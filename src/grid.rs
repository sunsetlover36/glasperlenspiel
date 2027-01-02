use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, stdout, IsTerminal};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::{cursor, execute};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line as TuiLine, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::algebra::{
    self, Crystal, CrystalCore, LawMode, Outcome, Rotor, Value,
};
use crate::ast::Expr;
use crate::cartridge::CartridgeData;
use crate::crawl::{self, CrawlOptions, PageFetcher, SteerTarget};
use crate::engine::{Engine, EngineStateSnapshot, SymbolStateExport};
use crate::explain::{self, ExplainClient};
use crate::frontier::{self, FrontierHit};
use crate::engine::RunResult;
use crate::ingest;
use crate::parser;
use crate::GlasError;

pub fn fuzzy_match(query: &str, text: &str) -> bool {
    let q: Vec<char> = query
        .to_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if q.is_empty() {
        return true;
    }
    let mut qi = 0usize;
    for ch in text.to_lowercase().chars() {
        if ch == q[qi] {
            qi += 1;
            if qi == q.len() {
                return true;
            }
        }
    }
    false
}

struct TerminalGuard {
    active: bool,
}

impl TerminalGuard {
    fn enter() -> crate::Result<Self> {
        enable_raw_mode()?;
        execute!(stdout(), EnterAlternateScreen, cursor::Hide)?;
        Ok(Self { active: true })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = execute!(stdout(), LeaveAlternateScreen, cursor::Show);
            let _ = disable_raw_mode();
            self.active = false;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewMode {
    Grid,
    Read,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReadLine {
    pub text: String,
    pub bead_id: Option<usize>,
    /// Char offset of this wrapped line inside the bead's canonical text.
    pub char_start: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct ReadBuffer {
    pub doc_key: String,
    pub title: String,
    pub year: Option<i32>,
    pub lines: Vec<ReadLine>,
    pub bead_order: Vec<usize>,
    pub bead_starts: BTreeMap<usize, usize>,
    pub bead_texts: BTreeMap<usize, String>,
    pub target_bead: usize,
    pub cursor_line: usize,
    pub scroll_line: usize,
    pub staged: bool,
    /// Number of leading lines in `lines` that belong to the scrollable flow
    /// legend (including its blank separator line). Zero when no legend is
    /// inserted.
    pub legend_count: usize,
}

pub const READ_GUTTER_WIDTH: u16 = 18;
pub const READ_MIN_FLOW_WIDTH: u16 = 96;
pub const READ_MAX_TEXT_WIDTH: usize = 78;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ReadColumnLayout {
    text_x: u16,
    text_w: u16,
    gutter_x: u16,
    gutter_w: u16,
    bar_x: u16,
    bar_w: u16,
}

pub fn read_wrap_width(terminal_width: usize) -> usize {
    terminal_width.saturating_sub(6).min(78).max(20)
}

fn flow_text_width(terminal_width: u16, bar_w: u16) -> u16 {
    terminal_width
        .saturating_sub(READ_GUTTER_WIDTH + bar_w + 2)
        .min(READ_MAX_TEXT_WIDTH as u16)
        .max(20)
}

fn truncate_with_ellipsis(text: &str, max: usize) -> String {
    if max == 0 {
        return String::new();
    }
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max - 1).collect();
    out.push('…');
    out
}

fn gutter_label_placement(
    layout: ReadColumnLayout,
    label: &str,
) -> Option<(u16, u16, String)> {
    if layout.gutter_w < 2 || layout.gutter_x >= layout.bar_x {
        return None;
    }
    // Keep one quiet space between the right-aligned label and the bar.
    let max_chars = layout.gutter_w.saturating_sub(1) as usize;
    let text = truncate_with_ellipsis(label, max_chars);
    let len = text.chars().count() as u16;
    if len == 0 || len > max_chars as u16 {
        return None;
    }
    let x = layout.gutter_x + max_chars as u16 - len;
    Some((x, len, text))
}

fn read_column_layout(area: Rect, use_gutter: bool, bar_w: u16) -> ReadColumnLayout {
    if use_gutter && area.width >= READ_MIN_FLOW_WIDTH {
        let gutter_w = READ_GUTTER_WIDTH;
        let bar_w = bar_w.clamp(1, 2);
        let text_w = flow_text_width(area.width, bar_w);
        let block_w = gutter_w + bar_w + 2 + text_w;
        let block_x = area.x + area.width.saturating_sub(block_w) / 2;
        ReadColumnLayout {
            text_x: block_x + gutter_w + bar_w + 2,
            text_w,
            gutter_x: block_x,
            gutter_w,
            bar_x: block_x + gutter_w,
            bar_w,
        }
    } else {
        let text_w = read_wrap_width(area.width as usize) as u16;
        let text_x = area.x + area.width.saturating_sub(text_w) / 2;
        ReadColumnLayout {
            text_x,
            text_w,
            gutter_x: text_x,
            gutter_w: 0,
            bar_x: text_x,
            bar_w: 0,
        }
    }
}

pub fn wrap_read_paragraph(paragraph: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let text = paragraph.trim_end();
    if text.trim().is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut current = String::new();
    let mut current_len = 0usize;
    for word in text.split_whitespace() {
        let wlen = word.chars().count();
        if current_len == 0 {
            if wlen <= width {
                current.push_str(word);
                current_len = wlen;
            } else {
                let chars: Vec<char> = word.chars().collect();
                for chunk in chars.chunks(width) {
                    out.push(chunk.iter().collect());
                }
            }
        } else if current_len + 1 + wlen <= width {
            current.push(' ');
            current.push_str(word);
            current_len += 1 + wlen;
        } else {
            out.push(std::mem::take(&mut current));
            current_len = 0;
            if wlen <= width {
                current.push_str(word);
                current_len = wlen;
            } else {
                let chars: Vec<char> = word.chars().collect();
                for chunk in chars.chunks(width) {
                    out.push(chunk.iter().collect());
                }
            }
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

impl ReadBuffer {
    pub fn build(
        engine: &Engine,
        doc_key: &str,
        initial_bead: usize,
        terminal_width: usize,
    ) -> crate::Result<Self> {
        Self::build_wrapped(
            engine,
            doc_key,
            initial_bead,
            read_wrap_width(terminal_width),
        )
    }

    pub fn build_wrapped(
        engine: &Engine,
        doc_key: &str,
        initial_bead: usize,
        width: usize,
    ) -> crate::Result<Self> {
        let data = engine.data();
        let ids = data.doc_bead_ids(doc_key);
        if ids.is_empty() {
            return Err(GlasError::msg(format!(
                "document '{}' has no beads",
                doc_key
            )));
        }
        let first = data.bead(ids[0]);
        let title = first.title.clone();
        let year = first.year;
        let mut lines: Vec<ReadLine> = Vec::new();
        let mut bead_starts = BTreeMap::new();
        let mut bead_texts = BTreeMap::new();
        for (idx, &id) in ids.iter().enumerate() {
            let b = data.bead(id);
            let full = engine
                .bead_full_text(id)
                .unwrap_or_else(|_| b.snippet.clone());
            bead_starts.insert(id, lines.len());
            bead_texts.insert(id, full.clone());
            let canonical = canonical_read_text(&full);
            let mut search_byte = 0usize;
            let mut wrote = false;
            for paragraph in full.lines() {
                let wrapped = wrap_read_paragraph(paragraph, width);
                for line in wrapped {
                    let found = canonical[search_byte..]
                        .find(&line)
                        .map(|rel| search_byte + rel)
                        .unwrap_or(search_byte);
                    let char_start = canonical[..found].chars().count();
                    search_byte = (found + line.len()).min(canonical.len());
                    lines.push(ReadLine {
                        text: line,
                        bead_id: Some(id),
                        char_start: Some(char_start),
                    });
                    wrote = true;
                }
            }
            if !wrote {
                lines.push(ReadLine {
                    text: b.snippet.clone(),
                    bead_id: Some(id),
                    char_start: Some(0),
                });
            }
            if idx + 1 < ids.len() {
                lines.push(ReadLine {
                    text: String::new(),
                    bead_id: None,
                    char_start: None,
                });
            }
        }
        let target_bead = if ids.contains(&initial_bead) {
            initial_bead
        } else {
            ids[0]
        };
        let scroll_line = *bead_starts.get(&target_bead).unwrap_or(&0);
        Ok(Self {
            doc_key: doc_key.to_string(),
            title,
            year,
            lines,
            bead_order: ids,
            bead_starts,
            bead_texts,
            target_bead,
            cursor_line: scroll_line,
            scroll_line,
            staged: false,
            legend_count: 0,
        })
    }

    /// Build a clean read view directly from a staged crawler document,
    /// before it is ingested into `meta.sqlite`.
    pub fn from_staged(doc: &StagedDoc, terminal_width: usize) -> Self {
        let width = read_wrap_width(terminal_width);
        let chunks = doc.chunks();
        let mut lines: Vec<ReadLine> = Vec::new();
        let mut bead_starts = BTreeMap::new();
        let mut bead_order = Vec::new();
        let mut bead_texts = BTreeMap::new();
        for (idx, chunk) in chunks.iter().enumerate() {
            bead_order.push(idx);
            bead_starts.insert(idx, lines.len());
            bead_texts.insert(idx, chunk.full_text.clone());
            let canonical = canonical_read_text(&chunk.full_text);
            let mut search_byte = 0usize;
            let mut wrote = false;
            for paragraph in chunk.full_text.lines() {
                for line in wrap_read_paragraph(paragraph, width) {
                    let found = canonical[search_byte..]
                        .find(&line)
                        .map(|rel| search_byte + rel)
                        .unwrap_or(search_byte);
                    let char_start = canonical[..found].chars().count();
                    search_byte = (found + line.len()).min(canonical.len());
                    lines.push(ReadLine {
                        text: line,
                        bead_id: Some(idx),
                        char_start: Some(char_start),
                    });
                    wrote = true;
                }
            }
            if !wrote {
                lines.push(ReadLine {
                    text: chunk.snippet.clone(),
                    bead_id: Some(idx),
                    char_start: Some(0),
                });
            }
            if idx + 1 < chunks.len() {
                lines.push(ReadLine {
                    text: String::new(),
                    bead_id: None,
                    char_start: None,
                });
            }
        }
        Self {
            doc_key: doc.doc_key.clone(),
            title: doc.title.clone(),
            year: doc.year,
            lines,
            bead_order,
            bead_starts,
            bead_texts,
            target_bead: 0,
            cursor_line: 0,
            scroll_line: 0,
            staged: true,
            legend_count: 0,
        }
    }

    pub fn remove_legend_at_top(&mut self) {
        let count = self.legend_count.min(self.lines.len());
        if count > 0 {
            self.lines.drain(0..count);
            for start in self.bead_starts.values_mut() {
                *start = start.saturating_sub(count);
            }
        }
        self.legend_count = 0;
    }

    pub fn insert_legend_at_top(&mut self, legend_lines: &[String]) {
        if legend_lines.is_empty() {
            return;
        }
        let count = legend_lines.len();
        for start in self.bead_starts.values_mut() {
            *start += count;
        }
        let mut new_lines = Vec::with_capacity(count + self.lines.len());
        for text in legend_lines {
            new_lines.push(ReadLine {
                text: text.clone(),
                bead_id: None,
                char_start: None,
            });
        }
        new_lines.append(&mut self.lines);
        self.lines = new_lines;
        self.legend_count = count;
    }

    pub fn max_scroll(&self, body_h: usize) -> usize {
        self.lines.len().saturating_sub(body_h.max(1))
    }

    pub fn scroll(&mut self, delta: isize, body_h: usize) {
        self.move_cursor(delta, body_h);
    }

    pub fn ensure_cursor_visible(&mut self, body_h: usize) {
        if self.lines.is_empty() {
            self.cursor_line = 0;
            self.scroll_line = 0;
            return;
        }
        let last = self.lines.len().saturating_sub(1);
        self.cursor_line = self.cursor_line.min(last);
        let h = body_h.max(1);
        let max_scroll = self.max_scroll(h);
        if self.cursor_line < self.scroll_line {
            self.scroll_line = self.cursor_line;
        } else if self.cursor_line >= self.scroll_line.saturating_add(h) {
            self.scroll_line = self.cursor_line.saturating_add(1).saturating_sub(h);
        }
        self.scroll_line = self.scroll_line.min(max_scroll);
    }

    pub fn move_cursor(&mut self, delta: isize, body_h: usize) {
        if self.lines.is_empty() {
            self.cursor_line = 0;
            self.scroll_line = 0;
            return;
        }
        let last = self.lines.len().saturating_sub(1) as isize;
        self.cursor_line = (self.cursor_line as isize + delta).clamp(0, last) as usize;
        self.ensure_cursor_visible(body_h);
    }

    pub fn jump_bead(&mut self, dir: i32, body_h: usize) {
        if self.bead_order.is_empty() {
            return;
        }
        let current = self.bead_at_cursor().unwrap_or(self.target_bead);
        let Some(pos) = self.bead_order.iter().position(|&id| id == current) else {
            return;
        };
        let next = (pos as i32 + dir).clamp(0, self.bead_order.len().saturating_sub(1) as i32) as usize;
        let id = self.bead_order[next];
        self.target_bead = id;
        let line = *self.bead_starts.get(&id).unwrap_or(&0);
        self.cursor_line = line.min(self.lines.len().saturating_sub(1));
        self.ensure_cursor_visible(body_h);
    }

    pub fn bead_at_cursor(&self) -> Option<usize> {
        if self.lines.is_empty() {
            return Some(self.target_bead);
        }
        let idx = self.cursor_line.min(self.lines.len() - 1);
        if let Some(id) = self.lines[idx].bead_id {
            return Some(id);
        }
        for distance in 1..self.lines.len() {
            if let Some(line) = self.lines.get(idx + distance) {
                if let Some(id) = line.bead_id {
                    return Some(id);
                }
            }
            if idx >= distance {
                if let Some(id) = self.lines[idx - distance].bead_id {
                    return Some(id);
                }
            }
        }
        Some(self.target_bead)
    }

    pub fn position_label(&self) -> String {
        let active = self.bead_at_cursor().unwrap_or(self.target_bead);
        let idx = self
            .bead_order
            .iter()
            .position(|&id| id == active)
            .unwrap_or(0);
        format!("{}/{}", idx + 1, self.bead_order.len())
    }
}

pub fn canonical_read_text(raw: &str) -> String {
    let mut out = String::new();
    for paragraph in raw.lines() {
        let normalized = paragraph
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if normalized.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(&normalized);
    }
    out
}

pub fn wrap_explanation_text(text: &str, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    for paragraph in text.split("\n\n") {
        let joined = paragraph
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if joined.is_empty() {
            continue;
        }
        let wrapped = wrap_read_paragraph(&joined, width);
        if wrapped.is_empty() {
            continue;
        }
        if !out.is_empty() {
            out.push(String::new());
        }
        out.extend(wrapped);
    }
    out
}

const READ_POLE_THRESHOLD: f32 = 0.24;
const READ_POLE_INDEPENDENCE: f32 = 0.35;
const ORBIT_TITLE_THRESHOLD: f32 = 0.30;
const MAX_MENTIONS_PER_BEAD: usize = 8;

#[derive(Clone, Debug)]
struct SelectedFlowPole {
    label: String,
    vector: Vec<f32>,
    doc_key: Option<String>,
}

fn read_pole_color(idx: usize) -> Color {
    match idx {
        0 => Color::LightRed,
        1 => Color::LightBlue,
        2 => Color::Green,
        _ => Color::Yellow,
    }
}

fn flow_legend_layout(flow: &ReadFlow, width: usize) -> Vec<Vec<(String, Option<Color>)>> {
    let width = width.max(1);
    let mut out: Vec<Vec<(String, Option<Color>)>> = Vec::new();
    let mut current: Vec<(String, Option<Color>)> = Vec::new();
    let mut current_len = 0usize;
    for (idx, pole) in flow.poles.iter().enumerate() {
        let raw = format!("{}● {}", idx + 1, pole.label);
        let item = if raw.chars().count() > width {
            truncate_with_ellipsis(&raw, width)
        } else {
            raw
        };
        let item_len = item.chars().count();
        if current_len > 0 && current_len + 3 + item_len > width {
            out.push(std::mem::take(&mut current));
            current_len = 0;
        }
        if current_len > 0 {
            current.push(("   ".to_string(), None));
            current_len += 3;
        }
        current.push((item, Some(read_pole_color(pole.color_idx))));
        current_len += item_len;
    }
    if !current.is_empty() {
        out.push(current);
    }
    // Quiet blank line between the legend and the first bead.
    out.push(Vec::new());
    out
}

fn flow_legend_plain_lines(flow: &ReadFlow, width: usize) -> Vec<String> {
    flow_legend_layout(flow, width)
        .into_iter()
        .map(|segments| {
            segments
                .into_iter()
                .map(|(text, _)| text)
                .collect::<String>()
        })
        .collect()
}

fn flow_legend_tui_lines(flow: &ReadFlow, width: usize) -> Vec<TuiLine<'static>> {
    flow_legend_layout(flow, width)
        .into_iter()
        .map(|segments| {
            let spans: Vec<Span<'static>> = segments
                .into_iter()
                .map(|(text, color)| match color {
                    Some(color) => Span::styled(text, Style::default().fg(color)),
                    None => Span::raw(text),
                })
                .collect();
            TuiLine::from(spans)
        })
        .collect()
}

fn clean_title_ws(title: &str) -> String {
    title.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_stop_title_word(word: &str) -> bool {
    matches!(
        word,
        "a" | "an" | "and" | "are" | "as" | "at" | "be" | "but" | "by" | "for" | "from"
            | "had" | "has" | "have" | "if" | "in" | "is" | "it" | "new" | "no" | "not"
            | "of" | "on" | "one" | "or" | "so" | "some" | "such" | "than" | "that" | "the"
            | "then" | "this" | "to" | "two" | "was" | "were" | "with" | "yes"
    )
}

fn title_is_noise(title: &str) -> bool {
    let clean = clean_title_ws(title);
    if clean.chars().count() < 4 {
        return true;
    }
    if clean.chars().all(|c| !c.is_alphabetic()) {
        return true;
    }
    let words: Vec<String> = clean
        .split_whitespace()
        .map(|w| {
            w.trim_matches(|c: char| !c.is_alphanumeric())
                .to_lowercase()
        })
        .filter(|w| !w.is_empty())
        .collect();
    words.is_empty() || words.iter().all(|w| is_stop_title_word(w))
}

fn strip_parentheticals(title: &str) -> String {
    let mut out = String::new();
    let mut depth = 0usize;
    for ch in title.chars() {
        match ch {
            '(' | '[' => depth += 1,
            ')' | ']' => {
                if depth > 0 {
                    depth -= 1;
                }
            }
            _ => {
                if depth == 0 {
                    out.push(ch);
                }
            }
        }
    }
    clean_title_ws(&out)
}

fn lower_char(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[derive(Clone, Debug)]
struct OrbitTarget {
    doc_key: String,
    pole_idx: usize,
}

#[derive(Clone, Debug, Default)]
struct OrbitTrieNode {
    children: HashMap<char, usize>,
    terminal: Option<OrbitTarget>,
}

struct OrbitLexicon {
    nodes: Vec<OrbitTrieNode>,
    max_len: usize,
}

fn select_flow_poles(
    data: &CartridgeData,
    groups: &[frontier::PoleGroup],
    read: &ReadBuffer,
) -> Vec<SelectedFlowPole> {
    if read.staged || groups.is_empty() || read.bead_order.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(f32, usize)> = Vec::new();
    for (idx, group) in groups.iter().enumerate() {
        let mut best = f32::NEG_INFINITY;
        for &id in &read.bead_order {
            if id >= data.len() {
                continue;
            }
            let s = algebra::dot(data.centered_vector(id), &group.vector);
            if s.is_finite() && s > best {
                best = s;
            }
        }
        if best.is_finite() {
            scored.push((best, idx));
        }
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let doc_vec = data
        .centroids
        .get(&read.doc_key)
        .map(|doc| algebra::center_and_normalize(&doc.vector, &data.corpus_mean));
    let mut used_docs: HashSet<String> = HashSet::new();
    let mut selected: Vec<SelectedFlowPole> = Vec::new();
    for (_, idx) in scored {
        if selected.len() >= 4 {
            break;
        }
        let group = &groups[idx];
        if !selected
            .iter()
            .all(|p| algebra::dot(&group.vector, &p.vector) < READ_POLE_INDEPENDENCE)
        {
            continue;
        }
        let mut label = group.label.clone();
        let mut doc_key = group.doc_key.clone();
        if doc_key.is_none() {
            if let Some(dv) = doc_vec.as_deref() {
                if let Some((nearest_key, nearest_title)) = nearest_document_for_pole(
                    data,
                    &group.vector,
                    dv,
                    &read.doc_key,
                    &used_docs,
                ) {
                    label = format!("~{}", nearest_title);
                    doc_key = Some(nearest_key);
                }
            }
        }
        if let Some(dk) = &doc_key {
            used_docs.insert(dk.clone());
        }
        selected.push(SelectedFlowPole {
            label,
            vector: group.vector.clone(),
            doc_key,
        });
    }
    selected
}

fn nearest_document_for_pole(
    data: &CartridgeData,
    pole_vec: &[f32],
    doc_vec: &[f32],
    current_doc_key: &str,
    used_docs: &HashSet<String>,
) -> Option<(String, String)> {
    let dim = data.dim;
    if pole_vec.len() != dim || doc_vec.len() != dim {
        return None;
    }
    let mut blended = vec![0.0f32; dim];
    for d in 0..dim {
        blended[d] = 0.7 * pole_vec[d] + 0.3 * doc_vec[d];
    }
    let query = algebra::normalize(&blended);
    if algebra::norm(&query) <= 1e-6 {
        return None;
    }
    let mut best: Option<(f32, String, String)> = None;
    for doc_key in &data.centroid_order {
        if doc_key == current_doc_key || used_docs.contains(doc_key) {
            continue;
        }
        let Some(doc) = data.centroids.get(doc_key) else {
            continue;
        };
        let centered = algebra::center_and_normalize(&doc.vector, &data.corpus_mean);
        let score = algebra::dot(&query, &centered);
        if !score.is_finite() {
            continue;
        }
        let title = doc
            .bead_ids
            .first()
            .and_then(|&id| data.beads.get(id))
            .map(|b| clean_title_ws(&b.title))
            .filter(|t| !t.is_empty())
            .unwrap_or_else(|| doc_key.clone());
        let better = match &best {
            None => true,
            Some((bs, bd, _)) => score > *bs || (score == *bs && doc_key < bd),
        };
        if better {
            best = Some((score, doc_key.clone(), title));
        }
    }
    best.map(|(_, dk, title)| (dk, title))
}

fn compute_margin_bars(
    data: &CartridgeData,
    read: &ReadBuffer,
    poles: &[SelectedFlowPole],
) -> BTreeMap<usize, Vec<usize>> {
    let mut bars = BTreeMap::new();
    if read.staged || poles.is_empty() {
        return bars;
    }
    for &id in &read.bead_order {
        if id >= data.len() {
            continue;
        }
        let bead_vec = data.centered_vector(id);
        let mut scored: Vec<(f32, usize)> = poles
            .iter()
            .enumerate()
            .filter_map(|(idx, pole)| {
                let s = algebra::dot(bead_vec, &pole.vector);
                if s.is_finite() && s >= READ_POLE_THRESHOLD {
                    Some((s, idx))
                } else {
                    None
                }
            })
            .collect();
        if scored.is_empty() {
            continue;
        }
        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        scored.truncate(2);
        bars.insert(id, scored.into_iter().map(|(_, idx)| idx).collect());
    }
    bars
}

fn build_orbit_lexicon(
    data: &CartridgeData,
    poles: &[SelectedFlowPole],
    current_doc_key: &str,
    current_title: &str,
) -> OrbitLexicon {
    let current_title_norm = clean_title_ws(current_title).to_lowercase();
    let candidates: Vec<(String, String, usize, f32)> = data
        .centroid_order
        .par_iter()
        .filter_map(|doc_key| {
            if doc_key == current_doc_key || doc_key.starts_with("note:") {
                return None;
            }
            let doc = data.centroids.get(doc_key)?;
            let lead = *doc.bead_ids.first()?;
            let title = clean_title_ws(&data.beads[lead].title);
            if title.to_lowercase() == current_title_norm || title_is_noise(&title) {
                return None;
            }
            let doc_vec = algebra::center_and_normalize(&doc.vector, &data.corpus_mean);
            let mut best = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            for (idx, pole) in poles.iter().enumerate() {
                let s = algebra::dot(&doc_vec, &pole.vector);
                if s.is_finite() && s > best {
                    best = s;
                    best_idx = idx;
                }
            }
            if !best.is_finite() || best < ORBIT_TITLE_THRESHOLD {
                return None;
            }
            Some((title, doc_key.clone(), best_idx, best))
        })
        .collect();

    let mut entries: HashMap<String, (String, usize, f32)> = HashMap::new();
    for (title, doc_key, pole_idx, score) in candidates {
        let mut variants = vec![title.clone()];
        let stripped = strip_parentheticals(&title);
        if stripped != title && stripped.chars().count() >= 5 {
            variants.push(stripped);
        }
        for variant in variants {
            if title_is_noise(&variant) {
                continue;
            }
            let key = variant.to_lowercase();
            let replace = match entries.get(&key) {
                None => true,
                Some((old_doc, _, old_score)) => {
                    score > *old_score || (score == *old_score && doc_key < *old_doc)
                }
            };
            if replace {
                entries.insert(key, (doc_key.clone(), pole_idx, score));
            }
        }
    }

    let mut nodes = vec![OrbitTrieNode::default()];
    let mut max_len = 0usize;
    for (key, (doc_key, pole_idx, _)) in entries {
        let chars: Vec<char> = key.chars().collect();
        if chars.is_empty() {
            continue;
        }
        max_len = max_len.max(chars.len());
        let mut node = 0usize;
        for ch in chars {
            let lower = lower_char(ch);
            let next = if let Some(&idx) = nodes[node].children.get(&lower) {
                idx
            } else {
                let idx = nodes.len();
                nodes.push(OrbitTrieNode::default());
                nodes[node].children.insert(lower, idx);
                idx
            };
            node = next;
        }
        nodes[node].terminal = Some(OrbitTarget {
            doc_key,
            pole_idx,
        });
    }
    OrbitLexicon { nodes, max_len }
}

fn scan_orbit_mentions(read: &ReadBuffer, lexicon: &OrbitLexicon) -> Vec<FlowMention> {
    let mut mentions = Vec::new();
    if lexicon.max_len == 0 {
        return mentions;
    }
    for &bead_id in &read.bead_order {
        let Some(raw) = read.bead_texts.get(&bead_id) else {
            continue;
        };
        let text = canonical_read_text(raw);
        let chars: Vec<char> = text.chars().collect();
        if chars.is_empty() {
            continue;
        }
        let mut i = 0usize;
        let mut accepted = 0usize;
        while i < chars.len() && accepted < MAX_MENTIONS_PER_BEAD {
            let mut node = 0usize;
            let mut j = i;
            let mut best: Option<(usize, OrbitTarget)> = None;
            while j < chars.len() && (j - i) < lexicon.max_len {
                let lower = lower_char(chars[j]);
                let Some(&next) = lexicon.nodes[node].children.get(&lower) else {
                    break;
                };
                node = next;
                j += 1;
                if let Some(target) = &lexicon.nodes[node].terminal {
                    let start_ok = i == 0 || !is_word_char(chars[i - 1]);
                    let end_ok = j == chars.len() || !is_word_char(chars[j]);
                    if start_ok && end_ok {
                        best = Some((j, target.clone()));
                    }
                }
            }
            if let Some((end, target)) = best {
                mentions.push(FlowMention {
                    bead_id,
                    char_start: i,
                    char_len: end - i,
                    doc_key: target.doc_key,
                    pole_idx: target.pole_idx,
                });
                accepted += 1;
                i = end;
            } else {
                i += 1;
            }
        }
    }
    mentions
}

fn eval_value_crystal(eval: &CellEval) -> Option<Crystal> {
    match eval.value.as_ref()? {
        Value::Crystal(crystal) => Some(crystal.clone()),
        Value::Rotor(rotor) => Some(rotor.to.clone()),
    }
}

fn grid_lens_crystal(
    engine: &Engine,
    board: &Board,
    cache: &HashMap<Pos, CellEval>,
    pos: Pos,
    depth: usize,
) -> Option<Crystal> {
    if depth > 32 {
        return None;
    }
    let data = engine.data();
    let cell = board.get(pos)?;
    let multi = |crystal: Crystal| {
        if frontier::analyze_lens(data, &crystal).multi_pole {
            Some(crystal)
        } else {
            None
        }
    };
    match cell {
        Cell::Source { .. } => {
            let crystal = eval_value_crystal(cache.get(&pos)?)?;
            multi(crystal)
        }
        Cell::Sink => {
            let driver = resolve_sink_driver(board, pos).ok().flatten()?;
            grid_lens_crystal(engine, board, cache, driver, depth + 1)
        }
        Cell::Stepper { orientation, .. } => {
            let driver = resolve_unary_driver(board, pos, *orientation).ok().flatten()?;
            grid_lens_crystal(engine, board, cache, driver, depth + 1)
        }
        Cell::Operator { op, orientation } if op.is_unary() => {
            let driver = resolve_unary_driver(board, pos, *orientation).ok().flatten()?;
            grid_lens_crystal(engine, board, cache, driver, depth + 1)
        }
        Cell::Operator { op, orientation } => {
            if let Some(eval) = cache.get(&pos) {
                if let Some(crystal) = eval_value_crystal(eval) {
                    if let Some(found) = multi(crystal) {
                        return Some(found);
                    }
                }
            }
            let (left, right) = binary_driver_positions(board, pos, *orientation).ok()?;
            let order = if matches!(op, GridOp::Horizon) {
                [right, left]
            } else {
                [right, left]
            };
            for driver in order.into_iter().flatten() {
                if let Some(found) = grid_lens_crystal(engine, board, cache, driver, depth + 1) {
                    return Some(found);
                }
            }
            None
        }
        Cell::Crawler { .. } => {
            let driver = resolve_input_driver(board, pos, Dir::N).ok().flatten()?;
            grid_lens_crystal(engine, board, cache, driver, depth + 1)
        }
        Cell::Valve { .. } => {
            let driver = resolve_input_driver(board, pos, Dir::W).ok().flatten()?;
            grid_lens_crystal(engine, board, cache, driver, depth + 1)
        }
        Cell::Wire | Cell::Note(_) | Cell::Latch { .. } => None,
    }
}

fn build_read_flow(
    data: &CartridgeData,
    groups: &[frontier::PoleGroup],
    read: &ReadBuffer,
) -> Option<ReadFlow> {
    let selected = select_flow_poles(data, groups, read);
    if selected.is_empty() {
        return None;
    }
    let margin_bars = compute_margin_bars(data, read, &selected);
    let lexicon = build_orbit_lexicon(data, &selected, &read.doc_key, &read.title);
    let mentions = scan_orbit_mentions(read, &lexicon);
    let poles = selected
        .iter()
        .enumerate()
        .map(|(idx, pole)| FlowPole {
            label: pole.label.clone(),
            color_idx: idx,
            doc_key: pole.doc_key.clone(),
        })
        .collect();
    Some(ReadFlow {
        poles,
        margin_bars,
        mentions,
    })
}

// ---------------------------------------------------------------------------
// Core spatial model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Pos {
    pub x: i32,
    pub y: i32,
}

impl Pos {
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    pub fn step(self, dir: Dir) -> Self {
        let (dx, dy) = dir.delta();
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dir {
    E = 0,
    S = 1,
    W = 2,
    N = 3,
}

impl Dir {
    const ALL: [Dir; 4] = [Dir::E, Dir::S, Dir::W, Dir::N];

    fn delta(self) -> (i32, i32) {
        match self {
            Dir::E => (1, 0),
            Dir::S => (0, 1),
            Dir::W => (-1, 0),
            Dir::N => (0, -1),
        }
    }

    fn opposite(self) -> Dir {
        match self {
            Dir::E => Dir::W,
            Dir::S => Dir::N,
            Dir::W => Dir::E,
            Dir::N => Dir::S,
        }
    }

    fn rotate(self, steps: u8) -> Dir {
        match (self as u8 + steps) % 4 {
            0 => Dir::E,
            1 => Dir::S,
            2 => Dir::W,
            _ => Dir::N,
        }
    }

    fn bit(self) -> u8 {
        match self {
            Dir::N => 1,
            Dir::E => 2,
            Dir::S => 4,
            Dir::W => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GridOp {
    Add,
    Sub,
    And,
    Horizon,
    Rotor,
    Bridge,
    Probe,
}

impl GridOp {
    pub fn symbol(self) -> &'static str {
        match self {
            GridOp::Add => "+",
            GridOp::Sub => "-",
            GridOp::And => "&",
            GridOp::Horizon => ">>",
            GridOp::Rotor => ":",
            GridOp::Bridge => "bridge",
            GridOp::Probe => "?",
        }
    }

    fn glyph(self) -> &'static str {
        match self {
            GridOp::Add => "+",
            GridOp::Sub => "-",
            GridOp::And => "&",
            GridOp::Horizon => ">",
            GridOp::Rotor => ":",
            GridOp::Bridge => "B",
            GridOp::Probe => "?",
        }
    }

    fn is_unary(self) -> bool {
        matches!(self, GridOp::Probe)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepperMode {
    Witnesses,
    Poles,
    Neighbors,
    Beads,
}

impl StepperMode {
    fn next(self) -> Self {
        match self {
            StepperMode::Witnesses => StepperMode::Poles,
            StepperMode::Poles => StepperMode::Neighbors,
            StepperMode::Neighbors => StepperMode::Beads,
            StepperMode::Beads => StepperMode::Witnesses,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            StepperMode::Witnesses => "witnesses",
            StepperMode::Poles => "poles",
            StepperMode::Neighbors => "neighbors",
            StepperMode::Beads => "beads",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ValveMode {
    Add,
    Sub,
}

impl ValveMode {
    fn symbol(self) -> &'static str {
        match self {
            ValveMode::Add => "+=",
            ValveMode::Sub => "-=",
        }
    }

    fn next(self) -> Self {
        match self {
            ValveMode::Add => ValveMode::Sub,
            ValveMode::Sub => ValveMode::Add,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StagedChunk {
    pub section: String,
    pub full_text: String,
    pub snippet: String,
    pub source_url: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StagedDoc {
    pub doc_key: String,
    pub title: String,
    pub year: Option<i32>,
    pub source_url: String,
    pub rows: Vec<serde_json::Value>,
}

impl StagedDoc {
    pub fn chunks(&self) -> Vec<StagedChunk> {
        self.rows
            .iter()
            .map(|row| StagedChunk {
                section: row
                    .get("section")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                full_text: row
                    .get("full_text")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                snippet: row
                    .get("snippet")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                source_url: row
                    .get("source_url")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub enum CrawlerFetchStatus {
    #[default]
    Idle,
    Fetching,
    Error(String),
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CrawlerPreview {
    pub status: CrawlerFetchStatus,
    pub staging_dir: Option<PathBuf>,
    pub docs: Vec<StagedDoc>,
    pub index: usize,
    pub last_kept: Option<String>,
    pub request_id: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CrawlerFetchResult {
    pub staging_dir: PathBuf,
    pub docs: Vec<StagedDoc>,
    pub kept_docs: usize,
    pub kept_chunks: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedRef {
    pub crawler: Pos,
    pub doc_index: usize,
}

fn default_crawler_max_pages() -> usize {
    6
}

fn default_crawler_depth() -> usize {
    1
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Cell {
    Source { expr: String },
    Operator { op: GridOp, orientation: u8 },
    Wire,
    Stepper {
        mode: StepperMode,
        index: usize,
        orientation: u8,
    },
    Sink,
    Crawler {
        #[serde(default = "default_crawler_max_pages")]
        max_pages: usize,
        #[serde(default = "default_crawler_depth")]
        depth: usize,
        #[serde(default)]
        jev_gate: bool,
        #[serde(default)]
        min_score: f32,
        #[serde(default)]
        rubric: String,
        #[serde(default)]
        focus: String,
    },
    Valve {
        mode: ValveMode,
        target: Option<String>,
    },
    Note(String),
    Latch {
        #[serde(default)]
        seed: Option<String>,
        #[serde(default)]
        value: Option<String>,
        #[serde(default)]
        rot: u8,
    },
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct LatchRuntime {
    /// Doc keys of the clocked states in chronological order (capped at 64).
    pub orbit_history: Vec<String>,
    /// Display titles parallel to `orbit_history`.
    pub orbit_titles: Vec<String>,
    /// Most recently detected cycle length, if any.
    pub period: Option<usize>,
    /// Total number of clock ticks applied (not capped).
    pub steps: usize,
}

impl Cell {
    pub fn source(expr: impl Into<String>) -> Self {
        Cell::Source { expr: expr.into() }
    }

    pub fn operator(op: GridOp) -> Self {
        Cell::Operator {
            op,
            orientation: 0,
        }
    }

    pub fn stepper(mode: StepperMode) -> Self {
        Cell::Stepper {
            mode,
            index: 0,
            orientation: 0,
        }
    }

    pub fn crawler() -> Self {
        Cell::Crawler {
            max_pages: default_crawler_max_pages(),
            depth: default_crawler_depth(),
            jev_gate: false,
            min_score: 0.0,
            rubric: String::new(),
            focus: String::new(),
        }
    }

    pub fn valve(mode: ValveMode) -> Self {
        Cell::Valve { mode, target: None }
    }

    pub fn latch() -> Self {
        Cell::Latch {
            seed: None,
            value: None,
            rot: 0,
        }
    }

    fn outputs(&self) -> Vec<Dir> {
        match self {
            Cell::Source { .. } => Dir::ALL.to_vec(),
            Cell::Operator { orientation, .. } => {
                let o = orientation % 4;
                vec![Dir::E.rotate(o), Dir::S.rotate(o)]
            }
            Cell::Stepper { orientation, .. } => {
                let o = orientation % 4;
                vec![Dir::E.rotate(o), Dir::S.rotate(o)]
            }
            Cell::Latch { rot, .. } => {
                let o = rot % 4;
                vec![Dir::E.rotate(o), Dir::S.rotate(o)]
            }
            Cell::Crawler { .. } | Cell::Valve { .. } | Cell::Sink => vec![Dir::E, Dir::S],
            Cell::Wire | Cell::Note(_) => Vec::new(),
        }
    }

    fn inputs(&self) -> Vec<Dir> {
        match self {
            Cell::Source { .. } | Cell::Wire => Vec::new(),
            Cell::Operator { orientation, .. } => {
                let o = orientation % 4;
                vec![Dir::W.rotate(o), Dir::N.rotate(o)]
            }
            Cell::Stepper { orientation, .. } => {
                let o = orientation % 4;
                vec![Dir::W.rotate(o), Dir::N.rotate(o)]
            }
            Cell::Latch { rot, .. } => {
                let o = rot % 4;
                vec![Dir::W.rotate(o), Dir::N.rotate(o)]
            }
            Cell::Crawler { .. } => vec![Dir::W, Dir::N],
            Cell::Valve { .. } => vec![Dir::W],
            Cell::Sink => Dir::ALL.to_vec(),
            Cell::Note(_) => Vec::new(),
        }
    }

    fn drives(&self, side: Dir) -> bool {
        self.outputs().contains(&side)
    }

    pub fn rotate(&mut self) -> bool {
        match self {
            Cell::Operator { orientation, .. } | Cell::Stepper { orientation, .. } => {
                *orientation = (*orientation + 1) % 4;
                true
            }
            Cell::Latch { rot, .. } => {
                *rot = (*rot + 1) % 4;
                true
            }
            _ => false,
        }
    }

    pub fn cycle_stepper_mode(&mut self) -> bool {
        match self {
            Cell::Stepper { mode, index, .. } => {
                *mode = mode.next();
                *index = 0;
                true
            }
            Cell::Valve { mode, .. } => {
                *mode = mode.next();
                true
            }
            Cell::Crawler { max_pages, .. } => {
                *max_pages = match *max_pages {
                    4 => 6,
                    6 => 8,
                    8 => 12,
                    _ => 6,
                };
                true
            }
            _ => false,
        }
    }

    fn glyph(&self) -> String {
        match self {
            Cell::Source { .. } => "S".to_string(),
            Cell::Operator { op, .. } => op.glyph().to_string(),
            Cell::Wire => "┼".to_string(),
            Cell::Stepper { .. } => "»".to_string(),
            Cell::Sink => "◉".to_string(),
            Cell::Crawler { .. } => "C".to_string(),
            Cell::Valve { mode, .. } => match mode {
                ValveMode::Add => "⊕".to_string(),
                ValveMode::Sub => "⊖".to_string(),
            },
            Cell::Note(_) => "#".to_string(),
            Cell::Latch { .. } => "R".to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Board {
    pub name: String,
    pub cells: BTreeMap<Pos, Cell>,
    /// Transient per-cell crawler runtime (never serialized to board JSON).
    pub crawler_runtime: HashMap<Pos, CrawlerPreview>,
    /// Transient per-cell latch orbit history (never serialized to board JSON).
    pub latch_runtime: HashMap<Pos, LatchRuntime>,
}

impl Board {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            cells: BTreeMap::new(),
            crawler_runtime: HashMap::new(),
            latch_runtime: HashMap::new(),
        }
    }

    pub fn put(&mut self, pos: Pos, cell: Cell) {
        self.cells.insert(pos, cell);
    }

    pub fn remove(&mut self, pos: Pos) -> Option<Cell> {
        self.cells.remove(&pos)
    }

    pub fn get(&self, pos: Pos) -> Option<&Cell> {
        self.cells.get(&pos)
    }

    pub fn step_stepper_at(&mut self, pos: Pos, delta: i32) -> bool {
        let Some(Cell::Stepper { index, .. }) = self.cells.get_mut(&pos) else {
            return false;
        };
        if delta >= 0 {
            *index = index.saturating_add(delta as usize);
        } else {
            *index = index.saturating_sub((-delta) as usize);
        }
        true
    }

    pub fn tick_all_steppers(&mut self) -> usize {
        let mut count = 0usize;
        for cell in self.cells.values_mut() {
            if let Cell::Stepper { index, .. } = cell {
                *index = index.saturating_add(1);
                count += 1;
            }
        }
        count
    }

    pub fn rotate_at(&mut self, pos: Pos) -> bool {
        match self.cells.get_mut(&pos) {
            Some(cell) => cell.rotate(),
            None => false,
        }
    }
}

#[derive(Serialize, Deserialize)]
struct StoredCell {
    x: i32,
    y: i32,
    cell: Cell,
}

#[derive(Serialize, Deserialize)]
struct BoardFile {
    version: u32,
    name: String,
    cells: Vec<StoredCell>,
}

fn sanitize_board_name(name: &str) -> crate::Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty()
        || trimmed.len() > 80
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
    {
        return Err(GlasError::msg(
            "board name must be 1-80 chars of [A-Za-z0-9._-]",
        ));
    }
    Ok(trimmed.to_string())
}

pub fn board_path(cartridge_dir: &Path, name: &str) -> crate::Result<PathBuf> {
    let safe = sanitize_board_name(name)?;
    Ok(cartridge_dir.join("boards").join(format!("{}.json", safe)))
}

pub fn save_board(cartridge_dir: &Path, board: &Board) -> crate::Result<PathBuf> {
    let path = board_path(cartridge_dir, &board.name)?;
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let file = BoardFile {
        version: 1,
        name: board.name.clone(),
        cells: board
            .cells
            .iter()
            .map(|(pos, cell)| StoredCell {
                x: pos.x,
                y: pos.y,
                cell: cell.clone(),
            })
            .collect(),
    };
    let text = serde_json::to_string_pretty(&file)?;
    fs::write(&path, text)?;
    Ok(path)
}

pub fn load_board(cartridge_dir: &Path, name: &str) -> crate::Result<Board> {
    let path = board_path(cartridge_dir, name)?;
    let text = fs::read_to_string(&path).map_err(|e| {
        GlasError::msg(format!("failed to read board {}: {}", path.display(), e))
    })?;
    let file: BoardFile = serde_json::from_str(&text)?;
    let mut board = Board::new(file.name);
    for sc in file.cells {
        board.cells.insert(Pos::new(sc.x, sc.y), sc.cell);
    }
    Ok(board)
}

pub fn list_boards(cartridge_dir: &Path) -> crate::Result<Vec<String>> {
    let dir = cartridge_dir.join("boards");
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("json") {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                names.push(stem.to_string());
            }
        }
    }
    names.sort();
    Ok(names)
}

// ---------------------------------------------------------------------------
// Port routing and cycle-safe evaluation
// ---------------------------------------------------------------------------

fn wire_component(board: &Board, start: Pos) -> Vec<Pos> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    let mut queue = VecDeque::new();
    if !matches!(board.cells.get(&start), Some(Cell::Wire)) {
        return out;
    }
    seen.insert(start);
    queue.push_back(start);
    while let Some(pos) = queue.pop_front() {
        out.push(pos);
        for dir in Dir::ALL {
            let next = pos.step(dir);
            if matches!(board.cells.get(&next), Some(Cell::Wire)) && seen.insert(next) {
                queue.push_back(next);
            }
        }
    }
    out
}

fn wire_drivers(board: &Board, component: &[Pos], component_set: &HashSet<Pos>) -> BTreeSet<Pos> {
    let mut drivers = BTreeSet::new();
    for &wire_pos in component {
        for dir in Dir::ALL {
            let neighbor = wire_pos.step(dir);
            if component_set.contains(&neighbor) {
                continue;
            }
            let Some(cell) = board.cells.get(&neighbor) else {
                continue;
            };
            // Side of the neighbor facing the wire is opposite(dir).
            if cell.drives(dir.opposite()) {
                drivers.insert(neighbor);
            }
        }
    }
    drivers
}

fn resolve_wire_driver(board: &Board, wire_pos: Pos) -> Result<Option<Pos>, String> {
    let component = wire_component(board, wire_pos);
    let set: HashSet<Pos> = component.iter().copied().collect();
    let drivers = wire_drivers(board, &component, &set);
    match drivers.len() {
        0 => Ok(None),
        1 => Ok(Some(*drivers.iter().next().unwrap())),
        n => Err(format!("ambiguous wire: {} drivers", n)),
    }
}

fn resolve_input_driver(
    board: &Board,
    pos: Pos,
    input_side: Dir,
) -> Result<Option<Pos>, String> {
    let neighbor_pos = pos.step(input_side);
    match board.cells.get(&neighbor_pos) {
        None => Ok(None),
        Some(Cell::Wire) => resolve_wire_driver(board, neighbor_pos),
        Some(cell) => {
            if cell.drives(input_side.opposite()) {
                Ok(Some(neighbor_pos))
            } else {
                Ok(None)
            }
        }
    }
}

fn resolve_unary_driver(board: &Board, pos: Pos, orientation: u8) -> Result<Option<Pos>, String> {
    let o = orientation % 4;
    let primary = Dir::W.rotate(o);
    if let Some(driver) = resolve_input_driver(board, pos, primary)? {
        return Ok(Some(driver));
    }
    let fallback = Dir::N.rotate(o);
    resolve_input_driver(board, pos, fallback)
}

fn resolve_sink_driver(board: &Board, pos: Pos) -> Result<Option<Pos>, String> {
    for side in [Dir::W, Dir::N, Dir::E, Dir::S] {
        if let Some(driver) = resolve_input_driver(board, pos, side)? {
            return Ok(Some(driver));
        }
    }
    Ok(None)
}

fn binary_driver_positions(
    board: &Board,
    pos: Pos,
    orientation: u8,
) -> Result<(Option<Pos>, Option<Pos>), String> {
    let o = orientation % 4;
    let left = resolve_input_driver(board, pos, Dir::W.rotate(o))?;
    let right = resolve_input_driver(board, pos, Dir::N.rotate(o))?;
    Ok((left, right))
}

fn cell_dependencies(board: &Board, pos: Pos) -> Vec<Pos> {
    let Some(cell) = board.cells.get(&pos) else {
        return Vec::new();
    };
    let mut deps = Vec::new();
    match cell {
        Cell::Source { .. } | Cell::Wire | Cell::Note(_) | Cell::Latch { .. } => {}
        Cell::Operator { op, orientation } => {
            if op.is_unary() {
                if let Ok(Some(d)) = resolve_unary_driver(board, pos, *orientation) {
                    deps.push(d);
                }
            } else if let Ok((l, r)) = binary_driver_positions(board, pos, *orientation) {
                if let Some(d) = l {
                    deps.push(d);
                }
                if let Some(d) = r {
                    deps.push(d);
                }
            }
        }
        Cell::Stepper { orientation, .. } => {
            if let Ok(Some(d)) = resolve_unary_driver(board, pos, *orientation) {
                deps.push(d);
            }
        }
        Cell::Sink => {
            if let Ok(Some(d)) = resolve_sink_driver(board, pos) {
                deps.push(d);
            }
        }
        Cell::Crawler { .. } => {
            for side in [Dir::W, Dir::N] {
                if let Ok(Some(d)) = resolve_input_driver(board, pos, side) {
                    deps.push(d);
                }
            }
        }
        Cell::Valve { .. } => {
            if let Ok(Some(d)) = resolve_input_driver(board, pos, Dir::W) {
                deps.push(d);
            }
        }
    }
    deps.sort();
    deps.dedup();
    deps
}

fn build_rev_deps(board: &Board) -> HashMap<Pos, Vec<Pos>> {
    let mut rev: HashMap<Pos, Vec<Pos>> = HashMap::new();
    for &pos in board.cells.keys() {
        for dep in cell_dependencies(board, pos) {
            rev.entry(dep).or_default().push(pos);
        }
    }
    for consumers in rev.values_mut() {
        consumers.sort();
        consumers.dedup();
    }
    rev
}

fn downstream_closure(
    rev: &HashMap<Pos, Vec<Pos>>,
    seeds: &BTreeSet<Pos>,
) -> BTreeSet<Pos> {
    let mut out = seeds.clone();
    let mut queue: VecDeque<Pos> = seeds.iter().copied().collect();
    while let Some(pos) = queue.pop_front() {
        if let Some(consumers) = rev.get(&pos) {
            for &next in consumers {
                if out.insert(next) {
                    queue.push_back(next);
                }
            }
        }
    }
    out
}

fn wire_neighbor_cells(board: &Board, wire_pos: Pos, out: &mut BTreeSet<Pos>) {
    let component = wire_component(board, wire_pos);
    let set: HashSet<Pos> = component.iter().copied().collect();
    for &wire in &component {
        for dir in Dir::ALL {
            let neighbor = wire.step(dir);
            if !set.contains(&neighbor) && board.cells.contains_key(&neighbor) {
                out.insert(neighbor);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct CellEval {
    pub compiled: String,
    pub atom: bool,
    pub value: Option<Value>,
    pub frontier_hits: Vec<FrontierHit>,
    pub error: Option<String>,
    pub top_bead: Option<usize>,
    pub top_doc: Option<String>,
    pub top_title: String,
    pub info: Option<String>,
    pub staged: Option<StagedRef>,
}

impl CellEval {
    fn incomplete() -> Self {
        Self {
            compiled: String::new(),
            atom: false,
            value: None,
            frontier_hits: Vec::new(),
            error: None,
            top_bead: None,
            top_doc: None,
            top_title: String::new(),
            info: None,
            staged: None,
        }
    }

    fn error(message: impl Into<String>) -> Self {
        Self {
            compiled: String::new(),
            atom: false,
            value: None,
            frontier_hits: Vec::new(),
            error: Some(message.into()),
            top_bead: None,
            top_doc: None,
            top_title: String::new(),
            info: None,
            staged: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GridEvaluation {
    pub cells: HashMap<Pos, CellEval>,
    pub cycle_cells: HashSet<Pos>,
}

impl GridEvaluation {
    pub fn cell(&self, pos: Pos) -> Option<&CellEval> {
        self.cells.get(&pos)
    }
}

fn stub_crystal(core: CrystalCore) -> Crystal {
    Crystal {
        core,
        witnesses: Vec::new(),
        outcome: Outcome::Unnamed {
            fit: 0.0,
            coherence: 0.0,
        },
        max_score: 0.0,
        override_scores: None,
        peek: Vec::new(),
        is_probe: false,
        from_lens: false,
    }
}

fn is_atom_expr(expr: &Expr) -> bool {
    matches!(
        expr,
        Expr::Ident(_)
            | Expr::Doc(_)
            | Expr::Str(_)
            | Expr::BeadRef(_)
            | Expr::WitnessRef(_)
            | Expr::MoveRef(_)
            | Expr::MoveWitnessRef(_, _)
            | Expr::Underscore
            | Expr::Number(_)
    )
}

fn describe_top(
    data: &CartridgeData,
    value: Option<&Value>,
    frontier_hits: &[FrontierHit],
) -> (Option<usize>, Option<String>, String) {
    if let Some(hit) = frontier_hits.first() {
        return (
            Some(hit.bead_id),
            Some(hit.doc_key.clone()),
            hit.title.clone(),
        );
    }
    let Some(value) = value else {
        return (None, None, String::new());
    };
    let crystal = match value {
        Value::Crystal(c) => c,
        Value::Rotor(r) => &r.to,
    };
    if let Some(w) = crystal.witnesses.first() {
        return (Some(w.bead_id), Some(w.doc_key.clone()), w.title.clone());
    }
    for pos in &crystal.core.pos {
        if let Some(dk) = &pos.doc_key {
            if let Some(doc) = data.centroids.get(dk) {
                if let Some(&lead) = doc.bead_ids.first() {
                    let title = data.beads[lead].title.clone();
                    return (Some(lead), Some(dk.clone()), title);
                }
            }
        }
    }
    match &crystal.outcome {
        Outcome::Named { title, .. } => (None, None, title.clone()),
        _ => (None, None, String::new()),
    }
}

fn find_doc_key(data: &CartridgeData, eval: &CellEval) -> Option<String> {
    if let Some(dk) = &eval.top_doc {
        return Some(dk.clone());
    }
    if let Some(id) = eval.top_bead {
        if id < data.len() {
            return Some(data.beads[id].doc_key.clone());
        }
    }
    if let Some(Value::Crystal(c)) = &eval.value {
        if let Some(w) = c.witnesses.first() {
            return Some(w.doc_key.clone());
        }
        if let Some(p) = c.core.pos.first() {
            if let Some(dk) = &p.doc_key {
                return Some(dk.clone());
            }
        }
    }
    None
}

fn eval_source(engine: &mut Engine, expr: &str) -> CellEval {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return CellEval::error("empty source expression");
    }
    let ast = match parser::parse_expr_str(trimmed) {
        Ok(ast) => ast,
        Err(e) => return CellEval::error(e.to_string()),
    };
    let atom = is_atom_expr(&ast);
    if let Expr::Str(s) = &ast {
        let s = s.trim();
        if s.starts_with("http://") || s.starts_with("https://") {
            return CellEval {
                compiled: trimmed.to_string(),
                atom: true,
                value: None,
                frontier_hits: Vec::new(),
                error: None,
                top_bead: None,
                top_doc: None,
                top_title: s.to_string(),
                info: Some("url".to_string()),
                staged: None,
            };
        }
    }
    match &ast {
        Expr::Doc(title) => {
            let Some(dk) = engine.data().resolve_doc_title(title) else {
                return CellEval::error(format!("no document matches '{}'", title));
            };
            let data = engine.data();
            let core = algebra::doc_core(data, &dk);
            let lead = data
                .centroids
                .get(&dk)
                .and_then(|d| d.bead_ids.first().copied());
            let top_title = lead
                .map(|id| data.beads[id].title.clone())
                .unwrap_or_else(|| title.clone());
            return CellEval {
                compiled: trimmed.to_string(),
                atom,
                value: Some(Value::Crystal(stub_crystal(core))),
                frontier_hits: Vec::new(),
                error: None,
                top_bead: lead,
                top_doc: Some(dk),
                top_title,
                info: None,
                staged: None,
            };
        }
        Expr::BeadRef(id) => {
            if *id >= engine.data().len() {
                return CellEval::error(format!(
                    "bead ${} does not exist (cartridge has {})",
                    id,
                    engine.data().len()
                ));
            }
            let data = engine.data();
            let core = algebra::bead_candle_core(data, *id);
            let b = data.bead(*id);
            return CellEval {
                compiled: trimmed.to_string(),
                atom,
                value: Some(Value::Crystal(stub_crystal(core))),
                frontier_hits: Vec::new(),
                error: None,
                top_bead: Some(*id),
                top_doc: Some(b.doc_key.clone()),
                top_title: b.title.clone(),
                info: None,
                staged: None,
            };
        }
        Expr::Ident(name) => {
            if engine.symbol(name).is_none() {
                let resolved = engine.data().resolve_title(name);
                if let Some(dk) = resolved {
                    let data = engine.data();
                    let core = algebra::doc_core(data, &dk);
                    let lead = data
                        .centroids
                        .get(&dk)
                        .and_then(|d| d.bead_ids.first().copied());
                    let top_title = lead
                        .map(|id| data.beads[id].title.clone())
                        .unwrap_or_else(|| name.clone());
                    return CellEval {
                        compiled: trimmed.to_string(),
                        atom,
                        value: Some(Value::Crystal(stub_crystal(core))),
                        frontier_hits: Vec::new(),
                        error: None,
                        top_bead: lead,
                        top_doc: Some(dk),
                        top_title,
                        info: None,
                        staged: None,
                    };
                }
            }
        }
        _ => {}
    }
    let value = if matches!(ast, Expr::Ident(_)) {
        engine.eval_lens_fast(trimmed).map(Value::Crystal)
    } else {
        engine.eval_ast(&ast)
    };
    match value {
        Ok(v) => {
            let (top_bead, top_doc, top_title) = describe_top(engine.data(), Some(&v), &[]);
            CellEval {
                compiled: trimmed.to_string(),
                atom,
                value: Some(v),
                frontier_hits: Vec::new(),
                error: None,
                top_bead,
                top_doc,
                top_title,
                info: None,
                staged: None,
            }
        }
        Err(e) => CellEval::error(e.to_string()),
    }
}

fn eval_latch(engine: &mut Engine, value: &Option<String>) -> CellEval {
    let expr = value.as_deref().map(str::trim).unwrap_or("");
    if expr.is_empty() {
        return CellEval {
            compiled: String::new(),
            atom: false,
            value: None,
            frontier_hits: Vec::new(),
            error: None,
            top_bead: None,
            top_doc: None,
            top_title: String::new(),
            info: Some("R ∅".to_string()),
            staged: None,
        };
    }
    let mut ev = eval_source(engine, expr);
    if ev.error.is_none() {
        ev.compiled = expr.to_string();
    }
    ev
}

impl LatchRuntime {
    pub fn reset(&mut self, state: Option<(String, String)>) {
        self.orbit_history.clear();
        self.orbit_titles.clear();
        self.period = None;
        self.steps = 0;
        if let Some((key, title)) = state {
            self.orbit_history.push(key);
            self.orbit_titles.push(title);
        }
    }

    pub fn observe(&mut self, key: String, title: String) {
        if let Some(pos) = self.orbit_history.iter().rposition(|k| k == &key) {
            self.period = Some(self.orbit_history.len() - pos);
        } else {
            self.period = None;
        }
        self.orbit_history.push(key);
        self.orbit_titles.push(title);
        self.steps += 1;
        while self.orbit_history.len() > 64 {
            self.orbit_history.remove(0);
            self.orbit_titles.remove(0);
        }
    }

    pub fn cycle_titles(&self) -> Vec<String> {
        let Some(period) = self.period else {
            return Vec::new();
        };
        if period == 1 {
            return self.orbit_titles.last().cloned().into_iter().collect();
        }
        let n = self.orbit_titles.len();
        let start = n.saturating_sub(period + 1);
        self.orbit_titles[start..].to_vec()
    }
}

#[derive(Clone, Debug)]
struct LatchUpdate {
    expr: String,
    key: String,
    title: String,
}

fn escape_glas_title(title: &str) -> String {
    title.replace('\\', "\\\\").replace('"', "\\\"")
}

fn latch_sample_from_eval(
    engine: &Engine,
    eval: &CellEval,
) -> Option<(String, String, String)> {
    if eval.error.is_some() {
        return None;
    }
    let data = engine.data();
    if let Some(id) = eval.top_bead {
        if id < data.len() {
            let b = data.bead(id);
            return Some((
                format!("${}", id),
                format!("${}", id),
                clean_title_ws(&b.title),
            ));
        }
    }
    if let Some(dk) = &eval.top_doc {
        if let Some(doc) = data.centroids.get(dk) {
            if let Some(&lead) = doc.bead_ids.first() {
                let b = data.bead(lead);
                return Some((
                    format!("${}", lead),
                    format!("${}", lead),
                    clean_title_ws(&b.title),
                ));
            }
        }
        let title = clean_title_ws(&eval.top_title);
        if !title.is_empty() {
            return Some((
                format!("@\"{}\"", escape_glas_title(&title)),
                dk.clone(),
                title,
            ));
        }
    }
    let title = clean_title_ws(&eval.top_title);
    if !title.is_empty() {
        return Some((
            format!("@\"{}\"", escape_glas_title(&title)),
            title.clone(),
            title,
        ));
    }
    None
}

fn latch_state_from_expr(engine: &mut Engine, expr: &str) -> (String, String) {
    let ev = eval_source(engine, expr);
    if ev.error.is_none() {
        if let Some((_, key, title)) = latch_sample_from_eval(engine, &ev) {
            return (key, title);
        }
    }
    (expr.to_string(), expr.to_string())
}

fn wrap_operand(eval: &CellEval) -> String {
    if eval.atom {
        eval.compiled.clone()
    } else {
        format!("({})", eval.compiled)
    }
}

#[cfg(test)]
thread_local! {
    static EVAL_EXECUTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn reset_eval_execution_count() {
    EVAL_EXECUTIONS.with(|c| c.set(0));
}

#[cfg(test)]
fn eval_execution_count() -> usize {
    EVAL_EXECUTIONS.with(|c| c.get())
}

#[cfg(test)]
fn record_eval_execution() {
    EVAL_EXECUTIONS.with(|c| c.set(c.get() + 1));
}

fn expect_crystal<'a>(value: &'a Option<Value>, what: &str) -> Result<&'a Crystal, String> {
    let value = value
        .as_ref()
        .ok_or_else(|| format!("{}: missing input", what))?;
    match value {
        Value::Crystal(c) => Ok(c),
        Value::Rotor(_) => Err(format!("{}: expected crystal, found rotor", what)),
    }
}

fn eval_cell_cached(
    engine: &mut Engine,
    board: &Board,
    pos: Pos,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &mut HashSet<Pos>,
    stack: &mut Vec<Pos>,
    cycle_cells: &mut HashSet<Pos>,
) -> CellEval {
    if let Some(cached) = cache.get(&pos) {
        if !dirty.contains(&pos) {
            return cached.clone();
        }
    }
    if stack.contains(&pos) {
        let start = stack.iter().position(|p| *p == pos).unwrap_or(0);
        for p in stack[start..].iter().copied() {
            cycle_cells.insert(p);
        }
        cycle_cells.insert(pos);
        let ce = CellEval::error("cycle");
        cache.insert(pos, ce.clone());
        dirty.remove(&pos);
        return ce;
    }
    #[cfg(test)]
    record_eval_execution();
    let Some(cell) = board.cells.get(&pos).cloned() else {
        return CellEval::incomplete();
    };
    if matches!(cell, Cell::Wire | Cell::Note(_)) {
        return CellEval::incomplete();
    }
    stack.push(pos);
    let ce = match cell {
        Cell::Source { expr } => eval_source(engine, &expr),
        Cell::Latch { seed, value, .. } => {
            let current = value.clone().or_else(|| seed.clone());
            eval_latch(engine, &current)
        }
        Cell::Wire | Cell::Note(_) => CellEval::incomplete(),
        Cell::Operator { op, orientation } => eval_operator(
            engine,
            board,
            pos,
            op,
            orientation,
            cache,
            dirty,
            stack,
            cycle_cells,
        ),
        Cell::Stepper {
            mode,
            index,
            orientation,
        } => eval_stepper(
            engine,
            board,
            pos,
            mode,
            index,
            orientation,
            cache,
            dirty,
            stack,
            cycle_cells,
        ),
        Cell::Sink => eval_sink(
            engine,
            board,
            pos,
            cache,
            dirty,
            stack,
            cycle_cells,
        ),
        Cell::Crawler { .. } => eval_crawler(engine, board, pos),
        Cell::Valve { mode, target } => eval_valve(
            engine,
            board,
            pos,
            mode,
            &target,
            cache,
            dirty,
            stack,
            cycle_cells,
        ),
    };
    stack.pop();
    if ce.error.as_deref() == Some("cycle") {
        cycle_cells.insert(pos);
    }
    cache.insert(pos, ce.clone());
    dirty.remove(&pos);
    ce
}

fn child_for_driver(
    engine: &mut Engine,
    board: &Board,
    driver: Option<Pos>,
    what: &str,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &mut HashSet<Pos>,
    stack: &mut Vec<Pos>,
    cycle_cells: &mut HashSet<Pos>,
) -> Result<Option<CellEval>, String> {
    let Some(driver_pos) = driver else {
        return Ok(None);
    };
    let eval = eval_cell_cached(
        engine,
        board,
        driver_pos,
        cache,
        dirty,
        stack,
        cycle_cells,
    );
    if let Some(err) = &eval.error {
        return Err(format!("{}: {}", what, err));
    }
    if eval.value.is_none()
        && eval.staged.is_none()
        && eval.info.is_none()
        && eval.top_bead.is_none()
    {
        return Ok(None);
    }
    Ok(Some(eval))
}

fn eval_operator(
    engine: &mut Engine,
    board: &Board,
    pos: Pos,
    op: GridOp,
    orientation: u8,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &mut HashSet<Pos>,
    stack: &mut Vec<Pos>,
    cycle_cells: &mut HashSet<Pos>,
) -> CellEval {
    if op.is_unary() {
        let driver = match resolve_unary_driver(board, pos, orientation) {
            Ok(d) => d,
            Err(e) => return CellEval::error(e),
        };
        let Some(input) = (match child_for_driver(
            engine,
            board,
            driver,
            "probe input",
            cache,
            dirty,
            stack,
            cycle_cells,
        ) {
            Ok(v) => v,
            Err(e) => return CellEval::error(e),
        }) else {
            return CellEval::incomplete();
        };
        let crystal = match expect_crystal(&input.value, "probe input") {
            Ok(c) => c.clone(),
            Err(e) => return CellEval::error(e),
        };
        let data = engine.data();
        let law = engine.law;
        let report = frontier::sharp_frontier(data, &crystal, 64);
        let (value, frontier_hits) = if report.multi_pole {
            if let Some(fc) = frontier::frontier_to_crystal(data, &report, &crystal) {
                (Value::Crystal(fc), report.hits)
            } else {
                (Value::Crystal(algebra::probe(data, &crystal, law)), Vec::new())
            }
        } else {
            (Value::Crystal(algebra::probe(data, &crystal, law)), Vec::new())
        };
        let (top_bead, top_doc, top_title) =
            describe_top(data, Some(&value), &frontier_hits);
        return CellEval {
            compiled: format!("?{}", wrap_operand(&input)),
            atom: false,
            value: Some(value),
            frontier_hits,
            error: None,
            top_bead,
            top_doc,
            top_title,
            info: None,
            staged: None,
        };
    }

    let (left_driver, right_driver) = match binary_driver_positions(board, pos, orientation) {
        Ok(v) => v,
        Err(e) => return CellEval::error(e),
    };
    let left = match child_for_driver(
        engine,
        board,
        left_driver,
        "left input",
        cache,
        dirty,
        stack,
        cycle_cells,
    ) {
        Ok(Some(v)) => v,
        Ok(None) => return CellEval::incomplete(),
        Err(e) => return CellEval::error(e),
    };
    let right = match child_for_driver(
        engine,
        board,
        right_driver,
        "right input",
        cache,
        dirty,
        stack,
        cycle_cells,
    ) {
        Ok(Some(v)) => v,
        Ok(None) => return CellEval::incomplete(),
        Err(e) => return CellEval::error(e),
    };

    let compiled = match op {
        GridOp::Bridge => format!(
            "bridge({}, {})",
            wrap_operand(&left),
            wrap_operand(&right)
        ),
        _ => format!(
            "{} {} {}",
            wrap_operand(&left),
            op.symbol(),
            wrap_operand(&right)
        ),
    };
    let data = engine.data();
    let law = engine.law;
    let value = match op {
        GridOp::Add | GridOp::Sub | GridOp::And => {
            let lc = match expect_crystal(&left.value, "left input") {
                Ok(c) => c,
                Err(e) => return CellEval::error(e),
            };
            let rc = match expect_crystal(&right.value, "right input") {
                Ok(c) => c,
                Err(e) => return CellEval::error(e),
            };
            let res = match op {
                GridOp::Add => algebra::add(data, lc, rc, law),
                GridOp::Sub => algebra::subtract(data, lc, rc, law),
                GridOp::And => algebra::harmonic(data, lc, rc, law),
                _ => unreachable!(),
            };
            Value::Crystal(res)
        }
        GridOp::Horizon => {
            let (Some(lv), Some(rv)) = (&left.value, &right.value) else {
                return CellEval::incomplete();
            };
            match algebra::shuffle_value_with_cache(data, lv, rv, law, None) {
                Ok(v) => v,
                Err(e) => return CellEval::error(e.to_string()),
            }
        }
        GridOp::Bridge => {
            let lc = match expect_crystal(&left.value, "bridge left") {
                Ok(c) => c,
                Err(e) => return CellEval::error(e),
            };
            let rc = match expect_crystal(&right.value, "bridge right") {
                Ok(c) => c,
                Err(e) => return CellEval::error(e),
            };
            Value::Crystal(algebra::bridge(data, lc, rc, law))
        }
        GridOp::Rotor => {
            let a = match expect_crystal(&left.value, "rotor left") {
                Ok(c) => c.clone(),
                Err(e) => return CellEval::error(e),
            };
            let b = match expect_crystal(&right.value, "rotor right") {
                Ok(c) => c.clone(),
                Err(e) => return CellEval::error(e),
            };
            let a_hat = a.pos_centroid().or_else(|| a.centroid()).unwrap_or_default();
            let b_hat = b.pos_centroid().or_else(|| b.centroid()).unwrap_or_default();
            let mut delta = vec![0.0f32; b_hat.len()];
            if !a_hat.is_empty() && a_hat.len() == b_hat.len() {
                let proj = algebra::dot(&b_hat, &a_hat);
                for i in 0..delta.len() {
                    delta[i] = b_hat[i] - proj * a_hat[i];
                }
                delta = algebra::normalize(&delta);
            }
            Value::Rotor(Rotor {
                from: a,
                to: b,
                delta,
            })
        }
        GridOp::Probe => unreachable!(),
    };
    let (top_bead, top_doc, top_title) = describe_top(data, Some(&value), &[]);
    CellEval {
        compiled,
        atom: false,
        value: Some(value),
        frontier_hits: Vec::new(),
        error: None,
        top_bead,
        top_doc,
        top_title,
        info: None,
        staged: None,
    }
}

fn nearest_neighbor_docs(data: &CartridgeData, query_doc: &str) -> Vec<usize> {
    let Some(query) = data.centroids.get(query_doc) else {
        return Vec::new();
    };
    let qv = algebra::center_and_normalize(&query.vector, &data.corpus_mean);
    let mut scored: Vec<(f32, String, usize)> = data
        .centroid_order
        .par_iter()
        .filter(|dk| dk.as_str() != query_doc && !dk.starts_with("note:"))
        .filter_map(|dk| {
            let doc = data.centroids.get(dk)?;
            let lead = *doc.bead_ids.first()?;
            let v = algebra::center_and_normalize(&doc.vector, &data.corpus_mean);
            let s = algebra::dot(&qv, &v);
            if !s.is_finite() {
                return None;
            }
            Some((s, dk.clone(), lead))
        })
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    scored.into_iter().take(64).map(|(_, _, lead)| lead).collect()
}

fn stepper_sequence(
    data: &CartridgeData,
    law: LawMode,
    eval: &CellEval,
    mode: StepperMode,
) -> Result<Vec<usize>, String> {
    match mode {
        StepperMode::Witnesses => {
            if !eval.frontier_hits.is_empty() {
                return Ok(eval.frontier_hits.iter().map(|h| h.bead_id).collect());
            }
            let ids: Vec<usize> = eval
                .value
                .as_ref()
                .map(|v| v.witnesses().iter().map(|w| w.bead_id).collect())
                .unwrap_or_default();
            if !ids.is_empty() {
                return Ok(ids);
            }
            if let Some(Value::Crystal(c)) = &eval.value {
                let report = frontier::sharp_frontier(data, c, 64);
                if report.multi_pole && !report.hits.is_empty() {
                    return Ok(report.hits.iter().map(|h| h.bead_id).collect());
                }
                let probe_c = algebra::probe(data, c, law);
                return Ok(probe_c.witnesses.iter().map(|w| w.bead_id).collect());
            }
            Ok(Vec::new())
        }
        StepperMode::Poles => {
            let crystal = match eval.value.as_ref() {
                Some(Value::Crystal(c)) => c,
                Some(Value::Rotor(r)) => &r.from,
                None => return Ok(Vec::new()),
            };
            let lens = frontier::analyze_lens(data, crystal);
            let mut out = Vec::new();
            for group in &lens.groups {
                let bead = group.member_beads.first().copied().or_else(|| {
                    group
                        .doc_key
                        .as_ref()
                        .and_then(|dk| data.centroids.get(dk))
                        .and_then(|d| d.bead_ids.first().copied())
                });
                if let Some(id) = bead {
                    if !out.contains(&id) {
                        out.push(id);
                    }
                }
            }
            Ok(out)
        }
        StepperMode::Neighbors => {
            let Some(dk) = find_doc_key(data, eval) else {
                return Ok(Vec::new());
            };
            Ok(nearest_neighbor_docs(data, &dk))
        }
        StepperMode::Beads => {
            let Some(dk) = find_doc_key(data, eval) else {
                return Ok(Vec::new());
            };
            Ok(data.doc_bead_ids(&dk))
        }
    }
}

fn eval_stepper(
    engine: &mut Engine,
    board: &Board,
    pos: Pos,
    mode: StepperMode,
    index: usize,
    orientation: u8,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &mut HashSet<Pos>,
    stack: &mut Vec<Pos>,
    cycle_cells: &mut HashSet<Pos>,
) -> CellEval {
    let driver = match resolve_unary_driver(board, pos, orientation) {
        Ok(d) => d,
        Err(e) => return CellEval::error(e),
    };
    let input = match child_for_driver(
        engine,
        board,
        driver,
        "stepper input",
        cache,
        dirty,
        stack,
        cycle_cells,
    ) {
        Ok(Some(v)) => v,
        Ok(None) => return CellEval::incomplete(),
        Err(e) => return CellEval::error(e),
    };
    let law = engine.law;
    let seq = match stepper_sequence(engine.data(), law, &input, mode) {
        Ok(seq) => seq,
        Err(e) => return CellEval::error(e),
    };
    if seq.is_empty() {
        return CellEval::error(format!("stepper {}: empty source", mode.as_str()));
    }
    let effective = index % seq.len();
    let bead = seq[effective];
    let data = engine.data();
    if bead >= data.len() {
        return CellEval::error(format!("stepper bead ${} out of range", bead));
    }
    let core = algebra::bead_candle_core(data, bead);
    let b = data.bead(bead);
    CellEval {
        compiled: format!("${}", bead),
        atom: true,
        value: Some(Value::Crystal(stub_crystal(core))),
        frontier_hits: Vec::new(),
        error: None,
        top_bead: Some(bead),
        top_doc: Some(b.doc_key.clone()),
        top_title: b.title.clone(),
        info: Some(format!("{} {}/{}", mode.as_str(), effective + 1, seq.len())),
        staged: None,
    }
}

fn eval_crawler(engine: &Engine, board: &Board, pos: Pos) -> CellEval {
    let data = engine.data();
    let Some(runtime) = board.crawler_runtime.get(&pos) else {
        return CellEval {
            compiled: String::new(),
            atom: false,
            value: None,
            frontier_hits: Vec::new(),
            error: None,
            top_bead: None,
            top_doc: None,
            top_title: String::new(),
            info: Some("C ∅".to_string()),
            staged: None,
        };
    };
    match &runtime.status {
        CrawlerFetchStatus::Fetching => {
            return CellEval {
                compiled: String::new(),
                atom: false,
                value: None,
                frontier_hits: Vec::new(),
                error: None,
                top_bead: None,
                top_doc: None,
                top_title: String::new(),
                info: Some("C …".to_string()),
                staged: None,
            };
        }
        CrawlerFetchStatus::Error(err) => {
            return CellEval {
                compiled: String::new(),
                atom: false,
                value: None,
                frontier_hits: Vec::new(),
                error: Some(err.clone()),
                top_bead: None,
                top_doc: None,
                top_title: String::new(),
                info: Some("C !".to_string()),
                staged: None,
            };
        }
        CrawlerFetchStatus::Idle => {}
    }
    if !runtime.docs.is_empty() {
        let idx = runtime.index.min(runtime.docs.len() - 1);
        let doc = &runtime.docs[idx];
        return CellEval {
            compiled: format!("@\"{}\"", doc.title),
            atom: true,
            value: None,
            frontier_hits: Vec::new(),
            error: None,
            top_bead: None,
            top_doc: Some(doc.doc_key.clone()),
            top_title: doc.title.clone(),
            info: Some(format!("C {}/{}", idx + 1, runtime.docs.len())),
            staged: Some(StagedRef {
                crawler: pos,
                doc_index: idx,
            }),
        };
    }
    if let Some(dk) = &runtime.last_kept {
        if let Some(meta) = data.centroids.get(dk) {
            if let Some(&lead) = meta.bead_ids.first() {
                let title = data.beads[lead].title.clone();
                let core = algebra::doc_core(data, dk);
                return CellEval {
                    compiled: format!("@\"{}\"", title),
                    atom: true,
                    value: Some(Value::Crystal(stub_crystal(core))),
                    frontier_hits: Vec::new(),
                    error: None,
                    top_bead: Some(lead),
                    top_doc: Some(dk.clone()),
                    top_title: title,
                    info: Some("C kept".to_string()),
                    staged: None,
                };
            }
        }
    }
    CellEval {
        compiled: String::new(),
        atom: false,
        value: None,
        frontier_hits: Vec::new(),
        error: None,
        top_bead: None,
        top_doc: None,
        top_title: String::new(),
        info: Some("C ∅".to_string()),
        staged: None,
    }
}

fn valve_target_name(board: &Board, pos: Pos, configured: &Option<String>) -> Option<String> {
    if let Some(target) = configured {
        let trimmed = target.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let east = board.cells.get(&pos.step(Dir::E))?;
    if let Cell::Source { expr } = east {
        if let Ok(Expr::Ident(name)) = parser::parse_expr_str(expr.trim()) {
            return Some(name);
        }
    }
    None
}

fn eval_valve(
    engine: &mut Engine,
    board: &Board,
    pos: Pos,
    mode: ValveMode,
    target: &Option<String>,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &mut HashSet<Pos>,
    stack: &mut Vec<Pos>,
    cycle_cells: &mut HashSet<Pos>,
) -> CellEval {
    let label = valve_target_name(board, pos, target).unwrap_or_else(|| "?".to_string());
    let info = Some(format!("{} {}", mode.symbol(), label));
    let driver = match resolve_input_driver(board, pos, Dir::W) {
        Ok(d) => d,
        Err(e) => return CellEval::error(e),
    };
    let input = match child_for_driver(
        engine,
        board,
        driver,
        "valve input",
        cache,
        dirty,
        stack,
        cycle_cells,
    ) {
        Ok(Some(v)) => v,
        Ok(None) => {
            let mut ce = CellEval::incomplete();
            ce.info = info;
            return ce;
        }
        Err(e) => return CellEval::error(e),
    };
    CellEval {
        compiled: input.compiled,
        atom: input.atom,
        value: input.value,
        frontier_hits: input.frontier_hits,
        error: input.error,
        top_bead: input.top_bead,
        top_doc: input.top_doc,
        top_title: input.top_title,
        info,
        staged: input.staged,
    }
}

fn group_staged_docs(rows: Vec<serde_json::Value>) -> Vec<StagedDoc> {
    let mut order: Vec<String> = Vec::new();
    let mut map: HashMap<String, StagedDoc> = HashMap::new();
    for row in rows {
        let doc_key = row
            .get("doc_key")
            .and_then(|v| v.as_str())
            .unwrap_or("staged")
            .to_string();
        let title = row
            .get("title")
            .and_then(|v| v.as_str())
            .unwrap_or(&doc_key)
            .to_string();
        let year = row.get("year").and_then(|v| v.as_i64()).map(|y| y as i32);
        let source_url = row
            .get("source_url")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if !map.contains_key(&doc_key) {
            order.push(doc_key.clone());
            map.insert(
                doc_key.clone(),
                StagedDoc {
                    doc_key: doc_key.clone(),
                    title,
                    year,
                    source_url,
                    rows: Vec::new(),
                },
            );
        }
        if let Some(doc) = map.get_mut(&doc_key) {
            doc.rows.push(row);
        }
    }
    order
        .into_iter()
        .filter_map(|dk| map.remove(&dk))
        .collect()
}

/// Run one bounded crawler-dispenser hop with an explicit fetcher. Used by
/// the background TUI worker and deterministic tests.
pub fn run_crawler_fetch_with_fetcher(
    seed_url: &str,
    steer: Option<SteerTarget>,
    cartridge_dir: &Path,
    staging_dir: &Path,
    depth: usize,
    max_pages: usize,
    fetcher: &dyn PageFetcher,
) -> crate::Result<CrawlerFetchResult> {
    run_crawler_fetch_configured_with_fetcher(
        seed_url,
        steer,
        cartridge_dir,
        staging_dir,
        depth,
        max_pages,
        false,
        0.0,
        "",
        "",
        fetcher,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_crawler_fetch_configured_with_fetcher(
    seed_url: &str,
    steer: Option<SteerTarget>,
    cartridge_dir: &Path,
    staging_dir: &Path,
    depth: usize,
    max_pages: usize,
    jev_gate: bool,
    min_score: f32,
    rubric: &str,
    focus: &str,
    fetcher: &dyn PageFetcher,
) -> crate::Result<CrawlerFetchResult> {
    let seed = seed_url.trim().trim_matches('"').to_string();
    if seed.is_empty() {
        return Err(GlasError::msg("crawler: empty seed URL"));
    }
    fs::create_dir_all(staging_dir)?;
    let cache_dir = cartridge_dir.join("staging");
    fs::create_dir_all(&cache_dir)?;
    let out = staging_dir.join("staged.jsonl");
    let rejected = staging_dir.join("rejected.jsonl");
    let focus = focus.trim();
    let opts = CrawlOptions {
        out: out.clone(),
        rejected_out: Some(rejected.clone()),
        cartridge: Some(cartridge_dir.to_path_buf()),
        depth,
        max_pages,
        same_domain: false,
        skip_existing: true,
        jev_gate,
        rubric: rubric.trim().to_string(),
        min_score,
        focus: if focus.is_empty() {
            None
        } else {
            Some(focus.to_string())
        },
        steer,
        cache_dir: Some(cache_dir),
    };
    let jev_client = if jev_gate || !focus.is_empty() {
        Some(crate::jev::JevClient::from_env().map_err(|e| {
            GlasError::msg(format!(
                "crawler: JEV_API_KEY (or TYPESAFE_API_KEY) is required for Jev settings: {}",
                e
            ))
        })?)
    } else {
        None
    };
    let jev_ref = jev_client
        .as_ref()
        .map(|c| c as &dyn crate::prepare::JevScorer);
    let summary = crawl::crawl_urls_with_fetcher(&[seed], &opts, fetcher, jev_ref)?;
    let rows = crawl::parse_rejected_rows(&out).unwrap_or_default();
    let kept_chunks = rows.len();
    let docs = group_staged_docs(rows);
    if docs.is_empty() {
        let rejected_rows = crawl::parse_rejected_rows(&rejected).unwrap_or_default();
        return Err(GlasError::msg(format_crawler_empty_error(
            &summary,
            &rejected_rows,
        )));
    }
    Ok(CrawlerFetchResult {
        staging_dir: staging_dir.to_path_buf(),
        kept_docs: docs.len(),
        kept_chunks,
        docs,
    })
}

fn format_crawler_empty_error(
    summary: &crawl::CrawlSummary,
    rejected_rows: &[serde_json::Value],
) -> String {
    if rejected_rows.is_empty() {
        return format!(
            "crawler: nothing staged (fetched {} page(s), rejected {})",
            summary.pages_fetched, summary.rejected
        );
    }
    let mut reasons: BTreeMap<String, (usize, String)> = BTreeMap::new();
    for row in rejected_rows {
        let reason = row
            .get("reason")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();
        let detail = row
            .get("full_text")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        let entry = reasons.entry(reason).or_insert((0, String::new()));
        entry.0 += 1;
        if entry.1.is_empty() && !detail.is_empty() {
            entry.1 = detail;
        }
    }
    let describe = |reason: &str, detail: &str| -> String {
        let text = match reason {
            "http_status_403" => "HTTP 403 (access blocked / bot protection)".to_string(),
            "http_status_404" => "HTTP 404 (not found)".to_string(),
            "fetch_error" => {
                if detail.is_empty() {
                    "fetch failed (network/HTTP error)".to_string()
                } else {
                    format!("fetch failed: {}", truncate_chars(detail, 120))
                }
            }
            "existing_source_url" | "existing_doc_key" => {
                "already in cartridge".to_string()
            }
            "too_short_or_js_stub" => "page too short / JS stub".to_string(),
            "unsupported_content_type" => "unsupported content type".to_string(),
            "scanned_or_unreadable_pdf" => "scanned or unreadable PDF".to_string(),
            "filtered_url" => "URL filtered".to_string(),
            "duplicate_in_batch" => "duplicate in batch".to_string(),
            "jev_below_threshold" => "below Jev threshold".to_string(),
            other if other.starts_with("http_status_") => {
                format!("HTTP {}", &other["http_status_".len()..])
            }
            other => other.to_string(),
        };
        text
    };
    let mut items: Vec<(usize, usize, String)> = reasons
        .iter()
        .map(|(reason, (count, detail))| {
            let priority = match reason.as_str() {
                "http_status_403" => 0,
                "fetch_error" => 1,
                "http_status_404" => 2,
                "existing_source_url" | "existing_doc_key" => 3,
                _ => 10,
            };
            (priority, *count, describe(reason, detail))
        })
        .collect();
    items.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
    let parts: Vec<String> = items
        .into_iter()
        .take(3)
        .map(|(_, count, text)| {
            if count > 1 {
                format!("{} ×{}", text, count)
            } else {
                text
            }
        })
        .collect();
    format!("crawler: {}", parts.join(" · "))
}

fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}

fn eval_sink(
    engine: &mut Engine,
    board: &Board,
    pos: Pos,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &mut HashSet<Pos>,
    stack: &mut Vec<Pos>,
    cycle_cells: &mut HashSet<Pos>,
) -> CellEval {
    let driver = match resolve_sink_driver(board, pos) {
        Ok(d) => d,
        Err(e) => return CellEval::error(e),
    };
    let input = match child_for_driver(
        engine,
        board,
        driver,
        "sink input",
        cache,
        dirty,
        stack,
        cycle_cells,
    ) {
        Ok(Some(v)) => v,
        Ok(None) => return CellEval::incomplete(),
        Err(e) => return CellEval::error(e),
    };
    CellEval {
        compiled: input.compiled,
        atom: input.atom,
        value: input.value,
        frontier_hits: input.frontier_hits,
        error: input.error,
        top_bead: input.top_bead,
        top_doc: input.top_doc,
        top_title: input.top_title,
        info: input.info,
        staged: input.staged,
    }
}

pub fn evaluate_board(engine: &mut Engine, board: &Board) -> GridEvaluation {
    let mut cache: HashMap<Pos, CellEval> = HashMap::new();
    let mut cycle_cells: HashSet<Pos> = HashSet::new();
    let mut dirty: HashSet<Pos> = board.cells.keys().copied().collect();
    let mut stack = Vec::new();
    for pos in board.cells.keys() {
        if !matches!(board.cells[pos], Cell::Wire) {
            eval_cell_cached(
                engine,
                board,
                *pos,
                &mut cache,
                &mut dirty,
                &mut stack,
                &mut cycle_cells,
            );
        }
    }
    GridEvaluation {
        cells: cache,
        cycle_cells,
    }
}

// ---------------------------------------------------------------------------
// Interactive grid shell
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct GridPickerItem {
    label: String,
    expr: String,
    detail: String,
}

struct GridPicker {
    items: Vec<GridPickerItem>,
    query: String,
    filtered: Vec<usize>,
    selected: usize,
}

impl GridPicker {
    fn new(items: Vec<GridPickerItem>) -> Self {
        let mut picker = Self {
            items,
            query: String::new(),
            filtered: Vec::new(),
            selected: 0,
        };
        picker.refilter();
        picker
    }

    fn refilter(&mut self) {
        self.filtered = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| self.query.is_empty() || fuzzy_match(&self.query, &item.label))
            .map(|(i, _)| i)
            .collect();
        if self.selected >= self.filtered.len() {
            self.selected = self.filtered.len().saturating_sub(1);
        }
    }

    fn push_char(&mut self, c: char) {
        self.query.push(c);
        self.selected = 0;
        self.refilter();
    }

    fn pop_char(&mut self) {
        self.query.pop();
        self.selected = 0;
        self.refilter();
    }

    fn move_selection(&mut self, delta: i32) {
        if self.filtered.is_empty() {
            self.selected = 0;
            return;
        }
        let max = self.filtered.len() - 1;
        let next = (self.selected as i32 + delta).clamp(0, max as i32) as usize;
        self.selected = next;
    }

    fn selected_item(&self) -> Option<&GridPickerItem> {
        self.filtered
            .get(self.selected)
            .and_then(|&idx| self.items.get(idx))
    }
}

#[derive(Clone, Debug)]
struct InspectWitness {
    doc_key: String,
    bead_id: usize,
    title: String,
}

#[derive(Clone, Debug)]
struct GridInspect {
    pos: Pos,
    compiled: String,
    title: String,
    error: Option<String>,
    info: Option<String>,
    details: Vec<String>,
    witnesses: Vec<InspectWitness>,
}

#[derive(Clone, Debug)]
struct StepperEntry {
    bead_id: usize,
    title: String,
}

#[derive(Clone, Debug)]
struct StepperListOverlay {
    pos: Pos,
    mode: StepperMode,
    items: Vec<StepperEntry>,
    active: usize,
    selected: usize,
    scroll: usize,
    picker: bool,
}

impl StepperListOverlay {
    fn cursor_index(&self) -> usize {
        if self.picker {
            self.selected
        } else {
            self.active
        }
    }

    fn clamp_scroll(&mut self, visible: usize) {
        let visible = visible.max(1);
        let max = self.items.len().saturating_sub(visible);
        if self.picker {
            if self.selected < self.scroll {
                self.scroll = self.selected;
            } else if self.selected >= self.scroll + visible {
                self.scroll = self.selected + 1 - visible;
            }
        }
        self.scroll = self.scroll.min(max);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GridMode {
    Normal,
    Input,
    Picker,
    Inspect,
    StepperInspect,
    StepperPicker,
    Result,
    CrawlerConfig,
    Help,
}

#[derive(Clone, Debug)]
struct CrawlerSettings {
    pos: Pos,
    selected: usize,
    editing: bool,
    input: String,
    note: Option<String>,
    depth: usize,
    max_pages: usize,
    jev_gate: bool,
    min_score: f32,
    rubric: String,
    focus: String,
}

impl CrawlerSettings {
    const FIELD_COUNT: usize = 6;

    fn from_cell(
        pos: Pos,
        depth: usize,
        max_pages: usize,
        jev_gate: bool,
        min_score: f32,
        rubric: String,
        focus: String,
    ) -> Self {
        Self {
            pos,
            selected: 0,
            editing: false,
            input: String::new(),
            note: None,
            depth,
            max_pages,
            jev_gate,
            min_score,
            rubric,
            focus,
        }
    }

    fn field_name(&self, idx: usize) -> &'static str {
        match idx {
            0 => "depth",
            1 => "max_pages",
            2 => "jev_gate",
            3 => "min_score",
            4 => "rubric",
            _ => "focus",
        }
    }

    fn field_value(&self, idx: usize) -> String {
        match idx {
            0 => self.depth.to_string(),
            1 => self.max_pages.to_string(),
            2 => {
                if self.jev_gate {
                    "on".to_string()
                } else {
                    "off".to_string()
                }
            }
            3 => format!("{:.2}", self.min_score),
            4 => self.rubric.clone(),
            _ => self.focus.clone(),
        }
    }

    fn start_edit(&mut self) {
        self.editing = true;
        self.note = None;
        self.input = self.field_value(self.selected);
    }

    fn commit_edit(&mut self) {
        let trimmed = self.input.trim();
        match self.selected {
            0 => match trimmed.parse::<usize>() {
                Ok(v) => {
                    self.depth = v.min(8);
                    self.note = None;
                }
                Err(_) => self.note = Some("depth must be an integer 0..8".to_string()),
            },
            1 => match trimmed.parse::<usize>() {
                Ok(v) => {
                    self.max_pages = v.clamp(1, 50);
                    self.note = None;
                }
                Err(_) => self.note = Some("max_pages must be an integer 1..50".to_string()),
            },
            3 => match trimmed.parse::<f32>() {
                Ok(v) if v.is_finite() => {
                    self.min_score = v.clamp(0.0, 1.0);
                    self.note = None;
                }
                _ => self.note = Some("min_score must be a number 0.0..1.0".to_string()),
            },
            4 => {
                self.rubric = self.input.clone();
                self.note = None;
            }
            5 => {
                self.focus = self.input.clone();
                self.note = None;
            }
            _ => {}
        }
        self.editing = false;
        self.input.clear();
    }

    fn adjust(&mut self, delta: i32) {
        self.note = None;
        match self.selected {
            0 => {
                let next = (self.depth as i32 + delta).clamp(0, 8) as usize;
                self.depth = next;
            }
            1 => {
                let next = (self.max_pages as i32 + delta).clamp(1, 50) as usize;
                self.max_pages = next;
            }
            2 => {
                self.jev_gate = !self.jev_gate;
            }
            3 => {
                let next = self.min_score + delta as f32 * 0.05;
                self.min_score = ((next.clamp(0.0, 1.0)) * 100.0).round() / 100.0;
            }
            4 | 5 => {
                self.start_edit();
            }
            _ => {}
        }
    }
}

#[derive(Clone, Debug)]
struct DocCompletion {
    start: usize,
    matches: Vec<String>,
    selected: Option<usize>,
}

const MAX_DOC_COMPLETIONS: usize = 6;

fn active_doc_quote(input: &str) -> Option<(usize, String)> {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut in_quote = false;
    let mut quote_start: Option<usize> = None;
    while i < bytes.len() {
        if bytes[i] == b'\\' {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            if in_quote {
                in_quote = false;
                quote_start = None;
            } else {
                in_quote = true;
                quote_start = if i > 0 && bytes[i - 1] == b'@' {
                    Some(i - 1)
                } else {
                    None
                };
            }
        }
        i += 1;
    }
    if in_quote {
        let start = quote_start?;
        let prefix = input.get(start + 2..).unwrap_or("").to_string();
        Some((start, prefix))
    } else {
        None
    }
}

fn doc_title_matches(engine: &Engine, prefix: &str) -> Vec<String> {
    if prefix.trim().is_empty() {
        return Vec::new();
    }
    let needle = prefix.to_lowercase();
    let data = engine.data();
    let mut titles: Vec<String> = Vec::new();
    let mut seen = HashSet::new();
    for doc_key in &data.centroid_order {
        let Some(doc) = data.centroids.get(doc_key) else {
            continue;
        };
        let Some(&lead) = doc.bead_ids.first() else {
            continue;
        };
        let Some(bead) = data.beads.get(lead) else {
            continue;
        };
        let title = clean_title_ws(&bead.title);
        if title.is_empty() {
            continue;
        }
        let key = title.to_lowercase();
        if seen.insert(key) {
            titles.push(title);
        }
    }
    let mut ranked: Vec<(u8, String, String)> = Vec::new();
    for title in titles {
        let lower = title.to_lowercase();
        let rank = if lower.starts_with(&needle) {
            0
        } else if lower
            .split(|c: char| !c.is_alphanumeric())
            .any(|word| !word.is_empty() && word.starts_with(&needle))
        {
            1
        } else if lower.contains(&needle) {
            2
        } else {
            continue;
        };
        ranked.push((rank, lower, title));
    }
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    ranked
        .into_iter()
        .take(MAX_DOC_COMPLETIONS)
        .map(|(_, _, title)| title)
        .collect()
}

fn refresh_grid_doc_completion(engine: &Engine, ui: &mut GridUi) {
    ui.doc_completion = active_doc_quote(&ui.input).and_then(|(start, prefix)| {
        let matches = doc_title_matches(engine, &prefix);
        if matches.is_empty() {
            None
        } else {
            Some(DocCompletion {
                start,
                matches,
                selected: None,
            })
        }
    });
}

fn cycle_grid_doc_completion(engine: &Engine, ui: &mut GridUi, dir: i32) {
    if ui.doc_completion.is_none() {
        refresh_grid_doc_completion(engine, ui);
    }
    let Some(completion) = ui.doc_completion.as_mut() else {
        return;
    };
    if completion.matches.is_empty() {
        return;
    }
    let len = completion.matches.len() as i32;
    let next = match completion.selected {
        None if dir >= 0 => 0usize,
        None => (len - 1) as usize,
        Some(idx) => (idx as i32 + dir).rem_euclid(len) as usize,
    };
    let title = completion.matches[next].clone();
    let escaped = title.replace('"', "\\\"");
    let replacement = format!("@\"{}\"", escaped);
    ui.input.truncate(completion.start);
    ui.input.push_str(&replacement);
    completion.selected = Some(next);
}

struct GridUi {
    mode: GridMode,
    input: String,
    doc_completion: Option<DocCompletion>,
    accum_mode: Option<ValveMode>,
    note_mode: bool,
    latch_mode: bool,
    picker: Option<GridPicker>,
    inspect: Option<GridInspect>,
    stepper_list: Option<StepperListOverlay>,
    crawler_settings: Option<CrawlerSettings>,
    result_lines: Vec<String>,
    message: Option<String>,
    wire_draw: bool,
}

impl Default for GridUi {
    fn default() -> Self {
        Self {
            mode: GridMode::Normal,
            input: String::new(),
            doc_completion: None,
            accum_mode: None,
            note_mode: false,
            latch_mode: false,
            picker: None,
            inspect: None,
            stepper_list: None,
            crawler_settings: None,
            result_lines: Vec::new(),
            message: None,
            wire_draw: false,
        }
    }
}

#[derive(Clone)]
struct GridUndo {
    board: Board,
    engine: EngineStateSnapshot,
}

#[derive(Clone, Debug)]
struct LatchResetWatch {
    generation: u64,
    before: HashMap<Pos, Option<String>>,
    clocked: HashSet<Pos>,
}

enum CrawlerMsg {
    Fetched {
        board_generation: u64,
        pos: Pos,
        request_id: u64,
        result: std::result::Result<CrawlerFetchResult, String>,
    },
}

enum EvalMsg {
    Done {
        generation: u64,
        cache: HashMap<Pos, CellEval>,
        cycle_cells: HashSet<Pos>,
    },
    Failed {
        generation: u64,
        error: String,
    },
}

#[derive(Clone, Debug)]
struct ReadExplanation {
    raw_text: String,
    lines: Vec<String>,
    scroll_line: usize,
}

#[derive(Clone, Debug)]
struct ExplainPending {
    generation: u64,
    scope_key: String,
    content_hash: String,
    model: String,
    lang: String,
}

#[derive(Clone, Debug)]
struct FlowPole {
    label: String,
    color_idx: usize,
    doc_key: Option<String>,
}

#[derive(Clone, Debug)]
struct FlowMention {
    bead_id: usize,
    char_start: usize,
    char_len: usize,
    doc_key: String,
    pole_idx: usize,
}

#[derive(Clone, Debug)]
struct ReadFlow {
    poles: Vec<FlowPole>,
    margin_bars: BTreeMap<usize, Vec<usize>>,
    mentions: Vec<FlowMention>,
}

#[derive(Clone, Debug)]
struct ReadJump {
    read: ReadBuffer,
    flow: Option<ReadFlow>,
    mention_focus: Option<usize>,
}

enum ExplainMsg {
    Done {
        generation: u64,
        result: std::result::Result<String, String>,
    },
}

struct GridApp {
    board: Board,
    cursor: Pos,
    camera: Pos,
    cache: HashMap<Pos, CellEval>,
    cycle_cells: HashSet<Pos>,
    deps_rev: HashMap<Pos, Vec<Pos>>,
    sink_prev: HashMap<Pos, (Option<usize>, String)>,
    changed_sinks: HashSet<Pos>,
    undo_stack: Vec<GridUndo>,
    redo_stack: Vec<GridUndo>,
    yank: Option<Cell>,
    active_stepper: Option<Pos>,
    baseline_symbols: SymbolStateExport,
    committed_sandbox: bool,
    status_notice: Option<String>,
    view: ViewMode,
    read: Option<ReadBuffer>,
    read_input: Option<String>,
    read_message: Option<String>,
    read_width: usize,
    read_explanation: Option<ReadExplanation>,
    read_show_explained: bool,
    read_flow: Option<ReadFlow>,
    read_mention_focus: Option<usize>,
    read_highlight_enabled: bool,
    read_jumps: Vec<ReadJump>,
    read_lens_groups: Option<frontier::LensPoles>,
    read_marked_beads: BTreeSet<usize>,
    explain_pending: Option<ExplainPending>,
    explain_tx: mpsc::Sender<ExplainMsg>,
    explain_rx: mpsc::Receiver<ExplainMsg>,
    explain_generation: u64,
    explain_client: Option<Arc<dyn ExplainClient>>,
    async_explain: bool,
    last_symbol: String,
    board_generation: u64,
    crawler_request_seq: u64,
    crawler_tx: mpsc::Sender<CrawlerMsg>,
    crawler_rx: mpsc::Receiver<CrawlerMsg>,
    async_eval: bool,
    eval_tx: mpsc::Sender<EvalMsg>,
    eval_rx: mpsc::Receiver<EvalMsg>,
    eval_generation: u64,
    eval_inflight: HashSet<Pos>,
    pending_latch_watch: Option<LatchResetWatch>,
    #[cfg(test)]
    panic_next_eval: bool,
    request_exit: bool,
    view_w: u16,
    view_h: u16,
}

impl GridApp {
    fn new(board: Board, baseline_symbols: SymbolStateExport) -> Self {
        let (crawler_tx, crawler_rx) = mpsc::channel();
        let (eval_tx, eval_rx) = mpsc::channel();
        let (explain_tx, explain_rx) = mpsc::channel();
        Self {
            board,
            cursor: Pos::new(0, 0),
            camera: Pos::new(0, -2),
            cache: HashMap::new(),
            cycle_cells: HashSet::new(),
            deps_rev: HashMap::new(),
            sink_prev: HashMap::new(),
            changed_sinks: HashSet::new(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            yank: None,
            active_stepper: None,
            baseline_symbols,
            committed_sandbox: false,
            status_notice: None,
            view: ViewMode::Grid,
            read: None,
            read_input: None,
            read_message: None,
            read_width: 0,
            read_explanation: None,
            read_show_explained: false,
            read_flow: None,
            read_mention_focus: None,
            read_highlight_enabled: true,
            read_jumps: Vec::new(),
            read_lens_groups: None,
            read_marked_beads: BTreeSet::new(),
            explain_pending: None,
            explain_tx,
            explain_rx,
            explain_generation: 0,
            explain_client: None,
            async_explain: false,
            last_symbol: "me".to_string(),
            board_generation: 0,
            crawler_request_seq: 0,
            crawler_tx,
            crawler_rx,
            async_eval: false,
            eval_tx,
            eval_rx,
            eval_generation: 0,
            eval_inflight: HashSet::new(),
            pending_latch_watch: None,
            #[cfg(test)]
            panic_next_eval: false,
            request_exit: false,
            view_w: 80,
            view_h: 20,
        }
    }

    fn ensure_camera(&mut self) {
        let w = self.view_w.max(1) as i32;
        let h = self.view_h.max(1) as i32;
        if self.cursor.x < self.camera.x + 2 {
            self.camera.x = self.cursor.x - 2;
        }
        if self.cursor.x >= self.camera.x + w - 1 {
            self.camera.x = self.cursor.x - w + 2;
        }
        if self.cursor.y < self.camera.y + 1 {
            self.camera.y = self.cursor.y - 1;
        }
        if self.cursor.y >= self.camera.y + h - 1 {
            self.camera.y = self.cursor.y - h + 2;
        }
    }

    fn spawn_async_eval(
        &mut self,
        engine: &Engine,
        board: Board,
        mut cache: HashMap<Pos, CellEval>,
        mut dirty: HashSet<Pos>,
        mut cycle_cells: HashSet<Pos>,
    ) -> crate::Result<()> {
        self.eval_generation = self.eval_generation.wrapping_add(1);
        let generation = self.eval_generation;
        self.eval_inflight.clear();
        if dirty.is_empty() {
            return Ok(());
        }
        let fork = engine.fork_for_eval()?;
        self.eval_inflight = dirty.clone();
        let tx = self.eval_tx.clone();
        #[cfg(test)]
        let force_panic = {
            let flag = self.panic_next_eval;
            self.panic_next_eval = false;
            flag
        };
        #[cfg(not(test))]
        let force_panic = false;
        std::thread::spawn(move || {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if force_panic {
                    panic!("injected worker panic");
                }
                let mut engine = fork;
                let mut stack = Vec::new();
                for pos in board.cells.keys() {
                    if !matches!(board.cells[pos], Cell::Wire) {
                        eval_cell_cached(
                            &mut engine,
                            &board,
                            *pos,
                            &mut cache,
                            &mut dirty,
                            &mut stack,
                            &mut cycle_cells,
                        );
                    }
                }
                (cache, cycle_cells)
            }));
            match outcome {
                Ok((cache, cycle_cells)) => {
                    let _ = tx.send(EvalMsg::Done {
                        generation,
                        cache,
                        cycle_cells,
                    });
                }
                Err(payload) => {
                    let detail = payload
                        .downcast_ref::<&str>()
                        .map(|s| (*s).to_string())
                        .or_else(|| payload.downcast_ref::<String>().cloned())
                        .unwrap_or_else(|| "worker panicked".to_string());
                    let _ = tx.send(EvalMsg::Failed {
                        generation,
                        error: detail,
                    });
                }
            }
        });
        Ok(())
    }

    fn poll_eval_messages(&mut self) {
        while let Ok(msg) = self.eval_rx.try_recv() {
            match msg {
                EvalMsg::Done {
                    generation,
                    cache,
                    cycle_cells,
                } => {
                    if generation != self.eval_generation {
                        continue;
                    }
                    self.cache = cache;
                    self.cycle_cells = cycle_cells;
                    self.eval_inflight.clear();
                    self.update_sinks();
                    if self
                        .pending_latch_watch
                        .as_ref()
                        .is_some_and(|w| w.generation == generation)
                    {
                        if let Some(watch) = self.pending_latch_watch.take() {
                            self.apply_latch_input_resets(&watch.before, &watch.clocked);
                        }
                    }
                }
                EvalMsg::Failed { generation, error } => {
                    if generation != self.eval_generation {
                        continue;
                    }
                    self.eval_inflight.clear();
                    self.pending_latch_watch = None;
                    self.status_notice = Some(format!("! eval failed: {}", error));
                    self.update_sinks();
                }
            }
        }
    }

    fn reset_eval_state(&mut self, engine: &mut Engine, reset_sinks: bool) -> crate::Result<()> {
        self.cache.clear();
        self.cycle_cells.clear();
        self.pending_latch_watch = None;
        self.deps_rev = build_rev_deps(&self.board);
        if reset_sinks {
            self.sink_prev.clear();
            self.changed_sinks.clear();
        }
        let mut dirty: HashSet<Pos> = self.board
            .cells
            .keys()
            .copied()
            .filter(|p| !matches!(self.board.cells[p], Cell::Wire))
            .collect();
        if self.async_eval {
            let board_snapshot = self.board.clone();
            if self
                .spawn_async_eval(
                    engine,
                    board_snapshot,
                    HashMap::new(),
                    dirty.clone(),
                    HashSet::new(),
                )
                .is_ok()
            {
                return Ok(());
            }
        }
        let mut cycle_tmp = HashSet::new();
        let mut stack = Vec::new();
        for pos in self.board.cells.keys() {
            if !matches!(self.board.cells[pos], Cell::Wire) {
                eval_cell_cached(
                    engine,
                    &self.board,
                    *pos,
                    &mut self.cache,
                    &mut dirty,
                    &mut stack,
                    &mut cycle_tmp,
                );
            }
        }
        self.cycle_cells = cycle_tmp;
        self.update_sinks();
        Ok(())
    }

    fn recompute_after(
        &mut self,
        engine: &mut Engine,
        changed: &[Pos],
        old_board: Option<&Board>,
        old_rev: Option<&HashMap<Pos, Vec<Pos>>>,
    ) {
        self.recompute_after_with_clocked(engine, changed, old_board, old_rev, &[]);
    }

    fn recompute_after_with_clocked(
        &mut self,
        engine: &mut Engine,
        changed: &[Pos],
        old_board: Option<&Board>,
        old_rev: Option<&HashMap<Pos, Vec<Pos>>>,
        clocked_latches: &[Pos],
    ) {
        let before_latches =
            self.latch_input_signatures(old_board.unwrap_or(&self.board));
        let clocked_latches: HashSet<Pos> = clocked_latches.iter().copied().collect();
        let mut seeds: BTreeSet<Pos> = changed.iter().copied().collect();
        for &pos in changed {
            if let Some(old) = old_board {
                if matches!(old.cells.get(&pos), Some(Cell::Wire)) {
                    wire_neighbor_cells(old, pos, &mut seeds);
                }
            }
            if matches!(self.board.cells.get(&pos), Some(Cell::Wire)) {
                wire_neighbor_cells(&self.board, pos, &mut seeds);
            }
        }
        let new_rev = build_rev_deps(&self.board);
        let mut dirty = seeds.clone();
        if let Some(rev) = old_rev {
            dirty.extend(downstream_closure(rev, &seeds));
        }
        dirty.extend(downstream_closure(&new_rev, &seeds));
        self.cache.retain(|p, _| self.board.cells.contains_key(p));
        for p in &dirty {
            self.cache.remove(p);
            self.cycle_cells.remove(p);
        }
        self.deps_rev = new_rev;
        let mut dirty_set: HashSet<Pos> = dirty.iter().copied().collect();
        let mut before_latches = before_latches;
        let mut clocked_latches = clocked_latches;

        // If a previous async generation is still pending, union its dirty
        // cells into the new generation's work set. Its result will be
        // discarded, so the latest generation must recompute both circuits.
        let prev_inflight = self.eval_inflight.clone();
        if !prev_inflight.is_empty() {
            dirty_set.extend(prev_inflight.iter().copied());
            for p in &prev_inflight {
                self.cache.remove(p);
                self.cycle_cells.remove(p);
            }
        }
        if let Some(prev_watch) = self.pending_latch_watch.take() {
            // Keep the earliest pre-change signature for any latch that was
            // already pending, and never lose a clocked latch position from
            // the superseded generation.
            for (pos, sig) in prev_watch.before {
                before_latches.insert(pos, sig);
            }
            clocked_latches.extend(prev_watch.clocked);
        }

        if self.async_eval {
            let board_snapshot = self.board.clone();
            let cache_snapshot = self.cache.clone();
            let cycle_snapshot = self.cycle_cells.clone();
            if dirty_set.is_empty() {
                let _ = self.spawn_async_eval(
                    engine,
                    board_snapshot,
                    cache_snapshot,
                    dirty_set.clone(),
                    cycle_snapshot,
                );
                self.pending_latch_watch = None;
                return;
            }
            if self
                .spawn_async_eval(
                    engine,
                    board_snapshot,
                    cache_snapshot,
                    dirty_set.clone(),
                    cycle_snapshot,
                )
                .is_ok()
            {
                self.pending_latch_watch = Some(LatchResetWatch {
                    generation: self.eval_generation,
                    before: before_latches,
                    clocked: clocked_latches,
                });
                return;
            }
        }
        self.pending_latch_watch = None;
        let mut cycle_tmp = self.cycle_cells.clone();
        let mut stack = Vec::new();
        for pos in self.board.cells.keys() {
            if !matches!(self.board.cells[pos], Cell::Wire) {
                eval_cell_cached(
                    engine,
                    &self.board,
                    *pos,
                    &mut self.cache,
                    &mut dirty_set,
                    &mut stack,
                    &mut cycle_tmp,
                );
            }
        }
        self.cycle_cells = cycle_tmp;
        self.update_sinks();
        self.apply_latch_input_resets(&before_latches, &clocked_latches);
    }

    fn update_sinks(&mut self) {
        let mut new_vals: Vec<(Pos, (Option<usize>, String))> = Vec::new();
        for (&pos, cell) in &self.board.cells {
            if matches!(cell, Cell::Sink) {
                let val = self
                    .cache
                    .get(&pos)
                    .map(|e| (e.top_bead, e.top_title.clone()))
                    .unwrap_or((None, String::new()));
                new_vals.push((pos, val));
            }
        }
        let active: HashSet<Pos> = new_vals.iter().map(|(p, _)| *p).collect();
        self.sink_prev.retain(|p, _| active.contains(p));
        self.changed_sinks.retain(|p| active.contains(p));
        for (pos, val) in new_vals {
            match self.sink_prev.get(&pos) {
                Some(prev) if prev != &val => {
                    self.changed_sinks.insert(pos);
                }
                Some(_) => {
                    self.changed_sinks.remove(&pos);
                }
                None => {
                    self.changed_sinks.remove(&pos);
                }
            }
            self.sink_prev.insert(pos, val);
        }
    }

    fn invalidate_all(&mut self, engine: &mut Engine) -> crate::Result<()> {
        self.reset_eval_state(engine, false)
    }

    fn push_undo(&mut self, engine: &Engine) {
        self.undo_stack.push(GridUndo {
            board: self.board.clone(),
            engine: engine.snapshot_working_state(),
        });
        if self.undo_stack.len() > 200 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
    }

    fn apply_edit<F: FnOnce(&mut Board)>(
        &mut self,
        engine: &mut Engine,
        changed: &[Pos],
        edit: F,
    ) -> crate::Result<()> {
        let old_board = self.board.clone();
        let old_rev = self.deps_rev.clone();
        self.push_undo(engine);
        edit(&mut self.board);
        for &pos in changed {
            let old_cell = old_board.cells.get(&pos);
            let new_cell = self.board.cells.get(&pos);
            let old_crawler = matches!(old_cell, Some(Cell::Crawler { .. }));
            let new_crawler = matches!(new_cell, Some(Cell::Crawler { .. }));
            if old_crawler != new_crawler || (old_crawler && old_cell != new_cell) {
                self.board.crawler_runtime.remove(&pos);
            }
        }
        self.recompute_after(engine, changed, Some(&old_board), Some(&old_rev));
        Ok(())
    }

    fn move_cursor(&mut self, engine: &mut Engine, dx: i32, dy: i32, wire_draw: bool) -> crate::Result<()> {
        let next = Pos::new(self.cursor.x + dx, self.cursor.y + dy);
        if wire_draw && !self.board.cells.contains_key(&self.cursor) {
            let pos = self.cursor;
            self.apply_edit(engine, &[pos], |board| board.put(pos, Cell::Wire))?;
        }
        self.cursor = next;
        if matches!(self.board.get(self.cursor), Some(Cell::Stepper { .. })) {
            self.active_stepper = Some(self.cursor);
        }
        Ok(())
    }

    fn place(&mut self, engine: &mut Engine, cell: Cell) -> crate::Result<()> {
        let pos = self.cursor;
        if matches!(cell, Cell::Stepper { .. }) {
            self.active_stepper = Some(pos);
        }
        if matches!(cell, Cell::Note(_))
            && matches!(
                self.board.get(pos),
                None | Some(Cell::Note(_))
            )
        {
            self.push_undo(engine);
            self.board.put(pos, cell);
            self.cache.remove(&pos);
            return Ok(());
        }
        if matches!(cell, Cell::Latch { .. }) {
            self.apply_edit(engine, &[pos], |board| {
                board.latch_runtime.remove(&pos);
                board.put(pos, cell);
            })
        } else {
            self.apply_edit(engine, &[pos], |board| board.put(pos, cell))
        }
    }

    fn place_note(&mut self, engine: &mut Engine, text: &str) {
        let pos = self.cursor;
        let trimmed = text.trim();
        if trimmed.is_empty() {
            if matches!(self.board.get(pos), Some(Cell::Note(_))) {
                self.push_undo(engine);
                self.board.remove(pos);
                self.cache.remove(&pos);
            }
            return;
        }
        let cell = Cell::Note(trimmed.to_string());
        if matches!(self.board.get(pos), None | Some(Cell::Note(_))) {
            self.push_undo(engine);
            self.board.put(pos, cell);
            self.cache.remove(&pos);
        } else if let Err(e) = self.apply_edit(engine, &[pos], |board| board.put(pos, cell)) {
            self.status_notice = Some(format!("! {}", e));
        }
    }

    fn delete_cursor(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let pos = self.cursor;
        if self.board.cells.contains_key(&pos) {
            if matches!(self.board.get(pos), Some(Cell::Note(_))) {
                self.push_undo(engine);
                self.board.remove(pos);
                self.cache.remove(&pos);
                return Ok(());
            }
            self.apply_edit(engine, &[pos], |board| {
                board.remove(pos);
                board.latch_runtime.remove(&pos);
            })?;
            if self.active_stepper == Some(pos) {
                self.active_stepper = None;
            }
        }
        Ok(())
    }

    fn rotate_cursor(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let pos = self.cursor;
        if matches!(
            self.board.get(pos),
            Some(Cell::Operator { .. } | Cell::Stepper { .. } | Cell::Latch { .. })
        ) {
            self.apply_edit(engine, &[pos], |board| {
                board.rotate_at(pos);
            })?;
        }
        Ok(())
    }

    fn cycle_stepper_mode(&mut self, engine: &mut Engine) -> crate::Result<bool> {
        let pos = self.cursor;
        if matches!(
            self.board.get(pos),
            Some(Cell::Stepper { .. } | Cell::Valve { .. } | Cell::Crawler { .. })
        ) {
            self.apply_edit(engine, &[pos], |board| {
                if let Some(cell) = board.cells.get_mut(&pos) {
                    cell.cycle_stepper_mode();
                }
            })?;
            if matches!(self.board.get(pos), Some(Cell::Stepper { .. })) {
                self.active_stepper = Some(pos);
            }
            Ok(true)
        } else {
            Ok(false)
        }
    }

    fn yank_cursor(&mut self) {
        self.yank = self.board.get(self.cursor).cloned();
    }

    fn paste_cursor(&mut self, engine: &mut Engine) -> crate::Result<bool> {
        let Some(cell) = self.yank.clone() else {
            return Ok(false);
        };
        if matches!(cell, Cell::Stepper { .. }) {
            self.active_stepper = Some(self.cursor);
        }
        let pos = self.cursor;
        if matches!(cell, Cell::Note(_))
            && matches!(self.board.get(pos), None | Some(Cell::Note(_)))
        {
            self.push_undo(engine);
            self.board.put(pos, cell);
            self.cache.remove(&pos);
            return Ok(true);
        }
        if matches!(cell, Cell::Latch { .. }) {
            self.apply_edit(engine, &[pos], |board| {
                board.latch_runtime.remove(&pos);
                board.put(pos, cell);
            })?;
        } else {
            self.apply_edit(engine, &[pos], |board| board.put(pos, cell))?;
        }
        Ok(true)
    }

    fn active_stepper_pos(&self) -> Option<Pos> {
        if matches!(self.board.get(self.cursor), Some(Cell::Stepper { .. })) {
            return Some(self.cursor);
        }
        if let Some(p) = self.active_stepper {
            if matches!(self.board.get(p), Some(Cell::Stepper { .. })) {
                return Some(p);
            }
        }
        self.board.cells.iter().find_map(|(p, c)| {
            if matches!(c, Cell::Stepper { .. }) {
                Some(*p)
            } else {
                None
            }
        })
    }

    fn step_active(&mut self, engine: &mut Engine, delta: i32) -> crate::Result<()> {
        let Some(pos) = self.active_stepper_pos() else {
            return Ok(());
        };
        let before = match self.board.get(pos) {
            Some(Cell::Stepper { index, .. }) => *index,
            _ => return Ok(()),
        };
        let old_board = self.board.clone();
        let old_rev = self.deps_rev.clone();
        self.push_undo(engine);
        let changed = self.board.step_stepper_at(pos, delta);
        let after = match self.board.get(pos) {
            Some(Cell::Stepper { index, .. }) => *index,
            _ => before,
        };
        if !changed || after == before {
            self.undo_stack.pop();
            return Ok(());
        }
        self.active_stepper = Some(pos);
        self.recompute_after(engine, &[pos], Some(&old_board), Some(&old_rev));
        Ok(())
    }

    fn tick_all(&mut self, engine: &mut Engine) -> crate::Result<()> {
        if self.async_eval && !self.eval_inflight.is_empty() {
            self.status_notice = Some("evaluating… wait for tick".to_string());
            return Ok(());
        }
        let steppers: Vec<Pos> = self
            .board
            .cells
            .iter()
            .filter_map(|(p, c)| {
                if matches!(c, Cell::Stepper { .. }) {
                    Some(*p)
                } else {
                    None
                }
            })
            .collect();
        let latches: Vec<Pos> = self
            .board
            .cells
            .iter()
            .filter_map(|(p, c)| {
                if matches!(c, Cell::Latch { .. }) {
                    Some(*p)
                } else {
                    None
                }
            })
            .collect();
        if steppers.is_empty() && latches.is_empty() {
            return Ok(());
        }
        // Sample every latch input from the current cache before mutating the
        // board, so multi-latch feedback circuits update synchronously.
        let mut updates: Vec<(Pos, LatchUpdate)> = Vec::new();
        for &pos in &latches {
            if let Ok(update) = self.latch_update_from_cache(engine, pos) {
                updates.push((pos, update));
            }
        }
        if steppers.is_empty() && updates.is_empty() {
            return Ok(());
        }
        let old_board = self.board.clone();
        let old_rev = self.deps_rev.clone();
        self.push_undo(engine);
        for &pos in &latches {
            self.ensure_latch_history(engine, pos);
        }
        self.board.tick_all_steppers();
        if self.active_stepper.is_none() {
            self.active_stepper = steppers.first().copied();
        }
        let mut changed = steppers.clone();
        for (pos, update) in updates {
            self.apply_latch_state(pos, update);
            changed.push(pos);
        }
        self.recompute_after_with_clocked(
            engine,
            &changed,
            Some(&old_board),
            Some(&old_rev),
            &latches,
        );
        Ok(())
    }

    fn undo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(GridUndo {
                board: self.board.clone(),
                engine: engine.snapshot_working_state(),
            });
            let runtime = self.board.crawler_runtime.clone();
            self.board = prev.board;
            self.board.crawler_runtime = runtime;
            engine.restore_working_state(prev.engine);
            self.reset_eval_state(engine, false)?;
        }
        Ok(())
    }

    fn redo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(GridUndo {
                board: self.board.clone(),
                engine: engine.snapshot_working_state(),
            });
            let runtime = self.board.crawler_runtime.clone();
            self.board = next.board;
            self.board.crawler_runtime = runtime;
            engine.restore_working_state(next.engine);
            self.reset_eval_state(engine, false)?;
        }
        Ok(())
    }

    fn crawler_pos_for_cursor(&self) -> Option<Pos> {
        match self.board.get(self.cursor) {
            Some(Cell::Crawler { .. }) => return Some(self.cursor),
            Some(Cell::Sink) => {
                if let Ok(Some(driver)) = resolve_sink_driver(&self.board, self.cursor) {
                    if matches!(self.board.get(driver), Some(Cell::Crawler { .. })) {
                        return Some(driver);
                    }
                }
            }
            _ => {}
        }
        None
    }

    fn crawler_has_queue(&self, crawler: Pos) -> bool {
        self.board
            .crawler_runtime
            .get(&crawler)
            .map(|rt| !rt.docs.is_empty())
            .unwrap_or(false)
    }

    fn current_staged_doc(&self, crawler: Pos) -> Option<StagedDoc> {
        let rt = self.board.crawler_runtime.get(&crawler)?;
        if rt.docs.is_empty() {
            return None;
        }
        let idx = rt.index.min(rt.docs.len() - 1);
        rt.docs.get(idx).cloned()
    }

    fn crawler_browse(&mut self, engine: &mut Engine, crawler: Pos, delta: isize) -> crate::Result<()> {
        if let Some(rt) = self.board.crawler_runtime.get_mut(&crawler) {
            if rt.docs.is_empty() {
                return Ok(());
            }
            let len = rt.docs.len() as isize;
            rt.index = ((rt.index as isize + delta).rem_euclid(len)) as usize;
        }
        self.invalidate_all(engine)
    }

    fn crawler_reject(&mut self, engine: &mut Engine, crawler: Pos) -> crate::Result<String> {
        let title = self
            .current_staged_doc(crawler)
            .map(|d| d.title)
            .unwrap_or_default();
        if let Some(rt) = self.board.crawler_runtime.get_mut(&crawler) {
            if rt.docs.is_empty() {
                return Ok("crawler: queue already empty".to_string());
            }
            let idx = rt.index.min(rt.docs.len() - 1);
            rt.docs.remove(idx);
            rt.index = idx.min(rt.docs.len().saturating_sub(1));
            if rt.docs.is_empty() {
                rt.status = CrawlerFetchStatus::Idle;
            }
        }
        self.invalidate_all(engine)?;
        Ok(format!("dropped {}", title))
    }

    fn crawler_keep(&mut self, engine: &mut Engine, crawler: Pos) -> crate::Result<String> {
        let Some(doc) = self.current_staged_doc(crawler) else {
            return Err(GlasError::msg("crawler: queue is empty"));
        };
        let idx = self
            .board
            .crawler_runtime
            .get(&crawler)
            .map(|rt| rt.index.min(rt.docs.len().saturating_sub(1)))
            .unwrap_or(0);
        let cart_dir = engine.cartridge.dir.clone();
        let staging_dir = self
            .board
            .crawler_runtime
            .get(&crawler)
            .and_then(|rt| rt.staging_dir.clone())
            .unwrap_or_else(|| cart_dir.join("staging"));
        fs::create_dir_all(&staging_dir)?;
        let safe_key: String = doc
            .doc_key
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
            .collect();
        let path = staging_dir.join(format!("selected-{}.jsonl", safe_key));
        let mut body = String::new();
        for row in &doc.rows {
            body.push_str(&serde_json::to_string(row)?);
            body.push('\n');
        }
        fs::write(&path, body)?;
        let inserted = ingest::ingest_path_with_options(&path, &cart_dir, None, false)?;
        let total = engine.reload_cartridge()?;
        if let Some(rt) = self.board.crawler_runtime.get_mut(&crawler) {
            if idx < rt.docs.len() {
                rt.docs.remove(idx);
            }
            rt.index = idx.min(rt.docs.len().saturating_sub(1));
            rt.last_kept = Some(doc.doc_key.clone());
            if rt.docs.is_empty() {
                rt.status = CrawlerFetchStatus::Idle;
            }
        }
        self.invalidate_all(engine)?;
        Ok(format!(
            "kept {} · {} bead(s) · {} total",
            doc.title, inserted, total
        ))
    }

    fn apply_crawler_result(
        &mut self,
        engine: &mut Engine,
        pos: Pos,
        result: std::result::Result<CrawlerFetchResult, String>,
    ) {
        let entry = self.board.crawler_runtime.entry(pos).or_default();
        match result {
            Ok(res) => {
                entry.status = CrawlerFetchStatus::Idle;
                entry.staging_dir = Some(res.staging_dir);
                entry.docs = res.docs;
                entry.index = 0;
                self.status_notice = None;
            }
            Err(e) => {
                self.status_notice = Some(format!("! {}", e));
                entry.status = CrawlerFetchStatus::Error(e);
            }
        }
        let _ = self.invalidate_all(engine);
    }

    fn poll_crawler_messages(&mut self, engine: &mut Engine) {
        let mut msgs = Vec::new();
        while let Ok(msg) = self.crawler_rx.try_recv() {
            msgs.push(msg);
        }
        for msg in msgs {
            match msg {
                CrawlerMsg::Fetched {
                    board_generation,
                    pos,
                    request_id,
                    result,
                } => {
                    if board_generation != self.board_generation {
                        continue;
                    }
                    let current_request = self
                        .board
                        .crawler_runtime
                        .get(&pos)
                        .map(|rt| rt.request_id)
                        .unwrap_or(0);
                    if request_id == 0 || current_request != request_id {
                        continue;
                    }
                    self.apply_crawler_result(engine, pos, result);
                }
            }
        }
    }

    fn source_url_from_eval(&self, engine: &Engine, eval: &CellEval) -> Option<String> {
        let data = engine.data();
        if let Some(bead) = eval.top_bead {
            if bead < data.len() {
                let url = data.bead(bead).source_url.clone();
                if !url.trim().is_empty() {
                    return Some(url);
                }
            }
        }
        if let Some(dk) = &eval.top_doc {
            if let Some(doc) = data.centroids.get(dk) {
                if let Some(&lead) = doc.bead_ids.first() {
                    let url = data.bead(lead).source_url.clone();
                    if !url.trim().is_empty() {
                        return Some(url);
                    }
                }
            }
        }
        if let Some(value) = &eval.value {
            let crystal = match value {
                Value::Crystal(c) => c,
                Value::Rotor(r) => &r.to,
            };
            if let Some(w) = crystal.witnesses.first() {
                if w.bead_id < data.len() {
                    let url = data.bead(w.bead_id).source_url.clone();
                    if !url.trim().is_empty() {
                        return Some(url);
                    }
                }
            }
            for pos in &crystal.core.pos {
                if let Some(dk) = &pos.doc_key {
                    if let Some(doc) = data.centroids.get(dk) {
                        if let Some(&lead) = doc.bead_ids.first() {
                            let url = data.bead(lead).source_url.clone();
                            if !url.trim().is_empty() {
                                return Some(url);
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn resolve_crawler_inputs(
        &self,
        engine: &Engine,
        pos: Pos,
    ) -> std::result::Result<(String, Option<SteerTarget>), String> {
        let west = resolve_input_driver(&self.board, pos, Dir::W)?;
        let Some(driver) = west else {
            return Err("crawler: West seed input is missing".to_string());
        };
        let mut seed = None;
        if let Some(Cell::Source { expr }) = self.board.cells.get(&driver) {
            if let Ok(Expr::Str(s)) = parser::parse_expr_str(expr.trim()) {
                let s = s.trim().to_string();
                if s.starts_with("http://") || s.starts_with("https://") {
                    seed = Some(s);
                }
            }
        }
        if seed.is_none() {
            if let Some(eval) = self.cache.get(&driver) {
                seed = self.source_url_from_eval(engine, eval);
            }
        }
        let Some(seed) = seed else {
            return Err(
                "crawler: West input has no http(s) source_url (use a URL literal or a document/witness)"
                    .to_string(),
            );
        };
        let north = resolve_input_driver(&self.board, pos, Dir::N)?;
        let steer = north.and_then(|d| self.cache.get(&d)).and_then(|eval| {
            let crystal = match eval.value.as_ref()? {
                Value::Crystal(c) => c.clone(),
                Value::Rotor(r) => r.to.clone(),
            };
            Some(SteerTarget {
                crystal,
                data: engine.cartridge.data.clone(),
                mode: engine.law,
                cartridge_dir: engine.cartridge.dir.clone(),
            })
        });
        Ok((seed, steer))
    }

    fn trigger_crawler_fetch(&mut self, engine: &mut Engine, pos: Pos) -> crate::Result<()> {
        let Some(Cell::Crawler {
            depth,
            max_pages,
            jev_gate,
            min_score,
            rubric,
            focus,
        }) = self.board.get(pos).cloned()
        else {
            return Ok(());
        };
        if matches!(
            self.board.crawler_runtime.get(&pos).map(|rt| &rt.status),
            Some(CrawlerFetchStatus::Fetching)
        ) {
            return Ok(());
        }
        let (seed, steer) = self
            .resolve_crawler_inputs(engine, pos)
            .map_err(GlasError::msg)?;
        let cart_dir = engine.cartridge.dir.clone();
        let staging = cart_dir
            .join("staging")
            .join(format!("grid-{}-{}-{}", now_stamp(), pos.x, pos.y));
        self.crawler_request_seq = self.crawler_request_seq.wrapping_add(1).max(1);
        let request_id = self.crawler_request_seq;
        let board_generation = self.board_generation;
        let entry = self.board.crawler_runtime.entry(pos).or_default();
        entry.status = CrawlerFetchStatus::Fetching;
        entry.staging_dir = Some(staging.clone());
        entry.docs.clear();
        entry.index = 0;
        entry.request_id = request_id;
        self.status_notice = None;
        self.invalidate_all(engine)?;
        let tx = self.crawler_tx.clone();
        std::thread::spawn(move || {
            let result = (|| -> crate::Result<CrawlerFetchResult> {
                let fetcher = crawl::ReqwestFetcher::new()?;
                run_crawler_fetch_configured_with_fetcher(
                    &seed,
                    steer,
                    &cart_dir,
                    &staging,
                    depth,
                    max_pages,
                    jev_gate,
                    min_score,
                    &rubric,
                    &focus,
                    &fetcher,
                )
            })();
            let _ = tx.send(CrawlerMsg::Fetched {
                board_generation,
                pos,
                request_id,
                result: result.map_err(|e| e.to_string()),
            });
        });
        Ok(())
    }

    fn accumulate_bead(
        &mut self,
        engine: &mut Engine,
        target: &str,
        mode: ValveMode,
        bead: usize,
    ) -> crate::Result<String> {
        let target = target.trim();
        if target.is_empty() {
            return Err(GlasError::msg("accumulator: target symbol is empty"));
        }
        if bead >= engine.data().len() {
            return Err(GlasError::msg(format!(
                "accumulator: bead ${} out of range",
                bead
            )));
        }
        self.push_undo(engine);
        let stmt = format!("{} {} ${}", target, mode.symbol(), bead);
        match engine.execute(&stmt) {
            Ok(_) => {
                self.last_symbol = target.to_string();
                self.invalidate_all(engine)?;
                Ok(stmt)
            }
            Err(e) => {
                self.undo_stack.pop();
                Err(e)
            }
        }
    }

    fn apply_valve(&mut self, engine: &mut Engine, pos: Pos) -> crate::Result<String> {
        let Some(Cell::Valve { mode, target }) = self.board.get(pos).cloned() else {
            return Ok(String::new());
        };
        let target_name = valve_target_name(&self.board, pos, &target)
            .ok_or_else(|| GlasError::msg("valve: no target symbol (place Source east or set with :)"))?;
        let bead = self
            .cache
            .get(&pos)
            .and_then(|ev| ev.top_bead)
            .ok_or_else(|| GlasError::msg("valve: West input has no bead"))?;
        self.accumulate_bead(engine, &target_name, mode, bead)
    }

    fn latch_input_signature(&self, board: &Board, pos: Pos) -> Option<String> {
        let Cell::Latch { rot, .. } = board.get(pos)? else {
            return None;
        };
        let driver = resolve_unary_driver(board, pos, *rot)
            .ok()
            .flatten()?;
        let ev = self.cache.get(&driver)?;
        Some(format!("{driver:?}|{ev:?}"))
    }

    fn latch_input_signatures(&self, board: &Board) -> HashMap<Pos, Option<String>> {
        board
            .cells
            .iter()
            .filter_map(|(&pos, cell)| {
                if matches!(cell, Cell::Latch { .. }) {
                    Some((pos, self.latch_input_signature(board, pos)))
                } else {
                    None
                }
            })
            .collect()
    }

    fn apply_latch_input_resets(
        &mut self,
        before: &HashMap<Pos, Option<String>>,
        clocked: &HashSet<Pos>,
    ) {
        if before.is_empty() {
            return;
        }
        let after = self.latch_input_signatures(&self.board);
        for (pos, old_sig) in before {
            if clocked.contains(pos) {
                continue;
            }
            let Some(new_sig) = after.get(pos) else {
                continue;
            };
            if old_sig == new_sig {
                continue;
            }
            if matches!(self.board.get(*pos), Some(Cell::Latch { .. })) {
                // Upstream circuit changed: keep the latched value as the new
                // starting point, but discard the old orbit trail so period
                // and step counts no longer describe the previous circuit.
                let rt = self.board.latch_runtime.entry(*pos).or_default();
                *rt = LatchRuntime::default();
            }
        }
    }

    fn latch_update_from_cache(
        &self,
        engine: &Engine,
        pos: Pos,
    ) -> std::result::Result<LatchUpdate, String> {
        let Some(Cell::Latch { rot, .. }) = self.board.get(pos) else {
            return Err("latch: not a latch cell".to_string());
        };
        let driver = resolve_unary_driver(&self.board, pos, *rot)?;
        let Some(driver) = driver else {
            return Err("latch: input port is empty".to_string());
        };
        let Some(ev) = self.cache.get(&driver) else {
            return Err("latch: input is not evaluated yet".to_string());
        };
        let Some((expr, key, title)) = latch_sample_from_eval(engine, ev) else {
            let detail = ev
                .error
                .clone()
                .unwrap_or_else(|| "input has no witness".to_string());
            return Err(format!("latch: {}", detail));
        };
        Ok(LatchUpdate { expr, key, title })
    }

    fn ensure_latch_history(&mut self, engine: &mut Engine, pos: Pos) {
        let Some(Cell::Latch { seed, value, .. }) = self.board.get(pos).cloned() else {
            return;
        };
        let has_history = self
            .board
            .latch_runtime
            .get(&pos)
            .map(|rt| !rt.orbit_history.is_empty())
            .unwrap_or(false);
        if has_history {
            return;
        }
        let current = value.or(seed);
        let state = current
            .as_deref()
            .map(str::trim)
            .filter(|e| !e.is_empty())
            .map(|expr| latch_state_from_expr(engine, expr));
        let rt = self.board.latch_runtime.entry(pos).or_default();
        if rt.orbit_history.is_empty() {
            rt.reset(state);
        }
    }

    fn apply_latch_state(&mut self, pos: Pos, update: LatchUpdate) {
        if let Some(Cell::Latch { value, .. }) = self.board.cells.get_mut(&pos) {
            *value = Some(update.expr);
        }
        let rt = self.board.latch_runtime.entry(pos).or_default();
        rt.observe(update.key, update.title);
    }

    fn clock_latch(&mut self, engine: &mut Engine, pos: Pos) -> crate::Result<String> {
        let update = self
            .latch_update_from_cache(engine, pos)
            .map_err(GlasError::msg)?;
        let old_board = self.board.clone();
        let old_rev = self.deps_rev.clone();
        self.push_undo(engine);
        self.ensure_latch_history(engine, pos);
        self.apply_latch_state(pos, update);
        self.recompute_after_with_clocked(
            engine,
            &[pos],
            Some(&old_board),
            Some(&old_rev),
            &[pos],
        );
        Ok(self.latch_summary(pos))
    }

    fn reset_latch(&mut self, engine: &mut Engine, pos: Pos) -> crate::Result<String> {
        let Some(Cell::Latch { seed, .. }) = self.board.get(pos).cloned() else {
            return Ok(String::new());
        };
        let old_board = self.board.clone();
        let old_rev = self.deps_rev.clone();
        self.push_undo(engine);
        if let Some(Cell::Latch { value, .. }) = self.board.cells.get_mut(&pos) {
            *value = seed.clone();
        }
        let state = seed
            .as_deref()
            .map(str::trim)
            .filter(|e| !e.is_empty())
            .map(|expr| latch_state_from_expr(engine, expr));
        let mut rt = LatchRuntime::default();
        rt.reset(state);
        self.board.latch_runtime.insert(pos, rt);
        self.recompute_after(engine, &[pos], Some(&old_board), Some(&old_rev));
        Ok(if seed.is_some() {
            "R reset to seed".to_string()
        } else {
            "R cleared".to_string()
        })
    }

    fn set_latch_seed(&mut self, engine: &mut Engine, text: &str) {
        let pos = self.cursor;
        if !matches!(self.board.get(pos), Some(Cell::Latch { .. })) {
            return;
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        let seed = Some(trimmed.to_string());
        let old_board = self.board.clone();
        let old_rev = self.deps_rev.clone();
        self.push_undo(engine);
        if let Some(Cell::Latch { seed: s, value, .. }) = self.board.cells.get_mut(&pos) {
            *s = seed.clone();
            *value = seed.clone();
        }
        let state = seed
            .as_deref()
            .map(|expr| latch_state_from_expr(engine, expr));
        let mut rt = LatchRuntime::default();
        rt.reset(state);
        self.board.latch_runtime.insert(pos, rt);
        self.recompute_after(engine, &[pos], Some(&old_board), Some(&old_rev));
    }

    fn latch_summary(&self, pos: Pos) -> String {
        let Some(Cell::Latch { seed, value, .. }) = self.board.get(pos) else {
            return String::new();
        };
        let current = value
            .as_ref()
            .or(seed.as_ref())
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("∅");
        let Some(rt) = self.board.latch_runtime.get(&pos) else {
            return format!("R {}", current);
        };
        if let Some(period) = rt.period {
            let cycle = rt.cycle_titles();
            if period == 1 {
                let title = cycle.first().cloned().unwrap_or_else(|| current.to_string());
                format!("R =1 fixed point (period 1): {}", title)
            } else {
                format!(
                    "R ⟲{} limit cycle (period {}): {}",
                    period,
                    period,
                    cycle.join(" → ")
                )
            }
        } else {
            format!("R {} · {} step(s)", current, rt.steps)
        }
    }

    fn enter_read_buffer(&mut self, buffer: ReadBuffer) {
        self.cancel_explanation();
        self.read_explanation = None;
        self.read_show_explained = false;
        self.read_flow = None;
        self.read_mention_focus = None;
        self.read_highlight_enabled = true;
        self.read_jumps.clear();
        self.read_lens_groups = None;
        self.read_marked_beads.clear();
        self.read = Some(buffer);
        self.read_input = None;
        self.read_message = None;
        self.read_width = read_wrap_width(self.view_w as usize);
        self.view = ViewMode::Read;
        let h = self.read_body_height();
        if let Some(read) = self.read.as_mut() {
            read.ensure_cursor_visible(h);
        }
    }

    fn resolve_read_lens_groups(&mut self, engine: &mut Engine) -> Option<frontier::LensPoles> {
        if let Some(crystal) =
            grid_lens_crystal(engine, &self.board, &self.cache, self.cursor, 0)
        {
            let poles = frontier::analyze_lens(engine.data(), &crystal);
            if poles.multi_pole {
                return Some(poles);
            }
        }
        if engine.symbol("me").is_some() {
            if let Ok(crystal) = engine.eval_lens_fast("me") {
                let poles = frontier::analyze_lens(engine.data(), &crystal);
                if poles.multi_pole {
                    return Some(poles);
                }
            }
        }
        None
    }

    fn rebuild_read_flow(&mut self, engine: &Engine) {
        let Some(read) = self.read.as_ref() else {
            self.read_flow = None;
            self.read_mention_focus = None;
            return;
        };
        let Some(groups) = self.read_lens_groups.as_ref() else {
            self.read_flow = None;
            self.read_mention_focus = None;
            self.sync_read_legend();
            return;
        };
        self.read_flow = build_read_flow(engine.data(), &groups.groups, read);
        self.read_mention_focus = None;
        self.sync_read_legend();
    }

    fn sync_read_legend(&mut self) {
        // The pole legend is pinned under the title during rendering, so it
        // never lives inside the scrollable ReadBuffer lines.
        if let Some(read) = self.read.as_mut() {
            if read.legend_count > 0 {
                let old_legend = read.legend_count;
                read.remove_legend_at_top();
                read.scroll_line = read.scroll_line.saturating_sub(old_legend);
            }
            read.scroll_line = read.scroll_line.min(read.lines.len().saturating_sub(1));
        }
    }

    fn read_flow_visible(&self) -> bool {
        self.view == ViewMode::Read
            && !self.read_show_explained
            && self.read_highlight_enabled
            && self.read_flow.is_some()
    }

    fn flow_bar_width(&self) -> u16 {
        self.read_flow
            .as_ref()
            .map(|flow| {
                flow.margin_bars
                    .values()
                    .map(|bars| bars.len())
                    .max()
                    .unwrap_or(1)
                    .clamp(1, 2) as u16
            })
            .unwrap_or(2)
    }

    fn should_use_flow_gutter(&self) -> bool {
        self.view == ViewMode::Read
            && self.view_w >= READ_MIN_FLOW_WIDTH
            && self.read_highlight_enabled
            && self.read_flow.is_some()
            && !self.read.as_ref().map(|r| r.staged).unwrap_or(true)
    }

    fn desired_read_wrap_width(&self) -> usize {
        if self.should_use_flow_gutter() {
            flow_text_width(self.view_w, self.flow_bar_width()) as usize
        } else {
            read_wrap_width(self.view_w as usize)
        }
    }

    fn setup_read_flow(&mut self, engine: &mut Engine) {
        if self.read.as_ref().map(|r| r.staged).unwrap_or(true) {
            self.read_flow = None;
            self.read_mention_focus = None;
            self.read_lens_groups = None;
            return;
        }
        self.read_lens_groups = self.resolve_read_lens_groups(engine);
        self.rebuild_read_flow(engine);
        self.reflow_read_if_needed(engine);
    }

    fn scroll_to_mention(&mut self, mention_idx: usize) {
        let Some(mention) = self
            .read_flow
            .as_ref()
            .and_then(|flow| flow.mentions.get(mention_idx))
            .cloned()
        else {
            return;
        };
        let body_h = self.read_body_height();
        let Some(read) = self.read.as_mut() else {
            return;
        };
        let line_idx = read
            .lines
            .iter()
            .enumerate()
            .filter(|(_, line)| {
                line.bead_id == Some(mention.bead_id)
                    && line
                        .char_start
                        .map(|start| start <= mention.char_start)
                        .unwrap_or(false)
            })
            .map(|(idx, _)| idx)
            .next_back()
            .or_else(|| {
                read.lines
                    .iter()
                    .position(|line| line.bead_id == Some(mention.bead_id))
            })
            .unwrap_or(0);
        read.cursor_line = line_idx.min(read.lines.len().saturating_sub(1));
        let max = read.max_scroll(body_h);
        if line_idx < read.scroll_line {
            read.scroll_line = line_idx.min(max);
        } else if line_idx >= read.scroll_line.saturating_add(body_h) {
            read.scroll_line = line_idx.saturating_sub(body_h / 2).min(max);
        }
        read.target_bead = mention.bead_id;
        read.ensure_cursor_visible(body_h);
        self.read_message = None;
    }

    fn focus_mention_step(&mut self, forward: bool) {
        if self.read_show_explained || !self.read_highlight_enabled {
            return;
        }
        let len = self
            .read_flow
            .as_ref()
            .map(|flow| flow.mentions.len())
            .unwrap_or(0);
        if len == 0 {
            return;
        }
        let next = match self.read_mention_focus {
            Some(idx) if forward => (idx + 1) % len,
            Some(idx) => (idx + len - 1) % len,
            None if forward => 0,
            None => len - 1,
        };
        self.read_mention_focus = Some(next);
        self.scroll_to_mention(next);
    }

    fn jump_to_focused_mention(&mut self, engine: &Engine) -> crate::Result<()> {
        if self.read_show_explained || !self.read_highlight_enabled {
            return Ok(());
        }
        let Some(focus) = self.read_mention_focus else {
            return Ok(());
        };
        let Some(mention) = self
            .read_flow
            .as_ref()
            .and_then(|flow| flow.mentions.get(focus))
            .cloned()
        else {
            return Ok(());
        };
        self.jump_to_document(engine, &mention.doc_key)
    }

    fn jump_to_legend_pole(&mut self, engine: &Engine, slot: usize) -> crate::Result<()> {
        if self.read_show_explained || !self.read_highlight_enabled {
            return Ok(());
        }
        let Some(doc_key) = self
            .read_flow
            .as_ref()
            .and_then(|flow| flow.poles.get(slot))
            .and_then(|pole| pole.doc_key.clone())
        else {
            return Ok(());
        };
        self.jump_to_document(engine, &doc_key)
    }

    fn jump_to_document(&mut self, engine: &Engine, doc_key: &str) -> crate::Result<()> {
        let Some(doc) = engine.data().centroids.get(doc_key) else {
            return Ok(());
        };
        let Some(&lead) = doc.bead_ids.first() else {
            return Ok(());
        };
        let buffer = ReadBuffer::build_wrapped(
            engine,
            doc_key,
            lead,
            self.desired_read_wrap_width(),
        )?;
        let Some(previous_read) = self.read.clone() else {
            return Ok(());
        };
        self.read_jumps.push(ReadJump {
            read: previous_read,
            flow: self.read_flow.clone(),
            mention_focus: self.read_mention_focus,
        });
        self.cancel_explanation();
        self.read_explanation = None;
        self.read_show_explained = false;
        self.read_input = None;
        self.read_message = None;
        self.read_marked_beads.clear();
        self.read_width = read_wrap_width(self.view_w as usize);
        self.read = Some(buffer);
        self.view = ViewMode::Read;
        self.read_width = self.desired_read_wrap_width();
        self.rebuild_read_flow(engine);
        self.reflow_read_if_needed(engine);
        let h = self.read_body_height();
        if let Some(read) = self.read.as_mut() {
            read.ensure_cursor_visible(h);
        }
        Ok(())
    }

    fn jump_back_read(&mut self) {
        if self.read_show_explained {
            return;
        }
        let Some(snapshot) = self.read_jumps.pop() else {
            return;
        };
        self.cancel_explanation();
        self.read_explanation = None;
        self.read_show_explained = false;
        self.read_input = None;
        self.read_message = None;
        self.read = Some(snapshot.read);
        self.read_flow = snapshot.flow;
        self.read_mention_focus = snapshot.mention_focus;
        self.read_marked_beads.clear();
        self.read_width = self.desired_read_wrap_width();
        self.view = ViewMode::Read;
    }

    fn reflow_read_if_needed(&mut self, engine: &Engine) {
        if self.view != ViewMode::Read {
            return;
        }
        let wrap = self.desired_read_wrap_width();
        let explain_wrap = read_wrap_width(self.view_w as usize);
        let body_h = self.read_body_height();
        if let Some(ex) = self.read_explanation.as_mut() {
            ex.lines = wrap_explanation_text(&ex.raw_text, explain_wrap);
            ex.scroll_line = ex.scroll_line.min(ex.lines.len().saturating_sub(body_h));
        }
        if wrap == self.read_width {
            return;
        }
        let Some(old) = self.read.take() else {
            self.read_width = wrap;
            return;
        };
        let old_legend = old.legend_count;
        let content_scroll = if old_legend > 0 {
            old.scroll_line.saturating_sub(old_legend)
        } else {
            old.scroll_line
        };
        self.read_width = wrap;
        if old.staged {
            self.read = Some(old);
            self.sync_read_legend();
            return;
        }
        let anchor_bead = old
            .lines
            .get(content_scroll.saturating_add(old_legend))
            .and_then(|l| l.bead_id)
            .unwrap_or(old.target_bead);
        let cursor_bead = old.bead_at_cursor().unwrap_or(old.target_bead);
        let cursor_offset = old
            .cursor_line
            .saturating_sub(*old.bead_starts.get(&cursor_bead).unwrap_or(&0));
        match ReadBuffer::build_wrapped(engine, &old.doc_key, anchor_bead, wrap) {
            Ok(mut next) => {
                next.scroll_line = *next.bead_starts.get(&anchor_bead).unwrap_or(&0);
                next.cursor_line = (*next.bead_starts.get(&cursor_bead).unwrap_or(&0)
                    + cursor_offset)
                    .min(next.lines.len().saturating_sub(1));
                next.ensure_cursor_visible(body_h);
                self.read = Some(next);
                self.sync_read_legend();
            }
            Err(_) => {
                self.read = Some(old);
                self.sync_read_legend();
            }
        }
    }

    fn enter_read(
        &mut self,
        engine: &mut Engine,
        doc_key: &str,
        bead_id: usize,
    ) -> crate::Result<()> {
        let buffer = ReadBuffer::build(engine, doc_key, bead_id, self.view_w as usize)?;
        self.enter_read_buffer(buffer);
        self.setup_read_flow(engine);
        Ok(())
    }

    fn exit_read(&mut self) {
        self.cancel_explanation();
        self.view = ViewMode::Grid;
        self.read = None;
        self.read_input = None;
        self.read_message = None;
        self.read_explanation = None;
        self.read_show_explained = false;
        self.read_flow = None;
        self.read_mention_focus = None;
        self.read_jumps.clear();
        self.read_lens_groups = None;
        self.read_marked_beads.clear();
    }

    fn cancel_explanation(&mut self) {
        self.explain_pending = None;
        self.explain_generation = self.explain_generation.wrapping_add(1);
    }

    fn install_explanation(&mut self, text: String) {
        let lines = wrap_explanation_text(&text, read_wrap_width(self.view_w as usize));
        self.read_explanation = Some(ReadExplanation {
            raw_text: text,
            lines,
            scroll_line: 0,
        });
        self.read_show_explained = true;
        self.read_message = None;
    }

    fn apply_explanation_result(
        &mut self,
        engine: &Engine,
        generation: u64,
        result: std::result::Result<String, String>,
    ) {
        let Some(pending) = self.explain_pending.as_ref() else {
            return;
        };
        if pending.generation != generation {
            return;
        }
        let pending = self.explain_pending.take().unwrap();
        match result {
            Ok(text) => {
                let trimmed = text.trim().to_string();
                if trimmed.is_empty() {
                    self.read_message = Some("! explanation was empty".to_string());
                    return;
                }
                let _ = explain::cache_put(
                    &engine.cartridge.dir,
                    &pending.scope_key,
                    &pending.model,
                    &pending.lang,
                    &pending.content_hash,
                    &trimmed,
                );
                self.install_explanation(trimmed);
            }
            Err(err) => {
                self.read_message = Some(format!("! {}", err));
            }
        }
    }

    fn poll_explain_messages(&mut self, engine: &Engine) {
        let mut messages = Vec::new();
        while let Ok(msg) = self.explain_rx.try_recv() {
            messages.push(msg);
        }
        for msg in messages {
            let ExplainMsg::Done { generation, result } = msg;
            self.apply_explanation_result(engine, generation, result);
        }
    }

    fn request_explanation(
        &mut self,
        engine: &mut Engine,
        force_refresh: bool,
    ) -> crate::Result<()> {
        let Some(read) = self.read.as_ref() else {
            return Ok(());
        };
        let title = read.title.clone();
        let whole_text = read
            .bead_order
            .iter()
            .filter_map(|id| read.bead_texts.get(id))
            .filter(|text| !text.trim().is_empty())
            .map(|text| text.trim().to_string())
            .collect::<Vec<_>>()
            .join("\n\n");
        if whole_text.trim().is_empty() {
            self.read_message = Some("! no text to explain".to_string());
            return Ok(());
        }
        let text = explain::limit_explanation_text(&whole_text, explain::EXPLAIN_MAX_DOC_CHARS);
        let content_hash = explain::cache_content_hash(&text);
        let scope_key = if read.staged {
            format!("staged:{}", content_hash)
        } else {
            format!("doc:{}", read.doc_key)
        };
        let model = explain::explain_model();
        let language = explain::explain_language();
        let lang_key = language.clone().unwrap_or_else(|| "auto".to_string());
        let cartridge_dir = engine.cartridge.dir.clone();

        if !force_refresh {
            if let Ok(Some(cached)) = explain::cache_get(
                &cartridge_dir,
                &scope_key,
                &model,
                &lang_key,
                &content_hash,
            ) {
                self.explain_pending = None;
                self.install_explanation(cached);
                return Ok(());
            }
        }

        let client: Arc<dyn ExplainClient> = if let Some(client) = &self.explain_client {
            client.clone()
        } else {
            match explain::OpenRouterExplainClient::from_env() {
                Ok(client) => Arc::new(client),
                Err(err) => {
                    self.read_message = Some(format!("! {}", err));
                    return Ok(());
                }
            }
        };

        let generation = self.explain_generation.wrapping_add(1);
        self.explain_generation = generation;
        let pending = ExplainPending {
            generation,
            scope_key,
            content_hash,
            model,
            lang: lang_key,
        };
        self.explain_pending = Some(pending);
        self.read_message = None;
        let system = explain::system_prompt(language.as_deref());
        let user = explain::user_prompt(&title, &text);
        if self.async_explain {
            let tx = self.explain_tx.clone();
            std::thread::spawn(move || {
                let result = client
                    .explain(&system, &user)
                    .map_err(|err| err.to_string());
                let _ = tx.send(ExplainMsg::Done { generation, result });
            });
        } else {
            let result = client
                .explain(&system, &user)
                .map_err(|err| err.to_string());
            self.apply_explanation_result(engine, generation, result);
        }
        Ok(())
    }

    fn handle_explain_toggle(&mut self, engine: &mut Engine) -> crate::Result<()> {
        if self.read_show_explained {
            self.read_show_explained = false;
            self.cancel_explanation();
            self.read_message = None;
            return Ok(());
        }
        if self.explain_pending.is_some() {
            self.cancel_explanation();
            self.read_message = None;
            return Ok(());
        }
        self.request_explanation(engine, false)
    }

    fn scroll_read(&mut self, delta: isize) {
        let h = self.read_body_height();
        if self.read_show_explained {
            if let Some(ex) = self.read_explanation.as_mut() {
                let max = ex.lines.len().saturating_sub(h.max(1)) as isize;
                ex.scroll_line = (ex.scroll_line as isize + delta).clamp(0, max) as usize;
            }
        } else if let Some(read) = self.read.as_mut() {
            read.move_cursor(delta, h);
        }
        self.read_message = None;
    }

    fn read_scroll_to_edge(&mut self, end: bool) {
        let h = self.read_body_height();
        if self.read_show_explained {
            if let Some(ex) = self.read_explanation.as_mut() {
                ex.scroll_line = if end {
                    ex.lines.len().saturating_sub(h.max(1))
                } else {
                    0
                };
            }
        } else if let Some(read) = self.read.as_mut() {
            if read.lines.is_empty() {
                read.cursor_line = 0;
                read.scroll_line = 0;
            } else {
                read.cursor_line = if end {
                    read.lines.len().saturating_sub(1)
                } else {
                    0
                };
                read.ensure_cursor_visible(h);
            }
        }
        self.read_message = None;
    }

    fn open_cursor_target(&mut self, engine: &mut Engine) -> crate::Result<bool> {
        if !matches!(
            self.board.get(self.cursor),
            Some(Cell::Source { .. } | Cell::Sink)
        ) {
            return Ok(false);
        }
        let Some(ev) = self.cache.get(&self.cursor) else {
            return Ok(false);
        };
        if let Some(staged) = ev.staged {
            if let Some(doc) = self
                .board
                .crawler_runtime
                .get(&staged.crawler)
                .and_then(|rt| rt.docs.get(staged.doc_index))
                .cloned()
            {
                let buffer = ReadBuffer::from_staged(&doc, self.view_w as usize);
                self.enter_read_buffer(buffer);
                return Ok(true);
            }
        }
        let Some(bead) = ev.top_bead else {
            return Ok(false);
        };
        if bead >= engine.data().len() {
            return Ok(false);
        }
        let dk = ev
            .top_doc
            .clone()
            .unwrap_or_else(|| engine.data().bead(bead).doc_key.clone());
        self.enter_read(engine, &dk, bead)?;
        Ok(true)
    }

    fn pinned_legend_height(&self) -> usize {
        if !self.read_flow_visible() || self.view_w < READ_MIN_FLOW_WIDTH {
            return 0;
        }
        let width = flow_text_width(self.view_w, self.flow_bar_width()) as usize;
        self.read_flow
            .as_ref()
            .map(|flow| flow_legend_plain_lines(flow, width).len())
            .unwrap_or(0)
    }

    fn read_body_height(&self) -> usize {
        (self.view_h as usize)
            .saturating_sub(2 + self.pinned_legend_height())
            .max(1)
    }

    fn handle_read_key(&mut self, engine: &mut Engine, key: KeyEvent) -> crate::Result<()> {
        if self.read_input.is_some() {
            match key.code {
                KeyCode::Esc => {
                    self.read_input = None;
                }
                KeyCode::Backspace => {
                    if let Some(buf) = self.read_input.as_mut() {
                        buf.pop();
                    }
                }
                KeyCode::Char(c) => {
                    if let Some(buf) = self.read_input.as_mut() {
                        buf.push(c);
                    }
                }
                KeyCode::Enter => {
                    let line = self.read_input.take().unwrap_or_default();
                    let trimmed = line.trim().to_string();
                    if trimmed.is_empty() {
                        return Ok(());
                    }
                    match engine.execute(&trimmed) {
                        Ok(res) => {
                            let lines = render_run_result_lines(engine, &res);
                            self.read_message = Some(
                                lines
                                    .iter()
                                    .find(|l| !l.trim().is_empty())
                                    .cloned()
                                    .unwrap_or_else(|| "ok".to_string()),
                            );
                            let _ = self.invalidate_all(engine);
                        }
                        Err(e) => self.read_message = Some(format!("! {}", e)),
                    }
                }
                _ => {}
            }
            return Ok(());
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => self.exit_read(),
            KeyCode::Char('j') | KeyCode::Down => self.scroll_read(1),
            KeyCode::Char('k') | KeyCode::Up => self.scroll_read(-1),
            KeyCode::PageDown => {
                let h = self.read_body_height() as isize;
                self.scroll_read(h);
            }
            KeyCode::PageUp => {
                let h = self.read_body_height() as isize;
                self.scroll_read(-h);
            }
            KeyCode::Char('g') => self.read_scroll_to_edge(false),
            KeyCode::Char('G') => self.read_scroll_to_edge(true),
            KeyCode::Char('h') => {
                self.read_highlight_enabled = !self.read_highlight_enabled;
                self.read_message = None;
                self.sync_read_legend();
                self.reflow_read_if_needed(engine);
            }
            KeyCode::Char(' ') => {
                if !self.read_show_explained {
                    self.toggle_read_mark();
                }
            }
            KeyCode::Char('y') => {
                self.yank_read_beads();
            }
            KeyCode::Char('w') => self.focus_mention_step(true),
            KeyCode::Char('W') => self.focus_mention_step(false),
            KeyCode::Enter => {
                self.jump_to_focused_mention(engine)?;
            }
            KeyCode::Backspace => {
                self.jump_back_read();
            }
            KeyCode::Char('s') => {
                self.handle_explain_toggle(engine)?;
            }
            KeyCode::Char('r') => {
                if self.read_show_explained {
                    self.request_explanation(engine, true)?;
                }
            }
            KeyCode::Char(']') => {
                if !self.read_show_explained {
                    let h = self.read_body_height();
                    if let Some(read) = self.read.as_mut() {
                        read.jump_bead(1, h);
                        self.read_message = None;
                    }
                }
            }
            KeyCode::Char('[') => {
                if !self.read_show_explained {
                    let h = self.read_body_height();
                    if let Some(read) = self.read.as_mut() {
                        read.jump_bead(-1, h);
                        self.read_message = None;
                    }
                }
            }
            KeyCode::Char(c @ '1'..='4') => {
                let slot = (c as u8).saturating_sub(b'1') as usize;
                self.jump_to_legend_pole(engine, slot)?;
            }
            KeyCode::Char(':') => {
                self.read_input = Some(String::new());
                self.read_message = None;
            }
            _ => {}
        }
        Ok(())
    }

    fn read_active_bead(&self) -> Option<usize> {
        let read = self.read.as_ref()?;
        read.bead_at_cursor()
    }

    fn toggle_read_mark(&mut self) {
        let Some(read) = self.read.as_ref() else {
            return;
        };
        if read.staged {
            self.read_message = Some("! marks are for cartridge beads".to_string());
            return;
        }
        let Some(bead) = self.read_active_bead() else {
            return;
        };
        if !self.read_marked_beads.insert(bead) {
            self.read_marked_beads.remove(&bead);
        }
        self.read_message = None;
    }

    fn yank_read_beads(&mut self) {
        let Some(read) = self.read.as_ref() else {
            return;
        };
        if read.staged {
            self.read_message = Some("! keep staged document before yanking".to_string());
            return;
        }
        let Some(active) = self.read_active_bead() else {
            return;
        };
        let selected: Vec<usize> = if self.read_marked_beads.is_empty() {
            vec![active]
        } else {
            read.bead_order
                .iter()
                .copied()
                .filter(|id| self.read_marked_beads.contains(id))
                .collect()
        };
        if selected.is_empty() {
            return;
        }
        let expr = selected
            .iter()
            .map(|id| format!("${}", id))
            .collect::<Vec<_>>()
            .join(" + ");
        self.yank = Some(Cell::Source { expr });
        self.read_message = Some(format!(
            "yanked {} bead{} — press v on grid",
            selected.len(),
            if selected.len() == 1 { "" } else { "s" }
        ));
    }

    fn inspect_cursor(&self, engine: &Engine) -> GridInspect {
        let ev = self.cache.get(&self.cursor);
        let compiled = ev.map(|e| e.compiled.clone()).unwrap_or_default();
        let title = ev.map(|e| e.top_title.clone()).unwrap_or_default();
        let error = ev.and_then(|e| e.error.clone());
        let info = ev.and_then(|e| e.info.clone());
        let mut witnesses = Vec::new();
        if let Some(ev) = ev {
            if !ev.frontier_hits.is_empty() {
                for h in ev.frontier_hits.iter().take(4) {
                    witnesses.push(InspectWitness {
                        doc_key: h.doc_key.clone(),
                        bead_id: h.bead_id,
                        title: h.title.clone(),
                    });
                }
            } else if let Some(v) = &ev.value {
                for w in v.witnesses().iter().take(4) {
                    witnesses.push(InspectWitness {
                        doc_key: w.doc_key.clone(),
                        bead_id: w.bead_id,
                        title: w.title.clone(),
                    });
                }
            }
            if witnesses.is_empty() {
                if let Some(bead) = ev.top_bead {
                    if bead < engine.data().len() {
                        let b = engine.data().bead(bead);
                        witnesses.push(InspectWitness {
                            doc_key: b.doc_key.clone(),
                            bead_id: bead,
                            title: b.title.clone(),
                        });
                    }
                }
            }
        }
        let mut details = Vec::new();
        if let Some(Cell::Latch { seed, value, .. }) = self.board.get(self.cursor) {
            let current = value
                .as_ref()
                .or(seed.as_ref())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "∅".to_string());
            details.push(format!("latched value: {}", current));
            if let Some(seed) = seed {
                details.push(format!("seed: {}", seed));
            }
            if let Some(rt) = self.board.latch_runtime.get(&self.cursor) {
                details.push(format!("steps: {}", rt.steps));
                if let Some(period) = rt.period {
                    let cycle = rt.cycle_titles();
                    if period == 1 {
                        details.push(format!(
                            "period: 1 (fixed point): {}",
                            cycle.first().cloned().unwrap_or_else(|| current.clone())
                        ));
                    } else {
                        details.push(format!(
                            "period: {} (limit cycle): {}",
                            period,
                            cycle.join(" → ")
                        ));
                    }
                } else {
                    details.push("period: none yet".to_string());
                }
                if !rt.orbit_titles.is_empty() {
                    let start = rt.steps.saturating_sub(rt.orbit_titles.len());
                    let skip = rt.orbit_titles.len().saturating_sub(8);
                    for (i, title) in rt.orbit_titles.iter().enumerate().skip(skip) {
                        details.push(format!("{}: {}", start + i, title));
                    }
                }
            }
        }
        GridInspect {
            pos: self.cursor,
            compiled,
            title,
            error,
            info,
            details,
            witnesses,
        }
    }

    fn open_stepper_overlay(
        &mut self,
        engine: &Engine,
        ui: &mut GridUi,
        picker: bool,
    ) -> bool {
        let Some(Cell::Stepper {
            mode,
            index,
            orientation,
        }) = self.board.get(self.cursor).cloned()
        else {
            return false;
        };
        let driver = match resolve_unary_driver(&self.board, self.cursor, orientation) {
            Ok(d) => d,
            Err(e) => {
                ui.message = Some(format!("! {}", e));
                return false;
            }
        };
        let Some(driver_pos) = driver else {
            ui.message = Some("stepper has no input".to_string());
            return false;
        };
        let Some(input_eval) = self.cache.get(&driver_pos) else {
            ui.message = Some("stepper input is not evaluated yet".to_string());
            return false;
        };
        let seq = match stepper_sequence(engine.data(), engine.law, input_eval, mode) {
            Ok(seq) => seq,
            Err(e) => {
                ui.message = Some(format!("! {}", e));
                return false;
            }
        };
        if seq.is_empty() {
            ui.message = Some("stepper list is empty".to_string());
            return false;
        }
        let data = engine.data();
        let items: Vec<StepperEntry> = seq
            .into_iter()
            .filter_map(|bead_id| {
                if bead_id >= data.len() {
                    return None;
                }
                let b = data.bead(bead_id);
                Some(StepperEntry {
                    bead_id,
                    title: b.title.clone(),
                })
            })
            .collect();
        if items.is_empty() {
            ui.message = Some("stepper list is empty".to_string());
            return false;
        }
        let active = index % items.len();
        let selected = active;
        ui.stepper_list = Some(StepperListOverlay {
            pos: self.cursor,
            mode,
            items,
            active,
            selected,
            scroll: selected.saturating_sub(4),
            picker,
        });
        ui.mode = if picker {
            GridMode::StepperPicker
        } else {
            GridMode::StepperInspect
        };
        true
    }

    fn commit_stepper_picker(&mut self, engine: &mut Engine, ui: &mut GridUi) -> crate::Result<()> {
        let Some(overlay) = ui.stepper_list.take() else {
            ui.mode = GridMode::Normal;
            return Ok(());
        };
        let selected = overlay.selected;
        let pos = overlay.pos;
        let current = match self.board.get(pos) {
            Some(Cell::Stepper { index, .. }) => Some(*index),
            _ => None,
        };
        if let Some(cur) = current {
            if cur != selected {
                self.apply_edit(engine, &[pos], |board| {
                    if let Some(Cell::Stepper { index, .. }) = board.cells.get_mut(&pos) {
                        *index = selected;
                    }
                })?;
            }
        }
        self.active_stepper = Some(pos);
        ui.mode = GridMode::Normal;
        Ok(())
    }

    fn handle_stepper_list_key(
        &mut self,
        engine: &mut Engine,
        ui: &mut GridUi,
        key: KeyEvent,
    ) -> crate::Result<()> {
        let Some(mut overlay) = ui.stepper_list.take() else {
            ui.mode = GridMode::Normal;
            return Ok(());
        };
        let picker = overlay.picker;
        let len = overlay.items.len();
        let page = 8usize;
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                ui.mode = GridMode::Normal;
                return Ok(());
            }
            KeyCode::Char('i') if !picker => {
                ui.mode = GridMode::Normal;
                return Ok(());
            }
            KeyCode::Char('j') | KeyCode::Down => {
                if picker {
                    if overlay.selected + 1 < len {
                        overlay.selected += 1;
                    }
                    overlay.clamp_scroll(page);
                } else {
                    overlay.scroll = overlay.scroll.saturating_add(1).min(len.saturating_sub(page));
                }
            }
            KeyCode::Char('k') | KeyCode::Up => {
                if picker {
                    overlay.selected = overlay.selected.saturating_sub(1);
                    overlay.clamp_scroll(page);
                } else {
                    overlay.scroll = overlay.scroll.saturating_sub(1);
                }
            }
            KeyCode::PageDown => {
                if picker {
                    overlay.selected = (overlay.selected + page).min(len.saturating_sub(1));
                    overlay.clamp_scroll(page);
                } else {
                    overlay.scroll = overlay.scroll.saturating_add(page).min(len.saturating_sub(page));
                }
            }
            KeyCode::PageUp => {
                if picker {
                    overlay.selected = overlay.selected.saturating_sub(page);
                    overlay.clamp_scroll(page);
                } else {
                    overlay.scroll = overlay.scroll.saturating_sub(page);
                }
            }
            KeyCode::Char('g') => {
                if picker {
                    overlay.selected = 0;
                    overlay.clamp_scroll(page);
                } else {
                    overlay.scroll = 0;
                }
            }
            KeyCode::Char('G') => {
                if picker {
                    overlay.selected = len.saturating_sub(1);
                    overlay.clamp_scroll(page);
                } else {
                    overlay.scroll = len.saturating_sub(page);
                }
            }
            KeyCode::Enter if picker => {
                ui.stepper_list = Some(overlay);
                return self.commit_stepper_picker(engine, ui);
            }
            _ => {}
        }
        ui.stepper_list = Some(overlay);
        Ok(())
    }

    fn build_picker_items(engine: &Engine) -> Vec<GridPickerItem> {
        let data = engine.data();
        let mut items = Vec::new();
        for sym in engine.symbol_names() {
            items.push(GridPickerItem {
                label: sym.clone(),
                expr: sym,
                detail: "symbol".to_string(),
            });
        }
        for dk in &data.centroid_order {
            let Some(doc) = data.centroids.get(dk) else {
                continue;
            };
            let Some(&lead) = doc.bead_ids.first() else {
                continue;
            };
            let b = data.bead(lead);
            items.push(GridPickerItem {
                label: b.title.clone(),
                expr: format!("@{:?}", b.title),
                detail: "document".to_string(),
            });
            items.push(GridPickerItem {
                label: format!("{} ${}", b.title, lead),
                expr: format!("${}", lead),
                detail: "bead".to_string(),
            });
        }
        for w in engine.last_witnesses().iter().take(24) {
            items.push(GridPickerItem {
                label: format!("{} ${}", w.title, w.bead_id),
                expr: format!("${}", w.bead_id),
                detail: "bead".to_string(),
            });
        }
        items
    }

    fn board_references_identifier(&self, name: &str) -> bool {
        self.board.cells.values().any(|cell| match cell {
            Cell::Source { expr } => contains_identifier(expr, name),
            Cell::Latch { seed, value, .. } => {
                seed.as_deref()
                    .map(|s| contains_identifier(s, name))
                    .unwrap_or(false)
                    || value
                        .as_deref()
                        .map(|s| contains_identifier(s, name))
                        .unwrap_or(false)
            }
            Cell::Valve { target, .. } => target
                .as_deref()
                .map(|s| contains_identifier(s, name))
                .unwrap_or(false),
            _ => false,
        })
    }

    fn board_references_any_function(&self, engine: &Engine) -> bool {
        let fn_names: Vec<String> = engine
            .symbol_names()
            .into_iter()
            .filter(|name| {
                matches!(
                    engine.symbol(name).map(|s| &s.kind),
                    Some(crate::engine::SymbolKind::Function { .. })
                )
            })
            .collect();
        if fn_names.is_empty() {
            return false;
        }
        self.board.cells.values().any(|cell| {
            let hits = |text: &str| fn_names.iter().any(|n| contains_identifier(text, n));
            match cell {
                Cell::Source { expr } => hits(expr),
                Cell::Latch { seed, value, .. } => {
                    seed.as_deref().map(hits).unwrap_or(false)
                        || value.as_deref().map(hits).unwrap_or(false)
                }
                Cell::Valve { target, .. } => {
                    target.as_deref().map(hits).unwrap_or(false)
                }
                _ => false,
            }
        })
    }

    fn submit_input(&mut self, engine: &mut Engine, ui: &mut GridUi, raw: &str) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let cmd = trimmed.strip_prefix(':').unwrap_or(trimmed);
        let mut parts = cmd.splitn(2, char::is_whitespace);
        let head = parts.next().unwrap_or("").trim();
        let rest = parts.next().unwrap_or("").trim();
        match head {
            "save" => {
                if rest.is_empty() {
                    ui.message = Some("usage: save <name>".to_string());
                    return;
                }
                let dir = engine.cartridge.dir.clone();
                if let Err(e) = sanitize_board_name(rest) {
                    ui.message = Some(format!("! {}", e));
                    return;
                }
                self.board.name = rest.to_string();
                match save_board(&dir, &self.board) {
                    Ok(path) => ui.message = Some(format!("saved {}", path.display())),
                    Err(e) => ui.message = Some(format!("! {}", e)),
                }
            }
            "load" => {
                if rest.is_empty() {
                    ui.message = Some("usage: load <name>".to_string());
                    return;
                }
                let dir = engine.cartridge.dir.clone();
                match load_board(&dir, rest) {
                    Ok(board) => {
                        self.board = board;
                        self.board_generation = self.board_generation.wrapping_add(1);
                        self.board.crawler_runtime.clear();
                        self.undo_stack.clear();
                        self.redo_stack.clear();
                        self.active_stepper = None;
                        if let Err(e) = self.reset_eval_state(engine, true) {
                            ui.message = Some(format!("! {}", e));
                        } else {
                            ui.message = Some(format!("loaded {}", rest));
                        }
                    }
                    Err(e) => ui.message = Some(format!("! {}", e)),
                }
            }
            "boards" => {
                let dir = engine.cartridge.dir.clone();
                match list_boards(&dir) {
                    Ok(names) => {
                        ui.message = Some(if names.is_empty() {
                            "(no saved boards)".to_string()
                        } else {
                            names.join("  ")
                        });
                    }
                    Err(e) => ui.message = Some(format!("! {}", e)),
                }
            }
            "commit" => match engine.persist_symbol_state() {
                Ok(()) => {
                    self.committed_sandbox = true;
                    if let Ok(baseline) = engine.persistent_symbol_state() {
                        self.baseline_symbols = baseline;
                    }
                    ui.message = Some("committed symbols to meta.sqlite".to_string());
                }
                Err(e) => ui.message = Some(format!("! {}", e)),
            },
            "reset" => match engine.import_symbol_state(&self.baseline_symbols) {
                Ok(()) => {
                    let _ = self.invalidate_all(engine);
                    ui.message = Some("reset sandbox symbols to baseline".to_string());
                }
                Err(e) => ui.message = Some(format!("! {}", e)),
            },
            "help" => {
                ui.mode = GridMode::Help;
            }
            _ if looks_like_inline_statement(trimmed) => {
                let let_name = let_binding_name(trimmed);
                let let_existed = let_name
                    .as_deref()
                    .map(|name| engine.symbol(name).is_some())
                    .unwrap_or(false);
                match engine.execute(trimmed) {
                    Ok(res) => {
                        let lines = render_run_result_lines(engine, &res);
                        if lines.len() > 1 {
                            ui.result_lines = lines;
                            ui.mode = GridMode::Result;
                        } else {
                            ui.message = Some(
                                lines
                                    .into_iter()
                                    .next()
                                    .unwrap_or_else(|| "ok".to_string()),
                            );
                        }
                        let referenced = let_name
                            .as_deref()
                            .map(|name| {
                                self.board_references_identifier(name)
                                    || (let_existed && self.board_references_any_function(engine))
                            })
                            .unwrap_or(true);
                        if referenced {
                            let _ = self.invalidate_all(engine);
                        }
                    }
                    Err(e) => ui.message = Some(format!("! {}", e)),
                }
            }
            _ => {
                let pos = self.cursor;
                if matches!(self.board.get(pos), Some(Cell::Valve { .. })) {
                    let target_label = trimmed.to_string();
                    let target_value = if trimmed.is_empty() {
                        None
                    } else {
                        Some(target_label.clone())
                    };
                    if let Err(e) = self.apply_edit(engine, &[pos], |board| {
                        if let Some(Cell::Valve { target: t, .. }) = board.cells.get_mut(&pos) {
                            *t = target_value;
                        }
                    }) {
                        ui.message = Some(format!("! {}", e));
                    } else {
                        ui.message = Some(format!("valve target {}", target_label));
                    }
                } else {
                    let expr = trimmed.to_string();
                    if let Err(e) = self.apply_edit(engine, &[pos], |board| {
                        board.put(pos, Cell::Source { expr });
                    }) {
                        ui.message = Some(format!("! {}", e));
                    }
                }
            }
        }
    }

    fn handle_picker_key(
        &mut self,
        engine: &mut Engine,
        ui: &mut GridUi,
        key: KeyEvent,
    ) {
        match key.code {
            KeyCode::Esc => {
                ui.picker = None;
                ui.mode = GridMode::Normal;
            }
            KeyCode::Up => {
                if let Some(p) = ui.picker.as_mut() {
                    p.move_selection(-1);
                }
            }
            KeyCode::Down => {
                if let Some(p) = ui.picker.as_mut() {
                    p.move_selection(1);
                }
            }
            KeyCode::Backspace => {
                if let Some(p) = ui.picker.as_mut() {
                    p.pop_char();
                }
            }
            KeyCode::Char(c) => {
                if let Some(p) = ui.picker.as_mut() {
                    p.push_char(c);
                }
            }
            KeyCode::Enter => {
                let selected = ui
                    .picker
                    .as_ref()
                    .and_then(|p| p.selected_item())
                    .cloned();
                ui.picker = None;
                ui.mode = GridMode::Normal;
                if let Some(item) = selected {
                    let pos = self.cursor;
                    let expr = item.expr;
                    if let Err(e) = self.apply_edit(engine, &[pos], |board| {
                        board.put(pos, Cell::Source { expr });
                    }) {
                        ui.message = Some(format!("! {}", e));
                    } else {
                        ui.message = Some(format!("source {}", item.label));
                    }
                }
            }
            _ => {}
        }
    }

    fn open_crawler_settings(&mut self, ui: &mut GridUi) {
        if let Some(Cell::Crawler {
            depth,
            max_pages,
            jev_gate,
            min_score,
            rubric,
            focus,
        }) = self.board.get(self.cursor).cloned()
        {
            ui.crawler_settings = Some(CrawlerSettings::from_cell(
                self.cursor,
                depth,
                max_pages,
                jev_gate,
                min_score,
                rubric,
                focus,
            ));
            ui.mode = GridMode::CrawlerConfig;
        }
    }

    fn save_crawler_settings(
        &mut self,
        engine: &mut Engine,
        settings: &CrawlerSettings,
    ) -> crate::Result<()> {
        let pos = settings.pos;
        let cell = Cell::Crawler {
            max_pages: settings.max_pages,
            depth: settings.depth,
            jev_gate: settings.jev_gate,
            min_score: settings.min_score,
            rubric: settings.rubric.clone(),
            focus: settings.focus.clone(),
        };
        if self.board.get(pos) != Some(&cell) {
            self.apply_edit(engine, &[pos], |board| {
                board.put(pos, cell);
            })?;
        }
        Ok(())
    }

    fn handle_crawler_config_key(
        &mut self,
        engine: &mut Engine,
        ui: &mut GridUi,
        key: KeyEvent,
    ) -> crate::Result<()> {
        let Some(mut settings) = ui.crawler_settings.clone() else {
            ui.mode = GridMode::Normal;
            return Ok(());
        };
        if settings.editing {
            match key.code {
                KeyCode::Esc => {
                    settings.editing = false;
                    settings.input.clear();
                    settings.note = None;
                }
                KeyCode::Backspace => {
                    settings.input.pop();
                }
                KeyCode::Char(c) => settings.input.push(c),
                KeyCode::Enter => settings.commit_edit(),
                _ => {}
            }
            ui.crawler_settings = Some(settings);
            return Ok(());
        }
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                let saved = settings.clone();
                ui.crawler_settings = None;
                ui.mode = GridMode::Normal;
                self.save_crawler_settings(engine, &saved)?;
                return Ok(());
            }
            KeyCode::Up | KeyCode::Char('k') => {
                settings.selected =
                    (settings.selected + CrawlerSettings::FIELD_COUNT - 1)
                        % CrawlerSettings::FIELD_COUNT;
                settings.note = None;
            }
            KeyCode::Down | KeyCode::Char('j') => {
                settings.selected =
                    (settings.selected + 1) % CrawlerSettings::FIELD_COUNT;
                settings.note = None;
            }
            KeyCode::Left => settings.adjust(-1),
            KeyCode::Right | KeyCode::Char(' ') => settings.adjust(1),
            KeyCode::Enter => {
                if settings.selected == 2 {
                    settings.jev_gate = !settings.jev_gate;
                    settings.note = None;
                } else {
                    settings.start_edit();
                }
            }
            _ => {}
        }
        ui.crawler_settings = Some(settings);
        Ok(())
    }

    fn handle_inspect_key(
        &mut self,
        engine: &mut Engine,
        ui: &mut GridUi,
        key: KeyEvent,
    ) {
        match key.code {
            KeyCode::Esc | KeyCode::Char('q') => {
                ui.inspect = None;
                ui.mode = GridMode::Normal;
            }
            KeyCode::Char(c @ '1'..='4') => {
                let idx = c.to_digit(10).unwrap_or(0) as usize;
                if let Some(inspect) = &ui.inspect {
                    if let Some(w) = inspect.witnesses.get(idx - 1) {
                        let (dk, bead) = (w.doc_key.clone(), w.bead_id);
                        let _ = self.enter_read(engine, &dk, bead);
                    }
                }
                ui.inspect = None;
                ui.mode = GridMode::Normal;
            }
            _ => {}
        }
    }

    fn handle_normal_key(
        &mut self,
        engine: &mut Engine,
        ui: &mut GridUi,
        key: KeyEvent,
    ) -> crate::Result<()> {
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let shift = key.modifiers.contains(KeyModifiers::SHIFT);

        if let Some(crawler) = self.crawler_pos_for_cursor() {
            if self.crawler_has_queue(crawler) {
                match key.code {
                    KeyCode::Char('k') => {
                        match self.crawler_keep(engine, crawler) {
                            Ok(msg) => ui.message = Some(msg),
                            Err(e) => ui.message = Some(format!("! {}", e)),
                        }
                        return Ok(());
                    }
                    KeyCode::Char('x') => {
                        match self.crawler_reject(engine, crawler) {
                            Ok(msg) => ui.message = Some(msg),
                            Err(e) => ui.message = Some(format!("! {}", e)),
                        }
                        return Ok(());
                    }
                    KeyCode::Char('[') => {
                        self.crawler_browse(engine, crawler, -1)?;
                        return Ok(());
                    }
                    KeyCode::Char(']') => {
                        self.crawler_browse(engine, crawler, 1)?;
                        return Ok(());
                    }
                    _ => {}
                }
            }
        }
        if matches!(self.board.get(self.cursor), Some(Cell::Sink)) {
            if matches!(key.code, KeyCode::Char('+') | KeyCode::Char('-')) {
                let mode = if matches!(key.code, KeyCode::Char('+')) {
                    ValveMode::Add
                } else {
                    ValveMode::Sub
                };
                ui.accum_mode = Some(mode);
                ui.input = self.last_symbol.clone();
                ui.note_mode = false;
                ui.latch_mode = false;
                ui.mode = GridMode::Input;
                return Ok(());
            }
        }
        match key.code {
            KeyCode::Char('q') => self.request_exit = true,
            KeyCode::Char('h') | KeyCode::Left => self.move_cursor(engine, -1, 0, ui.wire_draw)?,
            KeyCode::Char('l') | KeyCode::Right => self.move_cursor(engine, 1, 0, ui.wire_draw)?,
            KeyCode::Char('k') | KeyCode::Up => self.move_cursor(engine, 0, -1, ui.wire_draw)?,
            KeyCode::Char('j') | KeyCode::Down => self.move_cursor(engine, 0, 1, ui.wire_draw)?,
            KeyCode::Char('H') => self.move_cursor(engine, -5, 0, ui.wire_draw)?,
            KeyCode::Char('L') => self.move_cursor(engine, 5, 0, ui.wire_draw)?,
            KeyCode::Char('K') => self.move_cursor(engine, 0, -5, ui.wire_draw)?,
            KeyCode::Char('J') => self.move_cursor(engine, 0, 5, ui.wire_draw)?,
            KeyCode::Char('p') => {
                let items = Self::build_picker_items(engine);
                ui.picker = Some(GridPicker::new(items));
                ui.mode = GridMode::Picker;
            }
            KeyCode::Char(':') => {
                ui.input.clear();
                ui.doc_completion = None;
                ui.accum_mode = None;
                ui.note_mode = false;
                ui.latch_mode = false;
                ui.mode = GridMode::Input;
            }
            KeyCode::Char('#') => {
                ui.input = match self.board.get(self.cursor) {
                    Some(Cell::Note(text)) => text.clone(),
                    _ => String::new(),
                };
                ui.doc_completion = None;
                ui.accum_mode = None;
                ui.note_mode = true;
                ui.latch_mode = false;
                ui.mode = GridMode::Input;
            }
            KeyCode::Char('+') => self.place(engine, Cell::operator(GridOp::Add))?,
            KeyCode::Char('-') => self.place(engine, Cell::operator(GridOp::Sub))?,
            KeyCode::Char('&') => self.place(engine, Cell::operator(GridOp::And))?,
            KeyCode::Char('>') => self.place(engine, Cell::operator(GridOp::Horizon))?,
            KeyCode::Char('a') => self.place(engine, Cell::operator(GridOp::Rotor))?,
            KeyCode::Char('?') => self.place(engine, Cell::operator(GridOp::Probe))?,
            KeyCode::Char('b') => self.place(engine, Cell::operator(GridOp::Bridge))?,
            KeyCode::Char('s') => self.place(engine, Cell::stepper(StepperMode::Witnesses))?,
            KeyCode::Char('o') => self.place(engine, Cell::Sink)?,
            KeyCode::Char('c') => self.place(engine, Cell::crawler())?,
            KeyCode::Char('A') => self.place(engine, Cell::valve(ValveMode::Add))?,
            KeyCode::Char('D') => self.place(engine, Cell::valve(ValveMode::Sub))?,
            KeyCode::Char('R') => self.place(engine, Cell::latch())?,
            KeyCode::Char('w') => self.place(engine, Cell::Wire)?,
            KeyCode::Char('W') => {
                ui.wire_draw = !ui.wire_draw;
                ui.message = Some(if ui.wire_draw {
                    "wire draw: on".to_string()
                } else {
                    "wire draw: off".to_string()
                });
            }
            KeyCode::Char('r') if ctrl => self.redo(engine)?,
            KeyCode::Char('r') => {
                self.rotate_cursor(engine)?;
            }
            KeyCode::Char('m') => {
                if !self.cycle_stepper_mode(engine)? {
                    ui.message =
                        Some("m: place cursor on a stepper/crawler/valve".to_string());
                }
            }
            KeyCode::Char('d') => self.delete_cursor(engine)?,
            KeyCode::Char('y') => self.yank_cursor(),
            KeyCode::Char('v') => {
                if !self.paste_cursor(engine)? {
                    ui.message = Some("clipboard is empty".to_string());
                }
            }
            KeyCode::Char('u') => self.undo(engine)?,
            KeyCode::Char('f') => {
                if matches!(self.board.get(self.cursor), Some(Cell::Crawler { .. })) {
                    if let Err(e) = self.trigger_crawler_fetch(engine, self.cursor) {
                        ui.message = Some(format!("! {}", e));
                    }
                }
            }
            KeyCode::Char(' ') if shift => {
                if matches!(self.board.get(self.cursor), Some(Cell::Crawler { .. })) {
                    if let Err(e) = self.trigger_crawler_fetch(engine, self.cursor) {
                        ui.message = Some(format!("! {}", e));
                    }
                } else {
                    self.tick_all(engine)?;
                }
            }
            KeyCode::Char(' ') => match self.board.get(self.cursor) {
                Some(Cell::Crawler { .. }) => {
                    let has_queue = self.crawler_has_queue(self.cursor);
                    let fetching = matches!(
                        self.board
                            .crawler_runtime
                            .get(&self.cursor)
                            .map(|rt| &rt.status),
                        Some(CrawlerFetchStatus::Fetching)
                    );
                    if !has_queue && !fetching {
                        if let Err(e) = self.trigger_crawler_fetch(engine, self.cursor) {
                            ui.message = Some(format!("! {}", e));
                        }
                    } else if fetching {
                        ui.message = Some("crawling…".to_string());
                    } else if let Some(doc) = self.current_staged_doc(self.cursor) {
                        ui.message = Some(format!("C {}", doc.title));
                    }
                }
                Some(Cell::Valve { .. }) => match self.apply_valve(engine, self.cursor) {
                    Ok(msg) => ui.message = Some(msg),
                    Err(e) => ui.message = Some(format!("! {}", e)),
                },
                Some(Cell::Latch { .. }) => match self.clock_latch(engine, self.cursor) {
                    Ok(msg) => ui.message = Some(msg),
                    Err(e) => ui.message = Some(format!("! {}", e)),
                },
                _ => self.step_active(engine, 1)?,
            },
            KeyCode::Char('t') => self.tick_all(engine)?,
            KeyCode::Char(']') => self.step_active(engine, 1)?,
            KeyCode::Char('0') if matches!(self.board.get(self.cursor), Some(Cell::Latch { .. })) => {
                match self.reset_latch(engine, self.cursor) {
                    Ok(msg) => ui.message = Some(msg),
                    Err(e) => ui.message = Some(format!("! {}", e)),
                }
            }
            KeyCode::Backspace if matches!(self.board.get(self.cursor), Some(Cell::Latch { .. })) => {
                match self.reset_latch(engine, self.cursor) {
                    Ok(msg) => ui.message = Some(msg),
                    Err(e) => ui.message = Some(format!("! {}", e)),
                }
            }
            KeyCode::Char('[') | KeyCode::Backspace => self.step_active(engine, -1)?,
            KeyCode::Enter => match self.board.get(self.cursor).cloned() {
                Some(Cell::Crawler { .. }) => {
                    self.open_crawler_settings(ui);
                }
                Some(Cell::Note(text)) => {
                    ui.input = text;
                    ui.doc_completion = None;
                    ui.accum_mode = None;
                    ui.note_mode = true;
                    ui.latch_mode = false;
                    ui.mode = GridMode::Input;
                }
                Some(Cell::Latch { .. }) => {
                    // Start empty so typing a new seed never requires clearing
                    // the previous value first. Empty Enter is a no-op cancel.
                    ui.input.clear();
                    ui.doc_completion = None;
                    ui.accum_mode = None;
                    ui.note_mode = false;
                    ui.latch_mode = true;
                    ui.mode = GridMode::Input;
                }
                Some(Cell::Stepper { .. }) => {
                    if !self.open_stepper_overlay(engine, ui, true) {
                        ui.message.get_or_insert_with(|| {
                            "stepper: no evaluated list".to_string()
                        });
                    }
                }
                Some(Cell::Source { .. } | Cell::Sink) => {
                    match self.open_cursor_target(engine) {
                        Ok(true) => {}
                        Ok(false) => {
                            if let Some(ev) = self.cache.get(&self.cursor) {
                                if let Some(err) = &ev.error {
                                    ui.message = Some(format!("! {}", err));
                                } else {
                                    ui.message = Some("nothing to open".to_string());
                                }
                            } else {
                                ui.message = Some("nothing to open".to_string());
                            }
                        }
                        Err(e) => ui.message = Some(format!("! {}", e)),
                    }
                }
                Some(Cell::Operator { .. }) | Some(Cell::Valve { .. }) | Some(Cell::Wire) => {
                    ui.message = Some(
                        "Enter: Source/Sink open · Stepper picker · C settings · i inspect"
                            .to_string(),
                    );
                }
                None => {
                    ui.message = Some("nothing to open".to_string());
                }
            },
            KeyCode::Char('i') => {
                if matches!(self.board.get(self.cursor), Some(Cell::Stepper { .. })) {
                    self.open_stepper_overlay(engine, ui, false);
                } else {
                    ui.inspect = Some(self.inspect_cursor(engine));
                    ui.mode = GridMode::Inspect;
                }
            }
            KeyCode::F(1) => {
                ui.mode = GridMode::Help;
            }
            _ => {}
        }
        Ok(())
    }

    fn handle_key(
        &mut self,
        engine: &mut Engine,
        ui: &mut GridUi,
        key: KeyEvent,
    ) -> crate::Result<()> {
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            self.request_exit = true;
            return Ok(());
        }
        if self.view == ViewMode::Read {
            return self.handle_read_key(engine, key);
        }
        match ui.mode {
            GridMode::Input => match key.code {
                KeyCode::Esc => {
                    ui.mode = GridMode::Normal;
                    ui.input.clear();
                    ui.doc_completion = None;
                    ui.accum_mode = None;
                    ui.note_mode = false;
                    ui.latch_mode = false;
                }
                KeyCode::Backspace => {
                    ui.input.pop();
                    if !ui.note_mode {
                        refresh_grid_doc_completion(engine, ui);
                    }
                }
                KeyCode::Char(c) => {
                    ui.input.push(c);
                    if !ui.note_mode {
                        refresh_grid_doc_completion(engine, ui);
                    }
                }
                KeyCode::Tab if !ui.note_mode => {
                    let dir = if key.modifiers.contains(KeyModifiers::SHIFT) {
                        -1
                    } else {
                        1
                    };
                    cycle_grid_doc_completion(engine, ui, dir);
                }
                KeyCode::BackTab if !ui.note_mode => {
                    cycle_grid_doc_completion(engine, ui, -1);
                }
                KeyCode::Enter => {
                    let line = std::mem::take(&mut ui.input);
                    ui.doc_completion = None;
                    ui.mode = GridMode::Normal;
                    if std::mem::take(&mut ui.latch_mode) {
                        if !line.trim().is_empty() {
                            self.set_latch_seed(engine, &line);
                        }
                    } else if std::mem::take(&mut ui.note_mode) {
                        self.place_note(engine, &line);
                    } else if let Some(mode) = ui.accum_mode.take() {
                        let bead = self.cache.get(&self.cursor).and_then(|e| e.top_bead);
                        match bead {
                            Some(bead) => {
                                match self.accumulate_bead(engine, line.trim(), mode, bead) {
                                    Ok(msg) => ui.message = Some(msg),
                                    Err(e) => ui.message = Some(format!("! {}", e)),
                                }
                            }
                            None => {
                                ui.message = Some("! no active bead at cursor".to_string());
                            }
                        }
                    } else {
                        self.submit_input(engine, ui, &line);
                    }
                }
                _ => {}
            },
            GridMode::Picker => self.handle_picker_key(engine, ui, key),
            GridMode::Inspect => self.handle_inspect_key(engine, ui, key),
            GridMode::StepperInspect | GridMode::StepperPicker => {
                self.handle_stepper_list_key(engine, ui, key)?
            }
            GridMode::CrawlerConfig => self.handle_crawler_config_key(engine, ui, key)?,
            GridMode::Result => {
                if matches!(
                    key.code,
                    KeyCode::Esc | KeyCode::Char('q') | KeyCode::Enter
                ) {
                    ui.result_lines.clear();
                    ui.mode = GridMode::Normal;
                }
            }
            GridMode::Help => {
                if matches!(key.code, KeyCode::Esc | KeyCode::Char('q') | KeyCode::F(1)) {
                    ui.mode = GridMode::Normal;
                }
            }
            GridMode::Normal => self.handle_normal_key(engine, ui, key)?,
        }
        Ok(())
    }

    fn run_loop(
        &mut self,
        terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
        engine: &mut Engine,
    ) -> crate::Result<()> {
        let mut ui = GridUi::default();
        loop {
            self.poll_crawler_messages(engine);
            self.poll_eval_messages();
            self.poll_explain_messages(engine);
            let size = terminal.size()?;
            let w = size.width.max(1);
            let h = size.height.max(1);
            self.view_w = w;
            self.view_h = h.saturating_sub(1).max(1);
            self.reflow_read_if_needed(engine);
            self.ensure_camera();
            terminal.draw(|frame| match self.view {
                ViewMode::Grid => draw_grid(frame, self, &ui, engine),
                ViewMode::Read => draw_read(frame, self, engine),
            })?;
            if self.request_exit {
                return Ok(());
            }
            if event::poll(Duration::from_millis(80))? {
                match event::read()? {
                    Event::Key(key) => {
                        if key.kind == KeyEventKind::Release {
                            continue;
                        }
                        if self.view == ViewMode::Grid {
                            ui.message = None;
                            self.status_notice = None;
                        }
                        self.handle_key(engine, &mut ui, key)?;
                    }
                    Event::Resize(_, _) => {}
                    _ => {}
                }
            }
        }
    }

    fn status_line(&self) -> String {
        if self.eval_inflight.contains(&self.cursor) {
            return format!("{} evaluating…", spinner_frame());
        }
        if let Some(ev) = self.cache.get(&self.cursor) {
            if let Some(err) = &ev.error {
                return format!("! {}", err);
            }
        }
        if let Some(notice) = &self.status_notice {
            return notice.clone();
        }
        if matches!(self.board.get(self.cursor), Some(Cell::Latch { .. })) {
            return self.latch_summary(self.cursor);
        }
        if let Some(ev) = self.cache.get(&self.cursor) {
            if !ev.compiled.is_empty() {
                let mut out = ev.compiled.clone();
                if !ev.top_title.is_empty() {
                    out.push_str("  →  ");
                    out.push_str(&ev.top_title);
                }
                if let Some(info) = &ev.info {
                    out.push_str("  [");
                    out.push_str(info);
                    out.push(']');
                }
                if self.changed_sinks.contains(&self.cursor) {
                    out.insert(0, '+');
                }
                return out;
            }
        }
        match self.board.get(self.cursor) {
            Some(Cell::Wire) => "wire".to_string(),
            Some(Cell::Stepper { mode, index, .. }) => {
                format!("» {} {}", mode.as_str(), index)
            }
            Some(Cell::Source { expr }) => expr.clone(),
            Some(Cell::Note(text)) => format!("# {}", text),
            Some(Cell::Crawler { .. }) => match self.board.crawler_runtime.get(&self.cursor) {
                Some(rt) => match &rt.status {
                    CrawlerFetchStatus::Fetching => "C crawling…".to_string(),
                    CrawlerFetchStatus::Error(e) => format!("! {}", e),
                    CrawlerFetchStatus::Idle if !rt.docs.is_empty() => {
                        let idx = rt.index.min(rt.docs.len() - 1);
                        format!("C {}/{}  {}", idx + 1, rt.docs.len(), rt.docs[idx].title)
                    }
                    CrawlerFetchStatus::Idle if rt.last_kept.is_some() => "C kept".to_string(),
                    CrawlerFetchStatus::Idle => "C ∅".to_string(),
                },
                None => "C ∅".to_string(),
            },
            Some(Cell::Valve { mode, target }) => {
                let name = valve_target_name(&self.board, self.cursor, target)
                    .unwrap_or_else(|| "?".to_string());
                format!("{} {} (valve)", mode.symbol(), name)
            }
            Some(Cell::Latch { .. }) => self.latch_summary(self.cursor),
            Some(_) => self.board.name.clone(),
            None => self.board.name.clone(),
        }
    }
}

fn wire_glyph(board: &Board, pos: Pos) -> &'static str {
    let mut bits = 0u8;
    for dir in Dir::ALL {
        let neighbor = pos.step(dir);
        let connected = match board.cells.get(&neighbor) {
            Some(Cell::Wire) => true,
            Some(cell) => {
                let side = dir.opposite();
                cell.inputs().contains(&side) || cell.outputs().contains(&side)
            }
            None => false,
        };
        if connected {
            bits |= dir.bit();
        }
    }
    match bits {
        5 => "│",
        10 => "─",
        6 => "┌",
        3 => "└",
        12 => "┐",
        9 => "┘",
        7 => "├",
        13 => "┤",
        14 => "┬",
        11 => "┴",
        15 => "┼",
        0 => "┼",
        _ => "┼",
    }
}

fn draw_doc_completion_strip(frame: &mut Frame<'_>, area: Rect, completion: &DocCompletion) {
    if area.height < 2 || completion.matches.is_empty() {
        return;
    }
    let strip_area = Rect {
        x: area.x,
        y: area.y + area.height.saturating_sub(2),
        width: area.width,
        height: 1,
    };
    let total = completion.matches.len();
    let window_len = total.min(5);
    let start_idx = match completion.selected {
        Some(idx) if idx + 1 > window_len => idx + 1 - window_len,
        _ => 0,
    };
    let visible_len = (total - start_idx).min(window_len).max(1);
    let per_title = ((area.width as usize).saturating_sub(6) / visible_len)
        .saturating_sub(4)
        .clamp(10, 32);
    let mut spans: Vec<Span> = Vec::new();
    for (pos, idx) in (start_idx..start_idx + visible_len).enumerate() {
        if pos > 0 {
            spans.push(Span::styled(
                "  ·  ",
                Style::default().add_modifier(Modifier::DIM),
            ));
        }
        let title = truncate_with_ellipsis(&completion.matches[idx], per_title);
        let selected = completion.selected == Some(idx);
        let text = if selected {
            format!("▸ {}", title)
        } else {
            title
        };
        let style = if selected {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default().add_modifier(Modifier::DIM)
        };
        spans.push(Span::styled(text, style));
    }
    frame.render_widget(Paragraph::new(TuiLine::from(spans)), strip_area);
}

fn draw_grid(
    frame: &mut Frame<'_>,
    app: &GridApp,
    ui: &GridUi,
    engine: &Engine,
) {
    let area = frame.area();
    if area.width == 0 || area.height == 0 {
        return;
    }
    let canvas_h = area.height.saturating_sub(1) as usize;
    let canvas_w = area.width as usize;
    let mut grid: Vec<Vec<(String, Style)>> =
        vec![vec![(" ".to_string(), Style::default()); canvas_w]; canvas_h];
    for row in 0..canvas_h {
        let y = app.camera.y + row as i32;
        for col in 0..canvas_w {
            let x = app.camera.x + col as i32;
            let pos = Pos::new(x, y);
            let cursor_here = pos == app.cursor;
            let (glyph, style) = if cursor_here {
                let g = match app.board.get(pos) {
                    Some(cell) => {
                        if app.cache.get(&pos).and_then(|e| e.error.as_ref()).is_some() {
                            "!".to_string()
                        } else if matches!(cell, Cell::Wire) {
                            wire_glyph(&app.board, pos).to_string()
                        } else {
                            cell.glyph()
                        }
                    }
                    None => " ".to_string(),
                };
                (
                    g,
                    Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED),
                )
            } else if let Some(cell) = app.board.get(pos) {
                let g = if app.cache.get(&pos).and_then(|e| e.error.as_ref()).is_some() {
                    "!".to_string()
                } else if matches!(cell, Cell::Wire) {
                    wire_glyph(&app.board, pos).to_string()
                } else {
                    cell.glyph()
                };
                let style = match cell {
                    Cell::Wire => Style::default().add_modifier(Modifier::DIM),
                    Cell::Sink => {
                        if app.changed_sinks.contains(&pos) {
                            Style::default().add_modifier(Modifier::BOLD)
                        } else {
                            Style::default()
                        }
                    }
                    Cell::Note(_) => Style::default().fg(Color::DarkGray),
                    _ => Style::default(),
                };
                (g, style)
            } else {
                (" ".to_string(), Style::default())
            };
            grid[row][col] = (glyph, style);
        }
    }
    // Sink captions: show a short result title right next to the cell when
    // there is untouched whitespace to the right. Evaluating sinks show a
    // quiet animated braille spinner until the worker result arrives.
    for (&pos, cell) in &app.board.cells {
        if !matches!(cell, Cell::Sink) {
            continue;
        }
        let row = pos.y - app.camera.y;
        let col = pos.x - app.camera.x;
        if row < 0 || col < 0 || row as usize >= canvas_h {
            continue;
        }
        if app.eval_inflight.contains(&pos) {
            let start = col as usize + 2;
            if start < canvas_w && grid[row as usize][start].0 == " " {
                for (idx, ch) in spinner_frame().chars().enumerate() {
                    let c = start + idx;
                    if c >= canvas_w || grid[row as usize][c].0 != " " {
                        break;
                    }
                    grid[row as usize][c] = (
                        ch.to_string(),
                        Style::default().add_modifier(Modifier::DIM),
                    );
                }
            }
            continue;
        }
        let Some(ev) = app.cache.get(&pos) else {
            continue;
        };
        if ev.top_title.is_empty() {
            continue;
        }
        let row = pos.y - app.camera.y;
        let col = pos.x - app.camera.x;
        if row < 0 || col < 0 || row as usize >= canvas_h {
            continue;
        }
        let start = col as usize + 2;
        if start >= canvas_w || grid[row as usize][start].0 != " " {
            continue;
        }
        let label = if app.changed_sinks.contains(&pos) {
            format!("+ {}", ev.top_title)
        } else {
            ev.top_title.clone()
        };
        for (idx, ch) in label.chars().enumerate() {
            let c = start + idx;
            if c >= canvas_w || grid[row as usize][c].0 != " " {
                break;
            }
            grid[row as usize][c] = (
                ch.to_string(),
                Style::default().add_modifier(Modifier::DIM),
            );
        }
    }
    // Crawler captions: compact queue/fetch status beside the C cell.
    for (&pos, cell) in &app.board.cells {
        if !matches!(cell, Cell::Crawler { .. }) {
            continue;
        }
        let label = match app.board.crawler_runtime.get(&pos) {
            Some(rt) => match &rt.status {
                CrawlerFetchStatus::Fetching => "…".to_string(),
                CrawlerFetchStatus::Error(_) => "!".to_string(),
                CrawlerFetchStatus::Idle if !rt.docs.is_empty() => {
                    format!("{}/{}", rt.index.min(rt.docs.len() - 1) + 1, rt.docs.len())
                }
                CrawlerFetchStatus::Idle if rt.last_kept.is_some() => "kept".to_string(),
                CrawlerFetchStatus::Idle => "∅".to_string(),
            },
            None => "∅".to_string(),
        };
        let row = pos.y - app.camera.y;
        let col = pos.x - app.camera.x;
        if row < 0 || col < 0 || row as usize >= canvas_h {
            continue;
        }
        let start = col as usize + 2;
        if start >= canvas_w || grid[row as usize][start].0 != " " {
            continue;
        }
        for (idx, ch) in label.chars().enumerate() {
            let c = start + idx;
            if c >= canvas_w || grid[row as usize][c].0 != " " {
                break;
            }
            grid[row as usize][c] = (
                ch.to_string(),
                Style::default().add_modifier(Modifier::DIM),
            );
        }
    }
    // Inert freeform notes: dim gray `# <text>` starting at the note cell and
    // extending across empty cells to the right until the viewport edge or an
    // occupied cell. Truncated text ends cleanly with `…`.
    for (&pos, cell) in &app.board.cells {
        let Cell::Note(text) = cell else {
            continue;
        };
        let row = pos.y - app.camera.y;
        let col = pos.x - app.camera.x;
        if row < 0 || col < 0 || row as usize >= canvas_h || col as usize >= canvas_w {
            continue;
        }
        let row_idx = row as usize;
        let col_idx = col as usize;
        let mut c = col_idx + 1;
        if c >= canvas_w
            || grid[row_idx][c].0 != " "
            || app.board.get(Pos::new(pos.x + 1, pos.y)).is_some()
        {
            continue;
        }
        grid[row_idx][c] = (" ".to_string(), Style::default());
        c += 1;
        let mut last_written: Option<usize> = None;
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            let occupied = c >= canvas_w
                || grid[row_idx][c].0 != " "
                || app
                    .board
                    .get(Pos::new(app.camera.x + c as i32, pos.y))
                    .is_some();
            if occupied {
                if let Some(last) = last_written {
                    grid[row_idx][last].0 = "…".to_string();
                }
                break;
            }
            grid[row_idx][c] = (
                ch.to_string(),
                Style::default().fg(Color::DarkGray),
            );
            last_written = Some(c);
            c += 1;
            let _ = chars.peek();
        }
    }
    let rows: Vec<TuiLine> = grid
        .into_iter()
        .map(|row| TuiLine::from(row.into_iter().map(|(g, s)| Span::styled(g, s)).collect::<Vec<_>>()))
        .collect();
    let canvas_area = Rect {
        x: area.x,
        y: area.y,
        width: area.width,
        height: area.height.saturating_sub(1),
    };
    frame.render_widget(Paragraph::new(rows), canvas_area);

    let status_area = Rect {
        x: area.x,
        y: area.y + area.height.saturating_sub(1),
        width: area.width,
        height: 1,
    };
    let input_prefix = if ui.latch_mode {
        "R: ".to_string()
    } else if ui.note_mode {
        "# ".to_string()
    } else if let Some(mode) = ui.accum_mode {
        format!("{} ", mode.symbol())
    } else {
        ": ".to_string()
    };
    let status_text = if ui.mode == GridMode::Input {
        format!("{}{}", input_prefix, ui.input)
    } else if let Some(msg) = &ui.message {
        msg.clone()
    } else {
        app.status_line()
    };
    let status_style = if ui.mode == GridMode::Input || ui.message.is_some() {
        Style::default().add_modifier(Modifier::BOLD)
    } else {
        Style::default().add_modifier(Modifier::DIM)
    };
    frame.render_widget(
        Paragraph::new(Span::styled(status_text, status_style)),
        status_area,
    );
    if ui.mode == GridMode::Input && status_area.width > 0 {
        let cx = status_area
            .x
            .saturating_add(input_prefix.chars().count() as u16)
            .saturating_add(ui.input.chars().count() as u16)
            .min(status_area.x + status_area.width.saturating_sub(1));
        frame.set_cursor_position((cx, status_area.y));
    }
    if ui.mode == GridMode::Input {
        if let Some(completion) = &ui.doc_completion {
            draw_doc_completion_strip(frame, area, completion);
        }
    }

    match ui.mode {
        GridMode::Picker => {
            if let Some(picker) = &ui.picker {
                draw_picker(frame, area, picker);
            }
        }
        GridMode::Inspect => {
            if let Some(inspect) = &ui.inspect {
                draw_inspect(frame, area, inspect, engine);
            }
        }
        GridMode::StepperInspect | GridMode::StepperPicker => {
            if let Some(list) = &ui.stepper_list {
                draw_stepper_list(frame, area, list);
            }
        }
        GridMode::CrawlerConfig => {
            if let Some(settings) = &ui.crawler_settings {
                draw_crawler_config(frame, area, settings);
            }
        }
        GridMode::Result => {
            if !ui.result_lines.is_empty() {
                draw_result_overlay(frame, area, &ui.result_lines);
            }
        }
        GridMode::Help => draw_help(frame, area),
        _ => {}
    }
}

fn let_binding_name(trimmed: &str) -> Option<String> {
    let t = trimmed.trim();
    let rest = t.strip_prefix("let")?;
    let first = rest.chars().next()?;
    if !first.is_whitespace() {
        return None;
    }
    let rest = rest.trim_start();
    let name: String = rest
        .chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect();
    if name.is_empty() {
        None
    } else {
        Some(name)
    }
}

fn contains_identifier(text: &str, name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let is_ident_char = |c: char| c.is_alphanumeric() || c == '_';
    for (idx, _) in text.match_indices(name) {
        let before = text[..idx].chars().next_back();
        let after = text[idx + name.len()..].chars().next();
        if before.map(|c| !is_ident_char(c)).unwrap_or(true)
            && after.map(|c| !is_ident_char(c)).unwrap_or(true)
        {
            return true;
        }
    }
    false
}

fn looks_like_inline_statement(trimmed: &str) -> bool {
    let t = trimmed.trim();
    t.starts_with("let ")
        || t.starts_with("let\t")
        || t.starts_with("solve ")
        || t.starts_with("solve(")
        || t.starts_with("every ")
        || t.starts_with('?')
        || t.contains("+=")
        || t.contains("-=")
}

fn render_run_result_lines(engine: &Engine, res: &RunResult) -> Vec<String> {
    match res {
        RunResult::Value(v) => {
            crate::repl::render_value_lines(v, engine.data(), engine.law, false)
        }
        RunResult::Defined { detail, .. } | RunResult::Cultivated { detail, .. } => {
            vec![detail.clone()]
        }
        RunResult::Solved(r) => {
            crate::repl::render_solve_lines(r, engine.data(), engine.law, false)
        }
        RunResult::Every(r) => crate::repl::render_every_lines(r, engine.law, false),
        RunResult::CheckMember(r) => {
            crate::repl::render_check_member_lines(r, engine.law, false)
        }
        RunResult::Empty => Vec::new(),
    }
}

fn draw_read(frame: &mut Frame<'_>, app: &GridApp, _engine: &Engine) {
    let area = frame.area();
    frame.render_widget(Clear, area);
    let Some(read) = app.read.as_ref() else {
        return;
    };
    if area.width == 0 || area.height == 0 {
        return;
    }
    let flow_visible = app.read_flow_visible();
    let use_gutter = flow_visible && area.width >= READ_MIN_FLOW_WIDTH;
    let bar_w = app.flow_bar_width();
    let layout = read_column_layout(area, use_gutter, bar_w);
    let col_w = layout.text_w;
    let col_x = layout.text_x;

    // 1 quiet title line
    let title_area = Rect {
        x: col_x,
        y: area.y,
        width: col_w,
        height: 1,
    };
    let title = if let Some(year) = read.year {
        format!("{} ({})", read.title, year)
    } else {
        read.title.clone()
    };
    let explained = app.read_show_explained && app.read_explanation.is_some();
    if explained {
        let suffix = " · explained";
        let max_title = (col_w as usize).saturating_sub(suffix.chars().count());
        let title_line = TuiLine::from(vec![
            Span::styled(
                truncate_to_width(&title, max_title),
                Style::default().add_modifier(Modifier::BOLD),
            ),
            Span::styled(suffix, Style::default().add_modifier(Modifier::DIM)),
        ]);
        frame.render_widget(Paragraph::new(title_line), title_area);
    } else {
        frame.render_widget(
            Paragraph::new(Span::styled(
                truncate_to_width(&title, col_w as usize),
                Style::default().add_modifier(Modifier::BOLD),
            )),
            title_area,
        );
    }

    let flow_active = use_gutter;
    let flow = if flow_active && !explained {
        app.read_flow.as_ref()
    } else {
        None
    };
    let pinned_legend = flow
        .map(|f| flow_legend_tui_lines(f, col_w as usize))
        .unwrap_or_default();
    let legend_h = pinned_legend.len() as u16;
    if legend_h > 0 {
        let legend_y = area.y + 1;
        let legend_area = Rect {
            x: col_x,
            y: legend_y,
            width: col_w,
            height: legend_h,
        };
        frame.render_widget(Paragraph::new(pinned_legend), legend_area);
    }
    let body_y = (area.y + 1 + legend_h).min(area.y + area.height.saturating_sub(1));
    let body_h = area
        .height
        .saturating_sub(2 + legend_h) as usize;
    let body_area = Rect {
        x: col_x,
        y: body_y,
        width: col_w,
        height: body_h as u16,
    };
    let mut lines: Vec<TuiLine> = Vec::with_capacity(body_h);
    if explained {
        let ex = app.read_explanation.as_ref().unwrap();
        for line in ex.lines.iter().skip(ex.scroll_line).take(body_h) {
            let text = read_visible_line(line, col_w as usize);
            lines.push(TuiLine::from(text));
        }
        frame.render_widget(Paragraph::new(lines), body_area);
    } else {
        let start = read.scroll_line;
        let mut margin_rows: Vec<(u16, Vec<usize>)> = Vec::new();
        let mut gutter_labels: Vec<(u16, String, Color, u16)> = Vec::new();
        let mut marked_rows: Vec<u16> = Vec::new();
        for (row, (idx, line)) in read
            .lines
            .iter()
            .enumerate()
            .skip(start)
            .take(body_h)
            .enumerate()
        {
            let marked_start = line
                .bead_id
                .map(|id| {
                    app.read_marked_beads.contains(&id)
                        && read.bead_starts.get(&id).copied() == Some(idx)
                })
                .unwrap_or(false);
            if marked_start {
                marked_rows.push(row as u16);
            }
            if let Some(flow) = flow {
                if let Some(bead_id) = line.bead_id {
                    if let Some(bars) = flow.margin_bars.get(&bead_id) {
                        if !bars.is_empty() {
                            margin_rows.push((row as u16, bars.clone()));
                            if let Some(&bead_start) = read.bead_starts.get(&bead_id) {
                                let line_in_bead = idx.saturating_sub(bead_start);
                                if let Some(&pole_idx) = bars.get(line_in_bead) {
                                    if let Some(pole) = flow.poles.get(pole_idx) {
                                        gutter_labels.push((
                                            row as u16,
                                            pole.label.clone(),
                                            read_pole_color(pole.color_idx),
                                            bars.len() as u16,
                                        ));
                                    }
                                }
                            }
                        }
                    }
                }
                if line.text.is_empty() {
                    lines.push(TuiLine::from(""));
                } else {
                    lines.push(styled_read_line(
                        &read_visible_line(&line.text, col_w as usize),
                        line.char_start,
                        line.bead_id,
                        flow,
                        app.read_mention_focus,
                    ));
                }
            } else {
                let text = read_visible_line(&line.text, col_w as usize);
                lines.push(TuiLine::from(if line.text.is_empty() {
                    TuiLine::from("")
                } else {
                    TuiLine::from(text)
                }));
            }
        }
        frame.render_widget(Paragraph::new(lines), body_area);
        // Shared 1-character slot for the line cursor `[` and marked-bead
        // indicator `◆`: immediately right of the pole margin bars in full
        // mode; replacing the old gray bar in compact mode.
        let slot_x = if layout.bar_w > 0 {
            layout.bar_x + layout.bar_w
        } else {
            col_x.saturating_sub(2)
        };
        let cursor_row = read
            .cursor_line
            .checked_sub(start)
            .filter(|&row| row < body_h)
            .map(|row| row as u16);
        if let Some(row) = cursor_row {
            if slot_x >= area.x && slot_x < area.x + area.width {
                frame.render_widget(
                    Paragraph::new(Span::styled(
                        "[",
                        Style::default().fg(Color::DarkGray),
                    )),
                    Rect {
                        x: slot_x,
                        y: body_y + row,
                        width: 1,
                        height: 1,
                    },
                );
            }
        }
        if let Some(flow) = flow {
            for (row, bars) in margin_rows {
                let width = bars.len() as u16;
                if width == 0 || layout.bar_w == 0 {
                    continue;
                }
                let spans: Vec<Span> = bars
                    .iter()
                    .map(|idx| {
                        let color = flow
                            .poles
                            .get(*idx)
                            .map(|p| read_pole_color(p.color_idx))
                            .unwrap_or(Color::Reset);
                        Span::styled("│", Style::default().fg(color))
                    })
                    .collect();
                frame.render_widget(
                    Paragraph::new(TuiLine::from(spans)),
                    Rect {
                        x: layout.bar_x,
                        y: body_y + row,
                        width,
                        height: 1,
                    },
                );
            }
            for (row, label, color, _bars_width) in gutter_labels {
                let Some((x, len, text)) = gutter_label_placement(layout, &label) else {
                    continue;
                };
                frame.render_widget(
                    Paragraph::new(Span::styled(text, Style::default().fg(color))),
                    Rect {
                        x,
                        y: body_y + row,
                        width: len,
                        height: 1,
                    },
                );
            }
        }
        for row in marked_rows {
            // Cursor always wins when it sits on the marked bead's first line.
            if cursor_row == Some(row) {
                continue;
            }
            if slot_x >= area.x && slot_x < area.x + area.width {
                frame.render_widget(
                    Paragraph::new(Span::styled(
                        "◆",
                        Style::default().fg(Color::LightBlue),
                    )),
                    Rect {
                        x: slot_x,
                        y: body_y + row,
                        width: 1,
                        height: 1,
                    },
                );
            }
        }
    }

    // 1 quiet bottom line: command input or minimal bead position.
    let bottom_y = area.y + area.height.saturating_sub(1);
    let bottom_area = Rect {
        x: col_x,
        y: bottom_y,
        width: col_w,
        height: 1,
    };
    if let Some(input) = &app.read_input {
        let line = format!(": {}", input);
        frame.render_widget(
            Paragraph::new(Span::styled(
                line.clone(),
                Style::default().add_modifier(Modifier::BOLD),
            )),
            bottom_area,
        );
        let cx = col_x
            .saturating_add(line.chars().count() as u16)
            .min(col_x.saturating_add(col_w.saturating_sub(1)));
        frame.set_cursor_position((cx, bottom_y));
    } else if app.explain_pending.is_some() {
        let text = format!("{} explaining…", spinner_frame());
        frame.render_widget(
            Paragraph::new(Span::styled(
                truncate_to_width(&text, col_w as usize),
                Style::default().add_modifier(Modifier::DIM),
            )),
            bottom_area,
        );
    } else if let Some(msg) = &app.read_message {
        frame.render_widget(
            Paragraph::new(Span::styled(
                truncate_to_width(msg, col_w as usize),
                Style::default().add_modifier(Modifier::DIM),
            )),
            bottom_area,
        );
    } else {
        let right = if explained {
            "explained".to_string()
        } else {
            read.position_label()
        };
        let left = if app.read_marked_beads.is_empty() {
            String::new()
        } else {
            format!("{} marked", app.read_marked_beads.len())
        };
        let gap = (col_w as usize)
            .saturating_sub(left.chars().count() + right.chars().count());
        let text = if left.is_empty() {
            format!("{}{}", " ".repeat(gap), right)
        } else {
            format!("{}{}{}", left, " ".repeat(gap), right)
        };
        frame.render_widget(
            Paragraph::new(Span::styled(
                truncate_to_width(&text, col_w as usize),
                Style::default().add_modifier(Modifier::DIM),
            )),
            bottom_area,
        );
    }
}

fn styled_read_line(
    text: &str,
    line_start: Option<usize>,
    bead_id: Option<usize>,
    flow: &ReadFlow,
    focus: Option<usize>,
) -> TuiLine<'static> {
    if text.is_empty() {
        return TuiLine::from("");
    }
    let (Some(bead_id), Some(start)) = (bead_id, line_start) else {
        return TuiLine::from(text.to_string());
    };
    let chars: Vec<char> = text.chars().collect();
    let line_end = start + chars.len();
    let mut hits: Vec<(usize, usize, usize, bool)> = Vec::new();
    for (mi, mention) in flow.mentions.iter().enumerate() {
        if mention.bead_id != bead_id {
            continue;
        }
        let m_start = mention.char_start;
        let m_end = m_start + mention.char_len;
        let hit_start = m_start.max(start);
        let hit_end = m_end.min(line_end);
        if hit_start < hit_end {
            hits.push((
                hit_start - start,
                hit_end - start,
                mention.pole_idx,
                focus == Some(mi),
            ));
        }
    }
    if hits.is_empty() {
        return TuiLine::from(text.to_string());
    }
    hits.sort_by_key(|h| h.0);
    let mut spans: Vec<Span<'static>> = Vec::new();
    let mut cursor = 0usize;
    for (s, e, pole_idx, focused) in hits {
        if s < cursor {
            continue;
        }
        if s > cursor {
            spans.push(Span::raw(chars[cursor..s].iter().collect::<String>()));
        }
        let mut style = Style::default().fg(read_pole_color(pole_idx));
        if focused {
            style = style.add_modifier(Modifier::UNDERLINED | Modifier::BOLD);
        }
        spans.push(Span::styled(
            chars[s..e].iter().collect::<String>(),
            style,
        ));
        cursor = e;
    }
    if cursor < chars.len() {
        spans.push(Span::raw(chars[cursor..].iter().collect::<String>()));
    }
    if spans.is_empty() {
        TuiLine::from(text.to_string())
    } else {
        TuiLine::from(spans)
    }
}

fn read_visible_line(text: &str, width: usize) -> String {
    truncate_to_width(text, width)
}

fn truncate_to_width(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else if max <= 1 {
        s.chars().take(max).collect()
    } else {
        let mut out: String = s.chars().take(max - 1).collect();
        out.push('…');
        out
    }
}

fn modal_rect(area: Rect, width: u16, height: u16) -> Rect {
    let w = width.min(area.width.saturating_sub(2)).max(1);
    let h = height.min(area.height.saturating_sub(2)).max(1);
    Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    }
}

fn draw_picker(frame: &mut Frame<'_>, area: Rect, picker: &GridPicker) {
    let rect = modal_rect(area, 84.min(area.width.saturating_sub(4)), 18.min(area.height.saturating_sub(4)));
    frame.render_widget(Clear, rect);
    let mut lines: Vec<TuiLine> = Vec::new();
    lines.push(TuiLine::from(Span::styled(
        format!("> {}", picker.query),
        Style::default().add_modifier(Modifier::BOLD),
    )));
    lines.push(TuiLine::from(""));
    let visible_rows = rect.height.saturating_sub(4) as usize;
    let start = if picker.selected >= visible_rows {
        picker.selected + 1 - visible_rows
    } else {
        0
    };
    for (offset, &idx) in picker.filtered.iter().skip(start).take(visible_rows).enumerate() {
        let rank = start + offset;
        let item = &picker.items[idx];
        let selected = rank == picker.selected;
        let text = format!("{}  {}", rank + 1, item.label);
        let style = if selected {
            Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED)
        } else {
            Style::default()
        };
        lines.push(TuiLine::from(Span::styled(text, style)));
    }
    if let Some(item) = picker.selected_item() {
        lines.push(TuiLine::from(""));
        lines.push(TuiLine::from(Span::styled(
            format!("{} · {}", item.expr, item.detail),
            Style::default().add_modifier(Modifier::DIM),
        )));
    }
    let inner = Rect {
        x: rect.x + 1,
        y: rect.y + 1,
        width: rect.width.saturating_sub(2),
        height: rect.height.saturating_sub(2),
    };
    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: false }),
        inner,
    );
}

fn draw_stepper_list(frame: &mut Frame<'_>, area: Rect, list: &StepperListOverlay) {
    let rect = modal_rect(
        area,
        88.min(area.width.saturating_sub(4)),
        20.min(area.height.saturating_sub(4)),
    );
    frame.render_widget(Clear, rect);
    let mut lines: Vec<TuiLine> = Vec::new();
    let title = if list.picker {
        "stepper picker"
    } else {
        "stepper"
    };
    let header_idx = list.cursor_index();
    lines.push(TuiLine::from(Span::styled(
        format!(
            "{} · {} ({}/{}) @{},{}",
            title,
            list.mode.as_str(),
            header_idx + 1,
            list.items.len(),
            list.pos.x,
            list.pos.y
        ),
        Style::default().add_modifier(Modifier::DIM),
    )));
    let visible = rect.height.saturating_sub(4).max(1) as usize;
    let max_scroll = list.items.len().saturating_sub(visible);
    let start = list.scroll.min(max_scroll);
    for idx in start..(start + visible).min(list.items.len()) {
        let item = &list.items[idx];
        let marker = if idx == list.cursor_index() {
            "▸ "
        } else {
            "  "
        };
        let style = if idx == list.cursor_index() {
            Style::default().add_modifier(Modifier::BOLD)
        } else {
            Style::default()
        };
        lines.push(TuiLine::from(Span::styled(
            format!("{}{:>4}  {}  ${}", marker, idx + 1, item.title, item.bead_id),
            style,
        )));
    }
    lines.push(TuiLine::from(Span::styled(
        if list.picker {
            "j/k · PgUp/PgDn · g/G · Enter choose · Esc cancel"
        } else {
            "j/k scroll · PgUp/PgDn · g/G · Esc/q/i close"
        },
        Style::default().add_modifier(Modifier::DIM),
    )));
    let inner = Rect {
        x: rect.x + 1,
        y: rect.y + 1,
        width: rect.width.saturating_sub(2),
        height: rect.height.saturating_sub(2),
    };
    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_inspect(frame: &mut Frame<'_>, area: Rect, inspect: &GridInspect, _engine: &Engine) {
    let rect = modal_rect(area, 88.min(area.width.saturating_sub(4)), 22.min(area.height.saturating_sub(4)));
    frame.render_widget(Clear, rect);
    let mut lines: Vec<TuiLine> = Vec::new();
    lines.push(TuiLine::from(Span::styled(
        format!("inspect @{},{}", inspect.pos.x, inspect.pos.y),
        Style::default().add_modifier(Modifier::DIM),
    )));
    if !inspect.compiled.is_empty() {
        lines.push(TuiLine::from(Span::styled(
            inspect.compiled.clone(),
            Style::default().add_modifier(Modifier::BOLD),
        )));
    }
    if let Some(err) = &inspect.error {
        lines.push(TuiLine::from(format!("! {}", err)));
    } else if !inspect.title.is_empty() {
        lines.push(TuiLine::from(format!("→  {}", inspect.title)));
    }
    if let Some(info) = &inspect.info {
        lines.push(TuiLine::from(Span::styled(
            info.clone(),
            Style::default().add_modifier(Modifier::DIM),
        )));
    }
    for detail in &inspect.details {
        lines.push(TuiLine::from(Span::styled(
            detail.clone(),
            Style::default().add_modifier(Modifier::DIM),
        )));
    }
    if !inspect.witnesses.is_empty() {
        lines.push(TuiLine::from(""));
        for (idx, w) in inspect.witnesses.iter().enumerate() {
            lines.push(TuiLine::from(format!(
                "{}  {}  ${}",
                idx + 1,
                w.title,
                w.bead_id
            )));
        }
    }
    let inner = Rect {
        x: rect.x + 1,
        y: rect.y + 1,
        width: rect.width.saturating_sub(2),
        height: rect.height.saturating_sub(2),
    };
    frame.render_widget(Paragraph::new(lines), inner);
}

fn draw_crawler_config(frame: &mut Frame<'_>, area: Rect, settings: &CrawlerSettings) {
    let rect = modal_rect(
        area,
        68.min(area.width.saturating_sub(4)),
        12.min(area.height.saturating_sub(4)),
    );
    frame.render_widget(Clear, rect);
    let mut lines: Vec<TuiLine> = Vec::new();
    lines.push(TuiLine::from(Span::styled(
        format!("crawler @{},{}", settings.pos.x, settings.pos.y),
        Style::default().add_modifier(Modifier::DIM),
    )));
    for idx in 0..CrawlerSettings::FIELD_COUNT {
        let selected = idx == settings.selected;
        let marker = if selected { "› " } else { "  " };
        let name = settings.field_name(idx);
        let value = if selected && settings.editing {
            format!("[{}]", settings.input)
        } else {
            settings.field_value(idx)
        };
        let text = format!("{}{:<10} {}", marker, name, value);
        let style = if selected {
            Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED)
        } else {
            Style::default()
        };
        lines.push(TuiLine::from(Span::styled(text, style)));
    }
    if let Some(note) = &settings.note {
        lines.push(TuiLine::from(format!("! {}", note)));
    } else {
        lines.push(TuiLine::from(Span::styled(
            "j/k select · ←/→ adjust · Enter edit/toggle · Esc save",
            Style::default().add_modifier(Modifier::DIM),
        )));
    }
    let inner = Rect {
        x: rect.x + 1,
        y: rect.y + 1,
        width: rect.width.saturating_sub(2),
        height: rect.height.saturating_sub(2),
    };
    frame.render_widget(
        Paragraph::new(lines).wrap(Wrap { trim: false }),
        inner,
    );
    if settings.editing && inner.width > 0 && inner.height > 1 {
        let row = 1u16 + settings.selected as u16;
        if row < inner.height {
            // marker (2) + padded field name (10) + space + `[`
            let prefix = 2 + 10 + 1 + 1;
            let cx = inner
                .x
                .saturating_add((prefix + settings.input.chars().count()) as u16)
                .min(inner.x + inner.width.saturating_sub(1));
            frame.set_cursor_position((cx, inner.y + row));
        }
    }
}

fn draw_result_overlay(frame: &mut Frame<'_>, area: Rect, lines: &[String]) {
    let rect = modal_rect(
        area,
        92.min(area.width.saturating_sub(4)),
        18.min(area.height.saturating_sub(4)),
    );
    frame.render_widget(Clear, rect);
    let inner = Rect {
        x: rect.x + 1,
        y: rect.y + 1,
        width: rect.width.saturating_sub(2),
        height: rect.height.saturating_sub(2),
    };
    let ui_lines: Vec<TuiLine> = lines
        .iter()
        .take(inner.height as usize)
        .map(|l| TuiLine::from(l.clone()))
        .collect();
    frame.render_widget(Paragraph::new(ui_lines), inner);
}

fn draw_help(frame: &mut Frame<'_>, area: Rect) {
    let rect = modal_rect(area, 80.min(area.width.saturating_sub(4)), 25.min(area.height.saturating_sub(4)));
    frame.render_widget(Clear, rect);
    let lines = vec![
        TuiLine::from(Span::styled("grid", Style::default().add_modifier(Modifier::BOLD))),
        TuiLine::from(""),
        TuiLine::from("h j k l / arrows   move (H J K L = 5)"),
        TuiLine::from("p                  pick symbol / document / bead source"),
        TuiLine::from("#                  place / edit freeform note cell (inert)"),
        TuiLine::from(":                  edit source expression or command"),
        TuiLine::from("                   :save <n> :load <n> :boards :commit :reset :help"),
        TuiLine::from("+ - & > a ? b      operators: + - & >> : ? bridge"),
        TuiLine::from("s                  stepper »   o sink ◉   w wire   W wire-draw"),
        TuiLine::from("c                  crawler dispenser [C] (West seed, North steer)"),
        TuiLine::from("A / D              accumulator valve [+=] / [-=] (West input, East target)"),
        TuiLine::from("R                  latch (1-tick delay register for feedback loops)"),
        TuiLine::from("r                  rotate operator/stepper/latch"),
        TuiLine::from("m                  cycle stepper/crawler/valve mode"),
        TuiLine::from("Space              step stepper · valve apply · latch clock · crawler fetch"),
        TuiLine::from("Shift+Space / t    tick all steppers + latches"),
        TuiLine::from("k / x              keep / reject current staged crawler candidate"),
        TuiLine::from("[ ] / Backspace    browse staged queue · step backward / forward"),
        TuiLine::from("+ / -              quick accumulate at Sink"),
        TuiLine::from("Enter              Source/Sink open · Note edit · Latch seed · Stepper picker · C settings"),
        TuiLine::from("0 / Backspace      latch: reset to seed and clear orbit history"),
        TuiLine::from("i                  inspect cell witnesses / stepper list (1..4 jump)"),
        TuiLine::from("d y v              delete / yank / paste cell"),
        TuiLine::from("u Ctrl-r           undo / redo grid edits"),
        TuiLine::from("q                  exit (terminal restored; Esc closes overlays)"),
    ];
    let inner = Rect {
        x: rect.x + 1,
        y: rect.y + 1,
        width: rect.width.saturating_sub(2),
        height: rect.height.saturating_sub(2),
    };
    frame.render_widget(Paragraph::new(lines), inner);
}

fn now_stamp() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn spinner_frame() -> &'static str {
    const FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
    let idx = ((now_stamp() / 90) % FRAMES.len() as u128) as usize;
    FRAMES[idx]
}

fn restore_grid_engine(
    engine: &mut Engine,
    pre_grid: Option<EngineStateSnapshot>,
    committed: bool,
) {
    if let Some(snapshot) = pre_grid {
        engine.restore_working_state(snapshot);
    }
    if committed {
        let _ = engine.reload_persistent_symbols();
    }
}

pub fn run_grid(engine: &mut Engine, board_name: Option<&str>) -> crate::Result<()> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(GlasError::msg(
            "glas grid requires an interactive terminal",
        ));
    }
    let pre_grid = engine.snapshot_working_state();
    let baseline_symbols = engine.persistent_symbol_state()?;
    engine.begin_sandbox_in_place()?;
    let dir = engine.cartridge.dir.clone();
    let name = board_name.unwrap_or("untitled").to_string();
    let board = if board_name.is_some() && board_path(&dir, &name)?.exists() {
        load_board(&dir, &name)?
    } else {
        Board::new(name)
    };
    let mut app = GridApp::new(board, baseline_symbols);
    app.async_eval = true;
    app.async_explain = true;
    if let Err(e) = app.reset_eval_state(engine, true) {
        restore_grid_engine(engine, Some(pre_grid), false);
        return Err(e);
    }

    let result: crate::Result<()> = (|| {
        let guard = TerminalGuard::enter()?;
        let backend = CrosstermBackend::new(stdout());
        let mut terminal = Terminal::new(backend)?;
        let loop_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            app.run_loop(&mut terminal, engine)
        }));
        let _ = terminal.show_cursor();
        drop(guard);
        match loop_result {
            Ok(Ok(())) => Ok(()),
            Ok(Err(e)) => Err(e),
            Err(payload) => std::panic::resume_unwind(payload),
        }
    })();

    restore_grid_engine(engine, Some(pre_grid), app.committed_sandbox);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cartridge::{Cartridge, NewBead};
    use std::sync::Mutex;

    static TEST_ENV_LOCK: Mutex<()> = Mutex::new(());

    fn with_offline_embeddings<T>(f: impl FnOnce() -> T) -> T {
        let _guard = TEST_ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let keys = [
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "GLAS_CONFIG_PATH",
            "OPENROUTER_EMBEDDING_MODEL",
        ];
        let mut old = Vec::new();
        for key in keys {
            old.push((key, std::env::var(key).ok()));
            std::env::remove_var(key);
        }
        std::env::set_var("GLAS_CONFIG_PATH", "/nonexistent/grid-test-config.toml");
        let out = f();
        for (key, value) in old {
            match value {
                Some(value) => std::env::set_var(key, value),
                None => std::env::remove_var(key),
            }
        }
        out
    }

    fn autocomplete_cartridge(path: &Path) -> PathBuf {
        let dir = path.join("autocart");
        let dim = ingest::LOCAL_DIM;
        let titles = [
            "War in the Age of Intelligent Machines",
            "War of the Worlds",
            "The Art of War",
            "Total War",
            "Borges and I",
            "Jorge Luis Borges",
            "The Total Library",
        ];
        let mut items = Vec::new();
        for (i, title) in titles.iter().enumerate() {
            let mut vector = vec![0.0f32; dim];
            vector[i % dim] = 1.0;
            items.push(NewBead {
                doc_key: format!("doc_{}", i),
                title: (*title).to_string(),
                section: "Lead".to_string(),
                year: Some(2000 + i as i32),
                source_url: format!("https://example.com/doc/{}", i),
                snippet: format!("{} snippet", title),
                full_text: format!("{} full text for autocomplete tests.", title),
                model: format!("local-hash-{}", dim),
                vector,
            });
        }
        Cartridge::create(&dir, &items, &[]).unwrap();
        dir
    }

    fn type_grid_input(app: &mut GridApp, engine: &mut Engine, ui: &mut GridUi, text: &str) {
        for ch in text.chars() {
            app.handle_key(
                engine,
                ui,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            )
            .unwrap();
        }
    }

    fn tiny_cartridge(path: &Path, count: usize) -> PathBuf {
        let dir = path.join("cart");
        let dim = ingest::LOCAL_DIM;
        let mut items = Vec::new();
        for i in 0..count {
            let mut vector = vec![0.0f32; dim];
            vector[i % dim] = 1.0;
            items.push(NewBead {
                doc_key: format!("doc_{}", i),
                title: format!("Doc {}", i),
                section: "Lead".to_string(),
                year: Some(2000 + i as i32),
                source_url: format!("https://example.com/doc/{}", i),
                snippet: format!("Doc {} snippet", i),
                full_text: format!("Doc {} full text for grid tests.", i),
                model: format!("local-hash-{}", dim),
                vector,
            });
        }
        Cartridge::create(&dir, &items, &[]).unwrap();
        dir
    }

    struct MockPageFetcher {
        pages: HashMap<String, crawl::FetchedPage>,
    }

    impl MockPageFetcher {
        fn new(pages: Vec<(&str, String)>) -> Self {
            let mut map = HashMap::new();
            for (url, body) in pages {
                map.insert(
                    url.to_string(),
                    crawl::FetchedPage {
                        status: 200,
                        content_type: "text/html".to_string(),
                        final_url: url.to_string(),
                        body,
                        body_bytes: None,
                        extra_anchors: Vec::new(),
                        page_title: None,
                    },
                );
            }
            Self { pages: map }
        }
    }

    impl crawl::PageFetcher for MockPageFetcher {
        fn fetch(&self, url: &str) -> crate::Result<crawl::FetchedPage> {
            self.pages
                .get(url)
                .cloned()
                .ok_or_else(|| GlasError::msg(format!("mock fetch miss for {}", url)))
        }
    }

    fn mock_article(title: &str, link: Option<&str>) -> String {
        let words = "alpha beta gamma delta epsilon zeta ".repeat(60);
        let link_html = link
            .map(|href| format!(" <a href=\"{}\">Child Page</a>", href))
            .unwrap_or_default();
        format!(
            "<!doctype html><html><head><title>{}</title><meta property=\"og:title\" content=\"{}\"></head><body><article><p>{}{}</p></article></body></html>",
            title, title, words, link_html
        )
    }

    #[test]
    fn read_visible_line_preserves_full_measure() {
        assert_eq!(read_visible_line(&"a".repeat(78), 78), "a".repeat(78));
        let long = "Anyone who gazes into it can see everything in the universe from every";
        let wrapped = wrap_read_paragraph(long, 78);
        for line in &wrapped {
            assert_eq!(read_visible_line(line, 78), *line);
        }
        assert!(wrapped.iter().all(|l| !l.ends_with('…')));
    }

    fn empty_read_buffer() -> ReadBuffer {
        ReadBuffer {
            doc_key: "doc".to_string(),
            title: "Doc".to_string(),
            year: None,
            lines: vec![ReadLine {
                text: "hello".to_string(),
                bead_id: Some(0),
                char_start: Some(0),
            }],
            bead_order: vec![0],
            bead_starts: BTreeMap::from([(0, 0)]),
            bead_texts: BTreeMap::from([(0, "hello".to_string())]),
            target_bead: 0,
            cursor_line: 0,
            scroll_line: 0,
            staged: false,
            legend_count: 0,
        }
    }

    #[test]
    fn view_mode_transition_preserves_cursor_and_board() {
        let mut board = Board::new("view");
        board.put(Pos::new(2, 1), Cell::source(r#"@"Alpha One""#));
        board.put(Pos::new(3, 1), Cell::Sink);
        let mut app = GridApp::new(
            board.clone(),
            SymbolStateExport {
                symbols: Vec::new(),
                poles: Vec::new(),
            },
        );
        app.cursor = Pos::new(3, 1);
        app.camera = Pos::new(1, 0);
        let cursor_before = app.cursor;
        let camera_before = app.camera;
        app.enter_read_buffer(empty_read_buffer());
        assert_eq!(app.view, ViewMode::Read);
        assert_eq!(app.cursor, cursor_before);
        assert_eq!(app.camera, camera_before);
        assert_eq!(app.board, board);
        app.exit_read();
        assert_eq!(app.view, ViewMode::Grid);
        assert_eq!(app.cursor, cursor_before);
        assert_eq!(app.camera, camera_before);
        assert_eq!(app.board, board);
    }

    #[test]
    fn read_wrap_is_limited_to_78_columns() {
        assert_eq!(read_wrap_width(200), 78);
        assert_eq!(read_wrap_width(120), 78);
        assert_eq!(read_wrap_width(40), 34);
        let text = "word ".repeat(80);
        for line in wrap_read_paragraph(&text, 78) {
            assert!(line.chars().count() <= 78);
        }
    }

    #[test]
    fn crawler_queue_keep_reject_and_staged_read_with_mock_fetcher() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 1);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();

        let crawler = Pos::new(1, 0);
        let sink = Pos::new(2, 0);
        let mut board = Board::new("crawl");
        board.put(
            Pos::new(0, 0),
            Cell::source("\"https://example.com/a\""),
        );
        board.put(
            crawler,
            Cell::Crawler {
                max_pages: 2,
                depth: 1,
                jev_gate: false,
                min_score: 0.0,
                rubric: String::new(),
                focus: String::new(),
            },
        );
        board.put(sink, Cell::Sink);
        let mut app = GridApp::new(board, baseline);
        app.reset_eval_state(&mut engine, true).unwrap();

        let staging = tmp.path().join("stage");
        let fetcher = MockPageFetcher::new(vec![
            (
                "https://example.com/a",
                mock_article("Root Page", Some("https://example.com/b")),
            ),
            (
                "https://example.com/b",
                mock_article("Child Page", None),
            ),
        ]);
        let result = run_crawler_fetch_with_fetcher(
            "https://example.com/a",
            None,
            &dir,
            &staging,
            1,
            2,
            &fetcher,
        )
        .unwrap();
        assert!(
            result.docs.len() >= 2,
            "mock crawl should stage root and child: {:?}",
            result.docs.iter().map(|d| (&d.title, d.rows.len())).collect::<Vec<_>>()
        );
        app.apply_crawler_result(&mut engine, crawler, Ok(result));

        let sink_ev = app.cache.get(&sink).unwrap().clone();
        assert!(sink_ev.staged.is_some(), "sink must show staged candidate");
        assert_eq!(sink_ev.info.as_deref(), Some("C 1/2"));
        assert!(!sink_ev.top_title.is_empty());

        // Enter on sink opens the staged document directly in clean Read view.
        app.cursor = sink;
        assert!(app.open_cursor_target(&mut engine).unwrap());
        assert_eq!(app.view, ViewMode::Read);
        let read = app.read.as_ref().unwrap();
        assert!(read.staged);
        assert!(read.lines.iter().all(|l| l.text.chars().count() <= 78));
        app.exit_read();
        assert_eq!(app.cursor, sink);

        // Browse and reject head via `x` on the downstream Sink (the
        // grid delete key `d` must remain cell deletion).
        app.crawler_browse(&mut engine, crawler, 1).unwrap();
        assert_eq!(app.cache.get(&sink).unwrap().info.as_deref(), Some("C 2/2"));
        app.crawler_browse(&mut engine, crawler, -1).unwrap();
        let mut ui = GridUi::default();
        app.handle_key(
            &mut engine,
            &mut ui,
            KeyEvent::new(KeyCode::Char('x'), KeyModifiers::NONE),
        )
        .unwrap();
        assert!(
            ui.message
                .as_deref()
                .is_some_and(|m| m.starts_with("dropped ")),
            "expected staged reject message, got {:?}",
            ui.message
        );
        assert_eq!(
            app.board.crawler_runtime.get(&crawler).unwrap().docs.len(),
            1
        );
        assert!(app.cache.get(&sink).unwrap().staged.is_some());

        // Keep remaining candidate: ingests into cartridge, advances queue,
        // and emits last-kept crystal downstream.
        let before = engine.data().len();
        let kept = with_offline_embeddings(|| app.crawler_keep(&mut engine, crawler)).unwrap();
        assert!(kept.contains("kept"), "{}", kept);
        assert!(engine.data().len() > before);
        let rt = app.board.crawler_runtime.get(&crawler).unwrap();
        assert!(rt.docs.is_empty());
        assert!(rt.last_kept.is_some());
        let after_keep = app.cache.get(&sink).unwrap();
        assert!(after_keep.staged.is_none());
        assert!(after_keep.top_bead.is_some());
    }

    #[test]
    fn crawler_empty_result_reports_http_403_in_cell_and_status_bar() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 1);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();

        let url = "https://example.com/blocked";
        let source = Pos::new(0, 0);
        let crawler = Pos::new(1, 0);
        let mut board = Board::new("blocked");
        board.put(source, Cell::source(format!("\"{}\"", url)));
        board.put(crawler, Cell::crawler());
        let mut app = GridApp::new(board, baseline);
        app.reset_eval_state(&mut engine, true).unwrap();

        let fetcher = MockPageFetcher {
            pages: HashMap::from([(
                url.to_string(),
                crawl::FetchedPage {
                    status: 403,
                    content_type: "text/html".to_string(),
                    final_url: url.to_string(),
                    body: "<html><body>Forbidden</body></html>".to_string(),
                    body_bytes: None,
                    extra_anchors: Vec::new(),
                    page_title: None,
                },
            )]),
        };
        let staging = tmp.path().join("stage-403");
        let err = run_crawler_fetch_with_fetcher(url, None, &dir, &staging, 1, 2, &fetcher)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("HTTP 403"),
            "expected clear HTTP 403 reason, got: {}",
            err
        );
        app.apply_crawler_result(&mut engine, crawler, Err(err));
        let rt = app.board.crawler_runtime.get(&crawler).unwrap();
        assert!(
            matches!(&rt.status, CrawlerFetchStatus::Error(e) if e.contains("HTTP 403")),
            "crawler status should retain error: {:?}",
            rt.status
        );
        let ev = app.cache.get(&crawler).unwrap();
        assert!(
            ev.error.as_deref().unwrap_or("").contains("HTTP 403"),
            "crawler cell should show ! error, got: {:?}",
            ev.error
        );
        app.cursor = source;
        assert!(
            app.status_line().contains("HTTP 403"),
            "status bar must show crawler error away from cell: {}",
            app.status_line()
        );
    }

    #[test]
    fn valve_reactive_update_modes_and_sandbox_undo() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        engine.execute("let craft").unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();

        let west = Pos::new(0, 1);
        let valve = Pos::new(1, 1);
        let east = Pos::new(2, 1);
        let watch_src = Pos::new(0, 3);
        let watch_sink = Pos::new(1, 3);
        let mut board = Board::new("valve");
        board.put(west, Cell::source("$0"));
        board.put(valve, Cell::valve(ValveMode::Add));
        board.put(east, Cell::source("craft"));
        board.put(watch_src, Cell::source("craft"));
        board.put(watch_sink, Cell::Sink);
        let mut app = GridApp::new(board.clone(), baseline);
        app.reset_eval_state(&mut engine, true).unwrap();
        assert!(app.cache.get(&watch_sink).unwrap().top_bead.is_none());

        app.cursor = valve;
        let applied = app.apply_valve(&mut engine, valve).unwrap();
        assert_eq!(applied, "craft += $0");
        assert!(engine
            .poles_for("craft")
            .iter()
            .any(|p| p.bead_id == 0 && p.polarity == 1));
        assert_eq!(
            app.cache.get(&watch_sink).unwrap().top_bead,
            Some(0),
            "reactive craft source must recompute after valve trigger"
        );
        let persistent = Cartridge::open(&dir).unwrap();
        let persistent_poles = persistent.load_poles().unwrap();
        assert!(
            persistent_poles
                .get("craft")
                .map(|p| p.is_empty())
                .unwrap_or(true),
            "valve must stay sandboxed until :commit"
        );

        // Undo reverts the sandbox symbol edit and downstream recomputation
        // without moving cursor/board.
        let cursor_before = app.cursor;
        app.undo(&mut engine).unwrap();
        assert_eq!(app.cursor, cursor_before);
        assert!(engine.poles_for("craft").is_empty());
        assert!(app.cache.get(&watch_sink).unwrap().top_bead.is_none());
        app.redo(&mut engine).unwrap();
        assert!(engine
            .poles_for("craft")
            .iter()
            .any(|p| p.bead_id == 0 && p.polarity == 1));
        assert_eq!(app.cache.get(&watch_sink).unwrap().top_bead, Some(0));

        // m toggles valve mode to -=; apply against a different bead.
        app.cursor = valve;
        assert!(app.cycle_stepper_mode(&mut engine).unwrap());
        assert!(matches!(
            app.board.get(valve),
            Some(Cell::Valve {
                mode: ValveMode::Sub,
                ..
            })
        ));
        app.apply_edit(&mut engine, &[west, valve], |b| {
            b.put(west, Cell::source("$1"));
        })
        .unwrap();
        // apply_edit recomputes; valve target still resolves from East Source.
        let applied_sub = app.apply_valve(&mut engine, valve).unwrap();
        assert_eq!(applied_sub, "craft -= $1");
        assert!(engine
            .poles_for("craft")
            .iter()
            .any(|p| p.bead_id == 1 && p.polarity == -1));
    }

    #[test]
    fn sink_passthrough_feeds_downstream_valve() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 1);
        let mut engine = Engine::open(&dir).unwrap();
        engine.execute("let craft").unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();

        let src = Pos::new(0, 0);
        let probe = Pos::new(1, 0);
        let stepper = Pos::new(2, 0);
        let sink = Pos::new(3, 0);
        let valve = Pos::new(4, 0);
        let target = Pos::new(5, 0);
        let mut board = Board::new("through");
        board.put(src, Cell::source(r#"@"Doc 0""#));
        board.put(probe, Cell::operator(GridOp::Probe));
        board.put(stepper, Cell::stepper(StepperMode::Witnesses));
        board.put(sink, Cell::Sink);
        board.put(valve, Cell::valve(ValveMode::Add));
        board.put(target, Cell::source("craft"));
        let mut app = GridApp::new(board, baseline);
        app.reset_eval_state(&mut engine, true).unwrap();

        assert!(app.cache.get(&sink).unwrap().error.is_none());
        let sink_bead = app.cache.get(&sink).unwrap().top_bead;
        assert!(sink_bead.is_some(), "sink should inspect the probe witness");
        let valve_ev = app.cache.get(&valve).unwrap();
        assert!(
            valve_ev.error.is_none(),
            "pass-through sink must feed valve: {:?}",
            valve_ev.error
        );
        assert_eq!(valve_ev.top_bead, sink_bead);

        let applied = app.apply_valve(&mut engine, valve).unwrap();
        assert!(
            applied.starts_with("craft += $"),
            "unexpected valve statement: {}",
            applied
        );
        let bead = sink_bead.unwrap();
        assert!(engine
            .poles_for("craft")
            .iter()
            .any(|p| p.bead_id == bead && p.polarity == 1));
    }

    #[test]
    fn async_eval_discards_stale_generation_and_completes_latest() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();

        let src = Pos::new(0, 0);
        let mut board = Board::new("async");
        board.put(src, Cell::source(r#"@"Doc 0""#));
        let mut app = GridApp::new(board, baseline);
        app.async_eval = true;
        app.reset_eval_state(&mut engine, true).unwrap();
        assert!(!app.eval_inflight.is_empty());

        // Supersede generation 1 with a new edit.
        app.apply_edit(&mut engine, &[src], |b| {
            b.put(src, Cell::source(r#"@"Doc 1""#));
        })
        .unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !app.eval_inflight.is_empty() && std::time::Instant::now() < deadline {
            app.poll_eval_messages();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(app.eval_inflight.is_empty(), "worker result timed out");
        let ev = app.cache.get(&src).unwrap();
        assert!(ev.error.is_none(), "source eval failed: {:?}", ev.error);
        assert!(
            ev.top_title.contains("Doc 1"),
            "latest edit must win, got title {:?}",
            ev.top_title
        );

        // A stale generation message must be ignored completely.
        let poison: HashMap<Pos, CellEval> = HashMap::new();
        let _ = app.eval_tx.send(EvalMsg::Done {
            generation: app.eval_generation.wrapping_sub(1),
            cache: poison,
            cycle_cells: HashSet::new(),
        });
        app.poll_eval_messages();
        assert!(
            app.cache.contains_key(&src),
            "stale generation must not overwrite current cache"
        );
        assert!(app.eval_inflight.is_empty());
    }

    #[test]
    fn async_eval_unions_pending_cells_across_superseded_generations() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();

        let src_a = Pos::new(0, 0);
        let sink_a = Pos::new(1, 0);
        let src_b = Pos::new(0, 3);
        let sink_b = Pos::new(1, 3);
        let mut board = Board::new("async-disjoint");
        board.put(src_a, Cell::source(r#"@"Doc 0""#));
        board.put(sink_a, Cell::Sink);
        board.put(src_b, Cell::source(r#"@"Doc 0""#));
        board.put(sink_b, Cell::Sink);
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.reset_eval_state(&mut engine, true).unwrap();
        assert!(app.cache.contains_key(&src_a));
        assert!(app.cache.contains_key(&src_b));

        app.async_eval = true;
        app.undo_stack.clear();
        // gen 1: edit only circuit A.
        app.apply_edit(&mut engine, &[src_a], |b| {
            b.put(src_a, Cell::source(r#"@"Doc 1""#));
        })
        .unwrap();
        assert!(app.eval_inflight.contains(&src_a));
        assert!(app.eval_inflight.contains(&sink_a));
        assert!(!app.eval_inflight.contains(&src_b));
        let gen1 = app.eval_generation;

        // gen 2: edit only disjoint circuit B before gen 1 completes.
        app.apply_edit(&mut engine, &[src_b], |b| {
            b.put(src_b, Cell::source(r#"@"Doc 1""#));
        })
        .unwrap();
        assert!(app.eval_generation > gen1);
        // Both circuits stay in the pending spinner set for the latest gen.
        assert!(app.eval_inflight.contains(&src_a));
        assert!(app.eval_inflight.contains(&sink_a));
        assert!(app.eval_inflight.contains(&src_b));
        assert!(app.eval_inflight.contains(&sink_b));
        assert!(app.cache.get(&src_a).is_none());
        assert!(app.cache.get(&src_b).is_none());

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !app.eval_inflight.is_empty() && std::time::Instant::now() < deadline {
            app.poll_eval_messages();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(app.eval_inflight.is_empty(), "latest worker timed out");
        for (pos, expected) in [
            (src_a, "Doc 1"),
            (sink_a, "Doc 1"),
            (src_b, "Doc 1"),
            (sink_b, "Doc 1"),
        ] {
            let ev = app
                .cache
                .get(&pos)
                .unwrap_or_else(|| panic!("missing cache entry for {:?}", pos));
            assert!(ev.error.is_none(), "eval error at {:?}: {:?}", pos, ev.error);
            assert!(
                ev.top_title.contains(expected),
                "expected {:?} at {:?}, got {:?}",
                expected,
                pos,
                ev.top_title
            );
        }
    }

    #[test]
    fn board_serializes_crawler_and_valve_without_runtime() {
        let tmp = tempfile::tempdir().unwrap();
        let mut board = Board::new("cells");
        board.put(Pos::new(0, 0), Cell::crawler());
        board.put(
            Pos::new(1, 0),
            Cell::Valve {
                mode: ValveMode::Sub,
                target: Some("craft".to_string()),
            },
        );
        board.crawler_runtime.insert(
            Pos::new(0, 0),
            CrawlerPreview {
                status: CrawlerFetchStatus::Fetching,
                ..CrawlerPreview::default()
            },
        );
        let path = save_board(tmp.path(), &board).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(!text.contains("crawler_runtime"));
        assert!(!text.contains("Fetching"));
        let loaded = load_board(tmp.path(), "cells").unwrap();
        assert_eq!(loaded.cells, board.cells);
        assert!(loaded.crawler_runtime.is_empty());
        assert!(matches!(
            loaded.get(Pos::new(1, 0)),
            Some(Cell::Valve {
                mode: ValveMode::Sub,
                target: Some(t),
            }) if t == "craft"
        ));
    }

    #[test]
    fn enter_semantics_are_cell_specific_and_crawler_opens_settings() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();

        let source = Pos::new(0, 0);
        let sink = Pos::new(1, 0);
        let operator = Pos::new(2, 0);
        let stepper = Pos::new(3, 0);
        let valve = Pos::new(4, 0);
        let wire = Pos::new(5, 0);
        let crawler = Pos::new(6, 0);
        let mut board = Board::new("enter");
        board.put(source, Cell::source("$0"));
        board.put(sink, Cell::Sink);
        board.put(operator, Cell::operator(GridOp::Add));
        board.put(stepper, Cell::stepper(StepperMode::Witnesses));
        board.put(valve, Cell::valve(ValveMode::Add));
        board.put(wire, Cell::Wire);
        board.put(crawler, Cell::crawler());

        let mut app = GridApp::new(board, baseline);
        app.reset_eval_state(&mut engine, true).unwrap();
        let mut ui = GridUi::default();
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);

        app.cursor = source;
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(app.view, ViewMode::Read, "Source Enter must open reader");
        app.exit_read();

        app.cursor = sink;
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(app.view, ViewMode::Read, "Sink Enter must open reader");
        app.exit_read();

        for pos in [operator, stepper, valve, wire] {
            app.cursor = pos;
            app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
                .unwrap();
            assert_eq!(
                app.view,
                ViewMode::Grid,
                "Enter on {:?} must not open reader",
                app.board.get(pos)
            );
        }

        app.cursor = crawler;
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(app.view, ViewMode::Grid, "Enter on C must never open reader");
        assert_eq!(ui.mode, GridMode::CrawlerConfig);
        assert!(ui.crawler_settings.is_some());
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Right))
            .unwrap();
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Esc))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);
        assert!(matches!(
            app.board.get(crawler),
            Some(Cell::Crawler { depth: 2, .. })
        ));
    }

    #[test]
    fn crawler_config_round_trips_and_legacy_boards_default_new_fields() {
        let tmp = tempfile::tempdir().unwrap();
        let mut board = Board::new("cfg");
        let configured = Cell::Crawler {
            max_pages: 12,
            depth: 3,
            jev_gate: true,
            min_score: 0.42,
            rubric: "essays".to_string(),
            focus: "craft".to_string(),
        };
        board.put(Pos::new(0, 0), configured.clone());
        let _path = save_board(tmp.path(), &board).unwrap();
        let loaded = load_board(tmp.path(), "cfg").unwrap();
        assert_eq!(loaded.get(Pos::new(0, 0)), Some(&configured));

        let legacy_dir = tmp.path().join("boards");
        fs::create_dir_all(&legacy_dir).unwrap();
        fs::write(
            legacy_dir.join("legacy.json"),
            r#"{
  "version": 1,
  "name": "legacy",
  "cells": [
    { "x": 0, "y": 0, "cell": { "Crawler": { "max_pages": 7, "depth": 2 } } }
  ]
}"#,
        )
        .unwrap();
        let legacy = load_board(tmp.path(), "legacy").unwrap();
        assert!(matches!(
            legacy.get(Pos::new(0, 0)),
            Some(Cell::Crawler {
                max_pages: 7,
                depth: 2,
                jev_gate: false,
                rubric,
                focus,
                ..
            }) if rubric.is_empty() && focus.is_empty()
        ));
    }

    struct MockExplainClient {
        calls: Arc<Mutex<Vec<(String, String)>>>,
    }

    impl ExplainClient for MockExplainClient {
        fn model(&self) -> String {
            "mock-explain".to_string()
        }

        fn explain(&self, system: &str, user: &str) -> crate::Result<String> {
            let mut calls = self.calls.lock().unwrap();
            calls.push((system.to_string(), user.to_string()));
            let n = calls.len();
            Ok(format!("{} explanation call {}.", "word ".repeat(400), n))
        }
    }

    fn explanation_read_buffer() -> ReadBuffer {
        let mut lines = Vec::new();
        for idx in 0..12 {
            let text = format!("original line {}", idx);
            lines.push(ReadLine {
                char_start: Some(idx * 20),
                text,
                bead_id: if idx < 6 { Some(0) } else { Some(1) },
            });
        }
        ReadBuffer {
            doc_key: "doc".to_string(),
            title: "Doc".to_string(),
            year: Some(2001),
            lines,
            bead_order: vec![0, 1],
            bead_starts: BTreeMap::from([(0, 0), (1, 6)]),
            bead_texts: BTreeMap::from([
                (0, "First bead source text for explanation.".to_string()),
                (1, "Second bead source text for explanation.".to_string()),
            ]),
            target_bead: 0,
            cursor_line: 3,
            scroll_line: 3,
            staged: false,
            legend_count: 0,
        }
    }

    #[test]
    fn explain_prompt_rules_and_wrapping() {
        let prompt = explain::system_prompt(None);
        assert!(prompt.contains("15-25%"));
        assert!(prompt.contains("4-5x reduction"));
        assert!(prompt.contains("sentence-by-sentence paraphrase"));
        assert!(prompt.contains("NEVER use bullet points"));
        assert!(prompt.contains("NEVER use meta-framing"));
        assert!(prompt.contains("NEVER invent external connections"));
        assert!(prompt.contains("same language as the source text"));
        let ru = explain::system_prompt(Some("ru"));
        assert!(ru.contains("`ru`"));
        let wrapped = wrap_explanation_text(&"plain prose words ".repeat(80), 78);
        assert!(!wrapped.is_empty());
        assert!(wrapped.iter().all(|line| line.chars().count() <= 78));
    }

    #[test]
    fn explain_toggle_cache_refresh_and_meta_isolation() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let meta_path = dir.join("meta.sqlite");
        let meta_before = fs::read(&meta_path).unwrap();
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let mut app = GridApp::new(Board::new("explain"), baseline);
        let calls = Arc::new(Mutex::new(Vec::new()));
        app.explain_client = Some(Arc::new(MockExplainClient {
            calls: calls.clone(),
        }));
        app.async_explain = false;
        app.view_h = 8;
        app.enter_read_buffer(explanation_read_buffer());
        let mut ui = GridUi::default();
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        let original_scroll = app.read.as_ref().unwrap().scroll_line;
        assert_eq!(original_scroll, 3);
        assert!(!app.read_show_explained);

        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('s')))
            .unwrap();
        assert!(app.read_show_explained);
        assert!(app.read_explanation.is_some());
        assert_eq!(calls.lock().unwrap().len(), 1);
        let (system, user) = calls.lock().unwrap()[0].clone();
        assert!(system.contains("15-25%"));
        assert!(system.contains("NEVER use bullet points"));
        assert!(system.contains("NEVER use meta-framing"));
        assert!(system.contains("NEVER invent external connections"));
        // s always explains the whole open document.
        assert!(user.contains("First bead source text"));
        assert!(user.contains("Second bead source text"));
        assert_eq!(app.read.as_ref().unwrap().scroll_line, original_scroll);

        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('j')))
            .unwrap();
        assert!(app.read_explanation.as_ref().unwrap().scroll_line > 0);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, original_scroll);

        // Toggle back to Original: scroll position is preserved.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('s')))
            .unwrap();
        assert!(!app.read_show_explained);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, original_scroll);
        assert_eq!(calls.lock().unwrap().len(), 1);

        // Toggle again: cache hit must not call the model.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('s')))
            .unwrap();
        assert!(app.read_show_explained);
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert!(app.explain_pending.is_none());

        // r bypasses cache and regenerates.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('r')))
            .unwrap();
        assert_eq!(calls.lock().unwrap().len(), 2);
        assert!(app
            .read_explanation
            .as_ref()
            .unwrap()
            .raw_text
            .contains("call 2"));

        assert_eq!(fs::read(&meta_path).unwrap(), meta_before);
        assert!(explain::cache_path(&dir).exists());
        assert!(explain::cache_path(&dir).metadata().unwrap().len() > 0);
    }

    fn flow_axis(i: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; 8];
        v[i] = 1.0;
        v
    }

    fn flow_mix(parts: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![0.0f32; 8];
        for (i, w) in parts {
            v[*i] += *w;
        }
        algebra::normalize(&v)
    }

    fn flow_push_doc(
        items: &mut Vec<NewBead>,
        doc_key: &str,
        title: &str,
        section: &str,
        text: &str,
        vector: Vec<f32>,
    ) {
        items.push(NewBead {
            doc_key: doc_key.to_string(),
            title: title.to_string(),
            section: section.to_string(),
            year: Some(2000),
            source_url: format!("test://{}", doc_key),
            snippet: text.chars().take(80).collect(),
            full_text: text.to_string(),
            model: "test".to_string(),
            vector,
        });
    }

    fn flow_push_pair(
        items: &mut Vec<NewBead>,
        doc_key: &str,
        title: &str,
        vector: Vec<f32>,
        text: &str,
    ) {
        let neg: Vec<f32> = vector.iter().map(|x| -*x).collect();
        flow_push_doc(items, doc_key, title, "Lead", text, vector);
        flow_push_doc(
            items,
            &format!("neg_{}", doc_key),
            &format!("Neg {}", title),
            "Lead",
            "negative calibration pair",
            neg,
        );
    }

    fn build_flow_fixture() -> (tempfile::TempDir, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("flowcart");
        let mut items = Vec::new();
        let book0_text = format!(
            "{} Concept Alpha appears beside Canon. Beta Ray is nearby. AI 12345 The Concept Alphabet is not a match.",
            "filler ".repeat(120)
        );
        flow_push_doc(
            &mut items,
            "book",
            "Book",
            "Lead",
            &book0_text,
            flow_axis(0),
        );
        flow_push_doc(
            &mut items,
            "book",
            "Book",
            "Section 2",
            &format!(
                "Beta Ray and Gamma share this double-rhyme bead. {}",
                "additional prose to wrap this bead across multiple lines ".repeat(3)
            ),
            flow_mix(&[(1, 1.0), (2, 1.0)]),
        );
        flow_push_doc(
            &mut items,
            "book",
            "Book",
            "Section 3",
            "Quiet delta block with AI and 12345 and The.",
            flow_axis(7),
        );
        for vector in [
            flow_axis(0),
            flow_mix(&[(1, 1.0), (2, 1.0)]),
            flow_axis(7),
        ] {
            let neg: Vec<f32> = vector.iter().map(|x| -*x).collect();
            flow_push_doc(
                &mut items,
                "neg_book",
                "Neg Book",
                "Lead",
                "negative calibration pair",
                neg,
            );
        }
        flow_push_pair(
            &mut items,
            "pole_alpha",
            "Pole Alpha",
            flow_axis(0),
            "Pole Alpha document.",
        );
        flow_push_pair(
            &mut items,
            "pole_beta",
            "Pole Beta",
            flow_axis(1),
            "Pole Beta document.",
        );
        flow_push_pair(
            &mut items,
            "pole_gamma",
            "Pole Gamma",
            flow_axis(2),
            "Pole Gamma document.",
        );
        flow_push_pair(
            &mut items,
            "pole_delta",
            "Pole Delta",
            flow_axis(3),
            "Pole Delta document.",
        );
        flow_push_pair(
            &mut items,
            "concept_alpha",
            "Concept Alpha",
            flow_axis(0),
            "Concept Alpha document.",
        );
        flow_push_pair(
            &mut items,
            "beta_ray",
            "Beta Ray",
            flow_axis(1),
            "Beta Ray document.",
        );
        flow_push_pair(
            &mut items,
            "gamma_doc",
            "Gamma",
            flow_axis(2),
            "Gamma document.",
        );
        flow_push_pair(
            &mut items,
            "canon_music",
            "Canon (music)",
            flow_axis(0),
            "Canon music document.",
        );
        flow_push_pair(
            &mut items,
            "short_ai",
            "AI",
            flow_axis(0),
            "AI document.",
        );
        flow_push_pair(
            &mut items,
            "numeric",
            "12345",
            flow_axis(0),
            "numeric document.",
        );
        flow_push_pair(&mut items, "stop_the", "The", flow_axis(0), "the document.");
        Cartridge::create(&dir, &items, &[]).unwrap();
        (tmp, dir)
    }

    fn open_flow_fixture() -> (tempfile::TempDir, PathBuf, Engine, GridApp) {
        let (tmp, dir) = build_flow_fixture();
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let source = Pos::new(0, 0);
        let mut board = Board::new("flow");
        board.put(
            source,
            Cell::source(
                r#"@"Pole Alpha" + @"Pole Beta" + @"Pole Gamma" + @"Pole Delta""#,
            ),
        );
        let mut app = GridApp::new(board, baseline);
        app.cursor = source;
        app.view_w = 100;
        app.view_h = 20;
        app.async_eval = false;
        app.async_explain = false;
        app.reset_eval_state(&mut engine, true).unwrap();
        let book_ids = engine.data().doc_bead_ids("book");
        let buffer = ReadBuffer::build(&engine, "book", book_ids[0], 100).unwrap();
        app.enter_read_buffer(buffer);
        app.setup_read_flow(&mut engine);
        (tmp, dir, engine, app)
    }

    #[test]
    fn flow_selects_three_independent_poles_and_classifies_margin_bars() {
        let (_tmp, _dir, engine, app) = open_flow_fixture();
        let book_ids = engine.data().doc_bead_ids("book");
        let flow = app.read_flow.as_ref().expect("flow should be active");
        assert_eq!(flow.poles.len(), 4);
        let labels: BTreeSet<&str> = flow.poles.iter().map(|p| p.label.as_str()).collect();
        for expected in ["Pole Alpha", "Pole Beta", "Pole Gamma", "Pole Delta"] {
            assert!(labels.contains(expected), "missing pole {expected}: {labels:?}");
        }
        let alpha_idx = flow
            .poles
            .iter()
            .position(|p| p.label == "Pole Alpha")
            .unwrap();
        let beta_idx = flow
            .poles
            .iter()
            .position(|p| p.label == "Pole Beta")
            .unwrap();
        let gamma_idx = flow
            .poles
            .iter()
            .position(|p| p.label == "Pole Gamma")
            .unwrap();
        assert_eq!(
            flow.margin_bars.get(&book_ids[0]).map(Vec::as_slice),
            Some(&[alpha_idx][..])
        );
        let double = flow.margin_bars.get(&book_ids[1]).expect("double rhyme");
        assert_eq!(double.len(), 2);
        assert!(double.contains(&beta_idx));
        assert!(double.contains(&gamma_idx));
        assert!(
            !flow.margin_bars.contains_key(&book_ids[2]),
            "orthogonal bead should have blank delta margin"
        );

        let mention_docs: BTreeSet<&str> = flow
            .mentions
            .iter()
            .map(|m| m.doc_key.as_str())
            .collect();
        for expected in ["concept_alpha", "canon_music", "beta_ray", "gamma_doc"] {
            assert!(
                mention_docs.contains(expected),
                "missing mention doc {expected}: {mention_docs:?}"
            );
        }
        for filtered in ["short_ai", "numeric", "stop_the", "book"] {
            assert!(
                !mention_docs.contains(filtered),
                "noise title leaked into mentions: {filtered}"
            );
        }
        assert_eq!(
            flow.mentions
                .iter()
                .filter(|m| m.doc_key == "concept_alpha")
                .count(),
            1,
            "word-boundary check should reject Concept Alphabet"
        );
        assert!(app.read_flow_visible());
        assert_eq!(read_pole_color(0), Color::LightRed);
        assert_eq!(read_pole_color(1), Color::LightBlue);
        assert_eq!(read_pole_color(2), Color::Green);
        assert_eq!(read_pole_color(3), Color::Yellow);
    }

    #[test]
    fn flow_gutter_layout_centers_labels_left_of_bars_without_extra_header_lines() {
        let area = Rect::new(0, 0, 120, 20);
        let layout = read_column_layout(area, true, 2);
        assert_eq!(layout.gutter_w, READ_GUTTER_WIDTH);
        assert_eq!(layout.gutter_w, 18);
        assert_eq!(layout.bar_w, 2);
        assert_eq!(layout.text_w, 78);
        assert_eq!(layout.bar_x, layout.gutter_x + 18);
        assert_eq!(layout.text_x, layout.bar_x + 2 + 2);
        let block_w = layout.text_x + layout.text_w - layout.gutter_x;
        assert_eq!(block_w, 100);
        assert_eq!(layout.gutter_x, area.x + (area.width - block_w) / 2);

        let (x, len, text) = gutter_label_placement(layout, "Hermeticism").unwrap();
        assert_eq!(text, "Hermeticism");
        assert!(x + len < layout.bar_x);
        assert_eq!(x + len + 1, layout.bar_x);
        let (_, len, truncated) =
            gutter_label_placement(layout, "A very very very long pole title").unwrap();
        assert_eq!(len, 17);
        assert!(truncated.ends_with('…'));
        assert_eq!(truncated.chars().count(), 17);

        let narrow = read_column_layout(Rect::new(0, 0, 80, 20), true, 2);
        assert_eq!(narrow.gutter_w, 0);
        assert_eq!(narrow.bar_w, 0);
        assert!(gutter_label_placement(narrow, "Hermeticism").is_none());

        let (_tmp, _dir, engine, mut app) = open_flow_fixture();
        app.view_w = 120;
        app.view_h = 20;
        app.reflow_read_if_needed(&engine);
        let book_ids = engine.data().doc_bead_ids("book");
        let double_bead = book_ids[1];
        let start = *app
            .read
            .as_ref()
            .unwrap()
            .bead_starts
            .get(&double_bead)
            .unwrap();
        app.read.as_mut().unwrap().scroll_line = start;
        app.read.as_mut().unwrap().cursor_line = start;
        let flow = app.read_flow.as_ref().unwrap();
        let bars = flow.margin_bars.get(&double_bead).unwrap().clone();
        assert_eq!(bars.len(), 2);
        let labels: Vec<String> = bars
            .iter()
            .map(|idx| flow.poles[*idx].label.clone())
            .collect();

        use ratatui::backend::TestBackend;
        let mut terminal = Terminal::new(TestBackend::new(120, 20)).unwrap();
        terminal
            .draw(|frame| draw_read(frame, &app, &engine))
            .unwrap();
        let buffer = terminal.backend().buffer().clone();
        let row_text = |y: u16| -> String {
            (0..120)
                .filter_map(|x| buffer.cell((x, y)).map(|c| c.symbol().to_string()))
                .collect()
        };
        // Row 0 title, rows 1..=legend pinned, then body starts below.
        let legend_plain = flow_legend_plain_lines(flow, layout.text_w as usize);
        let body_y = 1u16 + legend_plain.len() as u16;
        let gutter_end = layout.text_x;
        let cells_text = |y: u16, x0: u16, x1: u16| -> String {
            (x0..x1)
                .filter_map(|x| buffer.cell((x, y)).map(|c| c.symbol().to_string()))
                .collect()
        };
        let first_gutter = cells_text(body_y, layout.gutter_x, gutter_end);
        let second_gutter = cells_text(body_y + 1, layout.gutter_x, gutter_end);
        assert!(
            first_gutter.contains(labels[0].as_str()),
            "line 0 gutter missing first pole label: {first_gutter:?}"
        );
        assert!(
            second_gutter.contains(labels[1].as_str()),
            "line 1 gutter missing second pole label: {second_gutter:?}"
        );
        assert_eq!(
            buffer.cell((layout.bar_x, body_y)).unwrap().symbol(),
            "│"
        );
        assert_eq!(
            buffer.cell((layout.bar_x + 1, body_y)).unwrap().symbol(),
            "│"
        );
        // Cursor slot sits immediately right of the bars, before the space
        // that separates it from the text column.
        assert_eq!(
            buffer
                .cell((layout.bar_x + layout.bar_w, body_y))
                .unwrap()
                .symbol(),
            "["
        );
        let text_start: String = row_text(body_y)
            .chars()
            .skip(layout.text_x as usize)
            .take(8)
            .collect();
        assert!(
            text_start.starts_with("Beta Ray"),
            "bead text must start immediately on line 0 without an extra header row: {text_start:?}"
        );
    }

    #[test]
    fn flow_legend_above_first_bead_and_hidden_on_h_off_or_explain() {
        let (_tmp, _dir, mut engine, mut app) = open_flow_fixture();
        app.view_w = 120;
        app.view_h = 24;
        app.reflow_read_if_needed(&engine);
        app.read.as_mut().unwrap().scroll_line = 0;
        assert_eq!(
            app.read.as_ref().unwrap().legend_count,
            0,
            "pinned legend must not live inside scrollable buffer lines"
        );
        assert!(
            !app.read
                .as_ref()
                .unwrap()
                .lines
                .iter()
                .any(|l| l.text.contains('●')),
            "scrollable lines must not contain the legend"
        );
        let flow = app.read_flow.as_ref().unwrap();
        let narrow_lines = flow_legend_plain_lines(flow, 20);
        assert!(
            narrow_lines.len() > 3,
            "legend should wrap onto multiple lines on narrow measure"
        );

        use ratatui::backend::TestBackend;
        let mut terminal = Terminal::new(TestBackend::new(120, 24)).unwrap();
        let draw_and_row = |app: &GridApp,
                            engine: &Engine,
                            y: u16,
                            terminal: &mut Terminal<TestBackend>|
         -> String {
            terminal
                .draw(|frame| draw_read(frame, app, engine))
                .unwrap();
            let buffer = terminal.backend().buffer().clone();
            (0..120)
                .filter_map(|x| buffer.cell((x, y)).map(|c| c.symbol().to_string()))
                .collect()
        };
        let legend_row = draw_and_row(&app, &engine, 1, &mut terminal);
        assert!(
            legend_row.contains("1● Pole Alpha")
                && legend_row.contains("4●")
                && legend_row.contains("● Pole Alpha")
                && legend_row.contains("● Pole Beta")
                && legend_row.contains("● Pole Gamma")
                && legend_row.contains("● Pole Delta"),
            "legend row missing pole labels: {legend_row:?}"
        );
        let blank_row = draw_and_row(&app, &engine, 2, &mut terminal);
        assert!(
            blank_row.trim().is_empty(),
            "blank line expected between legend and bead 1: {blank_row:?}"
        );
        let first_bead_row = draw_and_row(&app, &engine, 3, &mut terminal);
        assert!(
            !first_bead_row.contains('●') && first_bead_row.contains("filler"),
            "bead 1 should start right below legend: {first_bead_row:?}"
        );

        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        app.handle_read_key(&mut engine, key(KeyCode::Char('h')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().legend_count, 0);
        app.read.as_mut().unwrap().scroll_line = 0;
        let no_highlight_row = draw_and_row(&app, &engine, 1, &mut terminal);
        assert!(
            !no_highlight_row.contains('●'),
            "legend must hide when h is off: {no_highlight_row:?}"
        );

        app.handle_read_key(&mut engine, key(KeyCode::Char('h')))
            .unwrap();
        let reappeared_legend = draw_and_row(&app, &engine, 1, &mut terminal);
        assert!(
            reappeared_legend.contains("● Pole Alpha"),
            "legend must reappear when h is turned back on: {reappeared_legend:?}"
        );
        let calls = Arc::new(Mutex::new(Vec::new()));
        app.explain_client = Some(Arc::new(MockExplainClient {
            calls: calls.clone(),
        }));
        app.handle_read_key(&mut engine, key(KeyCode::Char('s')))
            .unwrap();
        assert!(app.read_show_explained);
        let explained_row = draw_and_row(&app, &engine, 1, &mut terminal);
        assert!(
            !explained_row.contains('●'),
            "legend must hide in Explained view: {explained_row:?}"
        );
        app.handle_read_key(&mut engine, key(KeyCode::Char('s')))
            .unwrap();
        app.read.as_mut().unwrap().scroll_line = 0;
        let restored_row = draw_and_row(&app, &engine, 1, &mut terminal);
        assert!(
            restored_row.contains("● Pole Alpha"),
            "legend must return when leaving Explained view: {restored_row:?}"
        );

        // Pinning: after scrolling deep into the document the title and
        // legend stay fixed at the top while body rows move.
        app.read.as_mut().unwrap().scroll_line =
            app.read.as_ref().unwrap().max_scroll(app.read_body_height());
        let scrolled_legend_row = draw_and_row(&app, &engine, 1, &mut terminal);
        assert!(
            scrolled_legend_row.contains("● Pole Alpha")
                && scrolled_legend_row.contains("● Pole Delta"),
            "legend must remain pinned after scrolling: {scrolled_legend_row:?}"
        );
        let scrolled_body_row = draw_and_row(&app, &engine, 3, &mut terminal);
        assert!(
            !scrolled_body_row.contains('●'),
            "body at row 3 must contain document text, not the legend: {scrolled_body_row:?}"
        );
    }

    #[test]
    fn anonymous_flow_pole_resolves_to_nearest_contextual_document() {
        let (_tmp, _dir, engine, app) = open_flow_fixture();
        let read = app.read.as_ref().unwrap().clone();
        let data = engine.data();
        let groups = vec![frontier::PoleGroup {
            label: "text #1".to_string(),
            doc_key: None,
            vector: flow_axis(1),
            member_beads: Vec::new(),
        }];
        let selected = select_flow_poles(data, &groups, &read);
        assert_eq!(selected.len(), 1);
        let pole = &selected[0];
        assert!(
            pole.label.starts_with('~'),
            "anonymous pole must resolve to ~Title, got {}",
            pole.label
        );
        assert!(!pole.label.starts_with("text #"));
        let resolved_key = pole.doc_key.clone().expect("resolved doc_key");
        assert_ne!(resolved_key, read.doc_key);
        assert!(data.centroids.contains_key(&resolved_key));
        let expected_title = {
            let lead = *data.centroids[&resolved_key].bead_ids.first().unwrap();
            clean_title_ws(&data.beads[lead].title)
        };
        assert_eq!(pole.label, format!("~{}", expected_title));

        // Known poles keep their exact title (no ~ prefix).
        let known = vec![frontier::PoleGroup {
            label: "Pole Alpha".to_string(),
            doc_key: Some("pole_alpha".to_string()),
            vector: flow_axis(0),
            member_beads: Vec::new(),
        }];
        let known_selected = select_flow_poles(data, &known, &read);
        assert_eq!(known_selected.len(), 1);
        assert_eq!(known_selected[0].label, "Pole Alpha");
        assert_eq!(known_selected[0].doc_key.as_deref(), Some("pole_alpha"));

        // Even when P equals the current document centroid, D itself is
        // excluded from nearest-document resolution.
        let d_vec = algebra::center_and_normalize(
            &data.centroids[&read.doc_key].vector,
            &data.corpus_mean,
        );
        let self_pole = vec![frontier::PoleGroup {
            label: "text #2".to_string(),
            doc_key: None,
            vector: d_vec,
            member_beads: Vec::new(),
        }];
        let self_selected = select_flow_poles(data, &self_pole, &read);
        assert_eq!(self_selected.len(), 1);
        assert_ne!(
            self_selected[0].doc_key.as_deref(),
            Some(read.doc_key.as_str())
        );
        assert!(self_selected[0].label.starts_with('~'));
    }

    #[test]
    fn flow_legend_digits_jump_and_backspace_restore() {
        let (_tmp, _dir, mut engine, mut app) = open_flow_fixture();
        app.view_h = 12;
        let previous_doc = app.read.as_ref().unwrap().doc_key.clone();
        let previous_focus = app.read_mention_focus;
        app.read.as_mut().unwrap().scroll_line = 2;
        app.read.as_mut().unwrap().cursor_line = 2;
        let previous_scroll = app.read.as_ref().unwrap().scroll_line;
        let previous_cursor = app.read.as_ref().unwrap().cursor_line;
        let pole_doc = app
            .read_flow
            .as_ref()
            .unwrap()
            .poles
            .first()
            .and_then(|p| p.doc_key.clone())
            .expect("first legend pole must resolve to a document");
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        app.handle_read_key(&mut engine, key(KeyCode::Char('1')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().doc_key, pole_doc);
        assert_eq!(app.read_jumps.len(), 1);
        app.handle_read_key(&mut engine, key(KeyCode::Char('h')))
            .unwrap();
        let saved_doc = app.read.as_ref().unwrap().doc_key.clone();
        app.handle_read_key(&mut engine, key(KeyCode::Char('2')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().doc_key, saved_doc);
        assert_eq!(app.read_jumps.len(), 1);
        app.handle_read_key(&mut engine, key(KeyCode::Char('h')))
            .unwrap();
        app.handle_read_key(&mut engine, key(KeyCode::Backspace))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().doc_key, previous_doc);
        assert_eq!(
            app.read.as_ref().unwrap().scroll_line,
            previous_scroll
        );
        assert_eq!(app.read.as_ref().unwrap().cursor_line, previous_cursor);
        assert_eq!(app.read_mention_focus, previous_focus);
        assert!(app.read_jumps.is_empty());
    }

    #[test]
    fn read_cursor_moves_with_edge_scroll_jumps_beads_and_renders_bracket() {
        let (_tmp, _dir, mut engine, mut app) = open_flow_fixture();
        app.view_w = 120;
        app.view_h = 8;
        app.reflow_read_if_needed(&engine);
        let body_h = app.read_body_height();
        assert!(body_h >= 2, "viewport must leave room for text: {body_h}");
        {
            let read = app.read.as_mut().unwrap();
            read.cursor_line = 0;
            read.scroll_line = 0;
        }
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);

        // j/k move a line cursor without touching the viewport until edge.
        app.handle_read_key(&mut engine, key(KeyCode::Char('j')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().cursor_line, 1);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, 0);
        app.handle_read_key(&mut engine, key(KeyCode::Char('k')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().cursor_line, 0);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, 0);

        for _ in 0..body_h {
            app.handle_read_key(&mut engine, key(KeyCode::Char('j')))
                .unwrap();
        }
        assert_eq!(app.read.as_ref().unwrap().cursor_line, body_h);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, 1);
        app.handle_read_key(&mut engine, key(KeyCode::Char('k')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().cursor_line, body_h - 1);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, 1);
        app.handle_read_key(&mut engine, key(KeyCode::Char('k')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().cursor_line, body_h - 2);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, 1);
        for _ in 0..body_h.saturating_sub(2) {
            app.handle_read_key(&mut engine, key(KeyCode::Char('k')))
                .unwrap();
        }
        assert_eq!(app.read.as_ref().unwrap().cursor_line, 0);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, 0);

        // ] / [ jump cursor to the first line of next/previous bead and
        // read_active_bead follows cursor_line.
        let ids = engine.data().doc_bead_ids("book");
        let second_start = *app.read.as_ref().unwrap().bead_starts.get(&ids[1]).unwrap();
        app.handle_read_key(&mut engine, key(KeyCode::Char(']')))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().cursor_line, second_start);
        assert_eq!(app.read_active_bead(), Some(ids[1]));
        app.handle_read_key(&mut engine, key(KeyCode::Char(' ')))
            .unwrap();
        assert!(app.read_marked_beads.contains(&ids[1]));
        assert!(!app.read_marked_beads.contains(&ids[0]));
        app.handle_read_key(&mut engine, key(KeyCode::Char('[')))
            .unwrap();
        let first_start = *app.read.as_ref().unwrap().bead_starts.get(&ids[0]).unwrap();
        assert_eq!(app.read.as_ref().unwrap().cursor_line, first_start);
        assert_eq!(app.read_active_bead(), Some(ids[0]));

        // Full mode: '[' and '◆' share the same 1-char slot right of the
        // bars. When the cursor sits on the marked bead's first line, '[' wins.
        {
            let read = app.read.as_mut().unwrap();
            read.cursor_line = second_start;
            read.scroll_line = second_start.saturating_sub(1);
        }
        use ratatui::backend::TestBackend;
        let mut terminal = Terminal::new(TestBackend::new(120, 20)).unwrap();
        terminal
            .draw(|frame| draw_read(frame, &app, &engine))
            .unwrap();
        let buffer = terminal.backend().buffer().clone();
        let area = Rect::new(0, 0, 120, 20);
        let layout = read_column_layout(area, true, app.flow_bar_width());
        let legend_h = app.pinned_legend_height() as u16;
        let body_y = 1 + legend_h;
        let cursor_x = layout.bar_x + layout.bar_w;
        let cursor_row = second_start
            .saturating_sub(app.read.as_ref().unwrap().scroll_line) as u16
            + body_y;
        assert_eq!(
            buffer.cell((cursor_x, cursor_row)).unwrap().symbol(),
            "["
        );
        let other_row = if cursor_row == body_y { body_y + 1 } else { body_y };
        assert_eq!(
            buffer.cell((cursor_x, other_row)).unwrap().symbol(),
            " "
        );
        let diamond_count = |buf: &ratatui::buffer::Buffer| -> usize {
            let mut count = 0;
            for y in 0..20 {
                for x in 0..120 {
                    if buf.cell((x, y)).map(|c| c.symbol()) == Some("◆") {
                        count += 1;
                    }
                }
            }
            count
        };
        assert_eq!(
            diamond_count(&buffer),
            0,
            "cursor '[' must take precedence over '◆' on the marked bead first line"
        );

        // Moving the cursor one line down reveals '◆' in the exact same slot
        // while '[' moves down to the new cursor line.
        {
            let read = app.read.as_mut().unwrap();
            read.cursor_line = second_start + 1;
        }
        terminal
            .draw(|frame| draw_read(frame, &app, &engine))
            .unwrap();
        let buffer = terminal.backend().buffer().clone();
        assert_eq!(
            buffer.cell((cursor_x, cursor_row)).unwrap().symbol(),
            "◆"
        );
        assert_eq!(
            buffer.cell((cursor_x, cursor_row + 1)).unwrap().symbol(),
            "["
        );
        assert_eq!(diamond_count(&buffer), 1);

        // Compact width: no gutter/bars, cursor replaces old gray bar at
        // col_x - 2, still on cursor_line only.
        app.view_w = 80;
        app.view_h = 12;
        app.reflow_read_if_needed(&engine);
        {
            let read = app.read.as_mut().unwrap();
            read.cursor_line = 0;
            read.scroll_line = 0;
        }
        let mut compact = Terminal::new(TestBackend::new(80, 12)).unwrap();
        compact
            .draw(|frame| draw_read(frame, &app, &engine))
            .unwrap();
        let cbuf = compact.backend().buffer().clone();
        let compact_layout = read_column_layout(Rect::new(0, 0, 80, 12), false, 0);
        let compact_cursor_x = compact_layout.text_x.saturating_sub(2);
        assert_eq!(
            cbuf.cell((compact_cursor_x, 1)).unwrap().symbol(),
            "["
        );
        assert_eq!(
            cbuf.cell((compact_cursor_x, 2)).unwrap().symbol(),
            " "
        );
    }

    #[test]
    fn read_space_marks_and_y_yanks_composite_source_for_grid_paste() {
        let (_tmp, _dir, mut engine, mut app) = open_flow_fixture();
        app.view_h = 6;
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        let ids = engine.data().doc_bead_ids("book");
        assert_eq!(app.read_active_bead(), Some(ids[0]));
        app.handle_read_key(&mut engine, key(KeyCode::Char(' ')))
            .unwrap();
        assert!(app.read_marked_beads.contains(&ids[0]));
        app.handle_read_key(&mut engine, key(KeyCode::Char(']')))
            .unwrap();
        assert_eq!(app.read_active_bead(), Some(ids[1]));
        app.handle_read_key(&mut engine, key(KeyCode::Char(' ')))
            .unwrap();
        assert_eq!(app.read_marked_beads.len(), 2);
        assert!(app.read_marked_beads.contains(&ids[1]));
        // Move cursor one line below the marked bead start so the shared
        // slot shows ◆ instead of being overridden by [.
        app.read.as_mut().unwrap().cursor_line += 1;

        use ratatui::backend::TestBackend;
        let mut terminal = Terminal::new(TestBackend::new(120, 24)).unwrap();
        terminal
            .draw(|frame| draw_read(frame, &app, &engine))
            .unwrap();
        let buffer = terminal.backend().buffer().clone();
        let mut screen = String::new();
        for y in 0..24 {
            for x in 0..120 {
                if let Some(cell) = buffer.cell((x, y)) {
                    screen.push_str(cell.symbol());
                }
            }
        }
        assert!(screen.contains('◆'), "marked beads must show a ◆ marker");
        assert!(
            screen.contains("2 marked"),
            "bottom line must show marked count: {screen:?}"
        );

        app.handle_read_key(&mut engine, key(KeyCode::Char('y')))
            .unwrap();
        let expected = format!("${} + ${}", ids[0], ids[1]);
        assert_eq!(app.yank, Some(Cell::Source { expr: expected.clone() }));
        assert!(app
            .read_message
            .as_ref()
            .is_some_and(|m| m.contains("yanked 2 beads")));
        app.handle_read_key(&mut engine, key(KeyCode::Char('q')))
            .unwrap();
        assert_eq!(app.view, ViewMode::Grid);
        assert!(app.read_marked_beads.is_empty());

        app.cursor = Pos::new(1, 0);
        let mut ui = GridUi::default();
        app.handle_key(
            &mut engine,
            &mut ui,
            KeyEvent::new(KeyCode::Char('v'), KeyModifiers::NONE),
        )
        .unwrap();
        assert_eq!(
            app.board.get(Pos::new(1, 0)),
            Some(&Cell::Source { expr: expected })
        );
        app.cursor = Pos::new(1, 0);
        app.reset_eval_state(&mut engine, true).unwrap();
        let ev = app.cache.get(&Pos::new(1, 0)).unwrap();
        assert!(
            ev.error.is_none(),
            "pasted composite Source must evaluate: {:?}",
            ev.error
        );
        assert!(!ev.top_title.is_empty());
    }

    #[test]
    fn read_y_with_no_marks_yanks_single_active_bead() {
        let (_tmp, _dir, mut engine, mut app) = open_flow_fixture();
        let active = app.read_active_bead().unwrap();
        app.handle_read_key(
            &mut engine,
            KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE),
        )
        .unwrap();
        assert_eq!(
            app.yank,
            Some(Cell::Source {
                expr: format!("${}", active)
            })
        );
        assert!(app
            .read_message
            .as_ref()
            .is_some_and(|m| m.contains("yanked 1 bead")));
    }

    #[test]
    fn grid_input_doc_title_completion_ranks_and_cycles_with_tab_and_backtab() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = autocomplete_cartridge(tmp.path());
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        let mut app = GridApp::new(Board::new("autocomplete"), baseline);
        let mut ui = GridUi::default();
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char(':')))
            .unwrap();
        type_grid_input(&mut app, &mut engine, &mut ui, "@\"war");
        assert_eq!(ui.mode, GridMode::Input);
        let completion = ui
            .doc_completion
            .as_ref()
            .expect("unclosed @\"war must suggest document titles");
        assert_eq!(
            completion.matches,
            vec![
                "War in the Age of Intelligent Machines".to_string(),
                "War of the Worlds".to_string(),
                "The Art of War".to_string(),
                "Total War".to_string(),
            ]
        );

        // Suggestion strip is shown quietly above the prompt.
        use ratatui::backend::TestBackend;
        let mut terminal = Terminal::new(TestBackend::new(120, 24)).unwrap();
        terminal
            .draw(|frame| draw_grid(frame, &app, &ui, &engine))
            .unwrap();
        let buffer = terminal.backend().buffer().clone();
        let mut screen = String::new();
        for y in 0..24 {
            for x in 0..120 {
                if let Some(cell) = buffer.cell((x, y)) {
                    screen.push_str(cell.symbol());
                }
            }
        }
        assert!(
            screen.contains("War in the Age"),
            "completion strip missing top suggestion: {screen:?}"
        );

        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "@\"War in the Age of Intelligent Machines\"");
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "@\"War of the Worlds\"");
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "@\"The Art of War\"");
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "@\"Total War\"");
        // Forward wraps.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "@\"War in the Age of Intelligent Machines\"");
        // BackTab steps backward and wraps.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::BackTab))
            .unwrap();
        assert_eq!(ui.input, "@\"Total War\"");
        app.handle_key(
            &mut engine,
            &mut ui,
            KeyEvent::new(KeyCode::Tab, KeyModifiers::SHIFT),
        )
        .unwrap();
        assert_eq!(ui.input, "@\"The Art of War\"");

        // Any normal character resets the cycle and refreshes from the new input.
        type_grid_input(&mut app, &mut engine, &mut ui, " + @\"bor");
        let completion = ui.doc_completion.as_ref().unwrap();
        assert_eq!(
            completion.matches,
            vec![
                "Borges and I".to_string(),
                "Jorge Luis Borges".to_string(),
            ]
        );
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "@\"The Art of War\" + @\"Borges and I\"");
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "@\"The Art of War\" + @\"Jorge Luis Borges\"");
        app.handle_key(&mut engine, &mut ui, key(KeyCode::BackTab))
            .unwrap();
        assert_eq!(ui.input, "@\"The Art of War\" + @\"Borges and I\"");
    }

    #[test]
    fn grid_input_completion_works_inside_expression_and_ignores_plain_quotes() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = autocomplete_cartridge(tmp.path());
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        let mut app = GridApp::new(Board::new("autocomplete"), baseline);
        let mut ui = GridUi::default();
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char(':')))
            .unwrap();
        type_grid_input(&mut app, &mut engine, &mut ui, "me + @\"bor");
        assert!(ui.doc_completion.is_some());
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "me + @\"Borges and I\"");

        ui.input.clear();
        ui.doc_completion = None;
        type_grid_input(&mut app, &mut engine, &mut ui, "\"war");
        assert!(
            ui.doc_completion.is_none(),
            "plain string literal without @ must not trigger document autocomplete"
        );
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Tab))
            .unwrap();
        assert_eq!(ui.input, "\"war");
        app.handle_key(&mut engine, &mut ui, key(KeyCode::BackTab))
            .unwrap();
        assert_eq!(ui.input, "\"war");
    }

    #[test]
    fn read_plus_minus_do_not_accumulate_or_open_prompt() {
        let (_tmp, _dir, mut engine, mut app) = open_flow_fixture();
        let before = engine.export_symbol_state();
        app.handle_read_key(
            &mut engine,
            KeyEvent::new(KeyCode::Char('+'), KeyModifiers::NONE),
        )
        .unwrap();
        assert!(app.read_input.is_none());
        assert_eq!(engine.export_symbol_state(), before);
        app.handle_read_key(
            &mut engine,
            KeyEvent::new(KeyCode::Char('-'), KeyModifiers::NONE),
        )
        .unwrap();
        assert!(app.read_input.is_none());
        assert_eq!(engine.export_symbol_state(), before);
    }

    #[test]
    fn flow_focus_jump_back_h_toggle_and_explain_suppression() {
        let (_tmp, _dir, mut engine, mut app) = open_flow_fixture();
        app.view_h = 6;
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        let focus_before = app.read_mention_focus;
        app.handle_read_key(&mut engine, key(KeyCode::Char('w')))
            .unwrap();
        assert!(app.read_mention_focus.is_some());
        assert_ne!(app.read_mention_focus, focus_before);
        assert!(
            app.read.as_ref().unwrap().scroll_line > 0,
            "w should auto-scroll to the mention in the long document"
        );
        let first = app.read_mention_focus.unwrap();
        app.handle_read_key(&mut engine, key(KeyCode::Char('w')))
            .unwrap();
        assert_ne!(app.read_mention_focus, Some(first));
        app.handle_read_key(&mut engine, key(KeyCode::Char('W')))
            .unwrap();
        assert_eq!(app.read_mention_focus, Some(first));

        let target_idx = app
            .read_flow
            .as_ref()
            .unwrap()
            .mentions
            .iter()
            .position(|m| m.doc_key == "concept_alpha")
            .unwrap();
        let target = app.read_flow.as_ref().unwrap().mentions[target_idx].clone();
        app.read_mention_focus = Some(target_idx);
        app.scroll_to_mention(target_idx);
        let previous_doc = app.read.as_ref().unwrap().doc_key.clone();
        let previous_scroll = app.read.as_ref().unwrap().scroll_line;
        let previous_focus = app.read_mention_focus;
        app.handle_read_key(&mut engine, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().doc_key, target.doc_key);
        assert_eq!(app.read_jumps.len(), 1);
        app.handle_read_key(&mut engine, key(KeyCode::Backspace))
            .unwrap();
        assert_eq!(app.read.as_ref().unwrap().doc_key, previous_doc);
        assert_eq!(app.read.as_ref().unwrap().scroll_line, previous_scroll);
        assert_eq!(app.read_mention_focus, previous_focus);
        assert!(app.read_flow_visible());

        app.handle_read_key(&mut engine, key(KeyCode::Char('h')))
            .unwrap();
        assert!(!app.read_highlight_enabled);
        assert!(!app.read_flow_visible());
        app.handle_read_key(&mut engine, key(KeyCode::Char('h')))
            .unwrap();
        assert!(app.read_flow_visible());

        let calls = Arc::new(Mutex::new(Vec::new()));
        app.explain_client = Some(Arc::new(MockExplainClient {
            calls: calls.clone(),
        }));
        app.handle_read_key(&mut engine, key(KeyCode::Char('s')))
            .unwrap();
        assert!(app.read_show_explained);
        assert!(!app.read_flow_visible());
        assert_eq!(calls.lock().unwrap().len(), 1);
        app.handle_read_key(&mut engine, key(KeyCode::Char('s')))
            .unwrap();
        assert!(!app.read_show_explained);
        assert!(app.read_flow_visible());
    }

    #[test]
    fn stepper_enter_picker_and_inspect_are_mode_aware() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 4);
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);

        // Multi-pole stepper: Enter picker jumps directly to the selected
        // index with a single downstream recompute; Esc cancels; i inspects
        // the full active list.
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let source = Pos::new(0, 0);
        let stepper = Pos::new(1, 0);
        let sink = Pos::new(2, 0);
        let mut board = Board::new("stepper");
        board.put(source, Cell::source(r#"@"Doc 0" + @"Doc 1" + @"Doc 2""#));
        board.put(
            stepper,
            Cell::Stepper {
                mode: StepperMode::Poles,
                index: 0,
                orientation: 0,
            },
        );
        board.put(sink, Cell::Sink);
        let mut app = GridApp::new(board, baseline);
        app.reset_eval_state(&mut engine, true).unwrap();
        let mut ui = GridUi::default();
        app.cursor = stepper;

        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(ui.mode, GridMode::StepperPicker);
        let overlay = ui.stepper_list.as_ref().unwrap();
        assert!(overlay.picker);
        assert_eq!(overlay.mode, StepperMode::Poles);
        assert!(overlay.items.len() >= 3, "poles list: {:?}", overlay.items);
        assert_eq!(overlay.selected, 0);
        let target_bead = overlay.items[2].bead_id;
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('j')))
            .unwrap();
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('j')))
            .unwrap();
        assert_eq!(ui.stepper_list.as_ref().unwrap().selected, 2);
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);
        assert!(matches!(
            app.board.get(stepper),
            Some(Cell::Stepper { index: 2, .. })
        ));
        let sink_ev = app.cache.get(&sink).unwrap();
        assert!(sink_ev.error.is_none(), "downstream sink error: {:?}", sink_ev.error);
        assert_eq!(sink_ev.top_bead, Some(target_bead));

        // Esc cancels selection without changing the stepper index.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('k')))
            .unwrap();
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Esc))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);
        assert!(matches!(
            app.board.get(stepper),
            Some(Cell::Stepper { index: 2, .. })
        ));

        // i shows the mode's active list (not just one witness) and closes
        // on i / Esc / q.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('i')))
            .unwrap();
        assert_eq!(ui.mode, GridMode::StepperInspect);
        let inspect = ui.stepper_list.as_ref().unwrap();
        assert!(!inspect.picker);
        assert_eq!(inspect.mode, StepperMode::Poles);
        assert_eq!(inspect.active, 2);
        assert!(inspect.items.len() >= 3);
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('i')))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);

        // Every stepper mode opens a picker/inspect populated from that
        // mode's list.
        for (mode, expr) in [
            (StepperMode::Witnesses, r#"@"Doc 0""#),
            (StepperMode::Poles, r#"@"Doc 0" + @"Doc 1" + @"Doc 2""#),
            (StepperMode::Neighbors, r#"@"Doc 0""#),
            (StepperMode::Beads, r#"@"Doc 0""#),
        ] {
            let tmp2 = tempfile::tempdir().unwrap();
            let dir2 = tiny_cartridge(tmp2.path(), 4);
            let mut eng2 = Engine::open(&dir2).unwrap();
            let base2 = eng2.persistent_symbol_state().unwrap();
            eng2.begin_sandbox_in_place().unwrap();
            let mut b = Board::new("stepper-mode");
            b.put(source, Cell::source(expr));
            b.put(
                stepper,
                Cell::Stepper {
                    mode,
                    index: 0,
                    orientation: 0,
                },
            );
            let mut app2 = GridApp::new(b, base2);
            app2.reset_eval_state(&mut eng2, true).unwrap();
            let mut ui2 = GridUi::default();
            app2.cursor = stepper;
            app2.handle_key(&mut eng2, &mut ui2, key(KeyCode::Enter))
                .unwrap();
            assert_eq!(ui2.mode, GridMode::StepperPicker, "mode {:?}", mode);
            let ov = ui2.stepper_list.as_ref().unwrap();
            assert_eq!(ov.mode, mode);
            assert!(
                !ov.items.is_empty(),
                "stepper mode {:?} should populate items",
                mode
            );
            app2.handle_key(&mut eng2, &mut ui2, key(KeyCode::Esc))
                .unwrap();
            app2.handle_key(&mut eng2, &mut ui2, key(KeyCode::Char('i')))
                .unwrap();
            assert_eq!(ui2.mode, GridMode::StepperInspect, "mode {:?}", mode);
            let ins = ui2.stepper_list.as_ref().unwrap();
            assert_eq!(ins.mode, mode);
            assert!(!ins.items.is_empty());
            app2.handle_key(&mut eng2, &mut ui2, key(KeyCode::Char('q')))
                .unwrap();
            assert_eq!(ui2.mode, GridMode::Normal);
        }
    }

    #[test]
    fn note_cells_are_inert_editable_serializable_and_clipped() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let note_pos = Pos::new(0, 0);
        let sink_pos = Pos::new(1, 0);
        let source_pos = Pos::new(5, 0);
        let mut board = Board::new("notes");
        board.put(sink_pos, Cell::Sink);
        board.put(source_pos, Cell::source("$0"));
        let mut app = GridApp::new(board, baseline);
        app.reset_eval_state(&mut engine, true).unwrap();
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);
        let mut ui = GridUi::default();

        // Notes are inert: no ports, no sink/frontier effect.
        let note = Cell::Note("hello".to_string());
        assert!(note.inputs().is_empty());
        assert!(note.outputs().is_empty());
        assert!(app.cache.get(&sink_pos).unwrap().top_bead.is_none());

        app.cursor = note_pos;
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('#')))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Input);
        assert!(ui.note_mode);
        for ch in "hello world".chars() {
            app.handle_key(&mut engine, &mut ui, key(KeyCode::Char(ch)))
                .unwrap();
        }
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);
        assert_eq!(
            app.board.get(note_pos),
            Some(&Cell::Note("hello world".to_string()))
        );
        assert!(app.cache.get(&sink_pos).unwrap().top_bead.is_none());

        // Enter edits an existing note with the `# ` prompt pre-filled.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Input);
        assert!(ui.note_mode);
        assert_eq!(ui.input, "hello world");
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('!')))
            .unwrap();
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(
            app.board.get(note_pos),
            Some(&Cell::Note("hello world!".to_string()))
        );

        // y/v and undo/redo move and restore note cells.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('y')))
            .unwrap();
        app.cursor = Pos::new(2, 0);
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('v')))
            .unwrap();
        assert_eq!(
            app.board.get(Pos::new(2, 0)),
            Some(&Cell::Note("hello world!".to_string()))
        );
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('u')))
            .unwrap();
        assert!(app.board.get(Pos::new(2, 0)).is_none());
        app.handle_key(
            &mut engine,
            &mut ui,
            KeyEvent::new(KeyCode::Char('r'), KeyModifiers::CONTROL),
        )
        .unwrap();
        assert_eq!(
            app.board.get(Pos::new(2, 0)),
            Some(&Cell::Note("hello world!".to_string()))
        );

        // d deletes note cells (and ordinary cells); undo restores.
        app.cursor = note_pos;
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('d')))
            .unwrap();
        assert!(app.board.get(note_pos).is_none());
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('u')))
            .unwrap();
        assert_eq!(
            app.board.get(note_pos),
            Some(&Cell::Note("hello world!".to_string()))
        );
        app.cursor = source_pos;
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('d')))
            .unwrap();
        assert!(app.board.get(source_pos).is_none());
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Char('u')))
            .unwrap();
        assert!(app.board.get(source_pos).is_some());

        // Board JSON round-trip keeps Note cells, while old boards without
        // notes still load normally.
        let mut saved = Board::new("notes-json");
        saved.put(Pos::new(1, 0), Cell::Note("persisted note".to_string()));
        save_board(tmp.path(), &saved).unwrap();
        let loaded = load_board(tmp.path(), "notes-json").unwrap();
        assert_eq!(
            loaded.get(Pos::new(1, 0)),
            Some(&Cell::Note("persisted note".to_string()))
        );

        // Right-collision clipping: `# <text>` stops before an occupied cell
        // and replaces its final visible glyph with `…`.
        let mut clip_board = Board::new("clip");
        clip_board.put(Pos::new(0, 0), Cell::Note("abcdef".to_string()));
        clip_board.put(Pos::new(4, 0), Cell::source("$0"));
        let mut clip_app = GridApp::new(clip_board, SymbolStateExport {
            symbols: Vec::new(),
            poles: Vec::new(),
        });
        clip_app.camera = Pos::new(0, 0);
        clip_app.cursor = Pos::new(0, 2);
        let clip_ui = GridUi::default();
        let backend = ratatui::backend::TestBackend::new(12, 4);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal
            .draw(|frame| draw_grid(frame, &clip_app, &clip_ui, &engine))
            .unwrap();
        let buf = terminal.backend().buffer();
        let row: String = (0..5)
            .filter_map(|x| buf.cell((x, 0)).map(|c| c.symbol().to_string()))
            .collect();
        assert_eq!(row, "# a…S");
    }

    fn latch_feedback_board() -> (Board, Pos, Pos) {
        let r = Pos::new(0, 0);
        let source = Pos::new(1, -1);
        let plus = Pos::new(1, 0);
        let probe = Pos::new(2, 0);
        let sink = Pos::new(3, 0);
        let mut board = Board::new("latch-loop");
        board.put(
            source,
            Cell::source(r#"@"Doc 1""#),
        );
        board.put(
            r,
            Cell::Latch {
                seed: Some(r#"@"Doc 0""#.to_string()),
                value: Some(r#"@"Doc 0""#.to_string()),
                rot: 0,
            },
        );
        board.put(plus, Cell::operator(GridOp::Add));
        board.put(probe, Cell::operator(GridOp::Probe));
        board.put(sink, Cell::Sink);
        for pos in [
            Pos::new(4, 0),
            Pos::new(4, 1),
            Pos::new(4, 2),
            Pos::new(3, 2),
            Pos::new(2, 2),
            Pos::new(1, 2),
            Pos::new(0, 2),
            Pos::new(-1, 2),
            Pos::new(-1, 1),
            Pos::new(-1, 0),
        ] {
            board.put(pos, Cell::Wire);
        }
        (board, r, sink)
    }

    #[test]
    fn latch_feedback_loop_is_acyclic_and_detects_fixed_point_and_tick_all() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 4);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let (board, r, sink) = latch_feedback_board();
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.async_explain = false;
        app.view_w = 120;
        app.view_h = 20;
        app.reset_eval_state(&mut engine, true).unwrap();
        assert!(app.cycle_cells.is_empty(), "feedback loop must not be a cycle");
        assert!(app
            .cache
            .values()
            .all(|ev| !matches!(ev.error.as_deref(), Some("cycle"))));
        let first_top = app
            .cache
            .get(&sink)
            .and_then(|e| e.top_bead)
            .expect("sink should evaluate in feedback loop");
        // Find the stable fixed point of the loop by seeding the latch to the
        // current sink witness until it reproduces itself.
        let mut target = first_top;
        app.cursor = r;
        for _ in 0..8 {
            app.set_latch_seed(&mut engine, &format!("${}", target));
            let cur = app
                .cache
                .get(&sink)
                .and_then(|e| e.top_bead)
                .unwrap_or(target);
            if cur == target {
                break;
            }
            target = cur;
        }
        app.undo_stack.clear();
        let cur = app.cache.get(&sink).and_then(|e| e.top_bead).unwrap();
        assert_eq!(cur, target);
        let msg = app.clock_latch(&mut engine, r).unwrap();
        assert!(msg.contains("fixed point (period 1)"), "got {msg:?}");
        let rt = app.board.latch_runtime.get(&r).unwrap();
        assert_eq!(rt.period, Some(1));
        assert_eq!(rt.steps, 1);
        assert_eq!(rt.orbit_history.len(), 2);
        assert_eq!(rt.orbit_history[0], rt.orbit_history[1]);
        assert!(app.cycle_cells.is_empty());

        // Reset and clock through the global tick path.
        app.reset_latch(&mut engine, r).unwrap();
        assert_eq!(app.board.latch_runtime.get(&r).unwrap().steps, 0);
        app.tick_all(&mut engine).unwrap();
        let rt = app.board.latch_runtime.get(&r).unwrap();
        assert_eq!(rt.steps, 1);
        assert_eq!(rt.period, Some(1));
    }

    #[test]
    fn latch_enter_prompt_opens_empty_and_empty_enter_cancels() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let latch = Pos::new(0, 0);
        let mut board = Board::new("latch-empty-prompt");
        board.put(
            latch,
            Cell::Latch {
                seed: Some("$0".to_string()),
                value: Some("$0".to_string()),
                rot: 0,
            },
        );
        let mut rt = LatchRuntime::default();
        rt.reset(Some(("doc_0".to_string(), "Doc 0".to_string())));
        rt.observe("doc_0".to_string(), "Doc 0".to_string());
        board.latch_runtime.insert(latch, rt.clone());
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.async_explain = false;
        app.view_w = 100;
        app.view_h = 20;
        app.cursor = latch;
        app.reset_eval_state(&mut engine, true).unwrap();
        app.board.latch_runtime.insert(latch, rt.clone());
        let mut ui = GridUi::default();
        let key = |code| KeyEvent::new(code, KeyModifiers::NONE);

        // Enter opens an empty R prompt (not prefilled with the old seed).
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Input);
        assert!(ui.latch_mode);
        assert!(ui.input.is_empty());
        // Backspace on empty input is a clean no-op.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Backspace))
            .unwrap();
        assert!(ui.input.is_empty());
        // Esc cancels without touching latch state or orbit history.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Esc))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);
        assert!(!ui.latch_mode);
        assert!(matches!(
            app.board.get(latch),
            Some(Cell::Latch { seed: Some(s), value: Some(v), .. })
                if s == "$0" && v == "$0"
        ));
        assert_eq!(app.board.latch_runtime.get(&latch), Some(&rt));

        // Empty Enter also cancels and preserves seed/value/history.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);
        assert!(matches!(
            app.board.get(latch),
            Some(Cell::Latch { seed: Some(s), value: Some(v), .. })
                if s == "$0" && v == "$0"
        ));
        assert_eq!(app.board.latch_runtime.get(&latch), Some(&rt));

        // Non-empty Enter overwrites seed/value and resets orbit counters.
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        for ch in "$1".chars() {
            app.handle_key(
                &mut engine,
                &mut ui,
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
            )
            .unwrap();
        }
        app.handle_key(&mut engine, &mut ui, key(KeyCode::Enter))
            .unwrap();
        assert_eq!(ui.mode, GridMode::Normal);
        assert!(matches!(
            app.board.get(latch),
            Some(Cell::Latch { seed: Some(s), value: Some(v), .. })
                if s == "$1" && v == "$1"
        ));
        let rt2 = app.board.latch_runtime.get(&latch).unwrap();
        assert_eq!(rt2.steps, 0);
        assert_eq!(rt2.period, None);
    }

    #[test]
    fn latch_history_resets_when_upstream_circuit_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 4);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let (board, r, sink) = latch_feedback_board();
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.async_explain = false;
        app.view_w = 120;
        app.view_h = 20;
        app.reset_eval_state(&mut engine, true).unwrap();

        let first_top = app
            .cache
            .get(&sink)
            .and_then(|e| e.top_bead)
            .expect("sink should evaluate in feedback loop");
        let mut target = first_top;
        app.cursor = r;
        for _ in 0..8 {
            app.set_latch_seed(&mut engine, &format!("${}", target));
            let cur = app
                .cache
                .get(&sink)
                .and_then(|e| e.top_bead)
                .unwrap_or(target);
            if cur == target {
                break;
            }
            target = cur;
        }
        app.undo_stack.clear();
        let msg = app.clock_latch(&mut engine, r).unwrap();
        assert!(msg.contains("fixed point (period 1)"), "got {msg:?}");
        let rt = app.board.latch_runtime.get(&r).unwrap();
        assert_eq!(rt.period, Some(1));
        assert_eq!(rt.steps, 1);
        assert_eq!(rt.orbit_history.len(), 2);

        let latched_before = match app.board.get(r) {
            Some(Cell::Latch { value, .. }) => value.clone(),
            _ => unreachable!(),
        };
        let plus = Pos::new(1, 0);
        app.apply_edit(&mut engine, &[plus], |board| {
            board.put(plus, Cell::operator(GridOp::Bridge));
        })
        .unwrap();

        let rt = app.board.latch_runtime.get(&r).unwrap();
        assert_eq!(rt.steps, 0, "upstream edit must clear step count");
        assert_eq!(rt.period, None, "upstream edit must clear period");
        assert!(
            rt.orbit_history.is_empty(),
            "upstream edit must clear orbit history"
        );
        assert!(rt.orbit_titles.is_empty());
        let latched_after = match app.board.get(r) {
            Some(Cell::Latch { value, .. }) => value.clone(),
            _ => unreachable!(),
        };
        assert_eq!(
            latched_after, latched_before,
            "reset must keep the current latched value as the new starting point"
        );
    }

    #[test]
    fn latch_undo_redo_and_board_json_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 3);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let latch = Pos::new(1, 1);
        let source = Pos::new(0, 1);
        let mut board = Board::new("latch-undo");
        board.put(source, Cell::source("$1"));
        board.put(
            latch,
            Cell::Latch {
                seed: Some(r#"@"Doc 0""#.to_string()),
                value: Some(r#"@"Doc 0""#.to_string()),
                rot: 0,
            },
        );
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.async_explain = false;
        app.reset_eval_state(&mut engine, true).unwrap();
        let old_value = match app.board.get(latch).unwrap() {
            Cell::Latch { value, .. } => value.clone(),
            _ => unreachable!(),
        };
        app.clock_latch(&mut engine, latch).unwrap();
        let new_value = match app.board.get(latch).unwrap() {
            Cell::Latch { value, .. } => value.clone(),
            _ => unreachable!(),
        };
        assert_ne!(old_value, new_value);
        app.undo(&mut engine).unwrap();
        let undone = match app.board.get(latch).unwrap() {
            Cell::Latch { value, .. } => value.clone(),
            _ => unreachable!(),
        };
        assert_eq!(undone, old_value);
        app.redo(&mut engine).unwrap();
        let redone = match app.board.get(latch).unwrap() {
            Cell::Latch { value, .. } => value.clone(),
            _ => unreachable!(),
        };
        assert_eq!(redone, new_value);

        // Persist seed/value/rot, never transient orbit history.
        let mut saved = Board::new("latch-json");
        saved.put(
            Pos::new(0, 0),
            Cell::Latch {
                seed: Some(r#"@"Doc 0""#.to_string()),
                value: Some("$1".to_string()),
                rot: 2,
            },
        );
        saved.latch_runtime.insert(
            Pos::new(0, 0),
            LatchRuntime {
                orbit_history: vec!["doc_0".to_string()],
                orbit_titles: vec!["Doc 0".to_string()],
                period: Some(1),
                steps: 9,
            },
        );
        let path = save_board(tmp.path(), &saved).unwrap();
        let text = fs::read_to_string(&path).unwrap();
        assert!(!text.contains("orbit_history"));
        assert!(!text.contains("orbit_titles"));
        let loaded = load_board(tmp.path(), "latch-json").unwrap();
        assert_eq!(
            loaded.get(Pos::new(0, 0)),
            Some(&Cell::Latch {
                seed: Some(r#"@"Doc 0""#.to_string()),
                value: Some("$1".to_string()),
                rot: 2,
            })
        );
        assert!(loaded.latch_runtime.is_empty());
    }

    #[test]
    fn latch_limit_cycle_badge_and_inspect_trail() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 1);
        let engine = Engine::open(&dir).unwrap();
        let mut rt = LatchRuntime::default();
        rt.reset(Some(("a".to_string(), "A".to_string())));
        rt.observe("b".to_string(), "B".to_string());
        rt.observe("c".to_string(), "C".to_string());
        rt.observe("a".to_string(), "A".to_string());
        assert_eq!(rt.period, Some(3));
        assert_eq!(rt.cycle_titles(), vec!["A", "B", "C", "A"]);
        let latch = Pos::new(0, 0);
        let mut board = Board::new("latch-cycle");
        board.put(
            latch,
            Cell::Latch {
                seed: Some("$0".to_string()),
                value: Some("$0".to_string()),
                rot: 0,
            },
        );
        board.latch_runtime.insert(latch, rt);
        let baseline = engine.persistent_symbol_state().unwrap();
        let mut app = GridApp::new(board, baseline);
        app.cursor = latch;
        let summary = app.latch_summary(latch);
        assert!(summary.contains("⟲3 limit cycle (period 3)"), "{summary:?}");
        let inspect = app.inspect_cursor(&engine);
        assert!(
            inspect.details.iter().any(|d| d.contains("period: 3")),
            "{:?}",
            inspect.details
        );
        assert!(
            inspect.details.iter().any(|d| d.starts_with("3:")),
            "orbit trail should use 0-based step labels: {:?}",
            inspect.details
        );
    }

    #[test]
    fn grid_let_unused_symbol_skips_recompute_but_referenced_symbol_recomputes() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let used_src = Pos::new(0, 0);
        let plain_src = Pos::new(4, 0);
        let mut board = Board::new("let-skip");
        board.put(used_src, Cell::source("solo"));
        board.put(plain_src, Cell::source(r#"@"Doc 0""#));
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.reset_eval_state(&mut engine, true).unwrap();
        assert!(app
            .cache
            .get(&plain_src)
            .map(|e| e.error.is_none())
            .unwrap_or(false));

        // Poison a cached cell: an unreferenced `let` must not invalidate it.
        app.cache.get_mut(&plain_src).unwrap().top_title = "SENTINEL".to_string();
        let mut ui = GridUi::default();
        app.submit_input(
            &mut engine,
            &mut ui,
            r#"let unused_sym = @"Doc 1""#,
        );
        assert!(engine.symbol("unused_sym").is_some());
        assert_eq!(
            app.cache.get(&plain_src).unwrap().top_title,
            "SENTINEL",
            "unreferenced let must keep board cache untouched"
        );
        assert!(
            app.cache
                .get(&used_src)
                .and_then(|e| e.error.as_deref())
                .is_some(),
            "unresolved board symbol must stay cached while unused let skips recompute"
        );

        // Redefining a symbol referenced by a Source cell must recompute.
        app.submit_input(&mut engine, &mut ui, r#"let solo = @"Doc 0""#);
        let ev = app.cache.get(&used_src).unwrap();
        assert!(ev.error.is_none(), "referenced let should recompute: {:?}", ev.error);
        assert!(ev.top_title.contains("Doc 0"), "got {:?}", ev.top_title);
    }

    #[test]
    fn eval_cache_evaluates_each_cell_once_in_linear_chain() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let mut board = Board::new("chain-once");
        board.put(Pos::new(0, 0), Cell::source("$0"));
        for x in 1..=3 {
            board.put(Pos::new(x, 0), Cell::operator(GridOp::Probe));
        }
        board.put(Pos::new(4, 0), Cell::Sink);
        reset_eval_execution_count();
        let eval = evaluate_board(&mut engine, &board);
        assert_eq!(eval.cells.len(), 5);
        assert_eq!(
            eval_execution_count(),
            5,
            "each cell in a 5-cell chain must be evaluated exactly once"
        );
    }

    #[test]
    fn horizon_with_empty_crawler_is_incomplete_without_panic() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 1);
        let mut engine = Engine::open(&dir).unwrap();
        let mut board = Board::new("empty-horizon");
        let crawler = Pos::new(0, 0);
        let right = Pos::new(1, -1);
        let op = Pos::new(1, 0);
        let sink = Pos::new(2, 0);
        board.put(crawler, Cell::crawler());
        board.put(right, Cell::source(r#"@"Doc 0""#));
        board.put(op, Cell::operator(GridOp::Horizon));
        board.put(sink, Cell::Sink);
        let eval = evaluate_board(&mut engine, &board);
        let op_ev = eval.cells.get(&op).unwrap();
        assert!(op_ev.error.is_none(), "empty horizon input must be quiet: {:?}", op_ev.error);
        assert!(op_ev.value.is_none());
        let sink_ev = eval.cells.get(&sink).unwrap();
        assert!(sink_ev.error.is_none());
    }

    #[test]
    fn worker_panic_guard_clears_inflight_and_future_eval_recovers() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 1);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let src = Pos::new(0, 0);
        let mut board = Board::new("worker-panic");
        board.put(src, Cell::source("$0"));
        let mut app = GridApp::new(board, baseline);
        app.async_eval = true;
        app.async_explain = false;
        app.panic_next_eval = true;
        app.reset_eval_state(&mut engine, true).unwrap();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !app.eval_inflight.is_empty() && std::time::Instant::now() < deadline {
            app.poll_eval_messages();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        app.poll_eval_messages();
        assert!(app.eval_inflight.is_empty(), "failed worker must clear inflight");
        assert!(
            app.status_notice
                .as_deref()
                .unwrap_or("")
                .contains("injected worker panic"),
            "worker panic must surface in status: {:?}",
            app.status_notice
        );
        // Subsequent synchronous recompute still works cleanly.
        app.async_eval = false;
        app.reset_eval_state(&mut engine, false).unwrap();
        let ev = app.cache.get(&src).unwrap();
        assert!(ev.error.is_none(), "future eval must recover: {:?}", ev.error);
        assert!(ev.top_title.contains("Doc 0"), "got {:?}", ev.top_title);
    }

    #[test]
    fn latch_bead_identity_distinguishes_same_doc_beads() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("multi_bead");
        let dim = ingest::LOCAL_DIM;
        let mut items = Vec::new();
        for (i, axis) in [0usize, 1].into_iter().enumerate() {
            let mut v = vec![0.0f32; dim];
            v[axis % dim] = 1.0;
            items.push(NewBead {
                doc_key: "same".to_string(),
                title: "Same".to_string(),
                section: "Lead".to_string(),
                year: Some(2020),
                source_url: format!("test://same/{}", i),
                snippet: format!("snippet {}", i),
                full_text: format!("same doc bead {} full text", i),
                model: format!("local-hash-{}", dim),
                vector: v,
            });
        }
        Cartridge::create(&dir, &items, &[]).unwrap();
        let mut engine = Engine::open(&dir).unwrap();
        let ev0 = eval_source(&mut engine, "$0");
        let ev1 = eval_source(&mut engine, "$1");
        let (_, key0, title0) = latch_sample_from_eval(&engine, &ev0).unwrap();
        let (_, key1, title1) = latch_sample_from_eval(&engine, &ev1).unwrap();
        assert_eq!(key0, "$0");
        assert_eq!(key1, "$1");
        let mut rt = LatchRuntime::default();
        rt.reset(Some((key0, title0)));
        rt.observe(key1, title1);
        assert_eq!(rt.period, None, "$0 -> $1 must not look like a period-1 fixed point");
        assert_ne!(rt.orbit_history[0], rt.orbit_history[1]);
    }

    #[test]
    fn global_tick_is_ignored_while_async_eval_inflight() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let stepper = Pos::new(1, 0);
        let mut board = Board::new("tick-guard");
        board.put(Pos::new(0, 0), Cell::source("$0"));
        board.put(stepper, Cell::stepper(StepperMode::Witnesses));
        let mut app = GridApp::new(board, baseline);
        app.async_eval = true;
        app.async_explain = false;
        app.eval_inflight.insert(stepper);
        let before = match app.board.get(stepper) {
            Some(Cell::Stepper { index, .. }) => *index,
            _ => unreachable!(),
        };
        app.tick_all(&mut engine).unwrap();
        let after = match app.board.get(stepper) {
            Some(Cell::Stepper { index, .. }) => *index,
            _ => unreachable!(),
        };
        assert_eq!(before, after, "tick must not advance stepper while eval is in flight");
        assert!(!app.eval_inflight.is_empty());
        assert!(
            app.status_notice
                .as_deref()
                .unwrap_or("")
                .contains("wait for tick"),
            "got {:?}",
            app.status_notice
        );
    }

    #[test]
    fn transitive_function_dependency_recomputes_on_let_redefinition() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 2);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        engine.execute("let xyz = $0").unwrap();
        engine.execute("let dynabc() = xyz").unwrap();
        let src = Pos::new(0, 0);
        let mut board = Board::new("transitive-let");
        board.put(src, Cell::source("dynabc()"));
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.reset_eval_state(&mut engine, true).unwrap();
        assert!(app.cache.get(&src).unwrap().error.is_none());
        app.cache.get_mut(&src).unwrap().top_title = "SENTINEL".to_string();
        let mut ui = GridUi::default();
        app.submit_input(&mut engine, &mut ui, "let xyz = $1");
        let ev = app.cache.get(&src).unwrap();
        assert_ne!(ev.top_title, "SENTINEL", "redefining transitive dependency must recompute");
        assert!(ev.error.is_none(), "got {:?}", ev.error);
        assert!(ev.top_title.contains("Doc 1"), "got {:?}", ev.top_title);
    }

    #[test]
    fn stale_crawler_messages_are_ignored_per_board_and_cell_generation() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tiny_cartridge(tmp.path(), 1);
        let mut engine = Engine::open(&dir).unwrap();
        let baseline = engine.persistent_symbol_state().unwrap();
        engine.begin_sandbox_in_place().unwrap();
        let c1 = Pos::new(0, 0);
        let c2 = Pos::new(1, 0);
        let mut board = Board::new("crawler-gen");
        board.put(c1, Cell::crawler());
        board.put(c2, Cell::crawler());
        let mut app = GridApp::new(board, baseline);
        app.async_eval = false;
        app.async_explain = false;
        app.board.crawler_runtime.insert(
            c1,
            CrawlerPreview {
                status: CrawlerFetchStatus::Fetching,
                request_id: 11,
                ..CrawlerPreview::default()
            },
        );
        app.board.crawler_runtime.insert(
            c2,
            CrawlerPreview {
                status: CrawlerFetchStatus::Fetching,
                request_id: 22,
                ..CrawlerPreview::default()
            },
        );
        let make_doc = |name: &str| StagedDoc {
            doc_key: name.to_string(),
            title: name.to_string(),
            year: None,
            source_url: format!("https://example.com/{}", name),
            rows: vec![],
        };
        let make_result = |doc: StagedDoc| CrawlerFetchResult {
            staging_dir: tmp.path().join("staging"),
            docs: vec![doc],
            kept_docs: 1,
            kept_chunks: 1,
        };

        // Wrong board generation: ignored.
        app.crawler_tx
            .send(CrawlerMsg::Fetched {
                board_generation: app.board_generation.wrapping_add(1),
                pos: c1,
                request_id: 11,
                result: Ok(make_result(make_doc("stale_gen"))),
            })
            .unwrap();
        app.poll_crawler_messages(&mut engine);
        assert!(app.board.crawler_runtime.get(&c1).unwrap().docs.is_empty());

        // Matching independent second crawler still receives its result.
        app.crawler_tx
            .send(CrawlerMsg::Fetched {
                board_generation: app.board_generation,
                pos: c2,
                request_id: 22,
                result: Ok(make_result(make_doc("good"))),
            })
            .unwrap();
        app.poll_crawler_messages(&mut engine);
        assert_eq!(app.board.crawler_runtime.get(&c2).unwrap().docs.len(), 1);
        assert_eq!(app.board.crawler_runtime.get(&c2).unwrap().docs[0].title, "good");
        assert!(app.board.crawler_runtime.get(&c1).unwrap().docs.is_empty());

        // Replacing c1's request id invalidates only c1's old in-flight message.
        app.board.crawler_runtime.get_mut(&c1).unwrap().request_id = 12;
        app.crawler_tx
            .send(CrawlerMsg::Fetched {
                board_generation: app.board_generation,
                pos: c1,
                request_id: 11,
                result: Ok(make_result(make_doc("stale_req"))),
            })
            .unwrap();
        app.poll_crawler_messages(&mut engine);
        assert!(app.board.crawler_runtime.get(&c1).unwrap().docs.is_empty());
        assert_eq!(app.board.crawler_runtime.get(&c2).unwrap().docs.len(), 1);

        // Deleting c1 removes its runtime; the independent c2 survives.
        app.cursor = c1;
        app.delete_cursor(&mut engine).unwrap();
        app.crawler_tx
            .send(CrawlerMsg::Fetched {
                board_generation: app.board_generation,
                pos: c1,
                request_id: 12,
                result: Ok(make_result(make_doc("deleted"))),
            })
            .unwrap();
        app.poll_crawler_messages(&mut engine);
        assert!(app.board.crawler_runtime.get(&c1).is_none());
        assert_eq!(app.board.crawler_runtime.get(&c2).unwrap().docs.len(), 1);

        // Loading another board bumps the board generation.
        save_board(&dir, &app.board).unwrap();
        let mut ui = GridUi::default();
        let before_gen = app.board_generation;
        app.submit_input(&mut engine, &mut ui, "load crawler-gen");
        assert_eq!(app.board_generation, before_gen.wrapping_add(1));
    }
}
