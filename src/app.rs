use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, stdout};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line as TuiLine, Span};
use ratatui::widgets::{Clear, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use serde::{Deserialize, Serialize};

use crate::algebra::{Crystal, CrystalCore, ScoredBead, Value};
use crate::ast::Expr;
use crate::engine::{Engine, EngineStateSnapshot, RunResult, SymbolStateExport};
use crate::frontier::{
    self, FrontierDelta, FrontierHit, LensDocIndex, PeripheryHit, PeripheryMode, PoleMatch,
};
use crate::parser;
use crate::reader::{
    self, fallback_crystal_from_core, list_expeditions, state_diff_counts, DocumentLayout,
    TerminalGuard,
};

const APP_EXPEDITION_VERSION: u32 = 2;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BufferKind {
    Frontier,
    Document,
    Card,
}

#[derive(Clone, Debug)]
pub struct Buffer {
    pub kind: BufferKind,
    pub title: String,
    pub doc_key: Option<String>,
    pub bead_id: Option<usize>,
    pub scroll_line: usize,
    pub layout: Option<DocumentLayout>,
    pub frontier_hits: Vec<FrontierHit>,
    pub selection: usize,
    pub card_lines: Vec<String>,
    pub card_witnesses: Vec<ScoredBead>,
    pub behind: Vec<PoleMatch>,
    pub periphery: Vec<PeripheryHit>,
    pub dropped: Vec<PeripheryHit>,
}

impl Buffer {
    fn frontier(title: String, hits: Vec<FrontierHit>) -> Self {
        Buffer {
            kind: BufferKind::Frontier,
            title,
            doc_key: None,
            bead_id: None,
            scroll_line: 0,
            layout: None,
            frontier_hits: hits,
            selection: 0,
            card_lines: Vec::new(),
            card_witnesses: Vec::new(),
            behind: Vec::new(),
            periphery: Vec::new(),
            dropped: Vec::new(),
        }
    }

    fn document(doc_key: String, title: String, layout: DocumentLayout, bead_id: usize) -> Self {
        let scroll_line = layout.bead_start_line(bead_id).unwrap_or(0);
        Buffer {
            kind: BufferKind::Document,
            title,
            doc_key: Some(doc_key),
            bead_id: Some(bead_id),
            scroll_line,
            layout: Some(layout),
            frontier_hits: Vec::new(),
            selection: 0,
            card_lines: Vec::new(),
            card_witnesses: Vec::new(),
            behind: Vec::new(),
            periphery: Vec::new(),
            dropped: Vec::new(),
        }
    }

    fn card(title: String, lines: Vec<String>, witnesses: Vec<ScoredBead>) -> Self {
        Buffer {
            kind: BufferKind::Card,
            title,
            doc_key: None,
            bead_id: None,
            scroll_line: 0,
            layout: None,
            frontier_hits: Vec::new(),
            selection: 0,
            card_lines: lines,
            card_witnesses: witnesses,
            behind: Vec::new(),
            periphery: Vec::new(),
            dropped: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Location {
    pub buffer: usize,
    pub doc_key: Option<String>,
    pub bead_id: usize,
    pub scroll_line: usize,
}

#[derive(Clone, Debug)]
pub struct BrowserWhatIf {
    pub whole_doc: bool,
    pub delta: FrontierDelta,
}

pub enum BrowserExitRequest {
    Commit,
    Suspend(String),
    Discard,
}

#[derive(Clone, Debug)]
pub enum BrowserOutcome {
    Committed,
    Discarded,
    Suspended { path: PathBuf },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedBuffer {
    kind: BufferKind,
    title: String,
    doc_key: Option<String>,
    bead_id: Option<usize>,
    scroll_line: usize,
    card_lines: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct AppExpeditionFile {
    version: u32,
    name: String,
    active_lens_expr: String,
    active_sym: String,
    mode: PeripheryMode,
    baseline: SymbolStateExport,
    sandbox: SymbolStateExport,
    buffers: Vec<PersistedBuffer>,
    active_buffer: usize,
    jump_back: Vec<Location>,
    jump_forward: Vec<Location>,
    counterfactual: bool,
    zen: bool,
}

pub struct BrowserApp {
    pub width: usize,
    pub active_lens_expr: String,
    pub active_sym: String,
    pub active_lens: Crystal,
    pub mode: PeripheryMode,
    pub buffers: Vec<Buffer>,
    pub active_buffer: usize,
    pub jump_back: Vec<Location>,
    pub jump_forward: Vec<Location>,
    pub baseline_symbols: SymbolStateExport,
    pub counterfactual_baseline: bool,
    pub zen: bool,
    pub split_with: Option<usize>,
    pub what_if: Option<BrowserWhatIf>,
    pub last_result_lines: Vec<String>,
    pub last_witnesses: Vec<ScoredBead>,
    pub request_exit: Option<BrowserExitRequest>,
    pub start_address: bool,
    pub staging_path: Option<PathBuf>,
    pre_browser: Option<EngineStateSnapshot>,
    undo_stack: Vec<EngineStateSnapshot>,
    redo_stack: Vec<EngineStateSnapshot>,
    fallback_lens: Option<Crystal>,
    lens_index: Option<LensDocIndex>,
    lens_dirty: bool,
}

fn escape_doc_title(title: &str) -> String {
    title.replace('\\', "\\\\").replace('"', "\\\"")
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let flat = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let mut cut: String = flat.chars().take(max_chars.saturating_sub(1)).collect();
        cut.push('…');
        cut
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PickerKind {
    Frontier,
    Documents,
    Symbols,
    Buffers,
    Expeditions,
    Staging,
}

impl PickerKind {
    fn label(self) -> &'static str {
        match self {
            PickerKind::Frontier => "frontier",
            PickerKind::Documents => "open",
            PickerKind::Symbols => "symbols",
            PickerKind::Buffers => "buffers",
            PickerKind::Expeditions => "expeditions",
            PickerKind::Staging => "staging",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PickerItem {
    pub title: String,
    pub subtitle: String,
    pub preview: String,
    pub doc_key: Option<String>,
    pub bead_id: Option<usize>,
    pub id: String,
}

impl PickerItem {
    pub fn new(title: impl Into<String>, id: impl Into<String>) -> Self {
        PickerItem {
            title: title.into(),
            subtitle: String::new(),
            preview: String::new(),
            doc_key: None,
            bead_id: None,
            id: id.into(),
        }
    }
}

/// Case-insensitive subsequence fuzzy match used by all browser pickers.
pub fn fuzzy_match(query: &str, text: &str) -> bool {
    let q: Vec<char> = query.to_lowercase().chars().filter(|c| !c.is_whitespace()).collect();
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

pub fn fuzzy_filter_indices(query: &str, titles: &[String]) -> Vec<usize> {
    titles
        .iter()
        .enumerate()
        .filter(|(_, title)| fuzzy_match(query, title))
        .map(|(idx, _)| idx)
        .collect()
}

#[derive(Clone, Debug)]
pub struct PickerState {
    pub kind: PickerKind,
    pub items: Vec<PickerItem>,
    pub query: String,
    pub filtered: Vec<usize>,
    pub selected: usize,
    pub marked: BTreeSet<usize>,
    pub preview: String,
}

impl PickerState {
    pub fn new(kind: PickerKind, items: Vec<PickerItem>) -> Self {
        let marked = if kind == PickerKind::Staging {
            (0..items.len()).collect()
        } else {
            BTreeSet::new()
        };
        let mut state = PickerState {
            kind,
            items,
            query: String::new(),
            filtered: Vec::new(),
            selected: 0,
            marked,
            preview: String::new(),
        };
        state.refilter();
        state
    }

    pub fn refilter(&mut self) {
        let titles: Vec<String> = self
            .items
            .iter()
            .map(|i| format!("{} {}", i.title, i.subtitle))
            .collect();
        self.filtered = fuzzy_filter_indices(&self.query, &titles);
        self.selected = 0;
    }

    pub fn selected_item(&self) -> Option<&PickerItem> {
        self.filtered
            .get(self.selected)
            .and_then(|idx| self.items.get(*idx))
    }

    pub fn selected_original_index(&self) -> Option<usize> {
        self.filtered.get(self.selected).copied()
    }

    pub fn move_selection(&mut self, delta: isize) {
        if self.filtered.is_empty() {
            self.selected = 0;
            return;
        }
        let max = self.filtered.len() - 1;
        self.selected = (self.selected as isize + delta).clamp(0, max as isize) as usize;
    }

    pub fn push_char(&mut self, c: char) {
        self.query.push(c);
        self.refilter();
    }

    pub fn pop_char(&mut self) {
        self.query.pop();
        self.refilter();
    }

    pub fn toggle_marked(&mut self) {
        if let Some(orig) = self.selected_original_index() {
            if !self.marked.insert(orig) {
                self.marked.remove(&orig);
            }
        }
    }

    pub fn update_preview(&mut self, engine: &Engine) {
        self.preview = self
            .selected_item()
            .map(|item| preview_for_item(engine, item))
            .unwrap_or_default();
    }
}

fn preview_for_item(engine: &Engine, item: &PickerItem) -> String {
    if let (Some(dk), Some(bid)) = (item.doc_key.as_deref(), item.bead_id) {
        let _ = dk;
        if bid < engine.data().len() {
            if let Ok(text) = engine.bead_full_text(bid) {
                return text;
            }
        }
    }
    item.preview.clone()
}

impl BrowserApp {
    fn text_measure(width: usize, zen: bool, has_doc_rail: bool) -> usize {
        let usable = if !zen && has_doc_rail && width >= 96 {
            width.saturating_sub(31)
        } else {
            width
        };
        usable.saturating_sub(4).clamp(20, 82)
    }

    fn measure_for(&self) -> usize {
        let has_doc_rail = self
            .buffers
            .get(self.active_buffer)
            .map(|b| b.kind == BufferKind::Document)
            .unwrap_or(false);
        Self::text_measure(self.width, self.zen, has_doc_rail)
    }

    pub fn open(engine: &mut Engine, width: usize) -> crate::Result<Self> {
        let pre_browser = engine.snapshot_working_state();
        let baseline_symbols = engine.persistent_symbol_state()?;
        let fallback_lens = match engine.last_value() {
            Some(Value::Crystal(c)) => Some(c.clone()),
            Some(Value::Rotor(r)) => Some(r.to.clone()),
            None => None,
        };
        engine.begin_sandbox_in_place()?;
        let has_me = engine.symbol("me").is_some();
        Ok(BrowserApp {
            width,
            active_lens_expr: if has_me { "me".to_string() } else { String::new() },
            active_sym: if has_me { "me".to_string() } else { String::new() },
            active_lens: fallback_crystal_from_core(CrystalCore::default()),
            mode: PeripheryMode::Horizon,
            buffers: Vec::new(),
            active_buffer: 0,
            jump_back: Vec::new(),
            jump_forward: Vec::new(),
            baseline_symbols,
            counterfactual_baseline: false,
            zen: false,
            split_with: None,
            what_if: None,
            last_result_lines: Vec::new(),
            last_witnesses: Vec::new(),
            request_exit: None,
            start_address: true,
            staging_path: None,
            pre_browser: Some(pre_browser),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            fallback_lens,
            lens_index: None,
            lens_dirty: true,
        })
    }

    pub fn ensure_lens(&mut self, engine: &mut Engine) -> crate::Result<()> {
        if !self.lens_dirty {
            return Ok(());
        }
        let expr = self.active_lens_expr.trim().to_string();
        if expr.is_empty() {
            return Ok(());
        }
        let lens = if self.counterfactual_baseline {
            let snap = engine.snapshot_working_state();
            engine.import_symbol_state(&self.baseline_symbols)?;
            let res = reader::eval_lens_expr(engine, &expr, &self.fallback_lens);
            engine.restore_working_state(snap);
            res?
        } else {
            reader::eval_lens_expr(engine, &expr, &self.fallback_lens)?
        };
        self.active_lens = lens;
        self.lens_index = None;
        self.lens_dirty = false;
        Ok(())
    }

    fn ensure_lens_index(&mut self, engine: &mut Engine) -> crate::Result<()> {
        self.ensure_lens(engine)?;
        if self.lens_index.is_none() && !self.active_lens.core.pos.is_empty() {
            self.lens_index = Some(LensDocIndex::build(engine.data(), &self.active_lens));
        }
        Ok(())
    }

    pub fn active_buffer(&self) -> Option<&Buffer> {
        self.buffers.get(self.active_buffer)
    }

    pub fn active_bead_id(&self) -> Option<usize> {
        self.active_buffer().and_then(|b| b.bead_id)
    }

    pub fn buffer_titles(&self) -> Vec<String> {
        self.buffers
            .iter()
            .enumerate()
            .map(|(i, b)| format!("{} {}", i + 1, b.title))
            .collect()
    }

    pub fn dirty(&self, engine: &Engine) -> bool {
        engine.export_symbol_state() != self.baseline_symbols
    }

    pub fn sandbox_diff_counts(&self, engine: &Engine) -> (usize, usize) {
        state_diff_counts(&engine.export_symbol_state(), &self.baseline_symbols)
    }

    fn current_location(&self) -> Option<Location> {
        let b = self.buffers.get(self.active_buffer)?;
        let scroll_line = if b.kind == BufferKind::Frontier {
            b.selection
        } else if b.kind == BufferKind::Card && !b.card_witnesses.is_empty() {
            b.selection
        } else {
            b.scroll_line
        };
        Some(Location {
            buffer: self.active_buffer,
            doc_key: b.doc_key.clone(),
            bead_id: b.bead_id.unwrap_or(0),
            scroll_line,
        })
    }

    pub fn push_jump_current(&mut self) {
        if let Some(loc) = self.current_location() {
            if self.jump_back.last() != Some(&loc) {
                self.jump_back.push(loc);
                if self.jump_back.len() > 128 {
                    self.jump_back.remove(0);
                }
            }
            self.jump_forward.clear();
        }
    }

    fn restore_location(&mut self, engine: &mut Engine, loc: Location) -> crate::Result<()> {
        if loc.buffer >= self.buffers.len() {
            return Ok(());
        }
        self.active_buffer = loc.buffer;
        {
            let b = &mut self.buffers[loc.buffer];
            match b.kind {
                BufferKind::Document => {
                    if let Some(dk) = loc.doc_key.as_deref() {
                        b.doc_key = Some(dk.to_string());
                    }
                    if let Some(layout) = &b.layout {
                        let bead = if layout.bead_ids.contains(&loc.bead_id) {
                            loc.bead_id
                        } else {
                            layout.bead_ids[0]
                        };
                        b.bead_id = Some(bead);
                        b.scroll_line = loc
                            .scroll_line
                            .min(layout.lines.len().saturating_sub(1));
                    }
                }
                BufferKind::Frontier => {
                    b.selection = loc.scroll_line.min(b.frontier_hits.len().saturating_sub(1));
                    b.scroll_line = b.selection;
                }
                BufferKind::Card => {
                    if !b.card_witnesses.is_empty() {
                        b.selection = loc
                            .scroll_line
                            .min(b.card_witnesses.len().saturating_sub(1));
                        b.scroll_line = b.selection;
                    } else {
                        b.scroll_line = loc.scroll_line.min(b.card_lines.len().saturating_sub(1));
                    }
                }
            }
        }
        self.what_if = None;
        self.recompute_active(engine)
    }

    pub fn navigate_back(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(loc) = self.jump_back.pop() else {
            return Ok(());
        };
        if let Some(cur) = self.current_location() {
            self.jump_forward.push(cur);
        }
        self.restore_location(engine, loc)
    }

    pub fn navigate_forward(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(loc) = self.jump_forward.pop() else {
            return Ok(());
        };
        if let Some(cur) = self.current_location() {
            self.jump_back.push(cur);
        }
        self.restore_location(engine, loc)
    }

    pub fn open_document(
        &mut self,
        engine: &mut Engine,
        doc_key: &str,
        bead_id: Option<usize>,
        record_jump: bool,
    ) -> crate::Result<()> {
        if record_jump {
            self.push_jump_current();
        }
        let measure = self.measure_for();
        let layout = DocumentLayout::build_minimal(engine, doc_key, measure)?;
        let chosen = bead_id
            .filter(|id| layout.bead_ids.contains(id))
            .unwrap_or(layout.bead_ids[0]);
        let title = layout.title.clone();
        if let Some(idx) = self.buffers.iter().position(|b| {
            b.kind == BufferKind::Document && b.doc_key.as_deref() == Some(doc_key)
        }) {
            let b = &mut self.buffers[idx];
            let scroll_line = layout.bead_start_line(chosen).unwrap_or(0);
            b.title = title.clone();
            b.layout = Some(layout);
            b.bead_id = Some(chosen);
            b.scroll_line = scroll_line;
            self.active_buffer = idx;
        } else {
            self.buffers
                .push(Buffer::document(doc_key.to_string(), title.clone(), layout, chosen));
            self.active_buffer = self.buffers.len() - 1;
        }
        if self.active_lens_expr.is_empty() {
            self.active_lens_expr = format!("@\"{}\"", escape_doc_title(&title));
            self.active_sym = title.clone();
            self.fallback_lens = None;
            self.lens_dirty = true;
            self.lens_index = None;
        }
        self.start_address = false;
        self.what_if = None;
        self.recompute_active(engine)
    }

    pub fn switch_buffer(&mut self, engine: &mut Engine, idx: usize) -> crate::Result<()> {
        if idx < self.buffers.len() {
            self.active_buffer = idx;
            self.what_if = None;
            self.recompute_active(engine)?;
        }
        Ok(())
    }

    fn recompute_active(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(buf) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        let kind = buf.kind.clone();
        let lens_changed = self.lens_dirty;
        if kind == BufferKind::Document && self.active_lens_expr.is_empty() {
            if let Some(title) = buf.layout.as_ref().map(|l| l.title.clone()) {
                self.active_lens_expr = format!("@\"{}\"", escape_doc_title(&title));
                self.active_sym = title;
                self.lens_dirty = true;
                self.lens_index = None;
            }
        }
        self.ensure_lens(engine)?;
        match kind {
            BufferKind::Frontier => {
                if lens_changed && !self.active_lens_expr.is_empty() {
                    let hits =
                        frontier::sharp_frontier(engine.data(), &self.active_lens, 60).hits;
                    let b = &mut self.buffers[self.active_buffer];
                    b.frontier_hits = hits;
                    b.selection = b.selection.min(b.frontier_hits.len().saturating_sub(1));
                    b.scroll_line = b.selection;
                }
            }
            BufferKind::Document => {
                self.ensure_lens_index(engine)?;
                let bead = self.buffers[self.active_buffer]
                    .bead_id
                    .unwrap_or(0);
                if bead >= engine.data().len() {
                    return Ok(());
                }
                let behind = frontier::behind_bead(engine.data(), &self.active_lens, bead, 3);
                let report = frontier::living_periphery_indexed(
                    engine.data(),
                    self.lens_index
                        .as_ref()
                        .ok_or_else(|| crate::GlasError::msg("browser lens index missing"))?,
                    bead,
                    self.mode,
                    5,
                );
                let mut hits = report.hits;
                let dropped = {
                    let old = &self.buffers[self.active_buffer].periphery;
                    frontier::diff_periphery(old, &mut hits)
                };
                let b = &mut self.buffers[self.active_buffer];
                b.behind = behind;
                b.periphery = hits;
                b.dropped = dropped;
            }
            BufferKind::Card => {}
        }
        Ok(())
    }

    pub fn resize(&mut self, engine: &mut Engine, width: usize) -> crate::Result<()> {
        if width == self.width || width < 20 {
            return Ok(());
        }
        self.width = width;
        let measure = self.measure_for();
        let active_bead = self.active_bead_id();
        for b in self.buffers.iter_mut() {
            if b.kind == BufferKind::Document {
                if let Some(dk) = b.doc_key.clone() {
                    if let Ok(layout) = DocumentLayout::build_minimal(engine, &dk, measure) {
                        let bead = active_bead
                            .filter(|id| layout.bead_ids.contains(id))
                            .or_else(|| b.bead_id.filter(|id| layout.bead_ids.contains(id)))
                            .unwrap_or(layout.bead_ids[0]);
                        let scroll = layout.bead_start_line(bead).unwrap_or(0);
                        b.layout = Some(layout);
                        b.bead_id = Some(bead);
                        b.scroll_line = scroll;
                    }
                }
            }
        }
        self.recompute_active(engine)
    }

    pub fn scroll_by(&mut self, engine: &mut Engine, delta: isize) -> crate::Result<()> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        match b.kind {
            BufferKind::Frontier => {
                let len = b.frontier_hits.len();
                if len == 0 {
                    return Ok(());
                }
                let max = len - 1;
                let next = (b.selection as isize + delta).clamp(0, max as isize) as usize;
                let b = &mut self.buffers[self.active_buffer];
                b.selection = next;
                b.scroll_line = next;
                Ok(())
            }
            BufferKind::Card => {
                if !b.card_witnesses.is_empty() {
                    let len = b.card_witnesses.len();
                    let max = len - 1;
                    let next =
                        (b.selection as isize + delta).clamp(0, max as isize) as usize;
                    let b = &mut self.buffers[self.active_buffer];
                    b.selection = next;
                    b.scroll_line = next;
                    return Ok(());
                }
                let len = b.card_lines.len();
                if len == 0 {
                    return Ok(());
                }
                let max = len - 1;
                let next = (b.scroll_line as isize + delta).clamp(0, max as isize) as usize;
                self.buffers[self.active_buffer].scroll_line = next;
                Ok(())
            }
            BufferKind::Document => {
                let layout = match &b.layout {
                    Some(l) if !l.lines.is_empty() => l,
                    _ => return Ok(()),
                };
                let max = layout.lines.len() - 1;
                let next = (b.scroll_line as isize + delta).clamp(0, max as isize) as usize;
                let bead = layout
                    .bead_at_line(next)
                    .unwrap_or_else(|| b.bead_id.unwrap_or(layout.bead_ids[0]));
                let old_bead = b.bead_id.unwrap_or(bead);
                {
                    let b = &mut self.buffers[self.active_buffer];
                    b.scroll_line = next;
                    b.bead_id = Some(bead);
                }
                if bead != old_bead {
                    self.what_if = None;
                    self.recompute_active(engine)?;
                }
                Ok(())
            }
        }
    }

    pub fn jump_bead(&mut self, engine: &mut Engine, delta: isize) -> crate::Result<()> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        if b.kind == BufferKind::Frontier {
            return self.scroll_by(engine, delta);
        }
        if b.kind != BufferKind::Document {
            return Ok(());
        }
        let layout = match &b.layout {
            Some(l) => l,
            None => return Ok(()),
        };
        let Some(pos) = layout
            .bead_ids
            .iter()
            .position(|id| Some(*id) == b.bead_id)
        else {
            return Ok(());
        };
        let max = layout.bead_ids.len().saturating_sub(1) as isize;
        let next = (pos as isize + delta).clamp(0, max) as usize;
        let id = layout.bead_ids[next];
        let line = layout.bead_start_line(id).unwrap_or(0);
        {
            let b = &mut self.buffers[self.active_buffer];
            b.bead_id = Some(id);
            b.scroll_line = line;
        }
        self.what_if = None;
        self.recompute_active(engine)
    }

    pub fn jump_periphery(&mut self, engine: &mut Engine, index_one_based: usize) -> crate::Result<()> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        if b.kind != BufferKind::Document || index_one_based == 0 {
            return Ok(());
        }
        let Some(hit) = b.periphery.get(index_one_based - 1).cloned() else {
            return Ok(());
        };
        self.push_jump_current();
        self.open_document(engine, &hit.doc_key, Some(hit.best_bead_id), false)
    }

    pub fn open_frontier_index(&mut self, engine: &mut Engine, index_one_based: usize) -> crate::Result<()> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        if b.kind != BufferKind::Frontier || index_one_based == 0 {
            return Ok(());
        }
        let Some(hit) = b.frontier_hits.get(index_one_based - 1).cloned() else {
            return Ok(());
        };
        self.push_jump_current();
        self.open_document(engine, &hit.doc_key, Some(hit.bead_id), false)
    }

    pub fn open_frontier_selection(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        if b.kind != BufferKind::Frontier {
            return Ok(());
        }
        let idx = b.selection + 1;
        self.open_frontier_index(engine, idx)
    }

    pub fn open_witness_selection(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        if b.kind != BufferKind::Card || b.card_witnesses.is_empty() {
            return Ok(());
        }
        let idx = b.selection + 1;
        self.open_witness(engine, idx)
    }

    pub fn open_witness(&mut self, engine: &mut Engine, index_one_based: usize) -> crate::Result<()> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Ok(());
        };
        if b.kind != BufferKind::Card || index_one_based == 0 {
            return Ok(());
        }
        let Some(w) = b.card_witnesses.get(index_one_based - 1).cloned() else {
            return Ok(());
        };
        self.push_jump_current();
        self.open_document(engine, &w.doc_key, Some(w.bead_id), false)
    }

    pub fn toggle_mode(&mut self, engine: &mut Engine) -> crate::Result<()> {
        self.mode = self.mode.toggled();
        self.what_if = None;
        self.recompute_active(engine)
    }

    pub fn toggle_counterfactual(&mut self, engine: &mut Engine) -> crate::Result<()> {
        self.counterfactual_baseline = !self.counterfactual_baseline;
        self.lens_dirty = true;
        self.lens_index = None;
        self.what_if = None;
        self.recompute_active(engine)
    }

    fn push_undo(&mut self, engine: &Engine) {
        if self.undo_stack.len() >= 64 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(engine.snapshot_working_state());
        self.redo_stack.clear();
    }

    pub fn undo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(snap) = self.undo_stack.pop() else {
            return Ok(());
        };
        self.redo_stack.push(engine.snapshot_working_state());
        engine.restore_working_state(snap);
        self.lens_dirty = true;
        self.lens_index = None;
        self.what_if = None;
        self.recompute_active(engine)
    }

    pub fn redo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(snap) = self.redo_stack.pop() else {
            return Ok(());
        };
        self.undo_stack.push(engine.snapshot_working_state());
        engine.restore_working_state(snap);
        self.lens_dirty = true;
        self.lens_index = None;
        self.what_if = None;
        self.recompute_active(engine)
    }

    pub fn reset_to_baseline(&mut self, engine: &mut Engine) -> crate::Result<Vec<String>> {
        self.push_undo(engine);
        engine.import_symbol_state(&self.baseline_symbols)?;
        self.counterfactual_baseline = false;
        self.lens_dirty = true;
        self.lens_index = None;
        self.what_if = None;
        self.recompute_active(engine)?;
        Ok(vec!["sandbox reset to persistent baseline".to_string()])
    }

    pub fn quick_cultivate(&mut self, engine: &mut Engine, sign: i8) -> crate::Result<Vec<String>> {
        let Some(bead) = self.active_bead_id() else {
            return Err(crate::GlasError::msg("no active bead to cultivate"));
        };
        let sym = if !self.active_sym.trim().is_empty() {
            self.active_sym.trim().to_string()
        } else if engine.symbol("me").is_some() {
            "me".to_string()
        } else {
            "me".to_string()
        };
        let op = if sign >= 0 { "+=" } else { "-=" };
        let line = format!("{} {} ${}", sym, op, bead);
        self.execute_inline(engine, &line)
    }

    pub fn what_if_preview(
        &mut self,
        engine: &mut Engine,
        whole_doc: bool,
    ) -> crate::Result<FrontierDelta> {
        let Some(b) = self.buffers.get(self.active_buffer) else {
            return Err(crate::GlasError::msg("open a document before what-if preview"));
        };
        if b.kind != BufferKind::Document {
            return Err(crate::GlasError::msg("what-if requires a document buffer"));
        }
        let bead = b.bead_id.unwrap_or(0);
        let added: Vec<usize> = if whole_doc {
            b.layout
                .as_ref()
                .map(|l| l.bead_ids.clone())
                .unwrap_or_else(|| vec![bead])
        } else {
            vec![bead]
        };
        let base_lens = if engine.symbol(self.active_lens_expr.trim()).is_some() {
            engine.eval_lens_fast(self.active_lens_expr.trim())?
        } else if self.active_lens_expr.trim().is_empty() {
            return Err(crate::GlasError::msg("no active lens for what-if"));
        } else {
            self.ensure_lens(engine)?;
            self.active_lens.clone()
        };
        let delta = frontier::what_if_delta(engine.data(), &base_lens, &added);
        self.what_if = Some(BrowserWhatIf {
            whole_doc,
            delta: delta.clone(),
        });
        Ok(delta)
    }

    pub fn set_lens_expr(&mut self, engine: &mut Engine, expr: &str) -> crate::Result<()> {
        let expr = expr.trim();
        if expr.is_empty() {
            return Err(crate::GlasError::msg("lens expression cannot be empty"));
        }
        self.active_lens_expr = expr.to_string();
        if engine.symbol(expr).is_some() {
            self.active_sym = expr.to_string();
        }
        self.fallback_lens = None;
        self.lens_dirty = true;
        self.lens_index = None;
        self.what_if = None;
        self.recompute_active(engine)
    }

    /// Evaluate an expression from the empty start-screen address bar.
    /// Direct document references (`@"Title"`) and bead refs (`$id`) open
    /// the continuous reader immediately; all other expressions show a minimal
    /// result/witness buffer.
    pub fn execute_address(
        &mut self,
        engine: &mut Engine,
        raw: &str,
    ) -> crate::Result<Vec<String>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if let Ok(ast) = parser::parse_expr_str(trimmed) {
            match ast {
                Expr::Doc(title) => {
                    let dk = engine.data().resolve_doc_title(&title).ok_or_else(|| {
                        crate::GlasError::msg(format!("no document matches '{}'", title))
                    })?;
                    self.open_document(engine, &dk, None, true)?;
                    return Ok(Vec::new());
                }
                Expr::BeadRef(id) => {
                    if id >= engine.data().len() {
                        return Err(crate::GlasError::msg(format!(
                            "bead ${} does not exist (cartridge has {})",
                            id,
                            engine.data().len()
                        )));
                    }
                    let dk = engine.data().bead(id).doc_key.clone();
                    self.open_document(engine, &dk, Some(id), true)?;
                    return Ok(Vec::new());
                }
                _ => {}
            }
        }
        self.execute_inline(engine, trimmed)
    }

    pub fn execute_inline(&mut self, engine: &mut Engine, raw: &str) -> crate::Result<Vec<String>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if !trimmed.starts_with(':') {
            let first = trimmed.split_whitespace().next().unwrap_or("");
            if matches!(
                first,
                "commit"
                    | "reset"
                    | "save"
                    | "suspend"
                    | "expedition"
                    | "source"
                    | "open"
                    | "help"
            ) {
                return self.execute_inline(engine, &format!(":{}", trimmed));
            }
        }
        if let Some(rest) = trimmed.strip_prefix(':') {
            let mut parts = rest.splitn(2, char::is_whitespace);
            let cmd = parts.next().unwrap_or("").trim();
            let arg = parts.next().unwrap_or("").trim();
            let lines = match cmd {
                "commit" => {
                    engine.persist_symbol_state()?;
                    self.baseline_symbols = engine.export_symbol_state();
                    self.undo_stack.clear();
                    self.redo_stack.clear();
                    vec!["sandbox committed to meta.sqlite".to_string()]
                }
                "reset" => self.reset_to_baseline(engine)?,
                "save" => {
                    let sym = arg.split_whitespace().next().unwrap_or("").trim();
                    if sym.is_empty() {
                        return Err(crate::GlasError::msg("usage: :save <symbol>"));
                    }
                    if self.active_lens_expr.trim().is_empty()
                        || self.active_lens_expr == "__last__"
                    {
                        return Err(crate::GlasError::msg(
                            "cannot save an empty or transient lens expression",
                        ));
                    }
                    self.push_undo(engine);
                    let line = format!("let {} = {}", sym, self.active_lens_expr.trim());
                    let res = engine.execute(&line)?;
                    self.active_sym = sym.to_string();
                    self.lens_dirty = true;
                    self.lens_index = None;
                    self.recompute_active(engine)?;
                    reader::render_run_result(engine, &res)
                }
                "suspend" => {
                    if arg.is_empty() {
                        return Err(crate::GlasError::msg("usage: :suspend <name>"));
                    }
                    let path = self.save_expedition(engine, arg)?;
                    self.request_exit = Some(BrowserExitRequest::Suspend(arg.to_string()));
                    vec![format!("expedition suspended to {}", path.display())]
                }
                "expedition" => {
                    let mut ep = arg.splitn(2, char::is_whitespace);
                    let sub = ep.next().unwrap_or("").trim();
                    let name = ep.next().unwrap_or("").trim();
                    match sub {
                        "save" => {
                            if name.is_empty() {
                                return Err(crate::GlasError::msg(
                                    "usage: :expedition save <name>",
                                ));
                            }
                            let path = self.save_expedition(engine, name)?;
                            vec![format!("expedition saved to {}", path.display())]
                        }
                        "list" => {
                            let names = list_expeditions(&engine.cartridge.dir)?;
                            if names.is_empty() {
                                vec!["(no suspended expeditions)".to_string()]
                            } else {
                                names.into_iter().map(|n| format!("expedition {}", n)).collect()
                            }
                        }
                        _ => {
                            return Err(crate::GlasError::msg(
                                "usage: :expedition save <name> | list",
                            ))
                        }
                    }
                }
                "source" => vec![
                    format!("lens: {}", self.active_lens_expr),
                    format!("symbol: {}", self.active_sym),
                ],
                "open" => {
                    let query = arg.trim_matches('"');
                    let dk = engine.data().resolve_title(query).ok_or_else(|| {
                        crate::GlasError::msg(format!("no document matches '{}'", query))
                    })?;
                    self.open_document(engine, &dk, None, true)?;
                    Vec::new()
                }
                "help" => vec![
                    ":commit · :reset · :save <sym> · :suspend <name> · :expedition save <name>|list · :source · :open <title>"
                        .to_string(),
                ],
                other => {
                    return Err(crate::GlasError::msg(format!(
                        "unknown browser command ':{}'",
                        other
                    )))
                }
            };
            self.last_result_lines = lines.clone();
            return Ok(lines);
        }

        let before_buffer = self.active_buffer;
        let snap = engine.snapshot_working_state();
        let res = engine.execute(trimmed)?;
        self.undo_stack.push(snap);
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        let lines = reader::render_run_result(engine, &res);
        self.last_result_lines = lines.clone();
        self.last_witnesses = engine.last_witnesses().to_vec();
        let mutated = matches!(
            res,
            RunResult::Defined { .. } | RunResult::Cultivated { .. }
        );
        let card_query = matches!(
            res,
            RunResult::Value(_)
                | RunResult::Solved(_)
                | RunResult::Every(_)
                | RunResult::CheckMember(_)
        );
        if self.active_lens_expr == "__last__" {
            match engine.last_value() {
                Some(Value::Crystal(c)) => self.fallback_lens = Some(c.clone()),
                Some(Value::Rotor(r)) => self.fallback_lens = Some(r.to.clone()),
                None => {}
            }
        }
        if mutated {
            self.lens_dirty = true;
            self.lens_index = None;
            self.recompute_active(engine)?;
        }
        if card_query && !lines.is_empty() {
            self.push_jump_current();
            let title = truncate_chars(trimmed, 36);
            self.buffers.push(Buffer::card(
                title,
                lines.clone(),
                engine.last_witnesses().to_vec(),
            ));
            self.active_buffer = self.buffers.len() - 1;
            self.what_if = None;
        }
        let _ = before_buffer;
        Ok(lines)
    }

    // ------------------------------------------------------------------
    // Pickers
    // ------------------------------------------------------------------

    pub fn picker_items(&mut self, engine: &mut Engine, kind: PickerKind) -> crate::Result<Vec<PickerItem>> {
        let mut items = Vec::new();
        match kind {
            PickerKind::Frontier => {
                self.ensure_lens(engine)?;
                if self.active_lens_expr.is_empty() {
                    return Ok(items);
                }
                let report = frontier::sharp_frontier(engine.data(), &self.active_lens, 80);
                for hit in report.hits {
                    let mut item = PickerItem::new(hit.title.clone(), hit.doc_key.clone());
                    item.subtitle = hit
                        .poles
                        .iter()
                        .map(|p| p.label.clone())
                        .collect::<Vec<_>>()
                        .join(" · ");
                    item.doc_key = Some(hit.doc_key.clone());
                    item.bead_id = Some(hit.bead_id);
                    item.preview = engine.data().bead(hit.bead_id).snippet.clone();
                    items.push(item);
                }
            }
            PickerKind::Documents => {
                let data = engine.data();
                for doc_key in &data.centroid_order {
                    let Some(ids) = data.centroids.get(doc_key).map(|c| &c.bead_ids) else {
                        continue;
                    };
                    if let Some(&bid) = ids.first() {
                        let b = data.bead(bid);
                        let mut item = PickerItem::new(b.title.clone(), doc_key.clone());
                        item.doc_key = Some(doc_key.clone());
                        item.bead_id = Some(bid);
                        if let Some(y) = b.year {
                            item.subtitle = y.to_string();
                        }
                        item.preview = b.snippet.clone();
                        items.push(item);
                    }
                }
            }
            PickerKind::Symbols => {
                let data = engine.data();
                let mut names = engine.symbol_names();
                names.extend(engine.lens_names());
                names.sort();
                names.dedup();
                for name in names {
                    let mut item = PickerItem::new(name.clone(), name.clone());
                    if let Some(sym) = engine.symbol(&name) {
                        item.subtitle = sym.kind_label().to_string();
                    } else {
                        item.subtitle = "lens".to_string();
                    }
                    let mut previews = Vec::new();
                    for p in engine.poles_for(&name) {
                        if p.bead_id < data.len() {
                            let b = data.bead(p.bead_id);
                            if let Ok(t) = engine.bead_full_text(p.bead_id) {
                                previews.push(format!("{}: {}", b.title, truncate_chars(&t, 180)));
                            } else {
                                previews.push(b.title.clone());
                            }
                            if previews.len() >= 5 {
                                break;
                            }
                        }
                    }
                    item.preview = previews.join("\n");
                    items.push(item);
                }
            }
            PickerKind::Buffers => {
                for (idx, b) in self.buffers.iter().enumerate() {
                    let mut item = PickerItem::new(b.title.clone(), idx.to_string());
                    item.subtitle = match b.kind {
                        BufferKind::Frontier => "frontier".to_string(),
                        BufferKind::Document => "document".to_string(),
                        BufferKind::Card => "card".to_string(),
                    };
                    item.preview = b
                        .layout
                        .as_ref()
                        .map(|l| {
                            l.lines
                                .iter()
                                .take(20)
                                .map(|line| line.text.as_str())
                                .collect::<Vec<_>>()
                                .join("\n")
                        })
                        .unwrap_or_else(|| b.card_lines.join("\n"));
                    items.push(item);
                }
            }
            PickerKind::Expeditions => {
                for name in list_expeditions(&engine.cartridge.dir)? {
                    let mut item = PickerItem::new(name.clone(), name.clone());
                    item.subtitle = "suspended".to_string();
                    item.preview = "Enter resume · s suspend current here · d delete".to_string();
                    items.push(item);
                }
            }
            PickerKind::Staging => {
                let (path, staged) = read_latest_staging(&engine.cartridge.dir)?;
                self.staging_path = Some(path);
                for (doc_key, title, preview) in staged {
                    let mut item = PickerItem::new(title.clone(), doc_key.clone());
                    item.doc_key = Some(doc_key);
                    item.preview = preview;
                    items.push(item);
                }
            }
        }
        Ok(items)
    }

    pub fn accept_picker_item(
        &mut self,
        engine: &mut Engine,
        kind: PickerKind,
        item: &PickerItem,
    ) -> crate::Result<Option<String>> {
        match kind {
            PickerKind::Frontier | PickerKind::Documents => {
                if let Some(doc_key) = item.doc_key.as_deref() {
                    self.open_document(engine, doc_key, item.bead_id, true)?;
                }
                Ok(None)
            }
            PickerKind::Symbols => {
                self.set_lens_expr(engine, &item.id)?;
                Ok(None)
            }
            PickerKind::Buffers => {
                let idx: usize = item.id.parse().unwrap_or(0);
                self.switch_buffer(engine, idx)?;
                Ok(None)
            }
            PickerKind::Expeditions => Ok(Some(item.id.clone())),
            PickerKind::Staging => Ok(None),
        }
    }

    pub fn symbol_detail_card(&mut self, engine: &Engine, name: &str) -> Vec<String> {
        let mut lines = vec![format!("▸ {}", name)];
        let data = engine.data();
        let poles = engine.poles_for(name);
        if poles.is_empty() {
            lines.push("  (no constituent poles)".to_string());
        } else {
            let mut seen = BTreeSet::new();
            for p in poles {
                if p.bead_id < data.len() {
                    let b = data.bead(p.bead_id);
                    if seen.insert(b.doc_key.clone()) {
                        lines.push(format!("  {}  {}", if p.polarity > 0 { "+" } else { "-" }, b.title));
                    }
                }
            }
        }
        lines
    }

    pub fn ingest_staging(&mut self, engine: &mut Engine, picker: &PickerState) -> crate::Result<Vec<String>> {
        let Some(path) = self.staging_path.as_deref() else {
            return Err(crate::GlasError::msg("no staged crawl found"));
        };
        let selected: BTreeSet<String> = picker
            .marked
            .iter()
            .filter_map(|idx| picker.items.get(*idx))
            .filter_map(|item| item.doc_key.clone())
            .collect();
        if selected.is_empty() {
            return Err(crate::GlasError::msg("no staged documents selected"));
        }
        let lines = ingest_selected_staged(path, &selected)?;
        let picked = path.with_file_name("picked.jsonl");
        fs::write(&picked, lines.join("\n"))?;
        let n = crate::ingest::ingest_path_with_options(&picked, &engine.cartridge.dir, None, false)?;
        let _ = fs::remove_file(&picked);
        engine.reload_cartridge()?;
        self.lens_dirty = true;
        self.lens_index = None;
        self.recompute_active(engine)?;
        Ok(vec![format!("ingested {} bead(s)", n)])
    }

    // ------------------------------------------------------------------
    // Persistence
    // ------------------------------------------------------------------

    pub fn save_expedition(&self, engine: &Engine, name: &str) -> crate::Result<PathBuf> {
        let safe = reader::safe_expedition_name(name)?;
        let path = reader::expedition_path(&engine.cartridge.dir, &safe)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let persisted_buffers = self
            .buffers
            .iter()
            .map(|b| PersistedBuffer {
                kind: b.kind.clone(),
                title: b.title.clone(),
                doc_key: b.doc_key.clone(),
                bead_id: b.bead_id,
                scroll_line: if b.kind == BufferKind::Frontier {
                    b.selection
                } else {
                    b.scroll_line
                },
                card_lines: b.card_lines.clone(),
            })
            .collect();
        let exp = AppExpeditionFile {
            version: APP_EXPEDITION_VERSION,
            name: safe,
            active_lens_expr: self.active_lens_expr.clone(),
            active_sym: self.active_sym.clone(),
            mode: self.mode,
            baseline: self.baseline_symbols.clone(),
            sandbox: engine.export_symbol_state(),
            buffers: persisted_buffers,
            active_buffer: self.active_buffer,
            jump_back: self.jump_back.clone(),
            jump_forward: self.jump_forward.clone(),
            counterfactual: self.counterfactual_baseline,
            zen: self.zen,
        };
        let json = serde_json::to_string_pretty(&exp)?;
        let tmp = path.with_extension("json.tmp");
        fs::write(&tmp, json)?;
        fs::rename(&tmp, &path)?;
        Ok(path)
    }

    pub fn load_expedition(
        engine: &mut Engine,
        cartridge_dir: &Path,
        name: &str,
        width: usize,
    ) -> crate::Result<Self> {
        let path = reader::expedition_path(cartridge_dir, name)?;
        let text = fs::read_to_string(&path).map_err(|e| {
            crate::GlasError::msg(format!("failed to read expedition '{}': {}", name, e))
        })?;
        let exp: AppExpeditionFile = serde_json::from_str(&text)?;
        if exp.version != APP_EXPEDITION_VERSION {
            return Err(crate::GlasError::msg(format!(
                "unsupported expedition version {}",
                exp.version
            )));
        }
        let pre_browser = engine.snapshot_working_state();
        engine.begin_sandbox_scope()?;
        engine.import_symbol_state(&exp.sandbox)?;
        let fallback_lens = None;
        let lens = if exp.active_lens_expr.trim().is_empty() {
            fallback_crystal_from_core(CrystalCore::default())
        } else {
            reader::eval_lens_expr(engine, &exp.active_lens_expr, &fallback_lens)?
        };
        let mut buffers = Vec::new();
        for pb in exp.buffers {
            match pb.kind {
                BufferKind::Document => {
                    if let Some(dk) = pb.doc_key.as_deref() {
                        if let Ok(layout) = DocumentLayout::build_minimal(engine, dk, {
                            let has_rail = true;
                            Self::text_measure(width, exp.zen, has_rail)
                        }) {
                            let bead = pb
                                .bead_id
                                .filter(|id| layout.bead_ids.contains(id))
                                .unwrap_or(layout.bead_ids[0]);
                            let mut b = Buffer::document(dk.to_string(), pb.title, layout, bead);
                            let max_line = b
                                .layout
                                .as_ref()
                                .map(|l| l.lines.len().saturating_sub(1))
                                .unwrap_or(0);
                            b.scroll_line = pb.scroll_line.min(max_line);
                            buffers.push(b);
                        }
                    }
                }
                BufferKind::Frontier => {
                    let hits = if exp.active_lens_expr.trim().is_empty() {
                        Vec::new()
                    } else {
                        frontier::sharp_frontier(engine.data(), &lens, 60).hits
                    };
                    let mut b = Buffer::frontier(pb.title, hits);
                    b.selection = pb.scroll_line.min(b.frontier_hits.len().saturating_sub(1));
                    b.scroll_line = b.selection;
                    buffers.push(b);
                }
                BufferKind::Card => {
                    let mut b = Buffer::card(pb.title, pb.card_lines, Vec::new());
                    b.scroll_line = pb.scroll_line.min(b.card_lines.len().saturating_sub(1));
                    buffers.push(b);
                }
            }
        }
        let active_buffer = exp.active_buffer.min(buffers.len().saturating_sub(1));
        let mut app = BrowserApp {
            width,
            active_lens_expr: exp.active_lens_expr,
            active_sym: exp.active_sym,
            active_lens: lens,
            mode: exp.mode,
            buffers,
            active_buffer,
            jump_back: exp.jump_back,
            jump_forward: exp.jump_forward,
            baseline_symbols: exp.baseline,
            counterfactual_baseline: exp.counterfactual,
            zen: exp.zen,
            split_with: None,
            what_if: None,
            last_result_lines: Vec::new(),
            last_witnesses: Vec::new(),
            request_exit: None,
            start_address: false,
            staging_path: None,
            pre_browser: Some(pre_browser),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            fallback_lens,
            lens_index: None,
            lens_dirty: exp.counterfactual,
        };
        if app.buffers.is_empty() {
            app.start_address = true;
            if engine.symbol("me").is_some() {
                app.active_lens_expr = "me".to_string();
                app.active_sym = "me".to_string();
            }
        } else {
            app.recompute_active(engine)?;
        }
        Ok(app)
    }

    pub fn discard(mut self, engine: &mut Engine) {
        if let Some(snap) = self.pre_browser.take() {
            engine.restore_working_state(snap);
        }
    }

    pub fn commit(mut self, engine: &mut Engine) -> crate::Result<()> {
        engine.persist_symbol_state()?;
        if let Some(snap) = self.pre_browser.take() {
            engine.restore_working_state(snap);
        }
        engine.reload_persistent_symbols()?;
        self.baseline_symbols = engine.export_symbol_state();
        Ok(())
    }

    pub fn suspend(mut self, engine: &mut Engine, name: &str) -> crate::Result<PathBuf> {
        let path = self.save_expedition(engine, name)?;
        if let Some(snap) = self.pre_browser.take() {
            engine.restore_working_state(snap);
        }
        Ok(path)
    }

    pub fn delete_expedition(cartridge_dir: &Path, name: &str) -> crate::Result<()> {
        let path = reader::expedition_path(cartridge_dir, name)?;
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Staging helpers
// ---------------------------------------------------------------------------

fn latest_staging_dir(cartridge_dir: &Path) -> Option<PathBuf> {
    let dir = cartridge_dir.join("staging");
    let mut best: Option<(u64, PathBuf)> = None;
    for entry in fs::read_dir(&dir).ok()? {
        let entry = entry.ok()?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let staged = path.join("staged.jsonl");
        if !staged.exists() || fs::metadata(&staged).map(|m| m.len() == 0).unwrap_or(true) {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let key = name.parse::<u64>().unwrap_or(0);
        if best.as_ref().map(|(k, _)| key > *k).unwrap_or(true) {
            best = Some((key, path));
        }
    }
    best.map(|(_, p)| p)
}

fn read_latest_staging(cartridge_dir: &Path) -> crate::Result<(PathBuf, Vec<(String, String, String)>)> {
    let dir = latest_staging_dir(cartridge_dir)
        .ok_or_else(|| crate::GlasError::msg("no staged crawl found"))?;
    let path = dir.join("staged.jsonl");
    let text = fs::read_to_string(&path)?;
    let mut seen: BTreeMap<String, (String, String)> = BTreeMap::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            let doc_key = v
                .get("doc_key")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            if doc_key.is_empty() {
                continue;
            }
            let title = v
                .get("title")
                .and_then(|x| x.as_str())
                .unwrap_or(&doc_key)
                .to_string();
            let preview = v
                .get("full_text")
                .and_then(|x| x.as_str())
                .map(|t| truncate_chars(t, 240))
                .unwrap_or_default();
            seen.entry(doc_key).or_insert((title, preview));
        }
    }
    let items = seen
        .into_iter()
        .map(|(key, (title, preview))| (key, title, preview))
        .collect();
    Ok((path, items))
}

fn ingest_selected_staged(path: &Path, selected: &BTreeSet<String>) -> crate::Result<Vec<String>> {
    let text = fs::read_to_string(path)?;
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
            if let Some(dk) = v.get("doc_key").and_then(|x| x.as_str()) {
                if selected.contains(dk) {
                    out.push(line.to_string());
                }
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Browser TUI
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum UiMode {
    Address,
    Normal,
    Space,
    Picker,
    Composer,
    ExitPrompt,
    SuspendName,
    CtrlW,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum UiOverlay {
    None,
    WhatIf,
    Provenance,
}

struct UiState {
    mode: UiMode,
    picker: Option<PickerState>,
    composer: String,
    composer_history: Vec<String>,
    composer_hist_idx: Option<usize>,
    drawer: Option<Vec<String>>,
    overlay: UiOverlay,
    exit_suspend: bool,
    suspend_name: String,
    no_color: bool,
    page_height: usize,
}

impl UiState {
    fn new(start_address: bool) -> Self {
        UiState {
            mode: if start_address {
                UiMode::Address
            } else {
                UiMode::Normal
            },
            picker: None,
            composer: String::new(),
            composer_history: Vec::new(),
            composer_hist_idx: None,
            drawer: None,
            overlay: UiOverlay::None,
            exit_suspend: false,
            suspend_name: String::new(),
            no_color: std::env::var_os("NO_COLOR").is_some(),
            page_height: 24,
        }
    }
}

fn open_picker(
    app: &mut BrowserApp,
    ui: &mut UiState,
    engine: &mut Engine,
    kind: PickerKind,
) -> crate::Result<()> {
    let items = match app.picker_items(engine, kind) {
        Ok(items) => items,
        Err(e) => {
            ui.mode = UiMode::Normal;
            ui.drawer = Some(vec![format!("! {}", e)]);
            return Ok(());
        }
    };
    let mut p = PickerState::new(kind, items);
    p.update_preview(engine);
    ui.picker = Some(p);
    ui.mode = UiMode::Picker;
    Ok(())
}

fn brace_balance_delta(input: &str) -> i32 {
    let mut bal = 0i32;
    let mut quote: Option<char> = None;
    let mut escape = false;
    for ch in input.chars() {
        if let Some(q) = quote {
            if escape {
                escape = false;
                continue;
            }
            if ch == '\\' {
                escape = true;
                continue;
            }
            if ch == q {
                quote = None;
            }
            continue;
        }
        match ch {
            '"' | '\'' => quote = Some(ch),
            '{' => bal += 1,
            '}' => bal -= 1,
            _ => {}
        }
    }
    bal
}

fn completion_candidates(engine: &Engine) -> Vec<String> {
    let mut out = Vec::new();
    for c in [
        ":commit",
        ":reset",
        ":save",
        ":suspend",
        ":expedition",
        ":source",
        ":open",
        ":help",
    ] {
        out.push(c.to_string());
    }
    for name in engine.completion_names() {
        out.push(name);
    }
    for doc_key in &engine.data().centroid_order {
        if let Some(&bid) = engine
            .data()
            .centroids
            .get(doc_key)
            .and_then(|c| c.bead_ids.first())
        {
            out.push(format!("@\"{}\"", engine.data().bead(bid).title));
        }
    }
    out
}

fn complete_composer(engine: &Engine, input: &str) -> String {
    let token_start = input
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_whitespace() || *c == '(' || *c == ',' || *c == '[')
        .map(|(i, c)| i + c.len_utf8())
        .unwrap_or(0);
    let prefix = &input[token_start..];
    if prefix.is_empty() {
        return input.to_string();
    }
    let candidates = completion_candidates(engine);
    let matches: Vec<&String> = candidates
        .iter()
        .filter(|c| c.to_lowercase().starts_with(&prefix.to_lowercase()))
        .collect();
    if matches.is_empty() {
        return input.to_string();
    }
    let first = matches[0];
    if matches.len() == 1 {
        return format!("{}{}", &input[..token_start], first);
    }
    let mut common = first.clone();
    for m in matches.iter().skip(1) {
        let mut i = 0;
        for (a, b) in common.chars().zip(m.chars()) {
            if a == b {
                i += a.len_utf8();
            } else {
                break;
            }
        }
        common.truncate(i);
    }
    if common.len() > prefix.len() {
        format!("{}{}", &input[..token_start], common)
    } else {
        format!("{}{}", &input[..token_start], first)
    }
}

fn render_document_pane(
    frame: &mut Frame<'_>,
    area: Rect,
    _app: &BrowserApp,
    buf: &Buffer,
    active: bool,
    no_color: bool,
) {
    let Some(layout) = &buf.layout else {
        return;
    };
    let measure = layout
        .lines
        .iter()
        .map(|l| l.text.chars().count())
        .max()
        .unwrap_or(40)
        .min(area.width as usize);
    let pad = ((area.width as usize).saturating_sub(measure + 2)) / 2;
    let inner = Rect {
        x: area.x + pad as u16,
        y: area.y,
        width: area.width.saturating_sub(pad as u16 * 2),
        height: area.height,
    };
    let height = inner.height as usize;
    let start = buf.scroll_line.min(layout.lines.len().saturating_sub(1));
    let end = (start + height).min(layout.lines.len());
    let active_bead = if active { buf.bead_id } else { None };
    let accent = if no_color {
        Style::default().add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(Color::Cyan)
    };
    let mut lines = Vec::new();
    for line in layout.lines[start..end].iter() {
        if line.text.is_empty() {
            lines.push(TuiLine::from(""));
            continue;
        }
        let marker = if active_bead == line.bead_id {
            Span::styled("│ ", accent)
        } else {
            Span::raw("  ")
        };
        let style = if active && active_bead == line.bead_id {
            Style::default()
        } else if active {
            Style::default()
        } else {
            Style::default().add_modifier(Modifier::DIM)
        };
        lines.push(TuiLine::from(vec![marker, Span::styled(line.text.clone(), style)]));
    }
    if lines.is_empty() {
        lines.push(TuiLine::from(""));
    }
    let paragraph = Paragraph::new(lines).wrap(Wrap { trim: false });
    frame.render_widget(paragraph, inner);
}

fn render_side_rail(frame: &mut Frame<'_>, area: Rect, app: &BrowserApp) {
    let Some(buf) = app.active_buffer() else {
        return;
    };
    let mut lines: Vec<TuiLine> = Vec::new();
    let lens = if app.active_lens_expr.is_empty() {
        "—"
    } else {
        app.active_lens_expr.as_str()
    };
    lines.push(TuiLine::from(Span::styled(
        format!("◉ {}", lens),
        Style::default().add_modifier(Modifier::BOLD),
    )));
    lines.push(TuiLine::from(""));
    lines.push(TuiLine::from(Span::styled(
        "behind",
        Style::default().add_modifier(Modifier::DIM),
    )));
    for p in buf.behind.iter().take(3) {
        lines.push(TuiLine::from(p.label.clone()));
    }
    if buf.behind.is_empty() {
        lines.push(TuiLine::from(Span::styled(
            "—",
            Style::default().add_modifier(Modifier::DIM),
        )));
    }
    lines.push(TuiLine::from(""));
    lines.push(TuiLine::from(Span::styled(
        "ahead",
        Style::default().add_modifier(Modifier::DIM),
    )));
    for (idx, hit) in buf.periphery.iter().take(5).enumerate() {
        let mark = if hit.diff_added { "+" } else { " " };
        let poles = hit
            .poles
            .iter()
            .map(|p| p.label.clone())
            .collect::<Vec<_>>()
            .join(" · ");
        lines.push(TuiLine::from(vec![
            Span::styled(
                format!("{} {}", idx + 1, mark),
                Style::default().add_modifier(Modifier::DIM),
            ),
            Span::raw(truncate_chars(&hit.title, 25)),
        ]));
        if !poles.is_empty() {
            lines.push(TuiLine::from(Span::styled(
                format!("   {}", truncate_chars(&poles, 27)),
                Style::default().add_modifier(Modifier::DIM),
            )));
        }
    }
    if !buf.dropped.is_empty() {
        lines.push(TuiLine::from(""));
        for hit in buf.dropped.iter().take(2) {
            lines.push(TuiLine::from(Span::styled(
                format!("- {}", truncate_chars(&hit.title, 27)),
                Style::default().add_modifier(Modifier::DIM),
            )));
        }
    }
    frame.render_widget(Paragraph::new(lines), area);
}

fn render_frontier_pane(frame: &mut Frame<'_>, area: Rect, buf: &Buffer, active: bool) {
    let mut lines = Vec::new();
    for (idx, hit) in buf.frontier_hits.iter().enumerate() {
        let selected = active && idx == buf.selection;
        let poles = hit
            .poles
            .iter()
            .map(|p| p.label.clone())
            .collect::<Vec<_>>()
            .join(" · ");
        let text = format!(
            "{:>2}  {}    {}",
            idx + 1,
            truncate_chars(&hit.title, 40),
            truncate_chars(&poles, 36)
        );
        let style = if selected {
            Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED)
        } else {
            Style::default()
        };
        lines.push(TuiLine::from(Span::styled(text, style)));
    }
    if lines.is_empty() {
        lines.push(TuiLine::from(Span::styled(
            "no sharp frontier intersections",
            Style::default().add_modifier(Modifier::DIM),
        )));
    }
    let pad = (area.height.saturating_sub(lines.len() as u16)) / 5;
    let inner = Rect {
        x: area.x + 3.min(area.width.saturating_sub(1)),
        y: area.y + pad,
        width: area.width.saturating_sub(6),
        height: area.height.saturating_sub(pad),
    };
    frame.render_widget(Paragraph::new(lines), inner);
}

fn strip_score_token(text: &str) -> String {
    let parts: Vec<&str> = text.split_whitespace().collect();
    if parts.len() > 1
        && parts
            .last()
            .and_then(|s| s.parse::<f32>().ok())
            .is_some()
    {
        parts[..parts.len() - 1].join(" ")
    } else {
        text.to_string()
    }
}

fn render_card_pane(frame: &mut Frame<'_>, area: Rect, buf: &Buffer, active: bool) {
    let inner = Rect {
        x: area.x + 2.min(area.width.saturating_sub(1)),
        width: area.width.saturating_sub(4),
        ..area
    };
    if !buf.card_witnesses.is_empty() {
        let mut lines = Vec::new();
        let max_w = inner.width as usize;
        for (idx, w) in buf.card_witnesses.iter().take(4).enumerate() {
            let selected = active && idx == buf.selection;
            let poles = w
                .provenance
                .iter()
                .map(|p| strip_score_token(p))
                .collect::<Vec<_>>()
                .join(" · ");
            let title = truncate_chars(&w.title, max_w.saturating_sub(18));
            let text = if poles.is_empty() {
                format!("{}  {}", idx + 1, title)
            } else {
                format!("{}  {}    {}", idx + 1, title, truncate_chars(&poles, 34))
            };
            let style = if selected {
                Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED)
            } else {
                Style::default()
            };
            lines.push(TuiLine::from(Span::styled(text, style)));
        }
        let pad = (area.height.saturating_sub(lines.len() as u16)) / 5;
        let list_area = Rect {
            y: inner.y + pad,
            height: inner.height.saturating_sub(pad),
            ..inner
        };
        frame.render_widget(Paragraph::new(lines), list_area);
        return;
    }
    let start = buf.scroll_line.min(buf.card_lines.len().saturating_sub(1));
    let lines: Vec<TuiLine> = buf
        .card_lines
        .iter()
        .skip(start)
        .take(area.height as usize)
        .map(|l| TuiLine::from(l.clone()))
        .collect();
    frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), inner);
}

fn render_picker_modal(
    frame: &mut Frame<'_>,
    area: Rect,
    _app: &BrowserApp,
    ui: &UiState,
    _engine: &Engine,
) {
    let Some(picker) = ui.picker.as_ref() else {
        return;
    };
    let w = (area.width.saturating_sub(8)).min(112).max(40);
    let h = (area.height.saturating_sub(4)).min(24).max(8);
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    let rect = Rect { x, y, width: w, height: h };
    frame.render_widget(Clear, rect);
    let rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1), Constraint::Min(1)])
        .split(rect);
    let title = format!("{}  /  {}", picker.kind.label(), picker.query);
    frame.render_widget(
        Paragraph::new(TuiLine::from(Span::styled(
            title,
            Style::default().add_modifier(Modifier::BOLD),
        ))),
        rows[0],
    );
    frame.render_widget(
        Paragraph::new(Span::styled(
            "─".repeat(rect.width as usize),
            Style::default().add_modifier(Modifier::DIM),
        )),
        rows[1],
    );
    let body = rows[2];
    let left_w = if body.width >= 80 {
        body.width * 45 / 100
    } else {
        body.width
    };
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Length(left_w), Constraint::Min(0)])
        .split(body);
    let list_h = cols[0].height as usize;
    let selected_pos = picker.selected;
    let start = selected_pos.saturating_sub(list_h / 2);
    let mut list_lines = Vec::new();
    for (pos, &orig_idx) in picker.filtered.iter().enumerate().skip(start).take(list_h) {
        let item = &picker.items[orig_idx];
        let mark = if picker.kind == PickerKind::Staging {
            if picker.marked.contains(&orig_idx) {
                "[x] "
            } else {
                "[ ] "
            }
        } else {
            ""
        };
        let sub = if item.subtitle.is_empty() {
            String::new()
        } else {
            format!("  {}", item.subtitle)
        };
        let max_title = cols[0].width as usize;
        let text = format!(
            "{}{}{}",
            mark,
            truncate_chars(&format!("{}{}", item.title, sub), max_title.saturating_sub(4)),
            if pos == selected_pos { "" } else { "" }
        );
        let style = if pos == selected_pos {
            Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED)
        } else {
            Style::default()
        };
        list_lines.push(TuiLine::from(Span::styled(text, style)));
    }
    frame.render_widget(Paragraph::new(list_lines), cols[0]);
    if cols[1].width > 4 {
        let right = Rect {
            x: cols[1].x + 2,
            width: cols[1].width.saturating_sub(2),
            ..cols[1]
        };
        let preview = picker.preview.clone();
        let lines: Vec<TuiLine> = preview
            .lines()
            .take(right.height as usize)
            .map(|l| TuiLine::from(l.to_string()))
            .collect();
        frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), right);
    }
}

fn draw_browser(frame: &mut Frame<'_>, app: &BrowserApp, ui: &UiState, engine: &Engine) {
    let area = frame.area();
    if ui.mode == UiMode::Address && app.buffers.is_empty() {
        frame.render_widget(Clear, area);
        let max_w = area.width.saturating_sub(8).min(76).max(20);
        let x = area.x + (area.width.saturating_sub(max_w)) / 2;
        let y = area.y + area.height / 2;
        let line_area = Rect {
            x,
            y,
            width: max_w,
            height: 1,
        };
        let input = format!("> {}", ui.composer.replace('\n', " "));
        frame.render_widget(Paragraph::new(input), line_area);
        let cursor_x = x
            .saturating_add(2)
            .saturating_add(ui.composer.chars().count() as u16)
            .min(x.saturating_add(max_w.saturating_sub(1)));
        frame.set_cursor_position((cursor_x, y));
        return;
    }
    let composer_lines = if ui.mode == UiMode::Composer {
        (ui.composer.lines().count().max(1).min(6)) as u16
    } else {
        0
    };
    let drawer_lines = ui
        .drawer
        .as_ref()
        .map(|d| d.len().min(2) as u16)
        .unwrap_or(0);
    let strip_len = if app.buffers.len() > 1 { 1 } else { 0 };
    let mut constraints = Vec::new();
    if strip_len > 0 {
        constraints.push(Constraint::Length(strip_len));
    }
    constraints.push(Constraint::Min(1));
    if drawer_lines > 0 {
        constraints.push(Constraint::Length(drawer_lines));
    }
    if composer_lines > 0 {
        constraints.push(Constraint::Length(composer_lines));
    }
    constraints.push(Constraint::Length(1));
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(area);
    let mut idx = 0usize;
    let strip_area = if strip_len > 0 {
        let a = chunks[idx];
        idx += 1;
        Some(a)
    } else {
        None
    };
    let main_area = chunks[idx];
    idx += 1;
    let drawer_area = if drawer_lines > 0 {
        let a = chunks[idx];
        idx += 1;
        Some(a)
    } else {
        None
    };
    let composer_area = if composer_lines > 0 {
        let a = chunks[idx];
        idx += 1;
        Some(a)
    } else {
        None
    };
    let status_area = chunks[idx];

    if let Some(a) = strip_area {
        let mut spans: Vec<Span> = Vec::new();
        for (i, b) in app.buffers.iter().enumerate() {
            let label = format!("{} {}", i + 1, truncate_chars(&b.title, 28));
            let style = if i == app.active_buffer {
                Style::default().add_modifier(Modifier::BOLD)
            } else {
                Style::default().add_modifier(Modifier::DIM)
            };
            spans.push(Span::styled(label, style));
            spans.push(Span::raw("   "));
        }
        frame.render_widget(Paragraph::new(TuiLine::from(spans)), a);
    }

    if let Some(buf) = app.buffers.get(app.active_buffer) {
        if app.split_with.is_some()
            && app
                .split_with
                .and_then(|i| app.buffers.get(i))
                .is_some()
            && area.width >= 80
        {
            let split = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
                .split(main_area);
            render_buffer_area(frame, split[0], app, buf, true, ui.no_color, engine);
            if let Some(other_idx) = app.split_with {
                if let Some(other) = app.buffers.get(other_idx) {
                    render_buffer_area(frame, split[1], app, other, false, ui.no_color, engine);
                }
            }
        } else {
            render_buffer_area(frame, main_area, app, buf, true, ui.no_color, engine);
        }
    } else {
        let hint = Paragraph::new("").alignment(Alignment::Center);
        frame.render_widget(hint, main_area);
    }

    if let Some(a) = drawer_area {
        if let Some(lines) = &ui.drawer {
            let rendered: Vec<TuiLine> = lines
                .iter()
                .take(2)
                .map(|l| TuiLine::from(Span::styled(l.clone(), Style::default().add_modifier(Modifier::DIM))))
                .collect();
            frame.render_widget(Paragraph::new(rendered).wrap(Wrap { trim: false }), a);
        }
    }

    if let Some(a) = composer_area {
        let mut lines = Vec::new();
        for (idx, line) in ui.composer.lines().enumerate() {
            let prefix = if idx == 0 { "› " } else { "· " };
            lines.push(TuiLine::from(format!("{}{}", prefix, line)));
        }
        if ui.composer.is_empty() {
            lines.push(TuiLine::from("› "));
        }
        frame.render_widget(Paragraph::new(lines), a);
    }

    // Statusline
    if ui.mode == UiMode::ExitPrompt {
        frame.render_widget(
            Paragraph::new(Span::styled(
                "uncommitted sandbox edits  [c]ommit  [s]uspend  [d]iscard  [Esc] stay",
                Style::default().add_modifier(Modifier::BOLD),
            )),
            status_area,
        );
        return;
    }
    if ui.mode == UiMode::SuspendName {
        let name = if ui.suspend_name.is_empty() {
            "expedition name: "
        } else {
            ui.suspend_name.as_str()
        };
        frame.render_widget(
            Paragraph::new(format!("expedition name: {}", name.trim_start_matches("expedition name: "))),
            status_area,
        );
        return;
    }
    let mode_badge = match ui.mode {
        UiMode::Composer => "ALG",
        UiMode::Picker => "PICK",
        _ => "NOR",
    };
    let mut left = vec![
        Span::styled(
            mode_badge,
            Style::default().add_modifier(Modifier::BOLD),
        ),
        Span::raw("  "),
    ];
    if !app.active_lens_expr.is_empty() {
        left.push(Span::raw(format!("◉ {}  ", app.active_lens_expr)));
    }
    if app.counterfactual_baseline {
        left.push(Span::styled(
            "[baseline]",
            Style::default().add_modifier(Modifier::BOLD),
        ));
    } else {
        let (added, removed) = app.sandbox_diff_counts(engine);
        if added > 0 || removed > 0 {
            left.push(Span::styled(
                format!("sandbox +{}", added),
                Style::default().add_modifier(Modifier::DIM),
            ));
        }
    }
    let mut right = Vec::new();
    if let Some(buf) = app.buffers.get(app.active_buffer) {
        match buf.kind {
            BufferKind::Document => {
                if let (Some(layout), Some(bead)) = (&buf.layout, buf.bead_id) {
                    if let Some((ord, total)) = layout.bead_ordinal(bead) {
                        right.push(Span::raw(format!("{}/{}", ord, total)));
                    }
                }
            }
            BufferKind::Frontier => {
                if !buf.frontier_hits.is_empty() {
                    right.push(Span::raw(format!(
                        "{}/{}",
                        buf.selection + 1,
                        buf.frontier_hits.len()
                    )));
                }
            }
            BufferKind::Card => {}
        }
    }
    if app.mode != PeripheryMode::Horizon {
        right.push(Span::raw(format!("  {}", app.mode.as_str())));
    }
    let left_width: usize = left.iter().map(|s| s.content.chars().count()).sum();
    let right_width: usize = right.iter().map(|s| s.content.chars().count()).sum();
    let gap = (status_area.width as usize)
        .saturating_sub(left_width + right_width)
        .min(4)
        .max(1);
    let mut status_spans = left;
    status_spans.push(Span::raw(" ".repeat(gap)));
    status_spans.extend(right);
    frame.render_widget(Paragraph::new(TuiLine::from(status_spans)), status_area);

    if ui.mode == UiMode::Space {
        let hint = "f frontier  o open  s symbols  b buffers  e expeditions  c staging  d delta  p behind  z zen  w split";
        let w = (hint.len() as u16).min(area.width);
        let h = 1u16;
        if area.height > 2 {
            let rect = Rect {
                x: area.x + area.width.saturating_sub(w),
                y: status_area.y.saturating_sub(1),
                width: w,
                height: h,
            };
            frame.render_widget(Clear, rect);
            frame.render_widget(
                Paragraph::new(Span::styled(
                    truncate_chars(hint, w as usize),
                    Style::default().add_modifier(Modifier::DIM),
                )),
                rect,
            );
        }
    }

    if ui.overlay == UiOverlay::WhatIf {
        if let Some(w) = &app.what_if {
            let rect = centered_modal(area, 76, 16);
            frame.render_widget(Clear, rect);
            let mut lines = vec![
                TuiLine::from(Span::styled(
                    "what-if delta",
                    Style::default().add_modifier(Modifier::BOLD),
                )),
                TuiLine::from(""),
                TuiLine::from(format!(
                    "+{} new frontier   +{} previously distant unlocked",
                    w.delta.new_frontier_count, w.delta.wall_unlocked_count
                )),
            ];
            for hit in w.delta.new_frontier.iter().take(5) {
                let poles = hit
                    .poles
                    .iter()
                    .map(|p| p.label.clone())
                    .collect::<Vec<_>>()
                    .join(" · ");
                lines.push(TuiLine::from(format!("+ {}    {}", hit.title, poles)));
            }
            for wall in w.delta.wall_unlocked.iter().take(3) {
                lines.push(TuiLine::from(Span::styled(
                    format!("+ {}", wall.title),
                    Style::default().add_modifier(Modifier::DIM),
                )));
            }
            lines.push(TuiLine::from(""));
            lines.push(TuiLine::from(Span::styled(
                "Esc dismiss",
                Style::default().add_modifier(Modifier::DIM),
            )));
            frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), rect);
        }
    } else if ui.overlay == UiOverlay::Provenance {
        if let Some(buf) = app.active_buffer() {
            let rect = centered_modal(area, 76, 16);
            frame.render_widget(Clear, rect);
            let mut lines = vec![
                TuiLine::from(Span::styled(
                    "behind",
                    Style::default().add_modifier(Modifier::BOLD),
                )),
                TuiLine::from(""),
            ];
            for (idx, p) in buf.behind.iter().enumerate() {
                let excerpt = p
                    .bead_id
                    .and_then(|id| engine.bead_full_text(id).ok())
                    .map(|t| truncate_chars(&t, 240))
                    .unwrap_or_default();
                lines.push(TuiLine::from(format!(
                    "{}  {}  {}",
                    idx + 1,
                    p.label,
                    excerpt
                )));
            }
            if buf.behind.is_empty() {
                lines.push(TuiLine::from(Span::styled(
                    "no constituent pole anchors",
                    Style::default().add_modifier(Modifier::DIM),
                )));
            }
            lines.push(TuiLine::from(""));
            lines.push(TuiLine::from(Span::styled(
                "1..3 jump to constituent passage   Esc dismiss",
                Style::default().add_modifier(Modifier::DIM),
            )));
            frame.render_widget(Paragraph::new(lines).wrap(Wrap { trim: false }), rect);
        }
    } else if ui.mode == UiMode::Picker {
        render_picker_modal(frame, area, app, ui, engine);
    }
}

fn centered_modal(area: Rect, max_w: u16, max_h: u16) -> Rect {
    let w = area.width.saturating_sub(6).min(max_w).max(20);
    let h = area.height.saturating_sub(4).min(max_h).max(6);
    Rect {
        x: area.x + (area.width.saturating_sub(w)) / 2,
        y: area.y + (area.height.saturating_sub(h)) / 2,
        width: w,
        height: h,
    }
}

fn render_buffer_area(
    frame: &mut Frame<'_>,
    area: Rect,
    app: &BrowserApp,
    buf: &Buffer,
    active: bool,
    no_color: bool,
    _engine: &Engine,
) {
    let show_rail = active && !app.zen && area.width >= 96 && buf.kind == BufferKind::Document;
    if show_rail {
        let rail_w = 30u16.min(area.width / 3);
        let main_w = area.width.saturating_sub(rail_w);
        let main_area = Rect {
            width: main_w,
            ..area
        };
        let rail = Rect {
            x: area.x + main_w,
            width: rail_w,
            ..area
        };
        render_document_pane(frame, main_area, app, buf, active, no_color);
        if active {
            render_side_rail(frame, rail, app);
        }
    } else {
        match buf.kind {
            BufferKind::Document => render_document_pane(frame, area, app, buf, active, no_color),
            BufferKind::Frontier => render_frontier_pane(frame, area, buf, active),
            BufferKind::Card => render_card_pane(frame, area, buf, active),
        }
    }
}

fn handle_picker_key(
    app: &mut BrowserApp,
    ui: &mut UiState,
    engine: &mut Engine,
    key: crossterm::event::KeyEvent,
) -> crate::Result<Option<BrowserApp>> {
    let code = key.code;
    match code {
        KeyCode::Esc => {
            ui.picker = None;
            ui.mode = UiMode::Normal;
            Ok(None)
        }
        KeyCode::Up => {
            if let Some(p) = ui.picker.as_mut() {
                p.move_selection(-1);
                p.update_preview(engine);
            }
            Ok(None)
        }
        KeyCode::Down => {
            if let Some(p) = ui.picker.as_mut() {
                p.move_selection(1);
                p.update_preview(engine);
            }
            Ok(None)
        }
        KeyCode::Backspace => {
            if let Some(p) = ui.picker.as_mut() {
                p.pop_char();
                p.update_preview(engine);
            }
            Ok(None)
        }
        KeyCode::Char(' ') => {
            if let Some(p) = ui.picker.as_mut() {
                if p.kind == PickerKind::Staging {
                    p.toggle_marked();
                } else {
                    p.push_char(' ');
                    p.update_preview(engine);
                }
            }
            Ok(None)
        }
        KeyCode::Char('d') if ui.picker.as_ref().map(|p| p.kind == PickerKind::Expeditions).unwrap_or(false) => {
            if let Some(name) = ui.picker.as_ref().and_then(|p| p.selected_item()).map(|i| i.id.clone()) {
                BrowserApp::delete_expedition(&engine.cartridge.dir, &name)?;
                if let Some(p) = ui.picker.as_mut() {
                    p.items.retain(|i| i.id != name);
                    p.refilter();
                    if let Some(p) = ui.picker.as_mut() {
                        p.update_preview(engine);
                    }
                }
            }
            Ok(None)
        }
        KeyCode::Char('s') if ui.picker.as_ref().map(|p| p.kind == PickerKind::Expeditions).unwrap_or(false) => {
            ui.exit_suspend = false;
            ui.suspend_name = "expedition".to_string();
            ui.mode = UiMode::SuspendName;
            Ok(None)
        }
        KeyCode::Char('d') if ui.picker.as_ref().map(|p| p.kind == PickerKind::Symbols).unwrap_or(false) => {
            if let Some(name) = ui.picker.as_ref().and_then(|p| p.selected_item()).map(|i| i.id.clone()) {
                let lines = app.symbol_detail_card(engine, &name);
                app.push_jump_current();
                app.buffers.push(Buffer::card(format!("symbol {}", name), lines, Vec::new()));
                app.active_buffer = app.buffers.len() - 1;
                ui.picker = None;
                ui.mode = UiMode::Normal;
            }
            Ok(None)
        }
        KeyCode::Char(c) => {
            if let Some(p) = ui.picker.as_mut() {
                p.push_char(c);
                p.update_preview(engine);
            }
            Ok(None)
        }
        KeyCode::Enter => {
            let Some(picker) = ui.picker.clone() else {
                ui.mode = UiMode::Normal;
                return Ok(None);
            };
            let Some(item) = picker.selected_item().cloned() else {
                return Ok(None);
            };
            match picker.kind {
                PickerKind::Staging => {
                    let lines = app.ingest_staging(engine, &picker)?;
                    ui.drawer = Some(lines);
                    ui.picker = None;
                    ui.mode = UiMode::Normal;
                }
                PickerKind::Expeditions => {
                    let name = item.id.clone();
                    let dir = engine.cartridge.dir.clone();
                    let fresh = BrowserApp::load_expedition(
                        engine,
                        &dir,
                        &name,
                        app.width,
                    )?;
                    return Ok(Some(fresh));
                }
                _ => {
                    app.accept_picker_item(engine, picker.kind, &item)?;
                    ui.picker = None;
                    ui.mode = UiMode::Normal;
                }
            }
            Ok(None)
        }
        _ => Ok(None),
    }
}

fn handle_normal_key(
    app: &mut BrowserApp,
    ui: &mut UiState,
    engine: &mut Engine,
    key: crossterm::event::KeyEvent,
) -> crate::Result<Option<BrowserApp>> {
    let code = key.code;
    match ui.mode {
        UiMode::Space => {
            ui.mode = UiMode::Normal;
            match code {
                KeyCode::Esc => {}
                KeyCode::Char('f') => open_picker(app, ui, engine, PickerKind::Frontier)?,
                KeyCode::Char('o') => open_picker(app, ui, engine, PickerKind::Documents)?,
                KeyCode::Char('s') => open_picker(app, ui, engine, PickerKind::Symbols)?,
                KeyCode::Char('b') => open_picker(app, ui, engine, PickerKind::Buffers)?,
                KeyCode::Char('e') => open_picker(app, ui, engine, PickerKind::Expeditions)?,
                KeyCode::Char('c') => open_picker(app, ui, engine, PickerKind::Staging)?,
                KeyCode::Char('d') => {
                    if app.what_if_preview(engine, false).is_ok() {
                        ui.overlay = UiOverlay::WhatIf;
                    }
                }
                KeyCode::Char('p') => {
                    ui.overlay = if ui.overlay == UiOverlay::Provenance {
                        UiOverlay::None
                    } else {
                        UiOverlay::Provenance
                    };
                }
                KeyCode::Char('z') => app.zen = !app.zen,
                KeyCode::Char('w') => {
                    if app.split_with.is_some() {
                        app.split_with = None;
                    } else if let Some(other) = app
                        .buffers
                        .iter()
                        .enumerate()
                        .position(|(i, _)| i != app.active_buffer)
                    {
                        app.split_with = Some(other);
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        UiMode::CtrlW => {
            ui.mode = UiMode::Normal;
            match code {
                KeyCode::Char('v') => {
                    if app.split_with.is_none() {
                        app.split_with = app
                            .buffers
                            .iter()
                            .enumerate()
                            .position(|(i, _)| i != app.active_buffer);
                    }
                }
                KeyCode::Char('w') => {
                    if let Some(other) = app.split_with {
                        app.split_with = Some(app.active_buffer);
                        app.active_buffer = other;
                        app.recompute_active(engine)?;
                    }
                }
                KeyCode::Char('q') => {
                    app.split_with = None;
                }
                _ => {}
            }
            return Ok(None);
        }
        UiMode::ExitPrompt => {
            match code {
                KeyCode::Char('c') | KeyCode::Char('C') => {
                    app.request_exit = Some(BrowserExitRequest::Commit);
                }
                KeyCode::Char('s') | KeyCode::Char('S') => {
                    ui.exit_suspend = true;
                    ui.suspend_name = "expedition".to_string();
                    ui.mode = UiMode::SuspendName;
                }
                KeyCode::Char('d') | KeyCode::Char('D') => {
                    app.request_exit = Some(BrowserExitRequest::Discard);
                }
                KeyCode::Esc => {
                    ui.mode = UiMode::Normal;
                }
                _ => {}
            }
            return Ok(None);
        }
        UiMode::SuspendName => {
            match code {
                KeyCode::Esc => {
                    ui.mode = if ui.exit_suspend {
                        UiMode::ExitPrompt
                    } else {
                        UiMode::Normal
                    };
                }
                KeyCode::Backspace => {
                    ui.suspend_name.pop();
                }
                KeyCode::Char(c) => ui.suspend_name.push(c),
                KeyCode::Enter => {
                    let name = if ui.suspend_name.trim().is_empty() {
                        "expedition".to_string()
                    } else {
                        ui.suspend_name.trim().to_string()
                    };
                    ui.mode = UiMode::Normal;
                    if ui.exit_suspend {
                        app.request_exit = Some(BrowserExitRequest::Suspend(name));
                    } else {
                        match app.save_expedition(engine, &name) {
                            Ok(path) => {
                                ui.drawer = Some(vec![format!("suspended to {}", path.display())]);
                            }
                            Err(e) => {
                                ui.drawer = Some(vec![format!("! {}", e)]);
                            }
                        }
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        UiMode::Address => {
            match code {
                KeyCode::Esc => {
                    ui.mode = UiMode::Normal;
                    ui.composer.clear();
                    ui.composer_hist_idx = None;
                }
                KeyCode::Char(c) => {
                    ui.composer.push(c);
                    ui.composer_hist_idx = None;
                }
                KeyCode::Backspace => {
                    ui.composer.pop();
                }
                KeyCode::Up => {
                    if !ui.composer_history.is_empty() {
                        let next = match ui.composer_hist_idx {
                            None => ui.composer_history.len() - 1,
                            Some(0) => 0,
                            Some(i) => i - 1,
                        };
                        ui.composer_hist_idx = Some(next);
                        ui.composer = ui.composer_history[next].clone();
                    }
                }
                KeyCode::Down => {
                    if let Some(i) = ui.composer_hist_idx {
                        if i + 1 < ui.composer_history.len() {
                            ui.composer_hist_idx = Some(i + 1);
                            ui.composer = ui.composer_history[i + 1].clone();
                        } else {
                            ui.composer_hist_idx = None;
                            ui.composer.clear();
                        }
                    }
                }
                KeyCode::Tab => {
                    ui.composer = complete_composer(engine, &ui.composer);
                }
                KeyCode::Enter => {
                    let line = ui.composer.trim().to_string();
                    if line.is_empty() {
                        return Ok(None);
                    }
                    ui.composer.clear();
                    ui.composer_hist_idx = None;
                    ui.mode = UiMode::Normal;
                    ui.composer_history.push(line.clone());
                    let before_len = app.buffers.len();
                    let before_active = app.active_buffer;
                    match app.execute_address(engine, &line) {
                        Ok(lines) => {
                            if app.buffers.len() == before_len
                                && app.active_buffer == before_active
                                && !lines.is_empty()
                            {
                                ui.drawer = Some(lines);
                            } else {
                                ui.drawer = None;
                            }
                        }
                        Err(e) => {
                            ui.drawer = Some(vec![format!("! {}", e)]);
                        }
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        UiMode::Composer => {
            match code {
                KeyCode::Esc => {
                    ui.mode = UiMode::Normal;
                    ui.composer.clear();
                    ui.composer_hist_idx = None;
                }
                KeyCode::Char(c) => {
                    ui.composer.push(c);
                    ui.composer_hist_idx = None;
                }
                KeyCode::Backspace => {
                    ui.composer.pop();
                }
                KeyCode::Up => {
                    if !ui.composer_history.is_empty() {
                        let next = match ui.composer_hist_idx {
                            None => ui.composer_history.len() - 1,
                            Some(0) => 0,
                            Some(i) => i - 1,
                        };
                        ui.composer_hist_idx = Some(next);
                        ui.composer = ui.composer_history[next].clone();
                    }
                }
                KeyCode::Down => {
                    if let Some(i) = ui.composer_hist_idx {
                        if i + 1 < ui.composer_history.len() {
                            ui.composer_hist_idx = Some(i + 1);
                            ui.composer = ui.composer_history[i + 1].clone();
                        } else {
                            ui.composer_hist_idx = None;
                            ui.composer.clear();
                        }
                    }
                }
                KeyCode::Tab => {
                    ui.composer = complete_composer(engine, &ui.composer);
                }
                KeyCode::Enter => {
                    if key.modifiers.contains(KeyModifiers::SHIFT)
                        || brace_balance_delta(&ui.composer) > 0
                    {
                        ui.composer.push('\n');
                    } else {
                        let line = ui.composer.trim().to_string();
                        ui.composer.clear();
                        ui.composer_hist_idx = None;
                        ui.mode = UiMode::Normal;
                        if line.is_empty() {
                            return Ok(None);
                        }
                        ui.composer_history.push(line.clone());
                        let before_len = app.buffers.len();
                        let before_active = app.active_buffer;
                        match app.execute_inline(engine, &line) {
                            Ok(lines) => {
                                if app.buffers.len() == before_len
                                    && app.active_buffer == before_active
                                    && !lines.is_empty()
                                {
                                    ui.drawer = Some(lines);
                                } else {
                                    ui.drawer = None;
                                }
                            }
                            Err(e) => {
                                ui.drawer = Some(vec![format!("! {}", e)]);
                            }
                        }
                    }
                }
                _ => {}
            }
            return Ok(None);
        }
        UiMode::Normal | UiMode::Picker => {}
    }

    if ui.mode == UiMode::Picker {
        return handle_picker_key(app, ui, engine, key);
    }

    if ui.overlay != UiOverlay::None {
        match code {
            KeyCode::Esc => {
                ui.overlay = UiOverlay::None;
                return Ok(None);
            }
            KeyCode::Char(c @ '1'..='3') if ui.overlay == UiOverlay::Provenance => {
                if let Some(buf) = app.buffers.get(app.active_buffer) {
                    if let Some(p) = c
                        .to_digit(10)
                        .and_then(|d| buf.behind.get(d as usize - 1))
                    {
                        if let Some(id) = p.bead_id {
                            if id < engine.data().len() {
                                let dk = engine.data().bead(id).doc_key.clone();
                                app.push_jump_current();
                                app.open_document(engine, &dk, Some(id), false)?;
                                ui.overlay = UiOverlay::None;
                                return Ok(None);
                            }
                        }
                    }
                }
                return Ok(None);
            }
            KeyCode::Char('v') if ui.overlay == UiOverlay::WhatIf => {
                ui.overlay = UiOverlay::None;
                return Ok(None);
            }
            _ => return Ok(None),
        }
    }

    match code {
        KeyCode::Char('q') => {
            if app.dirty(engine) {
                ui.mode = UiMode::ExitPrompt;
            } else {
                app.request_exit = Some(BrowserExitRequest::Discard);
            }
        }
        KeyCode::Esc => {
            if ui.drawer.is_some() {
                ui.drawer = None;
            }
        }
        KeyCode::Char(' ') => {
            ui.mode = UiMode::Space;
        }
        KeyCode::Char('j') | KeyCode::Down => app.scroll_by(engine, 1)?,
        KeyCode::Char('k') | KeyCode::Up => app.scroll_by(engine, -1)?,
        KeyCode::PageDown => app.scroll_by(engine, ui.page_height.max(1) as isize)?,
        KeyCode::PageUp => app.scroll_by(engine, -(ui.page_height.max(1) as isize))?,
        KeyCode::Char(']') | KeyCode::Char('n') => app.jump_bead(engine, 1)?,
        KeyCode::Char('[') | KeyCode::Char('N') => app.jump_bead(engine, -1)?,
        KeyCode::Enter => {
            if let Some(b) = app.active_buffer() {
                match b.kind {
                    BufferKind::Frontier => app.open_frontier_selection(engine)?,
                    BufferKind::Card if !b.card_witnesses.is_empty() => {
                        app.open_witness_selection(engine)?
                    }
                    _ => {}
                }
            }
        }
        KeyCode::Char(c @ '1'..='9') => {
            let digit = c.to_digit(10).unwrap_or(0) as usize;
            if let Some(b) = app.active_buffer() {
                match b.kind {
                    BufferKind::Frontier => app.open_frontier_index(engine, digit)?,
                    BufferKind::Document => app.jump_periphery(engine, digit)?,
                    BufferKind::Card => {
                        if digit <= 4 {
                            app.open_witness(engine, digit)?;
                        }
                    }
                }
            }
        }
        KeyCode::Backspace => app.navigate_back(engine)?,
        KeyCode::Char('o') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.navigate_back(engine)?;
        }
        KeyCode::Char('i') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.navigate_forward(engine)?;
        }
        KeyCode::Char('u') => app.undo(engine)?,
        KeyCode::Char('r') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            app.redo(engine)?;
        }
        KeyCode::Tab => app.toggle_counterfactual(engine)?,
        KeyCode::Char('m') => app.toggle_mode(engine)?,
        KeyCode::Char('v') => {
            if ui.overlay == UiOverlay::WhatIf {
                ui.overlay = UiOverlay::None;
            } else if app.what_if_preview(engine, false).is_ok() {
                ui.overlay = UiOverlay::WhatIf;
            }
        }
        KeyCode::Char('V') => {
            if app.what_if_preview(engine, true).is_ok() {
                ui.overlay = UiOverlay::WhatIf;
            }
        }
        KeyCode::Char('p') => {
            ui.overlay = if ui.overlay == UiOverlay::Provenance {
                UiOverlay::None
            } else {
                UiOverlay::Provenance
            };
        }
        KeyCode::Char('+') => {
            match app.quick_cultivate(engine, 1) {
                Ok(lines) => {
                    if !lines.is_empty() {
                        ui.drawer = Some(lines);
                    }
                }
                Err(e) => ui.drawer = Some(vec![format!("! {}", e)]),
            }
        }
        KeyCode::Char('-') => {
            match app.quick_cultivate(engine, -1) {
                Ok(lines) => {
                    if !lines.is_empty() {
                        ui.drawer = Some(lines);
                    }
                }
                Err(e) => ui.drawer = Some(vec![format!("! {}", e)]),
            }
        }
        KeyCode::Char(':') | KeyCode::Char('i') => {
            ui.mode = if app.buffers.is_empty() {
                UiMode::Address
            } else {
                UiMode::Composer
            };
            if app.buffers.is_empty() {
                ui.composer.clear();
            }
            ui.composer_hist_idx = None;
            ui.drawer = None;
        }
        KeyCode::Char('z') => {
            app.zen = !app.zen;
            app.resize(engine, app.width)?;
        }
        KeyCode::Char('w') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            ui.mode = UiMode::CtrlW;
        }
        _ => {}
    }
    Ok(None)
}

fn handle_key_any(
    app: &mut BrowserApp,
    ui: &mut UiState,
    engine: &mut Engine,
    key: crossterm::event::KeyEvent,
) -> crate::Result<Option<BrowserApp>> {
    if ui.mode == UiMode::Picker {
        return handle_picker_key(app, ui, engine, key);
    }
    handle_normal_key(app, ui, engine, key)
}

fn run_tui_inner2(
    terminal: &mut Terminal<ratatui::backend::CrosstermBackend<io::Stdout>>,
    app: &mut BrowserApp,
    ui: &mut UiState,
    engine: &mut Engine,
) -> crate::Result<Option<BrowserApp>> {
    if ui.mode == UiMode::Picker && ui.picker.is_none() {
        open_picker(app, ui, engine, PickerKind::Documents)?;
    }
    loop {
        let size = terminal.size()?;
        let width = size.width as usize;
        let height = size.height as usize;
        if width != app.width && width >= 20 {
            app.resize(engine, width)?;
        }
        let composer_lines = if ui.mode == UiMode::Composer {
            ui.composer.lines().count().max(1).min(6) as usize
        } else {
            0
        };
        let drawer_lines = ui.drawer.as_ref().map(|d| d.len().min(2)).unwrap_or(0);
        let chrome = 1
            + if app.buffers.len() > 1 { 1 } else { 0 }
            + composer_lines
            + drawer_lines;
        let main_height = height.saturating_sub(chrome).max(1);
        ui.page_height = main_height.saturating_sub(1).max(1);
        terminal.draw(|frame| draw_browser(frame, app, ui, engine))?;
        if app.request_exit.is_some() {
            return Ok(None);
        }
        if event::poll(Duration::from_millis(80))? {
            match event::read()? {
                Event::Key(key) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    if let Some(fresh) = handle_key_any(app, ui, engine, key)? {
                        *app = fresh;
                    }
                }
                Event::Resize(_, _) => {}
                _ => {}
            }
        }
    }
}

pub fn run_browser(engine: &mut Engine) -> crate::Result<BrowserOutcome> {
    crate::interrupt::install();
    let width = crossterm::terminal::size()
        .map(|(w, _)| w as usize)
        .unwrap_or(120)
        .max(20);
    let mut app = BrowserApp::open(engine, width)?;
    let mut ui = UiState::new(app.start_address);
    run_browser_loop(engine, &mut app, &mut ui)
}

pub fn run_resume_browser(engine: &mut Engine, name: &str) -> crate::Result<BrowserOutcome> {
    crate::interrupt::install();
    let width = crossterm::terminal::size()
        .map(|(w, _)| w as usize)
        .unwrap_or(120)
        .max(20);
    let dir = engine.cartridge.dir.clone();
    let mut app = BrowserApp::load_expedition(engine, &dir, name, width)?;
    let mut ui = UiState::new(app.start_address);
    run_browser_loop(engine, &mut app, &mut ui)
}

fn run_browser_loop(
    engine: &mut Engine,
    app: &mut BrowserApp,
    ui: &mut UiState,
) -> crate::Result<BrowserOutcome> {
    let guard = TerminalGuard::enter()?;
    let backend = ratatui::backend::CrosstermBackend::new(stdout());
    let mut terminal = Terminal::new(backend)?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_tui_inner2(&mut terminal, app, ui, engine)
    }));
    let _ = terminal.show_cursor();
    drop(guard);
    match result {
        Ok(Ok(_)) => {}
        Ok(Err(err)) => {
            let app = std::mem::replace(
                app,
                BrowserApp {
                    width: 80,
                    active_lens_expr: String::new(),
                    active_sym: String::new(),
                    active_lens: fallback_crystal_from_core(CrystalCore::default()),
                    mode: PeripheryMode::Horizon,
                    buffers: Vec::new(),
                    active_buffer: 0,
                    jump_back: Vec::new(),
                    jump_forward: Vec::new(),
                    baseline_symbols: SymbolStateExport {
                        symbols: Vec::new(),
                        poles: Vec::new(),
                    },
                    counterfactual_baseline: false,
                    zen: false,
                    split_with: None,
                    what_if: None,
                    last_result_lines: Vec::new(),
                    last_witnesses: Vec::new(),
                    request_exit: None,
                    start_address: false,
                    staging_path: None,
                    pre_browser: None,
                    undo_stack: Vec::new(),
                    redo_stack: Vec::new(),
                    fallback_lens: None,
                    lens_index: None,
                    lens_dirty: false,
                },
            );
            app.discard(engine);
            return Err(err);
        }
        Err(payload) => std::panic::resume_unwind(payload),
    }
    let outcome = match app.request_exit.take() {
        Some(BrowserExitRequest::Commit) => {
            let app_owned = std::mem::replace(
                app,
                BrowserApp {
                    width: 80,
                    active_lens_expr: String::new(),
                    active_sym: String::new(),
                    active_lens: fallback_crystal_from_core(CrystalCore::default()),
                    mode: PeripheryMode::Horizon,
                    buffers: Vec::new(),
                    active_buffer: 0,
                    jump_back: Vec::new(),
                    jump_forward: Vec::new(),
                    baseline_symbols: SymbolStateExport {
                        symbols: Vec::new(),
                        poles: Vec::new(),
                    },
                    counterfactual_baseline: false,
                    zen: false,
                    split_with: None,
                    what_if: None,
                    last_result_lines: Vec::new(),
                    last_witnesses: Vec::new(),
                    request_exit: None,
                    start_address: false,
                    staging_path: None,
                    pre_browser: None,
                    undo_stack: Vec::new(),
                    redo_stack: Vec::new(),
                    fallback_lens: None,
                    lens_index: None,
                    lens_dirty: false,
                },
            );
            app_owned.commit(engine)?;
            BrowserOutcome::Committed
        }
        Some(BrowserExitRequest::Suspend(name)) => {
            let app_owned = std::mem::replace(
                app,
                BrowserApp {
                    width: 80,
                    active_lens_expr: String::new(),
                    active_sym: String::new(),
                    active_lens: fallback_crystal_from_core(CrystalCore::default()),
                    mode: PeripheryMode::Horizon,
                    buffers: Vec::new(),
                    active_buffer: 0,
                    jump_back: Vec::new(),
                    jump_forward: Vec::new(),
                    baseline_symbols: SymbolStateExport {
                        symbols: Vec::new(),
                        poles: Vec::new(),
                    },
                    counterfactual_baseline: false,
                    zen: false,
                    split_with: None,
                    what_if: None,
                    last_result_lines: Vec::new(),
                    last_witnesses: Vec::new(),
                    request_exit: None,
                    start_address: false,
                    staging_path: None,
                    pre_browser: None,
                    undo_stack: Vec::new(),
                    redo_stack: Vec::new(),
                    fallback_lens: None,
                    lens_index: None,
                    lens_dirty: false,
                },
            );
            let path = app_owned.suspend(engine, &name)?;
            BrowserOutcome::Suspended { path }
        }
        Some(BrowserExitRequest::Discard) | None => {
            let app_owned = std::mem::replace(
                app,
                BrowserApp {
                    width: 80,
                    active_lens_expr: String::new(),
                    active_sym: String::new(),
                    active_lens: fallback_crystal_from_core(CrystalCore::default()),
                    mode: PeripheryMode::Horizon,
                    buffers: Vec::new(),
                    active_buffer: 0,
                    jump_back: Vec::new(),
                    jump_forward: Vec::new(),
                    baseline_symbols: SymbolStateExport {
                        symbols: Vec::new(),
                        poles: Vec::new(),
                    },
                    counterfactual_baseline: false,
                    zen: false,
                    split_with: None,
                    what_if: None,
                    last_result_lines: Vec::new(),
                    last_witnesses: Vec::new(),
                    request_exit: None,
                    start_address: false,
                    staging_path: None,
                    pre_browser: None,
                    undo_stack: Vec::new(),
                    redo_stack: Vec::new(),
                    fallback_lens: None,
                    lens_index: None,
                    lens_dirty: false,
                },
            );
            app_owned.discard(engine);
            BrowserOutcome::Discarded
        }
    };
    Ok(outcome)
}
