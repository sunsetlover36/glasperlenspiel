use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::{self, stdout};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crossterm::cursor;
use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line as TuiLine, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::{Frame, Terminal};
use serde::{Deserialize, Serialize};

use crate::algebra::{Crystal, CrystalCore, Outcome, ScoredBead, Value};
use crate::engine::{Engine, EngineStateSnapshot, RunResult, SymbolStateExport};
use crate::frontier::{
    self, FrontierDelta, PeripheryHit, PeripheryMode, PoleMatch,
};
use crate::parser;

const EXPEDITION_VERSION: u32 = 1;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ReaderPosition {
    pub doc_key: String,
    pub bead_id: usize,
    pub scroll_line: usize,
}

#[derive(Clone, Debug)]
pub struct DocLine {
    pub text: String,
    pub bead_id: Option<usize>,
    pub bead_header: bool,
}

#[derive(Clone, Debug)]
pub struct DocumentLayout {
    pub doc_key: String,
    pub title: String,
    pub year: Option<i32>,
    pub bead_ids: Vec<usize>,
    pub lines: Vec<DocLine>,
}

fn wrap_paragraph(text: &str, width: usize) -> Vec<String> {
    let width = width.max(8);
    if text.trim().is_empty() {
        return vec![String::new()];
    }
    let mut out = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let word_len = word.chars().count();
        let cur_len = line.chars().count();
        if !line.is_empty() && cur_len + 1 + word_len > width {
            out.push(line.trim_end().to_string());
            line.clear();
        }
        if word_len > width {
            if !line.is_empty() {
                out.push(line.trim_end().to_string());
                line.clear();
            }
            let mut chunk = String::new();
            for ch in word.chars() {
                if chunk.chars().count() >= width {
                    out.push(std::mem::take(&mut chunk));
                }
                chunk.push(ch);
            }
            line = chunk;
            continue;
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line.push_str(word);
    }
    if !line.is_empty() {
        out.push(line);
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

impl DocumentLayout {
    pub fn build(engine: &Engine, doc_key: &str, width: usize) -> crate::Result<Self> {
        let data = engine.data();
        let ids = data.doc_bead_ids(doc_key);
        if ids.is_empty() {
            return Err(crate::GlasError::msg(format!(
                "document '{}' has no beads",
                doc_key
            )));
        }
        let first = data.bead(ids[0]);
        let title = first.title.clone();
        let year = first.year;
        let inner_width = width.saturating_sub(2).max(20);
        let mut lines: Vec<DocLine> = Vec::new();
        let total = ids.len();
        for (idx, &id) in ids.iter().enumerate() {
            let b = data.bead(id);
            let header = if b.section.trim().is_empty() {
                format!("▸ ${} · {}/{}", id, idx + 1, total)
            } else {
                format!(
                    "▸ {}  ·  ${} · {}/{}",
                    b.section.trim(),
                    id,
                    idx + 1,
                    total
                )
            };
            lines.push(DocLine {
                text: header,
                bead_id: Some(id),
                bead_header: true,
            });
            let full = engine
                .bead_full_text(id)
                .unwrap_or_else(|_| b.snippet.clone());
            for paragraph in full.lines() {
                if paragraph.trim().is_empty() {
                    lines.push(DocLine {
                        text: String::new(),
                        bead_id: Some(id),
                        bead_header: false,
                    });
                } else {
                    for wrapped in wrap_paragraph(paragraph, inner_width) {
                        lines.push(DocLine {
                            text: wrapped,
                            bead_id: Some(id),
                            bead_header: false,
                        });
                    }
                }
            }
            if idx + 1 < total {
                lines.push(DocLine {
                    text: String::new(),
                    bead_id: Some(id),
                    bead_header: false,
                });
            }
        }
        Ok(DocumentLayout {
            doc_key: doc_key.to_string(),
            title,
            year,
            bead_ids: ids,
            lines,
        })
    }

    /// Quiet reading layout for the primary browser shell: continuous text
    /// with no per-bead header banners or `$id` chrome; only paragraph blank
    /// lines separate chunks and each line retains its bead_id for scrolling.
    pub fn build_minimal(
        engine: &Engine,
        doc_key: &str,
        width: usize,
    ) -> crate::Result<Self> {
        let data = engine.data();
        let ids = data.doc_bead_ids(doc_key);
        if ids.is_empty() {
            return Err(crate::GlasError::msg(format!(
                "document '{}' has no beads",
                doc_key
            )));
        }
        let first = data.bead(ids[0]);
        let title = first.title.clone();
        let year = first.year;
        let inner_width = width.max(20);
        let mut lines: Vec<DocLine> = Vec::new();
        let total = ids.len();
        for (idx, &id) in ids.iter().enumerate() {
            let b = data.bead(id);
            let full = engine
                .bead_full_text(id)
                .unwrap_or_else(|_| b.snippet.clone());
            let mut wrote_any = false;
            for paragraph in full.lines() {
                if paragraph.trim().is_empty() {
                    if wrote_any {
                        lines.push(DocLine {
                            text: String::new(),
                            bead_id: Some(id),
                            bead_header: false,
                        });
                    }
                } else {
                    for wrapped in wrap_paragraph(paragraph, inner_width) {
                        lines.push(DocLine {
                            text: wrapped,
                            bead_id: Some(id),
                            bead_header: false,
                        });
                        wrote_any = true;
                    }
                }
            }
            if idx + 1 < total && wrote_any {
                lines.push(DocLine {
                    text: String::new(),
                    bead_id: Some(id),
                    bead_header: false,
                });
            }
        }
        Ok(DocumentLayout {
            doc_key: doc_key.to_string(),
            title,
            year,
            bead_ids: ids,
            lines,
        })
    }

    pub fn bead_at_line(&self, line: usize) -> Option<usize> {
        if self.lines.is_empty() {
            return self.bead_ids.first().copied();
        }
        let line = line.min(self.lines.len() - 1);
        if let Some(id) = self.lines[line].bead_id {
            return Some(id);
        }
        self.lines[..=line]
            .iter()
            .rev()
            .find_map(|l| l.bead_id)
            .or_else(|| self.lines[line..].iter().find_map(|l| l.bead_id))
    }

    pub fn bead_start_line(&self, bead_id: usize) -> Option<usize> {
        self.lines
            .iter()
            .position(|l| l.bead_header && l.bead_id == Some(bead_id))
            .or_else(|| self.lines.iter().position(|l| l.bead_id == Some(bead_id)))
    }

    pub fn bead_ordinal(&self, bead_id: usize) -> Option<(usize, usize)> {
        self.bead_ids
            .iter()
            .position(|id| *id == bead_id)
            .map(|i| (i + 1, self.bead_ids.len()))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct ExpeditionFile {
    version: u32,
    name: String,
    current: ReaderPosition,
    nav_stack: Vec<ReaderPosition>,
    active_lens_expr: String,
    active_sym: String,
    mode: PeripheryMode,
    baseline: SymbolStateExport,
    sandbox: SymbolStateExport,
    #[serde(default)]
    fallback_lens_core: Option<CrystalCore>,
}

#[derive(Clone, Debug)]
pub struct WhatIfView {
    pub whole_doc: bool,
    pub delta: FrontierDelta,
}

pub enum ReaderExitRequest {
    Commit,
    Suspend(String),
    Discard,
}

#[derive(Clone, Debug)]
pub enum ReaderOutcome {
    Committed,
    Discarded,
    Suspended { path: PathBuf },
}

pub struct ReaderState {
    pub position: ReaderPosition,
    pub nav_stack: Vec<ReaderPosition>,
    pub active_lens_expr: String,
    pub active_sym: String,
    pub mode: PeripheryMode,
    pub active_lens: Crystal,
    pub layout: DocumentLayout,
    pub width: usize,
    pub behind: Vec<PoleMatch>,
    pub periphery: Vec<PeripheryHit>,
    pub dropped: Vec<PeripheryHit>,
    pub baseline_symbols: SymbolStateExport,
    pre_reader: Option<EngineStateSnapshot>,
    undo_stack: Vec<EngineStateSnapshot>,
    redo_stack: Vec<EngineStateSnapshot>,
    pub zen: bool,
    pub counterfactual_baseline: bool,
    pub last_result_lines: Vec<String>,
    pub last_witnesses: Vec<ScoredBead>,
    pub what_if: Option<WhatIfView>,
    pub request_exit: Option<ReaderExitRequest>,
    fallback_lens: Option<Crystal>,
    lens_index: Option<frontier::LensDocIndex>,
    lens_index_dirty: bool,
}

pub(crate) fn eval_lens_expr(
    engine: &mut Engine,
    expr: &str,
    fallback: &Option<Crystal>,
) -> crate::Result<Crystal> {
    let expr = expr.trim();
    if expr == "__last__" {
        return fallback
            .clone()
            .ok_or_else(|| crate::GlasError::msg("no last crystal available as reading lens"));
    }
    engine.eval_lens_fast(expr)
}

pub(crate) fn render_run_result(engine: &Engine, res: &RunResult) -> Vec<String> {
    match res {
        RunResult::Value(v) => crate::repl::render_value_lines(v, engine.data(), engine.law, false),
        RunResult::Solved(r) => crate::repl::render_solve_lines(r, engine.data(), engine.law, false),
        RunResult::Every(r) => crate::repl::render_every_lines(r, engine.law, false),
        RunResult::CheckMember(r) => crate::repl::render_check_member_lines(r, engine.law, false),
        RunResult::Defined { detail, .. } => vec![format!("✓ {}", detail)],
        RunResult::Cultivated { detail, .. } => vec![format!("  {}", detail)],
        RunResult::Empty => Vec::new(),
    }
}

fn export_pole_key(p: &crate::cartridge::PoleRow) -> (String, usize) {
    (p.symbol.clone(), p.bead_id)
}

pub(crate) fn state_diff_counts(current: &SymbolStateExport, baseline: &SymbolStateExport) -> (usize, usize) {
    let mut added = 0usize;
    let mut removed = 0usize;
    let cur_sym: BTreeMap<&str, &Option<String>> = current
        .symbols
        .iter()
        .map(|(n, s)| (n.as_str(), s))
        .collect();
    let base_sym: BTreeMap<&str, &Option<String>> = baseline
        .symbols
        .iter()
        .map(|(n, s)| (n.as_str(), s))
        .collect();
    for (name, src) in &cur_sym {
        match base_sym.get(name) {
            None => added += 1,
            Some(old) if old != src => {
                added += 1;
                removed += 1;
            }
            _ => {}
        }
    }
    for name in base_sym.keys() {
        if !cur_sym.contains_key(name) {
            removed += 1;
        }
    }
    let cur_poles: HashMap<(String, usize), (i8, u32)> = current
        .poles
        .iter()
        .map(|p| (export_pole_key(p), (p.polarity, p.weight.to_bits())))
        .collect();
    let base_poles: HashMap<(String, usize), (i8, u32)> = baseline
        .poles
        .iter()
        .map(|p| (export_pole_key(p), (p.polarity, p.weight.to_bits())))
        .collect();
    for (key, val) in &cur_poles {
        match base_poles.get(key) {
            None => added += 1,
            Some(old) if old != val => {
                added += 1;
                removed += 1;
            }
            _ => {}
        }
    }
    for key in base_poles.keys() {
        if !cur_poles.contains_key(key) {
            removed += 1;
        }
    }
    (added, removed)
}

pub(crate) fn safe_expedition_name(name: &str) -> crate::Result<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return Err(crate::GlasError::msg("expedition name cannot be empty"));
    }
    if trimmed
        .chars()
        .any(|c| !(c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-'))
    {
        return Err(crate::GlasError::msg(
            "expedition name may contain only letters, digits, '.', '_' and '-'",
        ));
    }
    Ok(trimmed.to_string())
}

fn expedition_dir(cartridge_dir: &Path) -> PathBuf {
    cartridge_dir.join("expeditions")
}

pub(crate) fn expedition_path(cartridge_dir: &Path, name: &str) -> crate::Result<PathBuf> {
    let safe = safe_expedition_name(name)?;
    Ok(expedition_dir(cartridge_dir).join(format!("{}.json", safe)))
}

pub fn list_expeditions(cartridge_dir: &Path) -> crate::Result<Vec<String>> {
    let dir = expedition_dir(cartridge_dir);
    if !dir.exists() {
        return Ok(Vec::new());
    }
    let mut names = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("json") {
            if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                names.push(stem.to_string());
            }
        }
    }
    names.sort();
    Ok(names)
}

pub(crate) fn fallback_crystal_from_core(core: CrystalCore) -> Crystal {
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

impl ReaderState {
    /// Enter the reader sandbox and open `doc_key` at a chosen bead. The
    /// current in-memory symbol table is cloned; the persistent SQLite state
    /// remains the reset baseline and is never modified until commit.
    pub fn open(
        engine: &mut Engine,
        doc_key: &str,
        bead_id: Option<usize>,
        lens_expr: Option<&str>,
        active_sym: Option<&str>,
        width: usize,
    ) -> crate::Result<Self> {
        let pre_reader = engine.snapshot_working_state();
        let baseline_symbols = engine.persistent_symbol_state()?;
        let fallback_lens = match engine.last_value() {
            Some(Value::Crystal(c)) => Some(c.clone()),
            Some(Value::Rotor(r)) => Some(r.to.clone()),
            None => None,
        };
        engine.begin_sandbox_in_place()?;
        let layout = DocumentLayout::build(engine, doc_key, width)?;
        let chosen_bead = bead_id
            .filter(|id| layout.bead_ids.contains(id))
            .unwrap_or(layout.bead_ids[0]);
        let scroll_line = layout.bead_start_line(chosen_bead).unwrap_or(0);
        let expr = if let Some(e) = lens_expr.map(str::trim).filter(|s| !s.is_empty()) {
            e.to_string()
        } else if engine.symbol("me").is_some() {
            "me".to_string()
        } else if fallback_lens.is_some() {
            "__last__".to_string()
        } else {
            return Err(crate::GlasError::msg(
                "no active lens: define `me` or pass `through <expr>`",
            ));
        };
        let lens = eval_lens_expr(engine, &expr, &fallback_lens)?;
        let sym = active_sym
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                if engine.symbol(expr.trim()).is_some() {
                    expr.trim().to_string()
                } else if engine.symbol("me").is_some() {
                    "me".to_string()
                } else {
                    expr.trim().to_string()
                }
            });
        let mut state = ReaderState {
            position: ReaderPosition {
                doc_key: doc_key.to_string(),
                bead_id: chosen_bead,
                scroll_line,
            },
            nav_stack: Vec::new(),
            active_lens_expr: expr,
            active_sym: sym,
            mode: PeripheryMode::Horizon,
            active_lens: lens,
            layout,
            width,
            behind: Vec::new(),
            periphery: Vec::new(),
            dropped: Vec::new(),
            baseline_symbols,
            pre_reader: Some(pre_reader),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            zen: false,
            counterfactual_baseline: false,
            last_result_lines: Vec::new(),
            last_witnesses: Vec::new(),
            what_if: None,
            request_exit: None,
            fallback_lens,
            lens_index: None,
            lens_index_dirty: true,
        };
        state.recompute(engine)?;
        for hit in &mut state.periphery {
            hit.diff_added = false;
        }
        state.dropped.clear();
        Ok(state)
    }

    pub fn active_bead_id(&self) -> usize {
        self.position.bead_id
    }

    pub fn dirty(&self, engine: &Engine) -> bool {
        engine.export_symbol_state() != self.baseline_symbols
    }

    pub fn sandbox_diff_counts(&self, engine: &Engine) -> (usize, usize) {
        state_diff_counts(&engine.export_symbol_state(), &self.baseline_symbols)
    }

    fn reload_layout(&mut self, engine: &Engine, keep_scroll_line: Option<usize>) -> crate::Result<()> {
        let old_scroll = keep_scroll_line.unwrap_or(self.position.scroll_line);
        let layout = DocumentLayout::build(engine, &self.position.doc_key, self.width)?;
        let line = old_scroll.min(layout.lines.len().saturating_sub(1));
        self.layout = layout;
        self.position.scroll_line = line;
        if !self.layout.bead_ids.contains(&self.position.bead_id) {
            self.position.bead_id = self.layout.bead_ids[0];
        }
        Ok(())
    }

    fn recompute(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let need_rebuild = self.lens_index_dirty || self.lens_index.is_none();
        let lens = if need_rebuild {
            if self.counterfactual_baseline {
                let snap = engine.snapshot_working_state();
                engine.import_symbol_state(&self.baseline_symbols)?;
                let res = eval_lens_expr(engine, &self.active_lens_expr, &self.fallback_lens);
                engine.restore_working_state(snap);
                res?
            } else {
                eval_lens_expr(engine, &self.active_lens_expr, &self.fallback_lens)?
            }
        } else {
            self.active_lens.clone()
        };
        if need_rebuild {
            self.lens_index = Some(frontier::LensDocIndex::build(engine.data(), &lens));
            self.lens_index_dirty = false;
        }
        let behind = frontier::behind_bead(engine.data(), &lens, self.position.bead_id, 3);
        let report = frontier::living_periphery_indexed(
            engine.data(),
            self.lens_index
                .as_ref()
                .ok_or_else(|| crate::GlasError::msg("reader lens index missing"))?,
            self.position.bead_id,
            self.mode,
            5,
        );
        let mut hits = report.hits;
        let dropped = frontier::diff_periphery(&self.periphery, &mut hits);
        self.active_lens = lens;
        self.behind = behind;
        self.periphery = hits;
        self.dropped = dropped;
        Ok(())
    }

    pub fn scroll_by(&mut self, engine: &mut Engine, delta: isize) -> crate::Result<()> {
        if self.layout.lines.is_empty() {
            return Ok(());
        }
        let max_line = self.layout.lines.len() - 1;
        let current = self.position.scroll_line.min(max_line) as isize;
        let next = (current + delta).clamp(0, max_line as isize) as usize;
        self.position.scroll_line = next;
        let bead = self
            .layout
            .bead_at_line(next)
            .unwrap_or(self.position.bead_id);
        if bead != self.position.bead_id {
            self.position.bead_id = bead;
            self.what_if = None;
            self.recompute(engine)?;
        }
        Ok(())
    }

    pub fn scroll_to_line(&mut self, engine: &mut Engine, line: usize) -> crate::Result<()> {
        if self.layout.lines.is_empty() {
            return Ok(());
        }
        let next = line.min(self.layout.lines.len() - 1);
        self.position.scroll_line = next;
        let bead = self
            .layout
            .bead_at_line(next)
            .unwrap_or(self.position.bead_id);
        if bead != self.position.bead_id {
            self.position.bead_id = bead;
            self.what_if = None;
            self.recompute(engine)?;
        }
        Ok(())
    }

    pub fn jump_bead(&mut self, engine: &mut Engine, delta: isize) -> crate::Result<()> {
        let Some(pos) = self
            .layout
            .bead_ids
            .iter()
            .position(|id| *id == self.position.bead_id)
        else {
            return Ok(());
        };
        let max = self.layout.bead_ids.len().saturating_sub(1) as isize;
        let next = (pos as isize + delta).clamp(0, max) as usize;
        let id = self.layout.bead_ids[next];
        self.position.bead_id = id;
        self.position.scroll_line = self.layout.bead_start_line(id).unwrap_or(0);
        self.what_if = None;
        self.recompute(engine)
    }

    fn open_doc_at(
        &mut self,
        engine: &mut Engine,
        doc_key: &str,
        bead_id: Option<usize>,
        scroll_line: Option<usize>,
    ) -> crate::Result<()> {
        let layout = DocumentLayout::build(engine, doc_key, self.width)?;
        let chosen = bead_id
            .filter(|id| layout.bead_ids.contains(id))
            .unwrap_or(layout.bead_ids[0]);
        let line = scroll_line
            .map(|l| l.min(layout.lines.len().saturating_sub(1)))
            .unwrap_or_else(|| layout.bead_start_line(chosen).unwrap_or(0));
        self.layout = layout;
        self.position = ReaderPosition {
            doc_key: doc_key.to_string(),
            bead_id: chosen,
            scroll_line: line,
        };
        self.what_if = None;
        self.recompute(engine)
    }

    pub fn jump_periphery(&mut self, engine: &mut Engine, index: usize) -> crate::Result<()> {
        let idx = index.checked_sub(1).ok_or_else(|| {
            crate::GlasError::msg("periphery links are numbered from #1")
        })?;
        let hit = self
            .periphery
            .get(idx)
            .cloned()
            .ok_or_else(|| crate::GlasError::msg(format!("no periphery link #{}", index)))?;
        self.nav_stack.push(self.position.clone());
        self.open_doc_at(engine, &hit.doc_key, Some(hit.best_bead_id), None)?;
        // Refresh hit numbering to reflect the new document's periphery.
        Ok(())
    }

    pub fn navigate_back(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(pos) = self.nav_stack.pop() else {
            return Ok(());
        };
        self.open_doc_at(
            engine,
            &pos.doc_key,
            Some(pos.bead_id),
            Some(pos.scroll_line),
        )
    }

    pub fn toggle_mode(&mut self, engine: &mut Engine) -> crate::Result<()> {
        self.mode = self.mode.toggled();
        self.what_if = None;
        self.recompute(engine)
    }

    pub fn set_lens(&mut self, engine: &mut Engine, expr: &str) -> crate::Result<()> {
        let expr = expr.trim();
        if expr.is_empty() {
            return Err(crate::GlasError::msg("lens expression cannot be empty"));
        }
        let snap = engine.snapshot_working_state();
        let crystal = if self.counterfactual_baseline {
            engine.import_symbol_state(&self.baseline_symbols)?;
            let c = eval_lens_expr(engine, expr, &self.fallback_lens);
            engine.restore_working_state(snap);
            c?
        } else {
            eval_lens_expr(engine, expr, &self.fallback_lens)?
        };
        self.active_lens_expr = expr.to_string();
        self.active_lens = crystal;
        self.what_if = None;
        self.lens_index_dirty = true;
        self.recompute(engine)
    }

    pub fn toggle_counterfactual(&mut self, engine: &mut Engine) -> crate::Result<()> {
        self.counterfactual_baseline = !self.counterfactual_baseline;
        self.what_if = None;
        self.lens_index_dirty = true;
        self.recompute(engine)
    }

    fn push_undo(&mut self, engine: &Engine) {
        if self.undo_stack.len() >= 64 {
            self.undo_stack.remove(0);
        }
        self.undo_stack.push(engine.snapshot_working_state());
        self.redo_stack.clear();
    }

    pub fn undo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(snapshot) = self.undo_stack.pop() else {
            return Ok(());
        };
        let current = engine.snapshot_working_state();
        self.redo_stack.push(current);
        engine.restore_working_state(snapshot);
        self.what_if = None;
        self.lens_index_dirty = true;
        self.recompute(engine)
    }

    pub fn redo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let Some(snapshot) = self.redo_stack.pop() else {
            return Ok(());
        };
        let current = engine.snapshot_working_state();
        self.undo_stack.push(current);
        engine.restore_working_state(snapshot);
        self.what_if = None;
        self.lens_index_dirty = true;
        self.recompute(engine)
    }

    pub fn reset_to_baseline(&mut self, engine: &mut Engine) -> crate::Result<Vec<String>> {
        self.push_undo(engine);
        let baseline = self.baseline_symbols.clone();
        engine.import_symbol_state(&baseline)?;
        self.counterfactual_baseline = false;
        self.what_if = None;
        self.lens_index_dirty = true;
        self.recompute(engine)?;
        let lines = vec!["sandbox reset to persistent baseline".to_string()];
        self.last_result_lines = lines.clone();
        Ok(lines)
    }

    pub fn quick_cultivate(&mut self, engine: &mut Engine, sign: i8) -> crate::Result<Vec<String>> {
        let sym = if self.active_sym.trim().is_empty() {
            "me"
        } else {
            self.active_sym.trim()
        };
        let op = if sign >= 0 { "+=" } else { "-=" };
        let line = format!("{} {} ${}", sym, op, self.position.bead_id);
        self.execute_inline(engine, &line)
    }

    pub fn what_if_preview(
        &mut self,
        engine: &mut Engine,
        whole_doc: bool,
    ) -> crate::Result<FrontierDelta> {
        let target = {
            let trimmed = self.active_lens_expr.trim();
            if engine.symbol(trimmed).is_some() {
                trimmed.to_string()
            } else if !self.active_sym.trim().is_empty() && engine.symbol(self.active_sym.trim()).is_some() {
                self.active_sym.trim().to_string()
            } else {
                trimmed.to_string()
            }
        };
        let base_lens = if engine.symbol(&target).is_some() {
            let ast = parser::parse_expr_str(&target)?;
            match engine.eval_ast(&ast)? {
                Value::Crystal(c) => c,
                Value::Rotor(r) => r.to,
            }
        } else if self.counterfactual_baseline {
            let snap = engine.snapshot_working_state();
            engine.import_symbol_state(&self.baseline_symbols)?;
            let c = self.active_lens.clone();
            engine.restore_working_state(snap);
            c
        } else {
            self.active_lens.clone()
        };
        let added: Vec<usize> = if whole_doc {
            self.layout.bead_ids.clone()
        } else {
            vec![self.position.bead_id]
        };
        let delta = frontier::what_if_delta(engine.data(), &base_lens, &added);
        self.what_if = Some(WhatIfView { whole_doc, delta: delta.clone() });
        Ok(delta)
    }

    pub fn execute_inline(&mut self, engine: &mut Engine, raw: &str) -> crate::Result<Vec<String>> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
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
                    if self.active_lens_expr == "__last__" {
                        return Err(crate::GlasError::msg(
                            "cannot save the transient last-crystal lens; use a named lens expression",
                        ));
                    }
                    self.push_undo(engine);
                    let line = format!("let {} = {}", sym, self.active_lens_expr);
                    let res = engine.execute(&line)?;
                    self.last_result_lines = render_run_result(engine, &res);
                    self.active_sym = sym.to_string();
                    self.lens_index_dirty = true;
                    self.recompute(engine)?;
                    self.last_result_lines.clone()
                }
                "suspend" => {
                    if arg.is_empty() {
                        return Err(crate::GlasError::msg("usage: :suspend <name>"));
                    }
                    let path = self.save_expedition(engine, arg)?;
                    self.request_exit = Some(ReaderExitRequest::Suspend(arg.to_string()));
                    vec![format!("expedition suspended to {}", path.display())]
                }
                "source" => vec![
                    format!("lens: {}", self.active_lens_expr),
                    format!("symbol: {}", self.active_sym),
                    format!(
                        "sandbox symbols: {} · poles: {}",
                        engine.symbol_names().len(),
                        engine.poles_for(&self.active_sym).len()
                    ),
                ],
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
                        "load" | "resume" => {
                            return Err(crate::GlasError::msg(
                                "leave the reader and use `:resume <name>` to load an expedition",
                            ))
                        }
                        _ => {
                            return Err(crate::GlasError::msg(
                                "usage: :expedition save <name> | list",
                            ))
                        }
                    }
                }
                "help" => vec![
                    "reader commands: :commit · :reset · :save <sym> · :suspend <name> · :expedition save <name> | list · :source".to_string(),
                ],
                other => {
                    return Err(crate::GlasError::msg(format!(
                        "unknown reader command ':{}'",
                        other
                    )))
                }
            };
            self.last_result_lines = lines.clone();
            return Ok(lines);
        }

        let previous = engine.snapshot_working_state();
        let res = engine.execute(trimmed)?;
        self.undo_stack.push(previous);
        if self.undo_stack.len() > 64 {
            self.undo_stack.remove(0);
        }
        self.redo_stack.clear();
        let lines = render_run_result(engine, &res);
        self.last_witnesses = engine.last_witnesses().to_vec();
        self.last_result_lines = lines.clone();
        if self.active_lens_expr == "__last__" {
            match engine.last_value() {
                Some(Value::Crystal(c)) => self.fallback_lens = Some(c.clone()),
                Some(Value::Rotor(r)) => self.fallback_lens = Some(r.to.clone()),
                None => {}
            }
        }
        self.lens_index_dirty = true;
        self.recompute(engine)?;
        Ok(lines)
    }

    pub fn save_expedition(&self, engine: &Engine, name: &str) -> crate::Result<PathBuf> {
        let safe = safe_expedition_name(name)?;
        let path = expedition_path(&engine.cartridge.dir, &safe)?;
        let dir = path.parent().unwrap();
        fs::create_dir_all(dir)?;
        let exp = ExpeditionFile {
            version: EXPEDITION_VERSION,
            name: safe,
            current: self.position.clone(),
            nav_stack: self.nav_stack.clone(),
            active_lens_expr: self.active_lens_expr.clone(),
            active_sym: self.active_sym.clone(),
            mode: self.mode,
            baseline: self.baseline_symbols.clone(),
            sandbox: engine.export_symbol_state(),
            fallback_lens_core: self.fallback_lens.as_ref().map(|c| c.core.clone()),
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
        let path = expedition_path(cartridge_dir, name)?;
        let text = fs::read_to_string(&path).map_err(|e| {
            crate::GlasError::msg(format!(
                "failed to read expedition '{}': {}",
                name, e
            ))
        })?;
        let exp: ExpeditionFile = serde_json::from_str(&text)?;
        if exp.version != EXPEDITION_VERSION {
            return Err(crate::GlasError::msg(format!(
                "unsupported expedition version {}",
                exp.version
            )));
        }
        let pre_reader = engine.snapshot_working_state();
        engine.begin_sandbox_scope()?;
        engine.import_symbol_state(&exp.sandbox)?;
        let fallback_lens = exp.fallback_lens_core.map(fallback_crystal_from_core);
        let layout = DocumentLayout::build(engine, &exp.current.doc_key, width)?;
        let bead = if layout.bead_ids.contains(&exp.current.bead_id) {
            exp.current.bead_id
        } else {
            layout.bead_ids[0]
        };
        let scroll = exp
            .current
            .scroll_line
            .min(layout.lines.len().saturating_sub(1));
        let lens = eval_lens_expr(engine, &exp.active_lens_expr, &fallback_lens)?;
        let mut state = ReaderState {
            position: ReaderPosition {
                doc_key: exp.current.doc_key.clone(),
                bead_id: bead,
                scroll_line: scroll,
            },
            nav_stack: exp.nav_stack,
            active_lens_expr: exp.active_lens_expr,
            active_sym: exp.active_sym,
            mode: exp.mode,
            active_lens: lens,
            layout,
            width,
            behind: Vec::new(),
            periphery: Vec::new(),
            dropped: Vec::new(),
            baseline_symbols: exp.baseline,
            pre_reader: Some(pre_reader),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            zen: false,
            counterfactual_baseline: false,
            last_result_lines: Vec::new(),
            last_witnesses: Vec::new(),
            what_if: None,
            request_exit: None,
            fallback_lens,
            lens_index: None,
            lens_index_dirty: true,
        };
        state.recompute(engine)?;
        for hit in &mut state.periphery {
            hit.diff_added = false;
        }
        state.dropped.clear();
        Ok(state)
    }

    pub fn discard(mut self, engine: &mut Engine) {
        if let Some(snapshot) = self.pre_reader.take() {
            engine.restore_working_state(snapshot);
        }
    }

    pub fn commit(mut self, engine: &mut Engine) -> crate::Result<()> {
        engine.persist_symbol_state()?;
        if let Some(snapshot) = self.pre_reader.take() {
            engine.restore_working_state(snapshot);
        }
        engine.reload_persistent_symbols()?;
        self.baseline_symbols = engine.export_symbol_state();
        Ok(())
    }

    pub fn suspend(mut self, engine: &mut Engine, name: &str) -> crate::Result<PathBuf> {
        let path = self.save_expedition(engine, name)?;
        if let Some(snapshot) = self.pre_reader.take() {
            engine.restore_working_state(snapshot);
        }
        Ok(path)
    }
}

// ---------------------------------------------------------------------------
// TUI ("submarine")
// ---------------------------------------------------------------------------

pub(crate) struct TerminalGuard {
    active: bool,
}

impl TerminalGuard {
    pub(crate) fn enter() -> crate::Result<Self> {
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

#[derive(Clone, Debug, PartialEq, Eq)]
enum InputMode {
    None,
    Lens,
    Command,
    SuspendName,
}

struct UiState {
    input: InputMode,
    buf: String,
    exit_prompt: bool,
    overlay: Overlay,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Overlay {
    None,
    Result,
    Provenance,
    WhatIf,
}

impl UiState {
    fn new() -> Self {
        UiState {
            input: InputMode::None,
            buf: String::new(),
            exit_prompt: false,
            overlay: Overlay::None,
        }
    }
}

fn deck_lines(state: &ReaderState, ui: &UiState, engine: &Engine) -> Vec<String> {
    let mut lines = Vec::new();
    let mode = state.mode.as_str();
    let status = if state.counterfactual_baseline {
        "BASELINE PREVIEW".to_string()
    } else {
        let (added, removed) = state.sandbox_diff_counts(engine);
        if added == 0 && removed == 0 {
            "clean".to_string()
        } else {
            format!("sandbox +{} -{}", added, removed)
        }
    };
    lines.push(format!("◉ lens {}   [{}]   [{}]", state.active_lens_expr, mode, status));
    if !state.behind.is_empty() {
        let behind = state
            .behind
            .iter()
            .map(|p| format!("{} {:.2}", p.label, p.score))
            .collect::<Vec<_>>()
            .join(" · ");
        lines.push(format!("behind: {}", behind));
    } else {
        lines.push("behind: (no constituent pole match)".to_string());
    }
    if ui.overlay != Overlay::None {
        return lines;
    }
    lines.push(format!("ahead ({})", mode));
    for (idx, hit) in state.periphery.iter().take(5).enumerate() {
        let mark = if hit.diff_added { "+" } else { " " };
        lines.push(format!(
            "#{} {} {}  ${}  {:.2}  [{}]",
            idx + 1,
            mark,
            hit.title,
            hit.best_bead_id,
            hit.score,
            hit.provenance_line()
        ));
    }
    if !state.dropped.is_empty() {
        let dropped = state
            .dropped
            .iter()
            .take(3)
            .map(|h| h.title.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        lines.push(format!("- dropped: {}", dropped));
    }
    if let Some(w) = &state.what_if {
        let scope = if w.whole_doc { "whole doc" } else { "active bead" };
        lines.push(format!(
            "what-if ({}): +{} frontier · +{} wall unlocked",
            scope, w.delta.new_frontier_count, w.delta.wall_unlocked_count
        ));
        for hit in w.delta.new_frontier.iter().take(3) {
            lines.push(format!(
                "  + {}  [{}]",
                hit.title,
                hit.provenance_line()
            ));
        }
        for w in w.delta.wall_unlocked.iter().take(3) {
            lines.push(format!(
                "  + {}  {:.2} → {:.2}",
                w.title, w.old_score, w.new_score
            ));
        }
    }
    if !state.last_result_lines.is_empty() {
        for line in state.last_result_lines.iter().take(2) {
            lines.push(line.clone());
        }
    }
    if ui.input != InputMode::None {
        let prefix = match ui.input {
            InputMode::Lens => "lens> ",
            InputMode::Command => ":",
            InputMode::SuspendName => "expedition name> ",
            InputMode::None => "",
        };
        lines.push(format!("{}{}", prefix, ui.buf));
    } else {
        lines.push("j/k scroll · 1-5 jump · Tab counterfactual · m mode · v what-if · p provenance · : sandbox · q exit".to_string());
    }
    lines
}

fn overlay_lines(state: &ReaderState, ui: &UiState, engine: &Engine) -> Vec<String> {
    match ui.overlay {
        Overlay::None => Vec::new(),
        Overlay::Result => {
            if state.last_result_lines.is_empty() {
                vec!["no command result card".to_string()]
            } else {
                let mut lines = vec!["result card (Esc to dismiss)".to_string()];
                lines.extend(state.last_result_lines.iter().cloned());
                if !state.last_witnesses.is_empty() {
                    lines.push(format!(
                        "witnesses: {}",
                        state
                            .last_witnesses
                            .iter()
                            .take(4)
                            .enumerate()
                            .map(|(i, w)| format!("#{} {}", i + 1, w.title))
                            .collect::<Vec<_>>()
                            .join(" · ")
                    ));
                }
                lines
            }
        }
        Overlay::Provenance => {
            let mut lines = vec![
                "provenance — press 1..3 to jump to an anchoring constituent passage (Esc to dismiss)"
                    .to_string(),
            ];
            for (idx, p) in state.behind.iter().enumerate() {
                let excerpt = p
                    .bead_id
                    .and_then(|id| engine.bead_full_text(id).ok())
                    .map(|t| {
                        let flat = t.split_whitespace().collect::<Vec<_>>().join(" ");
                        if flat.chars().count() > 180 {
                            let mut cut: String = flat.chars().take(177).collect();
                            cut.push_str("...");
                            cut
                        } else {
                            flat
                        }
                    })
                    .unwrap_or_default();
                lines.push(format!(
                    "{} {} {:.2}  {}  bead ${}  {}",
                    idx + 1,
                    p.label,
                    p.score,
                    p.bead_title.as_deref().unwrap_or(""),
                    p.bead_id.map(|i| i.to_string()).unwrap_or_else(|| "-".to_string()),
                    excerpt
                ));
            }
            if state.behind.is_empty() {
                lines.push("no constituent pole match for this bead".to_string());
            }
            lines.push(format!("active bead: ${}", state.position.bead_id));
            lines
        }
        Overlay::WhatIf => {
            let mut lines = vec!["what-if preview (Esc to dismiss)".to_string()];
            if let Some(w) = &state.what_if {
                lines.push(format!(
                    "scope: {} · +{} new frontier · +{} wall unlocked",
                    if w.whole_doc { "whole doc" } else { "active bead" },
                    w.delta.new_frontier_count,
                    w.delta.wall_unlocked_count
                ));
                for hit in w.delta.new_frontier.iter() {
                    lines.push(format!("+ {}  [{}]", hit.title, hit.provenance_line()));
                }
                for wall in w.delta.wall_unlocked.iter() {
                    lines.push(format!(
                        "+ {}  {:.2} → {:.2}",
                        wall.title, wall.old_score, wall.new_score
                    ));
                }
            } else {
                lines.push("press v to compute what-if delta".to_string());
            }
            let _ = engine;
            lines
        }
    }
}

fn draw_ui(
    frame: &mut Frame<'_>,
    state: &ReaderState,
    ui: &UiState,
    engine: &Engine,
) {
    let area = frame.area();
    let show_deck = !state.zen;
    let chunks = if show_deck {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),
                Constraint::Percentage(75),
                Constraint::Percentage(25),
            ])
            .split(area)
    } else {
        Layout::default()
            .direction(Direction::Vertical)
            .constraints([Constraint::Length(1), Constraint::Min(1)])
            .split(area)
    };
    let top_area = chunks[0];
    let main_area = chunks[1];
    let deck_area = if show_deck { Some(chunks[2]) } else { None };

    let (added, removed) = state.sandbox_diff_counts(engine);
    let sandbox = if state.counterfactual_baseline {
        "BASELINE PREVIEW".to_string()
    } else if added == 0 && removed == 0 {
        "clean".to_string()
    } else {
        format!("sandbox +{} -{}", added, removed)
    };
    let (ord, total) = state
        .layout
        .bead_ordinal(state.position.bead_id)
        .unwrap_or((1, state.layout.bead_ids.len().max(1)));
    let year = state
        .layout
        .year
        .map(|y| format!(" ({})", y))
        .unwrap_or_default();
    let top_text = format!(
        " {} {}  ${} · {}/{}  [{}]  [{}]",
        state.layout.title,
        year,
        state.position.bead_id,
        ord,
        total,
        state.mode.as_str(),
        sandbox
    );
    let top = Paragraph::new(TuiLine::from(Span::styled(
        top_text,
        Style::default().add_modifier(Modifier::BOLD),
    )));
    frame.render_widget(top, top_area);

    let main_height = main_area.height as usize;
    let start = state
        .position
        .scroll_line
        .min(state.layout.lines.len().saturating_sub(1));
    let end = (start + main_height).min(state.layout.lines.len());
    let mut main_lines: Vec<TuiLine> = Vec::new();
    for line in &state.layout.lines[start..end] {
        let marker = if line.bead_id == Some(state.position.bead_id) {
            "▸ "
        } else {
            "  "
        };
        let text = format!("{}{}", marker, line.text);
        let style = if line.bead_header {
            Style::default().add_modifier(Modifier::BOLD)
        } else if line.bead_id == Some(state.position.bead_id) {
            Style::default()
        } else {
            Style::default().add_modifier(Modifier::DIM)
        };
        main_lines.push(TuiLine::from(Span::styled(text, style)));
    }
    if main_lines.is_empty() {
        main_lines.push(TuiLine::from(""));
    }
    let main = Paragraph::new(main_lines).block(
        Block::default()
            .borders(Borders::NONE)
            .padding(ratatui::widgets::Padding::new(0, 1, 0, 1)),
    );
    frame.render_widget(main, main_area);

    if let Some(deck_area) = deck_area {
        let lines = if ui.overlay != Overlay::None {
            overlay_lines(state, ui, engine)
        } else if ui.exit_prompt {
            vec![
                "uncommitted sandbox edits — [c]ommit to sqlite / [s]uspend expedition / [d]iscard / [Esc] stay"
                    .to_string(),
            ]
        } else {
            deck_lines(state, ui, engine)
        };
        let paragraph = if ui.exit_prompt {
            Paragraph::new(lines.join("\n")).style(
                Style::default().add_modifier(Modifier::BOLD | Modifier::REVERSED),
            )
        } else {
            Paragraph::new(lines.join("\n")).wrap(Wrap { trim: false })
        };
        frame.render_widget(paragraph, deck_area);
    }
}

fn handle_key(
    state: &mut ReaderState,
    ui: &mut UiState,
    engine: &mut Engine,
    key: crossterm::event::KeyEvent,
    page_height: usize,
) -> crate::Result<()> {
    if key.kind == KeyEventKind::Release {
        return Ok(());
    }
    let code = key.code;
    if ui.input != InputMode::None {
        match code {
            KeyCode::Esc => {
                ui.input = InputMode::None;
                ui.buf.clear();
            }
            KeyCode::Enter => {
                let mode = std::mem::replace(&mut ui.input, InputMode::None);
                let buf = std::mem::take(&mut ui.buf);
                match mode {
                    InputMode::Lens => {
                        ui.overlay = Overlay::None;
                        let _ = state.set_lens(engine, &buf)?;
                    }
                    InputMode::Command => {
                        let line = if buf.trim_start().starts_with(':') {
                            buf
                        } else {
                            format!(":{}", buf)
                        };
                        let _ = state.execute_inline(engine, &line)?;
                        ui.overlay = Overlay::Result;
                    }
                    InputMode::SuspendName => {
                        let name = if buf.trim().is_empty() {
                            "expedition".to_string()
                        } else {
                            buf
                        };
                        state.request_exit = Some(ReaderExitRequest::Suspend(name));
                    }
                    InputMode::None => {}
                }
            }
            KeyCode::Backspace => {
                ui.buf.pop();
            }
            KeyCode::Char(c) => ui.buf.push(c),
            _ => {}
        }
        return Ok(());
    }
    if ui.exit_prompt {
        match code {
            KeyCode::Char('c') | KeyCode::Char('C') => {
                state.request_exit = Some(ReaderExitRequest::Commit);
            }
            KeyCode::Char('s') | KeyCode::Char('S') => {
                ui.exit_prompt = false;
                ui.input = InputMode::SuspendName;
                ui.buf = "expedition".to_string();
            }
            KeyCode::Char('d') | KeyCode::Char('D') => {
                state.request_exit = Some(ReaderExitRequest::Discard);
            }
            KeyCode::Esc => {
                ui.exit_prompt = false;
            }
            _ => {}
        }
        return Ok(());
    }
    if ui.overlay != Overlay::None && matches!(code, KeyCode::Esc | KeyCode::Char('q')) {
        ui.overlay = Overlay::None;
        return Ok(());
    }
    if ui.overlay == Overlay::Provenance {
        if let KeyCode::Char(c @ '1'..='3') = code {
            if let Some(p) = c
                .to_digit(10)
                .and_then(|d| state.behind.get(d as usize - 1))
            {
                if let Some(id) = p.bead_id {
                    if id < engine.data().len() {
                        let dk = engine.data().bead(id).doc_key.clone();
                        state.nav_stack.push(state.position.clone());
                        state.open_doc_at(engine, &dk, Some(id), None)?;
                        ui.overlay = Overlay::None;
                        return Ok(());
                    }
                }
            }
        }
    }
    match code {
        KeyCode::Char('q') | KeyCode::Esc => {
            if state.dirty(engine) {
                ui.exit_prompt = true;
            } else {
                state.request_exit = Some(ReaderExitRequest::Discard);
            }
        }
        KeyCode::Char('j') | KeyCode::Down => {
            state.scroll_by(engine, 1)?;
        }
        KeyCode::Char('k') | KeyCode::Up => {
            state.scroll_by(engine, -1)?;
        }
        KeyCode::PageDown => {
            state.scroll_by(engine, page_height.max(1) as isize)?;
        }
        KeyCode::PageUp => {
            state.scroll_by(engine, -(page_height.max(1) as isize))?;
        }
        KeyCode::Char(']') | KeyCode::Char('n') => {
            state.jump_bead(engine, 1)?;
        }
        KeyCode::Char('[') | KeyCode::Char('N') => {
            state.jump_bead(engine, -1)?;
        }
        KeyCode::Char(c @ '1'..='5') => {
            if let Some(digit) = c.to_digit(10) {
                state.jump_periphery(engine, digit as usize)?;
            }
        }
        KeyCode::Backspace => {
            state.navigate_back(engine)?;
        }
        KeyCode::Char('u') => {
            state.undo(engine)?;
        }
        KeyCode::Char('r') if key.modifiers.contains(KeyModifiers::CONTROL) => {
            state.redo(engine)?;
        }
        KeyCode::Tab => {
            state.toggle_counterfactual(engine)?;
        }
        KeyCode::Char('m') => {
            state.toggle_mode(engine)?;
        }
        KeyCode::Char('v') => {
            if ui.overlay == Overlay::WhatIf {
                ui.overlay = Overlay::None;
            } else {
                let _ = state.what_if_preview(engine, false)?;
                ui.overlay = Overlay::WhatIf;
            }
        }
        KeyCode::Char('V') => {
            let _ = state.what_if_preview(engine, true)?;
            ui.overlay = Overlay::WhatIf;
        }
        KeyCode::Char('p') => {
            if ui.overlay == Overlay::Provenance {
                ui.overlay = Overlay::None;
            } else {
                ui.overlay = Overlay::Provenance;
            }
        }
        KeyCode::Char('+') | KeyCode::Char('=') => {
            let _ = state.quick_cultivate(engine, 1)?;
            ui.overlay = Overlay::Result;
        }
        KeyCode::Char('-') | KeyCode::Char('_') => {
            let _ = state.quick_cultivate(engine, -1)?;
            ui.overlay = Overlay::Result;
        }
        KeyCode::Char('l') => {
            ui.overlay = Overlay::None;
            ui.input = InputMode::Lens;
            ui.buf.clear();
        }
        KeyCode::Char(':') => {
            ui.overlay = Overlay::None;
            ui.input = InputMode::Command;
            ui.buf.clear();
        }
        KeyCode::Char('z') => {
            state.zen = !state.zen;
        }
        _ => {}
    }
    Ok(())
}

fn run_tui_inner(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    state: &mut ReaderState,
    ui: &mut UiState,
    engine: &mut Engine,
) -> crate::Result<()> {
    loop {
        let size = terminal.size()?;
        let width = size.width as usize;
        let height = size.height as usize;
        if width != state.width && width >= 20 {
            state.width = width;
            let _ = state.reload_layout(engine, None)?;
        }
        let page_height = if state.zen {
            height.saturating_sub(2)
        } else {
            (height.saturating_sub(2) * 75 / 100).max(1)
        };
        terminal.draw(|frame| draw_ui(frame, state, ui, engine))?;
        if state.request_exit.is_some() {
            return Ok(());
        }
        if event::poll(Duration::from_millis(100))? {
            match event::read()? {
                Event::Key(key) => handle_key(state, ui, engine, key, page_height)?,
                Event::Resize(_, _) => {}
                _ => {}
            }
        }
    }
}

/// Launch the interactive turn-based TUI reader. The terminal is always
/// restored even when the draw/event loop panics.
pub fn run_tui(
    engine: &mut Engine,
    state: ReaderState,
) -> crate::Result<ReaderOutcome> {
    let guard = TerminalGuard::enter()?;
    let mut state = state;
    let mut ui = UiState::new();
    let backend = CrosstermBackend::new(stdout());
    let mut terminal = Terminal::new(backend)?;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_tui_inner(&mut terminal, &mut state, &mut ui, engine)
    }));
    let _ = terminal.show_cursor();
    drop(guard);
    match result {
        Ok(inner) => {
            if let Err(err) = inner {
                state.discard(engine);
                return Err(err);
            }
        }
        Err(payload) => std::panic::resume_unwind(payload),
    }
    match state.request_exit.take() {
        Some(ReaderExitRequest::Commit) => {
            state.commit(engine)?;
            Ok(ReaderOutcome::Committed)
        }
        Some(ReaderExitRequest::Suspend(name)) => {
            let path = state.suspend(engine, &name)?;
            Ok(ReaderOutcome::Suspended { path })
        }
        Some(ReaderExitRequest::Discard) | None => {
            state.discard(engine);
            Ok(ReaderOutcome::Discarded)
        }
    }
}

/// Resume an expedition directly into the TUI.
pub fn run_expedition_tui(
    engine: &mut Engine,
    cartridge_dir: &Path,
    name: &str,
    width: usize,
) -> crate::Result<ReaderOutcome> {
    let state = ReaderState::load_expedition(engine, cartridge_dir, name, width)?;
    run_tui(engine, state)
}
