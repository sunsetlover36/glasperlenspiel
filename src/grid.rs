use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{self, stdout, IsTerminal};
use std::path::{Path, PathBuf};
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
use crossterm::{cursor, execute};
use ratatui::backend::CrosstermBackend;
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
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
use crate::engine::{Engine, EngineStateSnapshot, SymbolStateExport};
use crate::frontier::{self, FrontierHit};
use crate::engine::RunResult;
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
}

#[derive(Clone, Debug)]
pub struct ReadBuffer {
    pub doc_key: String,
    pub title: String,
    pub year: Option<i32>,
    pub lines: Vec<ReadLine>,
    pub bead_order: Vec<usize>,
    pub bead_starts: BTreeMap<usize, usize>,
    pub target_bead: usize,
    pub scroll_line: usize,
}

pub fn read_wrap_width(terminal_width: usize) -> usize {
    terminal_width.saturating_sub(6).min(78).max(20)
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
        let width = read_wrap_width(terminal_width);
        let mut lines: Vec<ReadLine> = Vec::new();
        let mut bead_starts = BTreeMap::new();
        for (idx, &id) in ids.iter().enumerate() {
            let b = data.bead(id);
            let full = engine
                .bead_full_text(id)
                .unwrap_or_else(|_| b.snippet.clone());
            bead_starts.insert(id, lines.len());
            let mut wrote = false;
            for paragraph in full.lines() {
                let wrapped = wrap_read_paragraph(paragraph, width);
                for line in wrapped {
                    lines.push(ReadLine {
                        text: line,
                        bead_id: Some(id),
                    });
                    wrote = true;
                }
            }
            if !wrote {
                lines.push(ReadLine {
                    text: b.snippet.clone(),
                    bead_id: Some(id),
                });
            }
            if idx + 1 < ids.len() {
                lines.push(ReadLine {
                    text: String::new(),
                    bead_id: None,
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
            target_bead,
            scroll_line,
        })
    }

    pub fn max_scroll(&self, body_h: usize) -> usize {
        self.lines.len().saturating_sub(body_h.max(1))
    }

    pub fn scroll(&mut self, delta: isize, body_h: usize) {
        let max = self.max_scroll(body_h) as isize;
        self.scroll_line = (self.scroll_line as isize + delta).clamp(0, max) as usize;
    }

    pub fn jump_bead(&mut self, dir: i32, body_h: usize) {
        let Some(pos) = self.bead_order.iter().position(|&id| id == self.target_bead) else {
            return;
        };
        let next = (pos as i32 + dir).clamp(0, self.bead_order.len().saturating_sub(1) as i32) as usize;
        let id = self.bead_order[next];
        self.target_bead = id;
        let line = *self.bead_starts.get(&id).unwrap_or(&0);
        let max = self.max_scroll(body_h);
        self.scroll_line = line.min(max);
    }

    pub fn position_label(&self) -> String {
        let idx = self
            .bead_order
            .iter()
            .position(|&id| id == self.target_bead)
            .unwrap_or(0);
        format!("{}/{}", idx + 1, self.bead_order.len())
    }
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
            Cell::Wire | Cell::Sink => Vec::new(),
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
            Cell::Sink => Dir::ALL.to_vec(),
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
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Board {
    pub name: String,
    pub cells: BTreeMap<Pos, Cell>,
}

impl Board {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            cells: BTreeMap::new(),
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
        Cell::Source { .. } | Cell::Wire => {}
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
            }
        }
        Err(e) => CellEval::error(e.to_string()),
    }
}

fn wrap_operand(eval: &CellEval) -> String {
    if eval.atom {
        eval.compiled.clone()
    } else {
        format!("({})", eval.compiled)
    }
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
    dirty: &HashSet<Pos>,
    stack: &mut Vec<Pos>,
    cycle_cells: &mut HashSet<Pos>,
) -> CellEval {
    if !dirty.contains(&pos) {
        if let Some(cached) = cache.get(&pos) {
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
        return ce;
    }
    let Some(cell) = board.cells.get(&pos).cloned() else {
        return CellEval::incomplete();
    };
    if matches!(cell, Cell::Wire) {
        return CellEval::incomplete();
    }
    stack.push(pos);
    let ce = match cell {
        Cell::Source { expr } => eval_source(engine, &expr),
        Cell::Wire => CellEval::incomplete(),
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
    };
    stack.pop();
    if ce.error.as_deref() == Some("cycle") {
        cycle_cells.insert(pos);
    }
    cache.insert(pos, ce.clone());
    ce
}

fn child_for_driver(
    engine: &mut Engine,
    board: &Board,
    driver: Option<Pos>,
    what: &str,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &HashSet<Pos>,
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
    if eval.value.is_none() {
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
    dirty: &HashSet<Pos>,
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
            let lv = left.value.as_ref().unwrap();
            let rv = right.value.as_ref().unwrap();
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
    dirty: &HashSet<Pos>,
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
    }
}

fn eval_sink(
    engine: &mut Engine,
    board: &Board,
    pos: Pos,
    cache: &mut HashMap<Pos, CellEval>,
    dirty: &HashSet<Pos>,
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
    }
}

pub fn evaluate_board(engine: &mut Engine, board: &Board) -> GridEvaluation {
    let mut cache: HashMap<Pos, CellEval> = HashMap::new();
    let mut cycle_cells: HashSet<Pos> = HashSet::new();
    let dirty: HashSet<Pos> = board.cells.keys().copied().collect();
    let mut stack = Vec::new();
    for pos in board.cells.keys() {
        if !matches!(board.cells[pos], Cell::Wire) {
            eval_cell_cached(
                engine,
                board,
                *pos,
                &mut cache,
                &dirty,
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
    witnesses: Vec<InspectWitness>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GridMode {
    Normal,
    Input,
    Picker,
    Inspect,
    Result,
    Help,
}

struct GridUi {
    mode: GridMode,
    input: String,
    picker: Option<GridPicker>,
    inspect: Option<GridInspect>,
    result_lines: Vec<String>,
    message: Option<String>,
    wire_draw: bool,
}

impl Default for GridUi {
    fn default() -> Self {
        Self {
            mode: GridMode::Normal,
            input: String::new(),
            picker: None,
            inspect: None,
            result_lines: Vec::new(),
            message: None,
            wire_draw: false,
        }
    }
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
    undo_stack: Vec<Board>,
    redo_stack: Vec<Board>,
    yank: Option<Cell>,
    active_stepper: Option<Pos>,
    baseline_symbols: SymbolStateExport,
    committed_sandbox: bool,
    view: ViewMode,
    read: Option<ReadBuffer>,
    read_input: Option<String>,
    read_message: Option<String>,
    request_exit: bool,
    view_w: u16,
    view_h: u16,
}

impl GridApp {
    fn new(board: Board, baseline_symbols: SymbolStateExport) -> Self {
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
            view: ViewMode::Grid,
            read: None,
            read_input: None,
            read_message: None,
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

    fn reset_eval_state(&mut self, engine: &mut Engine, reset_sinks: bool) -> crate::Result<()> {
        self.cache.clear();
        self.cycle_cells.clear();
        self.deps_rev = build_rev_deps(&self.board);
        if reset_sinks {
            self.sink_prev.clear();
            self.changed_sinks.clear();
        }
        let dirty: HashSet<Pos> = self.board.cells.keys().copied().collect();
        let mut cycle_tmp = HashSet::new();
        let mut stack = Vec::new();
        for pos in self.board.cells.keys() {
            if !matches!(self.board.cells[pos], Cell::Wire) {
                eval_cell_cached(
                    engine,
                    &self.board,
                    *pos,
                    &mut self.cache,
                    &dirty,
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
        let dirty_set: HashSet<Pos> = dirty.iter().copied().collect();
        let mut cycle_tmp = self.cycle_cells.clone();
        let mut stack = Vec::new();
        for pos in self.board.cells.keys() {
            if !matches!(self.board.cells[pos], Cell::Wire) {
                eval_cell_cached(
                    engine,
                    &self.board,
                    *pos,
                    &mut self.cache,
                    &dirty_set,
                    &mut stack,
                    &mut cycle_tmp,
                );
            }
        }
        self.cycle_cells = cycle_tmp;
        self.deps_rev = new_rev;
        self.update_sinks();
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

    fn push_undo(&mut self) {
        self.undo_stack.push(self.board.clone());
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
        self.push_undo();
        edit(&mut self.board);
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
        self.apply_edit(engine, &[pos], |board| board.put(pos, cell))
    }

    fn delete_cursor(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let pos = self.cursor;
        if self.board.cells.contains_key(&pos) {
            self.apply_edit(engine, &[pos], |board| {
                board.remove(pos);
            })?;
            if self.active_stepper == Some(pos) {
                self.active_stepper = None;
            }
        }
        Ok(())
    }

    fn rotate_cursor(&mut self, engine: &mut Engine) -> crate::Result<()> {
        let pos = self.cursor;
        if matches!(self.board.get(pos), Some(Cell::Operator { .. } | Cell::Stepper { .. })) {
            self.apply_edit(engine, &[pos], |board| {
                board.rotate_at(pos);
            })?;
        }
        Ok(())
    }

    fn cycle_stepper_mode(&mut self, engine: &mut Engine) -> crate::Result<bool> {
        let pos = self.cursor;
        if matches!(self.board.get(pos), Some(Cell::Stepper { .. })) {
            self.apply_edit(engine, &[pos], |board| {
                if let Some(cell) = board.cells.get_mut(&pos) {
                    cell.cycle_stepper_mode();
                }
            })?;
            self.active_stepper = Some(pos);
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
        self.apply_edit(engine, &[pos], |board| board.put(pos, cell))?;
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
        self.push_undo();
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
        if steppers.is_empty() {
            return Ok(());
        }
        let old_board = self.board.clone();
        let old_rev = self.deps_rev.clone();
        self.push_undo();
        self.board.tick_all_steppers();
        if self.active_stepper.is_none() {
            self.active_stepper = steppers.first().copied();
        }
        self.recompute_after(engine, &steppers, Some(&old_board), Some(&old_rev));
        Ok(())
    }

    fn undo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        if let Some(prev) = self.undo_stack.pop() {
            self.redo_stack.push(self.board.clone());
            self.board = prev;
            self.reset_eval_state(engine, false)?;
        }
        Ok(())
    }

    fn redo(&mut self, engine: &mut Engine) -> crate::Result<()> {
        if let Some(next) = self.redo_stack.pop() {
            self.undo_stack.push(self.board.clone());
            self.board = next;
            self.reset_eval_state(engine, false)?;
        }
        Ok(())
    }

    fn enter_read_buffer(&mut self, buffer: ReadBuffer) {
        self.read = Some(buffer);
        self.read_input = None;
        self.read_message = None;
        self.view = ViewMode::Read;
    }

    fn enter_read(
        &mut self,
        engine: &Engine,
        doc_key: &str,
        bead_id: usize,
    ) -> crate::Result<()> {
        let buffer = ReadBuffer::build(engine, doc_key, bead_id, self.view_w as usize)?;
        self.enter_read_buffer(buffer);
        Ok(())
    }

    fn exit_read(&mut self) {
        self.view = ViewMode::Grid;
        self.read = None;
        self.read_input = None;
        self.read_message = None;
    }

    fn open_cursor_target(&mut self, engine: &mut Engine) -> crate::Result<bool> {
        let Some(ev) = self.cache.get(&self.cursor) else {
            return Ok(false);
        };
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

    fn read_body_height(&self) -> usize {
        (self.view_h as usize).saturating_sub(2).max(1)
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
            KeyCode::Char('j') | KeyCode::Down => {
                let h = self.read_body_height();
                if let Some(read) = self.read.as_mut() {
                    read.scroll(1, h);
                    self.read_message = None;
                }
            }
            KeyCode::Char('k') | KeyCode::Up => {
                let h = self.read_body_height();
                if let Some(read) = self.read.as_mut() {
                    read.scroll(-1, h);
                    self.read_message = None;
                }
            }
            KeyCode::PageDown => {
                let h = self.read_body_height();
                if let Some(read) = self.read.as_mut() {
                    read.scroll(h as isize, h);
                    self.read_message = None;
                }
            }
            KeyCode::PageUp => {
                let h = self.read_body_height();
                if let Some(read) = self.read.as_mut() {
                    read.scroll(-(h as isize), h);
                    self.read_message = None;
                }
            }
            KeyCode::Char('g') => {
                if let Some(read) = self.read.as_mut() {
                    read.scroll_line = 0;
                    self.read_message = None;
                }
            }
            KeyCode::Char('G') => {
                let h = self.read_body_height();
                if let Some(read) = self.read.as_mut() {
                    read.scroll_line = read.max_scroll(h);
                    self.read_message = None;
                }
            }
            KeyCode::Char(']') => {
                let h = self.read_body_height();
                if let Some(read) = self.read.as_mut() {
                    read.jump_bead(1, h);
                    self.read_message = None;
                }
            }
            KeyCode::Char('[') => {
                let h = self.read_body_height();
                if let Some(read) = self.read.as_mut() {
                    read.jump_bead(-1, h);
                    self.read_message = None;
                }
            }
            KeyCode::Char(':') => {
                self.read_input = Some(String::new());
                self.read_message = None;
            }
            _ => {}
        }
        Ok(())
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
        GridInspect {
            pos: self.cursor,
            compiled,
            title,
            error,
            info,
            witnesses,
        }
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
            _ if looks_like_inline_statement(trimmed) => match engine.execute(trimmed) {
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
                    let _ = self.invalidate_all(engine);
                }
                Err(e) => ui.message = Some(format!("! {}", e)),
            },
            _ => {
                let expr = trimmed.to_string();
                let pos = self.cursor;
                if let Err(e) = self.apply_edit(engine, &[pos], |board| {
                    board.put(pos, Cell::Source { expr });
                }) {
                    ui.message = Some(format!("! {}", e));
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
                    ui.message = Some("m: place cursor on a stepper".to_string());
                }
            }
            KeyCode::Char('x') => self.delete_cursor(engine)?,
            KeyCode::Char('y') => self.yank_cursor(),
            KeyCode::Char('v') => {
                if !self.paste_cursor(engine)? {
                    ui.message = Some("clipboard is empty".to_string());
                }
            }
            KeyCode::Char('u') => self.undo(engine)?,
            KeyCode::Char(' ') if shift => self.tick_all(engine)?,
            KeyCode::Char(' ') => self.step_active(engine, 1)?,
            KeyCode::Char('t') => self.tick_all(engine)?,
            KeyCode::Char(']') => self.step_active(engine, 1)?,
            KeyCode::Char('[') | KeyCode::Backspace => self.step_active(engine, -1)?,
            KeyCode::Enter => match self.open_cursor_target(engine) {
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
            },
            KeyCode::Char('i') => {
                ui.inspect = Some(self.inspect_cursor(engine));
                ui.mode = GridMode::Inspect;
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
                }
                KeyCode::Backspace => {
                    ui.input.pop();
                }
                KeyCode::Char(c) => ui.input.push(c),
                KeyCode::Enter => {
                    let line = std::mem::take(&mut ui.input);
                    ui.mode = GridMode::Normal;
                    self.submit_input(engine, ui, &line);
                }
                _ => {}
            },
            GridMode::Picker => self.handle_picker_key(engine, ui, key),
            GridMode::Inspect => self.handle_inspect_key(engine, ui, key),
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
            let size = terminal.size()?;
            let w = size.width.max(1);
            let h = size.height.max(1);
            self.view_w = w;
            self.view_h = h.saturating_sub(1).max(1);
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
        if let Some(ev) = self.cache.get(&self.cursor) {
            if let Some(err) = &ev.error {
                return format!("! {}", err);
            }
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
    // there is untouched whitespace to the right.
    for (&pos, cell) in &app.board.cells {
        if !matches!(cell, Cell::Sink) {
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
    let status_text = if ui.mode == GridMode::Input {
        format!(": {}", ui.input)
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
        GridMode::Result => {
            if !ui.result_lines.is_empty() {
                draw_result_overlay(frame, area, &ui.result_lines);
            }
        }
        GridMode::Help => draw_help(frame, area),
        _ => {}
    }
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
    let col_w = read_wrap_width(area.width as usize) as u16;
    let col_x = area.x + area.width.saturating_sub(col_w) / 2;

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
    frame.render_widget(
        Paragraph::new(Span::styled(
            truncate_to_width(&title, col_w as usize),
            Style::default().add_modifier(Modifier::BOLD),
        )),
        title_area,
    );

    let body_y = area.y + 1;
    let body_h = area.height.saturating_sub(2) as usize;
    let body_area = Rect {
        x: col_x,
        y: body_y,
        width: col_w,
        height: body_h as u16,
    };
    let mut lines: Vec<TuiLine> = Vec::with_capacity(body_h);
    let start = read.scroll_line;
    for (idx, line) in read
        .lines
        .iter()
        .enumerate()
        .skip(start)
        .take(body_h)
    {
        let is_target_start = line
            .bead_id
            .map(|id| read.bead_starts.get(&id).copied() == Some(idx))
            .unwrap_or(false)
            && line.bead_id == Some(read.target_bead);
        let prefix = if is_target_start { "│ " } else { "  " };
        let inner_w = col_w.saturating_sub(2) as usize;
        let text = format!(
            "{}{}",
            prefix,
            truncate_to_width(&line.text, inner_w)
        );
        lines.push(TuiLine::from(if line.text.is_empty() {
            TuiLine::from("")
        } else if is_target_start {
            TuiLine::from(Span::styled(
                text,
                Style::default().add_modifier(Modifier::DIM),
            ))
        } else {
            TuiLine::from(text)
        }));
    }
    frame.render_widget(Paragraph::new(lines), body_area);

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
                line,
                Style::default().add_modifier(Modifier::BOLD),
            )),
            bottom_area,
        );
        let cx = col_x
            .saturating_add(2)
            .saturating_add(input.chars().count() as u16)
            .min(col_x.saturating_add(col_w.saturating_sub(1)));
        frame.set_cursor_position((cx, bottom_y));
    } else if let Some(msg) = &app.read_message {
        frame.render_widget(
            Paragraph::new(Span::styled(
                truncate_to_width(msg, col_w as usize),
                Style::default().add_modifier(Modifier::DIM),
            )),
            bottom_area,
        );
    } else {
        let pos = read.position_label();
        let text = format!(
            "{}{}",
            " ".repeat(col_w.saturating_sub(pos.len() as u16) as usize),
            pos
        );
        frame.render_widget(
            Paragraph::new(Span::styled(
                text,
                Style::default().add_modifier(Modifier::DIM),
            )),
            bottom_area,
        );
    }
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

fn draw_inspect(frame: &mut Frame<'_>, area: Rect, inspect: &GridInspect, _engine: &Engine) {
    let rect = modal_rect(area, 88.min(area.width.saturating_sub(4)), 16.min(area.height.saturating_sub(4)));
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
    let rect = modal_rect(area, 76.min(area.width.saturating_sub(4)), 18.min(area.height.saturating_sub(4)));
    frame.render_widget(Clear, rect);
    let lines = vec![
        TuiLine::from(Span::styled("grid", Style::default().add_modifier(Modifier::BOLD))),
        TuiLine::from(""),
        TuiLine::from("h j k l / arrows   move (H J K L = 5)"),
        TuiLine::from("p                  pick symbol / document / bead source"),
        TuiLine::from(":                  edit source expression or command"),
        TuiLine::from("                   :save <n> :load <n> :boards :commit :reset :help"),
        TuiLine::from("+ - & > a ? b      operators: + - & >> : ? bridge"),
        TuiLine::from("s                  stepper »   o sink ◉   w wire   W wire-draw"),
        TuiLine::from("r                  rotate operator/stepper"),
        TuiLine::from("m                  cycle stepper mode (witnesses/poles/neighbors/beads)"),
        TuiLine::from("Space              step active stepper   Shift+Space/t  tick all"),
        TuiLine::from("[ ] / Backspace    step backward / forward"),
        TuiLine::from("Enter              open current result in continuous reader"),
        TuiLine::from("i                  inspect cell witnesses (1..4 jump)"),
        TuiLine::from("x y v              delete / yank / paste cell"),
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

    fn empty_read_buffer() -> ReadBuffer {
        ReadBuffer {
            doc_key: "doc".to_string(),
            title: "Doc".to_string(),
            year: None,
            lines: vec![ReadLine {
                text: "hello".to_string(),
                bead_id: Some(0),
            }],
            bead_order: vec![0],
            bead_starts: BTreeMap::from([(0, 0)]),
            target_bead: 0,
            scroll_line: 0,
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
}
