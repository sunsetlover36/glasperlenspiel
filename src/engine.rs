use std::collections::{BTreeSet, HashMap};
use std::io::{self, IsTerminal, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::algebra::{
    self, Crystal, CrystalCore, LawMode, Outcome, Rotor, ScoredBead, Value, WeightedVec,
};
use crate::ast::{self, BinOp, EverySystem, Expr, SolveConstraint, SolveKind, SolveSystem, Stmt};
use crate::cartridge::{Cartridge, CartridgeData, NewBead, PoleRow};
use crate::ingest::{self, LiteralEmbedding};
use crate::jev;
use crate::frontier;
use crate::parser;
use crate::{GlasError, Result};

#[derive(Clone, Debug)]
pub enum SymbolKind {
    PolesOnly,
    Snapshot(CrystalCore),
    Function {
        params: Vec<String>,
        body: Expr,
        live: bool,
    },
}

#[derive(Clone, Debug)]
pub struct SymbolDef {
    pub name: String,
    pub kind: SymbolKind,
    pub source: Option<String>,
}

#[derive(Clone, Debug)]
pub struct LensDef {
    pub name: String,
    pub rubric: String,
    pub model: String,
    /// Length equals the cartridge bead count. `f32::NAN` means "not scored
    /// by this lens"; a finite value (including explicit `0.0`) means scored.
    pub scores: Vec<f32>,
}

impl LensDef {
    pub fn scored_count(&self) -> usize {
        self.scores.iter().filter(|s| !s.is_nan()).count()
    }

    pub fn total_count(&self) -> usize {
        self.scores.len()
    }
}

#[derive(Clone, Debug)]
pub struct DeleteReport {
    pub name: String,
    pub removed_symbol: bool,
    pub removed_lens: bool,
    pub removed_poles: usize,
}

#[derive(Clone, Debug)]
pub struct LensCompileReport {
    pub name: String,
    pub model: String,
    pub evaluated: usize,
    pub cached: usize,
    pub fetched: usize,
    pub scored_count: usize,
    pub total_count: usize,
    pub crystal: Crystal,
}

impl SymbolDef {
    pub fn kind_label(&self) -> &'static str {
        match &self.kind {
            SymbolKind::PolesOnly => "poles",
            SymbolKind::Snapshot(_) => "snapshot",
            SymbolKind::Function { live: true, .. } => "live()",
            SymbolKind::Function { .. } => "fn",
        }
    }
}

#[derive(Clone, Debug)]
pub struct SolveSolution {
    pub label: String,
    pub score: f32,
    pub value: Value,
    /// When a user symbol is an exact alias of a whole corpus document, this
    /// carries the underlying doc_key without consuming a second solve slot.
    pub alias_doc: Option<String>,
    /// Set for ephemeral web candidates crawled during `:solve crawl`; the
    /// document was evaluated in-memory without writing to meta.sqlite.
    pub web_url: Option<String>,
}

#[derive(Clone, Debug)]
pub struct SolveReport {
    pub kind: String,
    pub equation: String,
    pub var: String,
    pub solutions: Vec<SolveSolution>,
    pub winner: Value,
    pub scanned: usize,
    /// `(scored beads, total beads)` when the horizon is a Jev lens.
    pub lens_coverage: Option<(usize, usize)>,
}

/// Ephemeral in-memory document candidate for `:solve crawl`. Never persisted
/// to meta.sqlite / vectors.f16 unless the player explicitly ingests it.
#[derive(Clone, Debug)]
pub struct WebCandidate {
    pub doc_key: String,
    pub title: String,
    pub source_url: String,
    pub year: Option<i32>,
    /// Normalized chunk vectors in the cartridge's embedding space.
    pub chunks: Vec<Vec<f32>>,
    /// Ephemeral crystal view of the document (chunks as positive poles).
    pub crystal: Crystal,
}

impl WebCandidate {
    pub fn from_chunks(
        doc_key: impl Into<String>,
        title: impl Into<String>,
        source_url: impl Into<String>,
        year: Option<i32>,
        chunks: Vec<Vec<f32>>,
    ) -> Self {
        let doc_key = doc_key.into();
        let title = title.into();
        let source_url = source_url.into();
        let mut core = CrystalCore::default();
        let mut normalized_chunks = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let v = algebra::normalize(&chunk);
            core.pos.push(WeightedVec {
                vec: v.clone(),
                weight: 1.0,
                doc_key: Some(doc_key.clone()),
            });
            normalized_chunks.push(v);
        }
        let empty = core.pos.is_empty();
        let outcome = if empty {
            Outcome::Empty { max_score: 0.0 }
        } else {
            Outcome::Named {
                title: title.clone(),
                fit: 1.0,
                coherence: 0.0,
            }
        };
        let crystal = Crystal {
            core,
            witnesses: Vec::new(),
            outcome,
            max_score: if empty { 0.0 } else { 1.0 },
            override_scores: None,
            peek: Vec::new(),
            is_probe: false,
            from_lens: false,
        };
        Self {
            doc_key,
            title,
            source_url,
            year,
            chunks: normalized_chunks,
            crystal,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EveryItem {
    pub label: String,
    pub score: f32,
    pub h_score: f32,
    pub condition_score: f32,
    pub failed: Option<String>,
    pub alias_doc: Option<String>,
    pub value: Value,
}

#[derive(Clone, Debug)]
pub struct EveryReport {
    pub var: String,
    pub horizon: String,
    pub held: usize,
    pub total: usize,
    pub counterexamples: Vec<EveryItem>,
    pub holding: Vec<EveryItem>,
    pub winner: Value,
    pub winner_label: String,
    pub winner_is_counterexample: bool,
    pub witnesses: Vec<ScoredBead>,
    pub scanned: usize,
    /// `(scored beads, total beads)` when the horizon is a Jev lens.
    pub lens_coverage: Option<(usize, usize)>,
}

#[derive(Clone, Debug)]
pub struct CheckMemberReport {
    pub lhs: String,
    pub rhs: String,
    pub negated: bool,
    /// Truth value of the proposition (`A in B`, or inverted for `A !in B`).
    pub holds: bool,
    /// Raw membership result (support >= threshold).
    pub membership: bool,
    pub support: f32,
    pub threshold: f32,
    /// True when the right-hand lens has no scored beads for the left crystal.
    pub unscored: bool,
    pub scored_count: usize,
    pub total_count: usize,
    pub lhs_value: Value,
}

#[derive(Clone, Debug)]
pub enum RunResult {
    Value(Value),
    Defined { name: String, detail: String },
    Cultivated { name: String, detail: String },
    Solved(SolveReport),
    Every(EveryReport),
    CheckMember(CheckMemberReport),
    Empty,
}

#[derive(Clone)]
struct EvalCtx<'a> {
    data: &'a CartridgeData,
    law: LawMode,
    symbols: &'a HashMap<String, SymbolDef>,
    poles: &'a HashMap<String, Vec<PoleRow>>,
    lenses: &'a HashMap<String, LensDef>,
    literals: &'a HashMap<String, LiteralEmbedding>,
    last: Option<&'a Value>,
    last_witnesses: &'a [ScoredBead],
    move_history: &'a HashMap<usize, (Value, Vec<ScoredBead>)>,
    map_clusters: &'a [Crystal],
    const_docs: Option<&'a HashMap<String, Crystal>>,
    horizon_cache: Option<&'a algebra::HorizonCache>,
    locals: HashMap<String, Value>,
    call_depth: usize,
}

#[derive(Clone)]
struct Candidate {
    label: String,
    value: Value,
    alias_doc: Option<String>,
    horizon_score: Option<f32>,
    web_url: Option<String>,
}

#[derive(Clone, Debug)]
pub struct MapClusterSummary {
    pub index: usize,
    pub source_count: usize,
    pub sources: Vec<String>,
}

#[derive(Clone)]
pub(crate) struct EngineStateSnapshot {
    symbols: HashMap<String, SymbolDef>,
    poles: HashMap<String, Vec<PoleRow>>,
    lenses: HashMap<String, LensDef>,
    literals: HashMap<String, LiteralEmbedding>,
    last: Option<Value>,
    last_witnesses: Vec<ScoredBead>,
    move_history: HashMap<usize, (Value, Vec<ScoredBead>)>,
    map_clusters: Vec<Crystal>,
    map_cluster_meta: Vec<MapClusterSummary>,
    peek_available: bool,
    overlay_active: bool,
    overlay_data: Option<CartridgeData>,
    sandbox_active: bool,
    move_count: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SymbolStateExport {
    pub symbols: Vec<(String, Option<String>)>,
    pub poles: Vec<PoleRow>,
}

pub struct Engine {
    pub cartridge: Cartridge,
    pub law: LawMode,
    pub solve_full: bool,
    symbols: HashMap<String, SymbolDef>,
    poles: HashMap<String, Vec<PoleRow>>,
    lenses: HashMap<String, LensDef>,
    literals: HashMap<String, LiteralEmbedding>,
    last: Option<Value>,
    last_witnesses: Vec<ScoredBead>,
    move_history: HashMap<usize, (Value, Vec<ScoredBead>)>,
    pub map_clusters: Vec<Crystal>,
    map_cluster_meta: Vec<MapClusterSummary>,
    peek_available: bool,
    interrupt: Arc<AtomicBool>,
    overlay_active: bool,
    overlay_data: Option<CartridgeData>,
    sandbox_active: bool,
    pub move_count: usize,
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Short human-readable elapsed time for transient progress lines.
pub fn format_elapsed_short(d: Duration) -> String {
    let secs = d.as_secs();
    if secs < 60 {
        format!("{:.1}s", d.as_secs_f64())
    } else {
        format!("{}m{:02}s", secs / 60, secs % 60)
    }
}

#[derive(Clone, Debug)]
struct PreparedDocCentroid {
    doc_key: String,
    centered: Vec<f32>,
    lead_id: usize,
}

fn prepare_doc_centroids(data: &CartridgeData) -> Vec<PreparedDocCentroid> {
    let mean = &data.corpus_mean;
    let mut out = Vec::with_capacity(data.centroid_order.len());
    for dk in &data.centroid_order {
        if let Some(doc) = data.centroids.get(dk) {
            if let Some(&lead_id) = doc.bead_ids.first() {
                let centered = algebra::center_and_normalize(&doc.vector, mean);
                out.push(PreparedDocCentroid {
                    doc_key: dk.clone(),
                    centered,
                    lead_id,
                });
            }
        }
    }
    out
}

/// Fast lightweight candidate for `solve`: builds the exact doc core but
/// derives witnesses from precomputed doc centroids rather than a full
/// O(N * poles * dim) materialization per candidate.
fn lightweight_doc_crystal(
    data: &CartridgeData,
    doc_key: &str,
    docs: &[PreparedDocCentroid],
) -> Crystal {
    let core = algebra::doc_core(data, doc_key);
    let dim = data.dim;
    let cand_centered = docs
        .iter()
        .find(|d| d.doc_key == doc_key)
        .map(|d| d.centered.clone())
        .unwrap_or_else(|| match algebra::crystal_pos_centroid(&core) {
            Some(v) => algebra::center_and_normalize(&v, &data.corpus_mean),
            None => vec![0.0f32; dim],
        });
    let mut scored: Vec<(f32, usize)> = docs
        .iter()
        .map(|d| (algebra::dot(&cand_centered, &d.centered).max(0.0), d.lead_id))
        .collect();
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let max_score = scored.first().map(|(s, _)| *s).unwrap_or(0.0);
    let mut witnesses: Vec<ScoredBead> = Vec::new();
    let mut seen_docs = std::collections::HashSet::new();
    for (s, id) in scored {
        if s < algebra::TAU_FLOOR {
            break;
        }
        let b = data.bead(id);
        if seen_docs.insert(b.doc_key.clone()) {
            witnesses.push(ScoredBead {
                bead_id: id,
                doc_key: b.doc_key.clone(),
                title: b.title.clone(),
                year: b.year,
                section: b.section.clone(),
                score: s,
                snippet: b.snippet.clone(),
                provenance: Vec::new(),
            });
            if witnesses.len() >= algebra::WITNESS_LIMIT {
                break;
            }
        }
    }
    let coh_n = witnesses.len().min(5);
    let mut coherence = 0.0f32;
    if coh_n >= 2 {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for a in 0..coh_n {
            for b in (a + 1)..coh_n {
                sum += data.dot_raw_pair(witnesses[a].bead_id, witnesses[b].bead_id);
                cnt += 1;
            }
        }
        coherence = sum / cnt as f32;
    }
    let n_distinct = witnesses.len();
    let outcome = if n_distinct == 0 || max_score < algebra::TAU_FLOOR {
        Outcome::Empty { max_score }
    } else if max_score >= algebra::TAU_NAMED
        && n_distinct >= 2
        && coherence >= algebra::COHERENCE_MIN
    {
        Outcome::Named {
            title: witnesses
                .first()
                .map(|w| w.title.clone())
                .unwrap_or_else(|| "crystal".to_string()),
            fit: max_score,
            coherence,
        }
    } else if n_distinct >= 2 && coherence >= algebra::COHERENCE_MIN {
        Outcome::Unnamed {
            fit: max_score,
            coherence,
        }
    } else {
        Outcome::Empty { max_score }
    };
    if matches!(outcome, Outcome::Empty { .. }) {
        witnesses.clear();
    }
    let peek = witnesses.clone();
    Crystal {
        core,
        witnesses,
        outcome,
        max_score,
        override_scores: None,
        peek,
        is_probe: false,
        from_lens: false,
    }
}

fn collect_const_docs_walk(
    symbols: &HashMap<String, SymbolDef>,
    expr: &Expr,
    doc_titles: &mut BTreeSet<String>,
    idents: &mut BTreeSet<String>,
    visited: &mut BTreeSet<String>,
) {
    match expr {
        Expr::Doc(s) => {
            doc_titles.insert(s.clone());
        }
        Expr::Ident(name) => {
            idents.insert(name.clone());
            if let Some(SymbolDef {
                kind: SymbolKind::Function { body, .. },
                ..
            }) = symbols.get(name)
            {
                if visited.insert(name.clone()) {
                    collect_const_docs_walk(symbols, body, doc_titles, idents, visited);
                }
            }
        }
        Expr::Call { name, args } => {
            for a in args {
                collect_const_docs_walk(symbols, a, doc_titles, idents, visited);
            }
            if let Some(SymbolDef {
                kind: SymbolKind::Function { body, .. },
                ..
            }) = symbols.get(name)
            {
                if visited.insert(name.clone()) {
                    collect_const_docs_walk(symbols, body, doc_titles, idents, visited);
                }
            }
        }
        Expr::List(items) => {
            for e in items {
                collect_const_docs_walk(symbols, e, doc_titles, idents, visited);
            }
        }
        Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
            collect_const_docs_walk(symbols, e, doc_titles, idents, visited);
        }
        Expr::Binary { lhs, rhs, .. } => {
            collect_const_docs_walk(symbols, lhs, doc_titles, idents, visited);
            collect_const_docs_walk(symbols, rhs, doc_titles, idents, visited);
        }
        _ => {}
    }
}

#[derive(Clone, Copy, Debug)]
enum ConstraintScore {
    Positive(f32),
    Margin(f32),
}

fn horizon_tau(_mode: LawMode) -> f32 {
    algebra::TAU_FLOOR
}

fn lens_override_coverage(c: &Crystal) -> Option<(usize, usize)> {
    if !c.from_lens {
        return None;
    }
    let ov = c.override_scores.as_deref().unwrap_or(&[]);
    let scored = ov.iter().filter(|v| !v.is_nan()).count();
    Some((scored, ov.len()))
}

fn doc_horizon_score(
    h: &Crystal,
    data: &CartridgeData,
    dk: &str,
    prep: Option<&algebra::PreparedCenteredCore>,
) -> f32 {
    if h.from_lens {
        let Some(scores) = &h.override_scores else {
            return 0.0;
        };
        let Some(doc) = data.centroids.get(dk) else {
            return 0.0;
        };
        let vals: Vec<f32> = doc
            .bead_ids
            .iter()
            .filter_map(|id| {
                scores
                    .get(*id)
                    .copied()
                    .filter(|s| !s.is_nan())
            })
            .collect();
        if vals.is_empty() {
            return 0.0;
        }
        return top2_mean_scores(vals).clamp(0.0, 1.0);
    }
    let Some(doc) = data.centroids.get(dk) else {
        return 0.0;
    };
    match prep {
        Some(p) => {
            let centered = algebra::center_and_normalize(&doc.vector, &data.corpus_mean);
            p.score(&centered).clamp(0.0, 1.0)
        }
        None => 0.0,
    }
}

/// Horizon score used by `every`: in Glas (non-lens), combine the lead chunk
/// score with the top-2 chunk mean so long multi-section articles are not
/// diluted below stubby short pages.
fn every_doc_horizon_score(
    h: &Crystal,
    data: &CartridgeData,
    dk: &str,
    prep: Option<&algebra::PreparedCenteredCore>,
) -> f32 {
    if h.from_lens {
        return doc_horizon_score(h, data, dk, prep);
    }
    let Some(doc) = data.centroids.get(dk) else {
        return 0.0;
    };
    let Some(p) = prep else {
        return 0.0;
    };
    let Some(&lead_id) = doc.bead_ids.first() else {
        return 0.0;
    };
    let lead_score = p.score(data.centered_vector(lead_id)).clamp(0.0, 1.0);
    let mut chunk_scores: Vec<f32> = doc
        .bead_ids
        .iter()
        .filter(|id| match h.core.year {
            Some((lo, hi)) => data.beads[**id]
                .year
                .map(|y| y >= lo && y <= hi)
                .unwrap_or(false),
            None => true,
        })
        .map(|id| p.score(data.centered_vector(*id)).clamp(0.0, 1.0))
        .collect();
    if chunk_scores.is_empty() {
        chunk_scores.push(lead_score);
    }
    let top2 = top2_mean_scores(chunk_scores);
    (0.55 * lead_score + 0.45 * top2).clamp(0.0, 1.0)
}

/// Horizon score for an ephemeral web candidate against `h`: score each
/// embedded chunk against the prepared horizon core (top-2 mean), matching
/// `doc_horizon_score` semantics. Lens horizons are honest: web candidates
/// have no cached Jev scores, so they cannot join a lens horizon.
fn web_horizon_score(
    h: &Crystal,
    cand: &WebCandidate,
    data: &CartridgeData,
    prep: Option<&algebra::PreparedCenteredCore>,
) -> f32 {
    if h.from_lens {
        return 0.0;
    }
    if let Some((lo, hi)) = h.core.year {
        match cand.year {
            Some(y) if y >= lo && y <= hi => {}
            _ => return 0.0,
        }
    }
    if cand.chunks.is_empty() {
        return 0.0;
    }
    match prep {
        Some(p) => {
            let scores: Vec<f32> = cand
                .chunks
                .iter()
                .map(|v| {
                    p.score(&algebra::center_and_normalize(v, &data.corpus_mean))
                        .clamp(0.0, 1.0)
                })
                .collect();
            top2_mean_scores(scores).clamp(0.0, 1.0)
        }
        None => 0.0,
    }
}

#[derive(Clone)]
struct HorizonSpec {
    crystal: Crystal,
    prep: Option<algebra::PreparedCenteredCore>,
    pos_docs: BTreeSet<String>,
    neg_docs: BTreeSet<String>,
}

impl HorizonSpec {
    fn new(h: &Crystal, data: &CartridgeData, _law: LawMode) -> Self {
        let prep = Some(algebra::PreparedCenteredCore::new(&h.core, &data.corpus_mean));
        let pos_docs = h.core.pos.iter().filter_map(|w| w.doc_key.clone()).collect();
        let neg_docs = h.core.neg.iter().filter_map(|w| w.doc_key.clone()).collect();
        Self {
            crystal: h.clone(),
            prep,
            pos_docs,
            neg_docs,
        }
    }

    fn allow_pos_doc(&self, dk: &str) -> bool {
        self.pos_docs.contains(dk)
            && !self.neg_docs.contains(dk)
            && !self.crystal.core.excluded_docs.contains(dk)
    }

    fn doc_excluded(&self, dk: &str) -> bool {
        self.crystal.core.excluded_docs.contains(dk)
    }

    fn doc_year_ok(&self, data: &CartridgeData, dk: &str) -> bool {
        match self.crystal.core.year {
            None => true,
            Some((lo, hi)) => data
                .centroids
                .get(dk)
                .map(|doc| {
                    doc.bead_ids.iter().any(|id| {
                        data.beads[*id]
                            .year
                            .map(|y| y >= lo && y <= hi)
                            .unwrap_or(false)
                    })
                })
                .unwrap_or(false),
        }
    }

    fn doc_score(&self, data: &CartridgeData, dk: &str, _law: LawMode) -> f32 {
        doc_horizon_score(&self.crystal, data, dk, self.prep.as_ref())
    }

    fn every_doc_score(&self, data: &CartridgeData, dk: &str, _law: LawMode) -> f32 {
        every_doc_horizon_score(&self.crystal, data, dk, self.prep.as_ref())
    }

    fn symbol_score(&self, c: &Crystal, data: &CartridgeData, _law: LawMode) -> f32 {
        symbol_horizon_score(&self.crystal, c, data, self.prep.as_ref())
    }

    fn web_score(&self, wc: &WebCandidate, data: &CartridgeData, _law: LawMode) -> f32 {
        web_horizon_score(&self.crystal, wc, data, self.prep.as_ref())
    }
}

fn eval_horizon_crystals(
    ctx: &EvalCtx<'_>,
    expr: &Expr,
    verb: &str,
    label: &str,
) -> Result<Vec<Crystal>> {
    let exprs: Vec<&Expr> = match expr {
        Expr::List(items) => items.iter().collect(),
        other => vec![other],
    };
    if exprs.is_empty() {
        return Err(GlasError::msg("empty horizon list is not allowed"));
    }
    let mut out = Vec::with_capacity(exprs.len());
    for item in exprs {
        let value = eval_expr(ctx, item)?;
        let crystal = match value {
            Value::Crystal(c) => c,
            Value::Rotor(_) => {
                return Err(GlasError::msg(format!(
                    "{} horizon must evaluate to a crystal, not a rotor",
                    verb
                )));
            }
        };
        if !crystal.from_lens
            && crystal.core.pos.is_empty()
            && crystal.core.neg.is_empty()
        {
            if verb == "every" {
                return Err(GlasError::msg(format!(
                    "every horizon '{}' has neither a lens nor positive/negative poles",
                    label
                )));
            }
            return Err(GlasError::msg(format!(
                "{} horizon has neither a lens nor positive/negative poles",
                verb
            )));
        }
        out.push(crystal);
    }
    Ok(out)
}

/// Convert ephemeral web candidates into solver candidates, skipping any whose
/// `doc_key` already exists locally. When horizons are supplied, enforce the
/// same horizon affinity threshold as local documents against any member.
fn build_extra_candidates(
    extra: &[WebCandidate],
    data: &CartridgeData,
    law: LawMode,
    horizons: Option<&[HorizonSpec]>,
) -> Vec<Candidate> {
    let mut out = Vec::new();
    for wc in extra {
        if data.centroids.contains_key(&wc.doc_key) {
            continue;
        }
        let horizon_score = match horizons {
            None => None,
            Some(specs) => {
                let tau = horizon_tau(law);
                let mut best = 0.0f32;
                let mut allowed = false;
                for spec in specs {
                    let s = spec.web_score(wc, data, law);
                    let explicit_member = spec
                        .crystal
                        .core
                        .pos
                        .iter()
                        .any(|p| p.doc_key.as_deref() == Some(wc.doc_key.as_str()));
                    if s >= tau || explicit_member {
                        allowed = true;
                        if s > best {
                            best = s;
                        }
                    }
                }
                if !allowed {
                    continue;
                }
                Some(best)
            }
        };
        out.push(Candidate {
            label: wc.doc_key.clone(),
            value: Value::Crystal(wc.crystal.clone()),
            alias_doc: None,
            horizon_score,
            web_url: Some(wc.source_url.clone()),
        });
    }
    out
}

fn symbol_horizon_score(
    h: &Crystal,
    c: &Crystal,
    data: &CartridgeData,
    prep: Option<&algebra::PreparedCenteredCore>,
) -> f32 {
    if h.from_lens {
        let Some(scores) = &h.override_scores else {
            return 0.0;
        };
        let mut ids: BTreeSet<usize> = BTreeSet::new();
        for p in &c.core.pos {
            if let Some(dk) = &p.doc_key {
                if let Some(doc) = data.centroids.get(dk) {
                    ids.extend(doc.bead_ids.iter().copied());
                }
            }
        }
        // If the symbol has no corpus-document constituent poles (e.g. it
        // was built from an ephemeral literal), fall back to its witnesses.
        if ids.is_empty() {
            for w in &c.witnesses {
                ids.insert(w.bead_id);
            }
        }
        let vals: Vec<f32> = ids
            .into_iter()
            .filter_map(|id| {
                scores
                    .get(id)
                    .copied()
                    .filter(|s| !s.is_nan())
            })
            .collect();
        if vals.is_empty() {
            return 0.0;
        }
        return top2_mean_scores(vals).clamp(0.0, 1.0);
    }
    match prep {
        Some(p) => match algebra::core_summary_centered(data, &c.core) {
            Some(v) => p.score(&v).clamp(0.0, 1.0),
            None => match algebra::crystal_pos_centroid(&c.core) {
                Some(raw) => {
                    let v = algebra::center_and_normalize(&raw, &data.corpus_mean);
                    p.score(&v).clamp(0.0, 1.0)
                }
                None => 0.0,
            },
        },
        None => 0.0,
    }
}

fn eval_side_crystal(ctx: &EvalCtx<'_>, expr: &Expr) -> Option<Crystal> {
    match eval_expr(ctx, expr).ok()? {
        Value::Crystal(c) => Some(c),
        Value::Rotor(r) => Some(r.to),
    }
}

fn core_single_doc_key(core: &CrystalCore) -> Option<String> {
    let mut key: Option<String> = None;
    for w in core
        .pos
        .iter()
        .chain(core.neg.iter())
        .chain(core.guard.iter())
    {
        match &w.doc_key {
            Some(dk) => {
                if let Some(existing) = &key {
                    if existing != dk {
                        return None;
                    }
                } else {
                    key = Some(dk.clone());
                }
            }
            None => return None,
        }
    }
    key
}

fn membership_tau(_mode: LawMode) -> f32 {
    0.18
}

fn all_pos_doc_keys(core: &CrystalCore) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    if core.pos.is_empty() {
        return out;
    }
    for w in &core.pos {
        match &w.doc_key {
            Some(dk) => {
                out.insert(dk.clone());
            }
            None => return BTreeSet::new(),
        }
    }
    out
}

fn explicit_year_satisfied(
    data: &CartridgeData,
    docs: &BTreeSet<String>,
    year: Option<(i32, i32)>,
) -> bool {
    match year {
        None => true,
        Some((lo, hi)) => {
            for dk in docs {
                if let Some(doc) = data.centroids.get(dk) {
                    for id in &doc.bead_ids {
                        if let Some(y) = data.beads[*id].year {
                            if y >= lo && y <= hi {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        }
    }
}

fn top2_mean_scores(mut vals: Vec<f32>) -> f32 {
    vals.retain(|v| v.is_finite());
    if vals.is_empty() {
        return 0.0;
    }
    vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    let top = if vals.len() >= 2 {
        (vals[0] + vals[1]) * 0.5
    } else {
        vals[0]
    };
    top.max(0.0).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug)]
pub struct MembershipDetail {
    pub membership: bool,
    pub support: f32,
    pub threshold: f32,
    pub unscored: bool,
    pub scored_count: usize,
    pub total_count: usize,
}

fn membership_detail(
    membership: bool,
    support: f32,
    threshold: f32,
) -> MembershipDetail {
    MembershipDetail {
        membership,
        support,
        threshold,
        unscored: false,
        scored_count: 0,
        total_count: 0,
    }
}

/// First-class membership relation (`A in B`) used identically by top-level
/// `CheckMember`, `solve`, and `every`. Unlike corpus-wide `A & B` harmonic
/// resonance, this audits `A`'s own constituent evidence against `B`.
pub fn eval_membership_detail(
    data: &CartridgeData,
    a: &Crystal,
    b: &Crystal,
    mode: LawMode,
) -> MembershipDetail {
    let tau_in = membership_tau(mode);
    // 1. Empty operands.
    if (a.core.pos.is_empty() && !a.from_lens)
        || (b.core.pos.is_empty() && b.core.neg.is_empty() && !b.from_lens)
    {
        if b.from_lens {
            return MembershipDetail {
                membership: false,
                support: 0.0,
                threshold: 0.50,
                unscored: true,
                scored_count: 0,
                total_count: 0,
            };
        }
        return membership_detail(false, 0.0, tau_in);
    }

    // 2. Jev lens tier (authoritative over derived core.neg misses). Lens
    // probabilities are a different calibrated scale: membership is
    // prob >= 0.50, and unscored beads are explicitly unknown.
    let a_pos_docs = all_pos_doc_keys(&a.core);
    if b.from_lens {
        let mut ids: Vec<usize> = Vec::new();
        for dk in &a_pos_docs {
            if let Some(doc) = data.centroids.get(dk) {
                ids.extend(doc.bead_ids.iter().copied());
            }
        }
        if ids.is_empty() {
            ids.extend(a.witnesses.iter().map(|w| w.bead_id));
        }
        let total_count = ids.len();
        let scores = b.override_scores.as_deref();
        let vals: Vec<f32> = ids
            .into_iter()
            .filter_map(|id| {
                scores
                    .and_then(|s| s.get(id).copied())
                    .filter(|p| !p.is_nan())
            })
            .collect();
        if vals.is_empty() {
            return MembershipDetail {
                membership: false,
                support: 0.0,
                threshold: 0.50,
                unscored: true,
                scored_count: 0,
                total_count,
            };
        }
        let scored_count = vals.len();
        let prob = top2_mean_scores(vals);
        return MembershipDetail {
            membership: prob >= 0.50,
            support: prob,
            threshold: 0.50,
            unscored: false,
            scored_count,
            total_count,
        };
    }

    // 3. Explicit exclusion / set rejection tier.
    let b_neg_docs: BTreeSet<String> = b
        .core
        .neg
        .iter()
        .filter_map(|w| w.doc_key.clone())
        .chain(b.core.excluded_docs.iter().cloned())
        .collect();
    if !a_pos_docs.is_empty() && a_pos_docs.iter().all(|dk| b_neg_docs.contains(dk)) {
        return membership_detail(false, 0.0, tau_in);
    }

    // 4. Explicit constituent / set inclusion tier (a ⊆ b).
    let b_pos_docs: BTreeSet<String> = b
        .core
        .pos
        .iter()
        .filter_map(|w| w.doc_key.clone())
        .filter(|dk| !b_neg_docs.contains(dk))
        .collect();
    if !a_pos_docs.is_empty()
        && a.core.neg.is_empty()
        && a_pos_docs.iter().all(|dk| b_pos_docs.contains(dk))
        && explicit_year_satisfied(data, &a_pos_docs, b.core.year)
    {
        return membership_detail(true, 1.0, tau_in);
    }

    // 5. Direct local semantic audit tier (no third-party bystanders).
    let a_neg_docs: BTreeSet<String> = a
        .core
        .neg
        .iter()
        .filter_map(|w| w.doc_key.clone())
        .chain(a.core.excluded_docs.iter().cloned())
        .collect();
    let mut doc_ids: Vec<usize> = Vec::new();
    for dk in &a_pos_docs {
        if a_neg_docs.contains(dk) {
            continue;
        }
        if let Some(doc) = data.centroids.get(dk) {
            doc_ids.extend(doc.bead_ids.iter().copied());
        }
    }
    let had_doc_ids = !doc_ids.is_empty();
    let a_bead_ids: Vec<usize> = if let Some((lo, hi)) = b.core.year {
        let filtered: Vec<usize> = doc_ids
            .into_iter()
            .filter(|id| {
                data.beads[*id]
                    .year
                    .map(|y| y >= lo && y <= hi)
                    .unwrap_or(false)
            })
            .collect();
        if had_doc_ids && filtered.is_empty() {
            return membership_detail(false, 0.0, tau_in);
        }
        filtered
    } else {
        doc_ids
    };

    let score = {
        let prep_b = algebra::PreparedCenteredCore::new(&b.core, &data.corpus_mean);
        let cen_score = algebra::core_summary_centered(data, &a.core)
            .map(|v| prep_b.score(&v).clamp(0.0, 1.0))
            .unwrap_or(0.0);
        let own_top2 = if !a_bead_ids.is_empty() {
            let vals: Vec<f32> = a_bead_ids
                .iter()
                .map(|id| prep_b.score(data.centered_vector(*id)).clamp(0.0, 1.0))
                .collect();
            top2_mean_scores(vals)
        } else {
            let vals: Vec<f32> = a
                .core
                .pos
                .iter()
                .filter(|w| {
                    w.doc_key
                        .as_ref()
                        .map(|dk| !a_neg_docs.contains(dk))
                        .unwrap_or(true)
                })
                .map(|w| {
                    let c = algebra::center_and_normalize(&w.vec, &data.corpus_mean);
                    prep_b.score(&c).clamp(0.0, 1.0)
                })
                .collect();
            top2_mean_scores(vals)
        };
        let mut local = (0.50 * cen_score + 0.50 * own_top2).clamp(0.0, 1.0);
        let raw_a = if !a_bead_ids.is_empty() {
            let mut sum = vec![0.0f32; data.dim];
            for id in &a_bead_ids {
                let v = data.raw_vector(*id);
                for d in 0..data.dim.min(v.len()) {
                    sum[d] += v[d];
                }
            }
            if algebra::norm(&sum) > 1e-9 {
                algebra::normalize(&sum)
            } else {
                Vec::new()
            }
        } else {
            algebra::crystal_pos_centroid(&a.core).unwrap_or_default()
        };
        if !b.core.pos.is_empty()
            && (raw_a.is_empty()
                || !b
                    .core
                    .pos
                    .iter()
                    .any(|p| algebra::dot(&raw_a, &p.vec) > 0.0))
        {
            local = 0.0;
        }
        local
    };
    let score = if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    membership_detail(score >= tau_in, score, tau_in)
}

pub fn eval_membership(
    data: &CartridgeData,
    a: &Crystal,
    b: &Crystal,
    mode: LawMode,
) -> (bool, f32) {
    let d = eval_membership_detail(data, a, b, mode);
    (d.membership, d.support)
}

fn eval_crystal_as_side(ctx: &EvalCtx<'_>, expr: &Expr) -> Result<Crystal> {
    match eval_expr(ctx, expr)? {
        Value::Crystal(c) => Ok(c),
        Value::Rotor(r) => Ok(r.to),
    }
}

fn combine_membership_details(
    details: &[MembershipDetail],
    mode: LawMode,
) -> MembershipDetail {
    if details.is_empty() {
        return membership_detail(false, 0.0, membership_tau(mode));
    }
    let membership = details.iter().any(|d| d.membership);
    let any_unscored = details.iter().any(|d| d.unscored);
    let support = details
        .iter()
        .map(|d| d.support)
        .fold(0.0f32, f32::max)
        .clamp(0.0, 1.0);
    let scored_count = details.iter().map(|d| d.scored_count).sum();
    let total_count = details.iter().map(|d| d.total_count).sum();
    let threshold = if membership {
        details
            .iter()
            .filter(|d| d.membership)
            .map(|d| d.threshold)
            .fold(f32::INFINITY, f32::min)
    } else {
        details
            .iter()
            .map(|d| d.threshold)
            .fold(0.0f32, f32::max)
    };
    let threshold = if threshold.is_finite() && threshold > 0.0 {
        threshold
    } else {
        membership_tau(mode)
    };
    MembershipDetail {
        membership,
        support,
        threshold,
        unscored: !membership && any_unscored,
        scored_count,
        total_count,
    }
}

/// Evaluate `lhs in rhs` / `lhs !in rhs` where `rhs` may be a single crystal
/// expression or a bracket list (`[A, B, C]`). A list is logical OR: membership
/// holds if any listed target contains `lhs`; `!in` (negated by callers)
/// therefore requires none of them to contain `lhs`.
fn eval_membership_rhs_detail(
    ctx: &EvalCtx<'_>,
    lc: &Crystal,
    rhs: &Expr,
) -> Result<MembershipDetail> {
    match rhs {
        Expr::List(items) => {
            if items.is_empty() {
                return Err(GlasError::msg("empty list [] is not allowed"));
            }
            let mut details = Vec::with_capacity(items.len());
            for item in items {
                if matches!(item, Expr::List(_)) {
                    return Err(GlasError::msg("nested lists are not allowed"));
                }
                let rc = eval_crystal_as_side(ctx, item)?;
                details.push(eval_membership_detail(ctx.data, lc, &rc, ctx.law));
            }
            Ok(combine_membership_details(&details, ctx.law))
        }
        _ => {
            let rc = eval_crystal_as_side(ctx, rhs)?;
            Ok(eval_membership_detail(ctx.data, lc, &rc, ctx.law))
        }
    }
}

fn evaluate_system_constraint(
    ctx: &EvalCtx<'_>,
    constraint: &SolveConstraint,
) -> Option<ConstraintScore> {
    match constraint {
        SolveConstraint::Silence { lhs } => {
            let c = eval_side_crystal(ctx, lhs)?;
            if !c.is_empty() {
                return None;
            }
            let tau = horizon_tau(ctx.law);
            let margin = 1.0 - (c.max_score / tau).clamp(0.0, 1.0);
            Some(ConstraintScore::Margin(margin.clamp(0.0, 1.0)))
        }
        SolveConstraint::Existence { lhs } => {
            let c = eval_side_crystal(ctx, lhs)?;
            if c.is_empty() {
                return None;
            }
            let fit = c.fit();
            if !fit.is_finite() || fit <= 0.0 {
                return None;
            }
            Some(ConstraintScore::Positive(fit.clamp(0.0, 1.0)))
        }
        SolveConstraint::Equation { lhs, rhs } => {
            let lc = eval_side_crystal(ctx, lhs)?;
            let rc = eval_side_crystal(ctx, rhs)?;
            if lc.is_empty() || rc.is_empty() {
                return None;
            }
            let sim = algebra::crystal_similarity(ctx.data, &lc, &rc);
            if !sim.is_finite() || sim < 0.10 {
                return None;
            }
            Some(ConstraintScore::Positive(sim.clamp(0.0, 1.0)))
        }
        SolveConstraint::NonIdentity { lhs, rhs } => {
            let lc = eval_side_crystal(ctx, lhs)?;
            let rc = eval_side_crystal(ctx, rhs)?;
            if algebra::cores_effectively_equal(&lc.core, &rc.core) {
                return None;
            }
            if let (Some(a), Some(b)) = (
                core_single_doc_key(&lc.core),
                core_single_doc_key(&rc.core),
            ) {
                if a == b {
                    return None;
                }
            }
            let sim = algebra::crystal_similarity(ctx.data, &lc, &rc);
            if !sim.is_finite() || sim >= 0.78 {
                return None;
            }
            let margin = (1.0 - sim).clamp(0.22, 1.0);
            Some(ConstraintScore::Margin(margin))
        }
        SolveConstraint::Member { lhs, rhs } => {
            let lc = eval_side_crystal(ctx, lhs)?;
            let detail = eval_membership_rhs_detail(ctx, &lc, rhs).ok()?;
            if detail.membership && !detail.unscored {
                Some(ConstraintScore::Positive(detail.support.clamp(0.0, 1.0)))
            } else {
                None
            }
        }
        SolveConstraint::NotMember { lhs, rhs } => {
            let lc = eval_side_crystal(ctx, lhs)?;
            let detail = eval_membership_rhs_detail(ctx, &lc, rhs).ok()?;
            if detail.unscored || detail.membership {
                None
            } else {
                let tau = membership_tau(ctx.law);
                let margin = (1.0 - (detail.support / tau).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                Some(ConstraintScore::Margin(margin))
            }
        }
    }
}

fn combine_system_scores(
    pos: &[f32],
    neg: &[f32],
    horizon: Option<f32>,
) -> f32 {
    let score = if !pos.is_empty() {
        let min_pos = pos.iter().cloned().fold(f32::INFINITY, f32::min);
        let sum_log = pos
            .iter()
            .map(|s| (*s).max(1e-12).ln())
            .sum::<f32>();
        let geo = (sum_log / pos.len() as f32).exp();
        let pos_combined = 0.65 * min_pos + 0.35 * geo;
        let mut s = match horizon {
            Some(h) => 0.85 * pos_combined + 0.15 * h,
            None => pos_combined,
        };
        if !neg.is_empty() {
            let mean_neg = neg.iter().sum::<f32>() / neg.len() as f32;
            s *= 0.95 + 0.05 * mean_neg;
        }
        s
    } else {
        let mean_neg = if neg.is_empty() {
            0.0
        } else {
            neg.iter().sum::<f32>() / neg.len() as f32
        };
        match horizon {
            Some(h) => h * (0.75 + 0.25 * mean_neg),
            None => mean_neg,
        }
    };
    if score.is_finite() {
        score.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn every_tau_named(_mode: LawMode) -> f32 {
    0.26
}

/// Evaluate one constraint for a universal claim (`every`).
/// Returns `(holds, satisfaction_score, violation_severity)`.
fn evaluate_every_constraint(
    ctx: &EvalCtx<'_>,
    constraint: &SolveConstraint,
) -> (bool, Option<ConstraintScore>, f32) {
    let tau_floor = horizon_tau(ctx.law);
    let tau_named = every_tau_named(ctx.law);
    match constraint {
        SolveConstraint::Silence { lhs } => match eval_side_crystal(ctx, lhs) {
            None => (false, None, 1.0),
            Some(c) => {
                if c.is_empty() {
                    let margin = (1.0 - (c.max_score / tau_floor).clamp(0.0, 1.0))
                        .clamp(0.0, 1.0);
                    (true, Some(ConstraintScore::Margin(margin)), 0.0)
                } else {
                    (false, None, c.fit().clamp(0.0, 1.0))
                }
            }
        },
        SolveConstraint::Existence { lhs } => match eval_side_crystal(ctx, lhs) {
            None => (false, None, 1.0),
            Some(c) => {
                if !c.is_empty() {
                    let fit = c.fit();
                    if fit.is_finite() && fit > 0.0 {
                        (true, Some(ConstraintScore::Positive(fit.clamp(0.0, 1.0))), 0.0)
                    } else {
                        (false, None, 1.0)
                    }
                } else {
                    let sev = (1.0 - (c.max_score / tau_floor).clamp(0.0, 1.0))
                        .clamp(0.0, 1.0);
                    (false, None, sev)
                }
            }
        },
        SolveConstraint::Equation { lhs, rhs } => {
            match (eval_side_crystal(ctx, lhs), eval_side_crystal(ctx, rhs)) {
                (Some(lc), Some(rc)) if !lc.is_empty() && !rc.is_empty() => {
                    let sim = algebra::crystal_similarity(ctx.data, &lc, &rc);
                    if !sim.is_finite() {
                        (false, None, 1.0)
                    } else if sim >= tau_named {
                        (true, Some(ConstraintScore::Positive(sim.clamp(0.0, 1.0))), 0.0)
                    } else {
                        let sev = (1.0 - sim.max(0.0) / tau_named).clamp(0.0, 1.0);
                        (false, None, sev)
                    }
                }
                _ => (false, None, 1.0),
            }
        }
        SolveConstraint::NonIdentity { lhs, rhs } => {
            match (eval_side_crystal(ctx, lhs), eval_side_crystal(ctx, rhs)) {
                (Some(lc), Some(rc)) => {
                    let sim = algebra::crystal_similarity(ctx.data, &lc, &rc);
                    let same_core = algebra::cores_effectively_equal(&lc.core, &rc.core);
                    let same_doc = match (
                        core_single_doc_key(&lc.core),
                        core_single_doc_key(&rc.core),
                    ) {
                        (Some(a), Some(b)) => a == b,
                        _ => false,
                    };
                    if same_core || same_doc || !sim.is_finite() || sim >= 0.78 {
                        let sev = if sim.is_finite() { sim.clamp(0.0, 1.0) } else { 1.0 };
                        (false, None, sev)
                    } else {
                        (true, Some(ConstraintScore::Margin((1.0 - sim).clamp(0.22, 1.0))), 0.0)
                    }
                }
                _ => (false, None, 1.0),
            }
        }
        SolveConstraint::Member { lhs, rhs } => match eval_side_crystal(ctx, lhs) {
            Some(lc) => match eval_membership_rhs_detail(ctx, &lc, rhs) {
                Ok(detail) => {
                    let tau = if detail.threshold > 0.0 {
                        detail.threshold
                    } else {
                        membership_tau(ctx.law)
                    };
                    if detail.membership && !detail.unscored {
                        (
                            true,
                            Some(ConstraintScore::Positive(detail.support.clamp(0.0, 1.0))),
                            0.0,
                        )
                    } else {
                        let sev =
                            (1.0 - (detail.support / tau).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                        (false, None, if detail.unscored { 1.0 } else { sev })
                    }
                }
                Err(_) => (false, None, 1.0),
            },
            None => (false, None, 1.0),
        },
        SolveConstraint::NotMember { lhs, rhs } => match eval_side_crystal(ctx, lhs) {
            Some(lc) => match eval_membership_rhs_detail(ctx, &lc, rhs) {
                Ok(detail) => {
                    if detail.unscored {
                        (false, None, 1.0)
                    } else if !detail.membership {
                        let tau = membership_tau(ctx.law);
                        let margin = (1.0 - (detail.support / tau).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                        (true, Some(ConstraintScore::Margin(margin)), 0.0)
                    } else {
                        (false, None, detail.support.clamp(0.40, 1.0))
                    }
                }
                Err(_) => (false, None, 1.0),
            },
            None => (false, None, 1.0),
        },
    }
}

/// Evaluate all constraints for one universal member.
/// Returns `(holds, satisfaction, violation_severity, failed_constraint)`.
fn evaluate_every_member(
    ctx: &EvalCtx<'_>,
    constraints: &[SolveConstraint],
) -> (bool, f32, f32, Option<String>) {
    let mut holds = true;
    let mut pos: Vec<f32> = Vec::new();
    let mut neg: Vec<f32> = Vec::new();
    let mut max_sev = -1.0f32;
    let mut failed: Option<String> = None;
    for constraint in constraints {
        let (ok, sat, sev) = evaluate_every_constraint(ctx, constraint);
        if ok {
            if let Some(sat) = sat {
                match sat {
                    ConstraintScore::Positive(v) => pos.push(v),
                    ConstraintScore::Margin(v) => neg.push(v),
                }
            }
        } else {
            holds = false;
            if sev > max_sev {
                max_sev = sev;
                failed = Some(constraint.to_string());
            }
        }
    }
    if holds {
        let satisfaction = combine_system_scores(&pos, &neg, None);
        (true, satisfaction, 0.0, None)
    } else {
        (false, 0.0, max_sev.clamp(0.0, 1.0), failed)
    }
}

fn every_lead_bead(data: &CartridgeData, item: &EveryItem) -> Option<ScoredBead> {
    if let Some(w) = item.value.witnesses().first() {
        let mut w = w.clone();
        w.score = item.score;
        return Some(w);
    }
    let dk = item
        .alias_doc
        .clone()
        .or_else(|| match &item.value {
            Value::Crystal(c) => core_single_doc_key(&c.core),
            Value::Rotor(_) => None,
        })
        .or_else(|| {
            if data.centroids.contains_key(&item.label) {
                Some(item.label.clone())
            } else {
                None
            }
        })?;
    let doc = data.centroids.get(&dk)?;
    let id = *doc.bead_ids.first()?;
    let b = data.bead(id);
    Some(ScoredBead {
        bead_id: id,
        doc_key: b.doc_key.clone(),
        title: b.title.clone(),
        year: b.year,
        section: b.section.clone(),
        score: item.score,
        snippet: b.snippet.clone(),
        provenance: Vec::new(),
    })
}

fn push_seed_bead(
    data: &CartridgeData,
    bead_id: usize,
    max_seeds: usize,
    seeds: &mut Vec<String>,
    seen_urls: &mut std::collections::HashSet<String>,
    seen_docs: &mut std::collections::HashSet<String>,
) {
    if seeds.len() >= max_seeds || bead_id >= data.len() {
        return;
    }
    let bead = data.bead(bead_id);
    let Some(url) = crate::crawl::canonicalize_url(&bead.source_url) else {
        return;
    };
    let doc_key = bead.doc_key.to_lowercase();
    if !doc_key.is_empty() && !seen_docs.insert(doc_key) {
        return;
    }
    if seen_urls.insert(url.clone()) {
        seeds.push(url);
    }
}

fn solve_kind_exprs_and_var(kind: &SolveKind) -> (Vec<&Expr>, &str) {
    match kind {
        SolveKind::Equation { lhs, rhs } => (vec![lhs, rhs], "x"),
        SolveKind::Existence { lhs } => (vec![lhs], "x"),
        SolveKind::OpSearch { a, b, c } => (vec![a, b, c], "x"),
        SolveKind::System(sys) => (sys.all_exprs(), sys.var.as_str()),
    }
}

impl Engine {
    fn push_doc_seed_url(
        &self,
        doc_key: &str,
        max_seeds: usize,
        seeds: &mut Vec<String>,
        seen: &mut std::collections::HashSet<String>,
    ) {
        if seeds.len() >= max_seeds {
            return;
        }
        let data = self.data();
        let Some(doc) = data.centroids.get(doc_key) else {
            return;
        };
        for id in &doc.bead_ids {
            if let Some(url) = crate::crawl::canonicalize_url(&data.beads[*id].source_url) {
                if seen.insert(url.clone()) {
                    seeds.push(url);
                }
                return;
            }
        }
    }

    fn prepare_solve_literals(&mut self, kind: &SolveKind) -> Result<()> {
        let (roots, all_functions) = match kind {
            SolveKind::Equation { lhs, rhs } => (vec![lhs, rhs], true),
            SolveKind::Existence { lhs } => (vec![lhs], true),
            SolveKind::OpSearch { a, b, c } => (vec![a, b, c], true),
            SolveKind::System(system) => {
                let mut roots = Vec::new();
                if let Some(h) = &system.horizon {
                    roots.push(h);
                }
                for c in &system.constraints {
                    roots.extend(c.exprs());
                }
                (roots, true)
            }
        };
        self.prepare_literals(&roots, all_functions)
    }

    /// Run an offline solve for `stmt` without committing `_` / `last_witnesses`.
    pub fn solve_local(&mut self, stmt: &Stmt) -> Result<SolveReport> {
        let Stmt::Solve(kind) = stmt else {
            return Err(GlasError::msg("solve_local expects a solve statement"));
        };
        self.prepare_solve_literals(kind)?;
        algebra::with_peek(false, || self.run_solve(kind))
    }

    /// Run `stmt` (a `Stmt::Solve`) with additional ephemeral web candidates
    /// appended to the local candidate pool, and commit the winning solution
    /// as `_`.
    pub fn solve_with_extra_candidates(
        &mut self,
        stmt: &Stmt,
        extra: &[WebCandidate],
    ) -> Result<SolveReport> {
        let Stmt::Solve(kind) = stmt else {
            return Err(GlasError::msg(
                "solve_with_extra_candidates expects a solve statement",
            ));
        };
        self.peek_available = false;
        self.prepare_solve_literals(kind)?;
        let report = algebra::with_peek(false, || self.run_solve_with_extra(kind, extra))?;
        self.last_witnesses = report.winner.witnesses().to_vec();
        self.last = Some(report.winner.clone());
        Ok(report)
    }

    /// Collect up to `max_seeds` canonical http(s) seed URLs for `:solve crawl`:
    /// round-robin across the top local solutions, then from explicit positive
    /// document constants / horizon docs referenced in the solve AST.
    pub fn solve_web_seeds(
        &mut self,
        stmt: &Stmt,
        report: Option<&SolveReport>,
        max_seeds: usize,
    ) -> Result<Vec<String>> {
        let Stmt::Solve(kind) = stmt else {
            return Err(GlasError::msg("solve_web_seeds expects a solve statement"));
        };
        let max_seeds = max_seeds.max(1);
        let mut seeds: Vec<String> = Vec::new();
        let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

        // Solution seeds: round-robin across the top local solutions so the
        // first solution cannot consume every slot.
        if let Some(rep) = report {
            let sol_limit = max_seeds.min(4);
            let mut per_solution: Vec<Vec<String>> = Vec::new();
            for sol in &rep.solutions {
                let Value::Crystal(c) = &sol.value else {
                    continue;
                };
                let mut docs: Vec<String> = Vec::new();
                let mut local_seen: std::collections::HashSet<String> =
                    std::collections::HashSet::new();
                for w in &c.witnesses {
                    if local_seen.insert(w.doc_key.clone()) {
                        docs.push(w.doc_key.clone());
                    }
                }
                for p in &c.core.pos {
                    if let Some(dk) = &p.doc_key {
                        if local_seen.insert(dk.clone()) {
                            docs.push(dk.clone());
                        }
                    }
                }
                if !docs.is_empty() {
                    per_solution.push(docs);
                }
            }
            let mut round = 0usize;
            while seeds.len() < sol_limit {
                let mut progressed = false;
                for docs in &per_solution {
                    if seeds.len() >= sol_limit {
                        break;
                    }
                    if let Some(dk) = docs.get(round) {
                        progressed = true;
                        self.push_doc_seed_url(dk, max_seeds, &mut seeds, &mut seen);
                    }
                }
                if !progressed {
                    break;
                }
                round += 1;
            }
        }

        // Positive constants / horizon only: identifiers that appear solely
        // inside negative constraints (`x !in me`, `x != A`, `x & A = ()`)
        // must not leak into the seed list.
        let (_, var) = solve_kind_exprs_and_var(kind);
        let mut positive_exprs: Vec<&Expr> = Vec::new();
        match kind {
            SolveKind::Equation { lhs, rhs } => {
                positive_exprs.push(lhs);
                positive_exprs.push(rhs);
            }
            SolveKind::Existence { lhs } => positive_exprs.push(lhs),
            SolveKind::OpSearch { a, b, c } => {
                positive_exprs.push(a);
                positive_exprs.push(b);
                positive_exprs.push(c);
            }
            SolveKind::System(sys) => {
                for c in &sys.constraints {
                    match c {
                        SolveConstraint::Equation { lhs, rhs }
                        | SolveConstraint::Member { lhs, rhs } => {
                            positive_exprs.push(lhs);
                            positive_exprs.push(rhs);
                        }
                        SolveConstraint::Existence { lhs } => positive_exprs.push(lhs),
                        SolveConstraint::Silence { .. }
                        | SolveConstraint::NonIdentity { .. }
                        | SolveConstraint::NotMember { .. } => {}
                    }
                }
            }
        }

        let mut const_docs: Vec<String> = Vec::new();
        let mut doc_seen: std::collections::HashSet<String> = std::collections::HashSet::new();
        let push_const_doc = |docs: &mut Vec<String>,
                              doc_seen: &mut std::collections::HashSet<String>,
                              dk: String| {
            if doc_seen.insert(dk.clone()) {
                docs.push(dk);
            }
        };

        if let SolveKind::System(sys) = kind {
            if let Some(h) = &sys.horizon {
                if let Ok(cs) = self.eval_expr_crystal_list(h) {
                    for c in cs {
                        for w in &c.witnesses {
                            push_const_doc(&mut const_docs, &mut doc_seen, w.doc_key.clone());
                        }
                        for p in &c.core.pos {
                            if let Some(dk) = &p.doc_key {
                                push_const_doc(&mut const_docs, &mut doc_seen, dk.clone());
                            }
                        }
                    }
                }
            }
        }

        let mut doc_refs: Vec<String> = Vec::new();
        for e in &positive_exprs {
            ast::collect_doc_refs(e, &mut doc_refs);
        }
        for s in doc_refs {
            if let Some(dk) = self.data().resolve_doc_title(&s) {
                push_const_doc(&mut const_docs, &mut doc_seen, dk);
            }
        }

        let mut cluster_refs: Vec<usize> = Vec::new();
        for e in &positive_exprs {
            ast::collect_cluster_refs(e, &mut cluster_refs);
        }
        for k in cluster_refs {
            if let Ok(Value::Crystal(c)) = self.eval_ast(&Expr::ClusterRef(k)) {
                for w in &c.witnesses {
                    push_const_doc(&mut const_docs, &mut doc_seen, w.doc_key.clone());
                }
                for p in &c.core.pos {
                    if let Some(dk) = &p.doc_key {
                        push_const_doc(&mut const_docs, &mut doc_seen, dk.clone());
                    }
                }
            }
        }

        let mut idents: Vec<String> = Vec::new();
        for e in &positive_exprs {
            ast::collect_idents(e, &mut idents);
        }
        for name in idents {
            if name == var {
                continue;
            }
            if let Some(sym) = self.symbols.get(&name) {
                if let SymbolKind::Snapshot(core) = &sym.kind {
                    for p in &core.pos {
                        if let Some(dk) = &p.doc_key {
                            push_const_doc(&mut const_docs, &mut doc_seen, dk.clone());
                        }
                    }
                }
            } else if let Some(dk) = self.data().resolve_title(&name) {
                push_const_doc(&mut const_docs, &mut doc_seen, dk);
            }
        }

        for dk in &const_docs {
            if seeds.len() >= max_seeds {
                break;
            }
            self.push_doc_seed_url(dk, max_seeds, &mut seeds, &mut seen);
        }
        if seeds.is_empty() {
            return Err(GlasError::msg(
                "solve crawl: no http(s) seed URLs found in local solutions or equation constants",
            ));
        }
        Ok(seeds)
    }

    /// Build a steering crystal for `:solve crawl` from the equation's horizon
    /// / document constants and top local solutions (summed), falling back to
    /// the `me` symbol when none of those produce evidence.
    pub fn solve_steer_crystal(
        &mut self,
        stmt: &Stmt,
        report: Option<&SolveReport>,
    ) -> Result<Option<Crystal>> {
        let Stmt::Solve(kind) = stmt else {
            return Err(GlasError::msg(
                "solve_steer_crystal expects a solve statement",
            ));
        };
        let (exprs, var) = solve_kind_exprs_and_var(kind);
        let (const_docs, _const_syms) = self.collect_exclusions(&exprs, false, var);
        let mut parts: Vec<Crystal> = Vec::new();
        if let SolveKind::System(sys) = kind {
            if let Some(h) = &sys.horizon {
                if let Ok(cs) = self.eval_expr_crystal_list(h) {
                    for c in cs {
                        if !c.is_empty() {
                            parts.push(c);
                        }
                    }
                }
            }
        }
        for dk in &const_docs {
            let c = algebra::doc_crystal(self.data(), dk, self.law);
            if !c.is_empty() {
                parts.push(c);
            }
        }
        if let Some(rep) = report {
            for sol in rep.solutions.iter().take(3) {
                if let Value::Crystal(c) = &sol.value {
                    if !c.is_empty() {
                        parts.push(c.clone());
                    }
                }
            }
        }
        let mut acc: Option<Crystal> = None;
        for c in parts {
            acc = Some(match acc {
                None => c,
                Some(prev) => algebra::add(self.data(), &prev, &c, self.law),
            });
        }
        let mut steer = acc.filter(|c| !c.is_empty());
        if steer.is_none() && self.symbols.contains_key("me") {
            if let Ok(Value::Crystal(c)) = self.eval_ast(&Expr::Ident("me".to_string())) {
                if !c.is_empty() {
                    steer = Some(c);
                }
            }
        }
        Ok(steer)
    }

    pub fn open(dir: &Path) -> Result<Self> {
        let cartridge = Cartridge::open(dir)?;
        Engine::new(cartridge)
    }


    fn eval_expr_crystal_list(&mut self, expr: &Expr) -> Result<Vec<Crystal>> {
        let items: Vec<&Expr> = match expr {
            Expr::List(items) => items.iter().collect(),
            other => vec![other],
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            match self.eval_ast(item)? {
                Value::Crystal(c) => out.push(c),
                Value::Rotor(_) => {
                    return Err(GlasError::msg(
                        "horizon must evaluate to a crystal, not a rotor",
                    ));
                }
            }
        }
        Ok(out)
    }

    /// Evaluate a steering expression in the current REPL state and return a
    /// non-empty Crystal (used by algebra-steered crawling).
    pub fn eval_steer_crystal(&mut self, expr_src: &str) -> Result<Crystal> {
        let expr = parser::parse_expr_str(expr_src)?;
        match self.eval_ast(&expr)? {
            Value::Crystal(c) => {
                if c.is_empty() {
                    return Err(GlasError::msg(format!(
                        "steer expression '{}' evaluated to an empty crystal (∅)",
                        expr_src.trim()
                    )));
                }
                Ok(c)
            }
            Value::Rotor(_) => Err(GlasError::msg(format!(
                "steer expression '{}' must evaluate to a Crystal, not a Rotor",
                expr_src.trim()
            ))),
        }
    }

    /// Resolve a crystal/witness expression to distinct http(s) `source_url`s
    /// already stored in the cartridge, preserving witness priority order.
    pub fn resolve_crawl_seeds(
        &mut self,
        expr_src: &str,
        max_seeds: usize,
    ) -> Result<(String, Vec<String>)> {
        let label = expr_src.trim().to_string();
        if label.is_empty() {
            return Err(GlasError::msg(
                "expected a glas expression that resolves to corpus source URLs",
            ));
        }
        let expr = parser::parse_expr_str(&label)
            .map_err(|e| GlasError::msg(format!("invalid crawl seed expression '{}': {}", label, e)))?;
        let exprs: Vec<&Expr> = match &expr {
            Expr::List(items) => items.iter().collect(),
            _ => vec![&expr],
        };
        if exprs.is_empty() {
            return Err(GlasError::msg("empty list [] is not allowed"));
        }
        let mut crystals: Vec<Crystal> = Vec::with_capacity(exprs.len());
        for item in exprs {
            match self.eval_ast(item)? {
                Value::Crystal(c) => crystals.push(c),
                Value::Rotor(_) => {
                    return Err(GlasError::msg(format!(
                        "crawl seed expression '{}' must evaluate to a Crystal, not a Rotor",
                        label
                    )))
                }
            }
        }
        let max_seeds = max_seeds.max(1);
        let data = &self.cartridge.data;
        let mut per_crystal: Vec<Vec<String>> = Vec::with_capacity(crystals.len());
        for crystal in &crystals {
            let mut urls: Vec<String> = Vec::new();
            let mut seen_urls: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            let mut seen_docs: std::collections::HashSet<String> =
                std::collections::HashSet::new();
            for w in &crystal.witnesses {
                push_seed_bead(
                    data,
                    w.bead_id,
                    usize::MAX,
                    &mut urls,
                    &mut seen_urls,
                    &mut seen_docs,
                );
            }
            for wv in &crystal.core.pos {
                let Some(dk) = wv.doc_key.as_deref() else {
                    continue;
                };
                let Some(doc) = data.centroids.get(dk) else {
                    continue;
                };
                for id in doc.bead_ids.iter().take(4) {
                    push_seed_bead(
                        data,
                        *id,
                        usize::MAX,
                        &mut urls,
                        &mut seen_urls,
                        &mut seen_docs,
                    );
                }
            }
            per_crystal.push(urls);
        }
        // Round-robin across crystal members so a verbose first operand does
        // not consume every seed slot in `[A, B, C]`.
        let mut seeds: Vec<String> = Vec::new();
        let mut global_seen: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let max_len = per_crystal.iter().map(|urls| urls.len()).max().unwrap_or(0);
        'outer: for round in 0..max_len {
            for urls in &per_crystal {
                if let Some(url) = urls.get(round) {
                    if global_seen.insert(url.clone()) {
                        seeds.push(url.clone());
                        if seeds.len() >= max_seeds {
                            break 'outer;
                        }
                    }
                }
            }
        }
        if seeds.is_empty() {
            return Err(GlasError::msg(format!(
                "crystal '{}' has no http(s) source_urls to crawl from",
                label
            )));
        }
        Ok((label, seeds))
    }

    /// Hot-reload the cartridge from disk after an ingest. Existing symbols,
    /// move state (`_`, witnesses), law mode and move tree stay intact; loaded
    /// lens score vectors are extended with NaNs for newly appended beads.
    pub fn reload_cartridge(&mut self) -> Result<usize> {
        let dir = self.cartridge.dir.clone();
        let fresh = Cartridge::open(&dir)?;
        let new_len = fresh.data.len();
        self.cartridge = fresh;
        for lens in self.lenses.values_mut() {
            if lens.scores.len() != new_len {
                lens.scores.resize(new_len, f32::NAN);
            }
        }
        Ok(new_len)
    }

    fn parse_symbol_def(name: String, expr_source: Option<String>) -> Result<SymbolDef> {
        let kind = match expr_source.as_deref() {
            None => SymbolKind::PolesOnly,
            Some(s) if s.starts_with("snap:") => {
                let core: CrystalCore = serde_json::from_str(&s[5..]).map_err(|e| {
                    GlasError::msg(format!("corrupt snapshot for symbol {}: {}", name, e))
                })?;
                SymbolKind::Snapshot(core)
            }
            Some(s) if s.starts_with("fn:") => {
                let rest = &s[3..];
                let (params_str, body_str) = rest.split_once(" = ").ok_or_else(|| {
                    GlasError::msg(format!("corrupt function source for {}", name))
                })?;
                let params: Vec<String> = params_str
                    .split(',')
                    .map(|p| p.trim())
                    .filter(|p| !p.is_empty())
                    .map(|p| p.to_string())
                    .collect();
                let body = parser::parse_expr_str(body_str)?;
                let live = params.is_empty();
                SymbolKind::Function { params, body, live }
            }
            Some(_) => SymbolKind::PolesOnly,
        };
        Ok(SymbolDef {
            name,
            kind,
            source: expr_source,
        })
    }

    fn load_persistent_state(
        cartridge: &Cartridge,
    ) -> Result<(
        HashMap<String, SymbolDef>,
        HashMap<String, Vec<PoleRow>>,
        HashMap<String, LensDef>,
    )> {
        let mut symbols = HashMap::new();
        for row in cartridge.load_symbols()? {
            symbols.insert(
                row.name.clone(),
                Self::parse_symbol_def(row.name, row.expr_source)?,
            );
        }
        let poles = cartridge.load_poles()?;
        let n = cartridge.data.len();
        let mut lenses: HashMap<String, LensDef> = HashMap::new();
        for row in cartridge.load_jev_lenses()? {
            let map = cartridge.load_jev_scores(&row.name)?;
            let mut scores = vec![f32::NAN; n];
            for (id, prob) in map {
                if id < n {
                    scores[id] = prob;
                }
            }
            lenses.insert(
                row.name.clone(),
                LensDef {
                    name: row.name,
                    rubric: row.rubric,
                    model: row.model,
                    scores,
                },
            );
        }
        Ok((symbols, poles, lenses))
    }

    /// Lightweight evaluation fork sharing `CartridgeData`/mmap vectors and the
    /// current sandbox symbol/pole/function state. The SQLite connection is
    /// read-only, so worker evaluation cannot mutate `meta.sqlite`.
    pub fn fork_for_eval(&self) -> Result<Self> {
        let cartridge = self.cartridge.fork_read_only()?;
        Ok(Engine {
            cartridge,
            law: self.law,
            solve_full: self.solve_full,
            symbols: self.symbols.clone(),
            poles: self.poles.clone(),
            lenses: self.lenses.clone(),
            literals: self.literals.clone(),
            last: self.last.clone(),
            last_witnesses: self.last_witnesses.clone(),
            move_history: self.move_history.clone(),
            map_clusters: self.map_clusters.clone(),
            map_cluster_meta: self.map_cluster_meta.clone(),
            peek_available: false,
            interrupt: Arc::new(AtomicBool::new(false)),
            overlay_active: false,
            overlay_data: None,
            sandbox_active: true,
            move_count: self.move_count,
        })
    }

    pub fn new(cartridge: Cartridge) -> Result<Self> {
        let (symbols, poles, lenses) = Self::load_persistent_state(&cartridge)?;
        Ok(Engine {
            cartridge,
            law: LawMode::Glas,
            solve_full: false,
            symbols,
            poles,
            lenses,
            literals: HashMap::new(),
            last: None,
            last_witnesses: Vec::new(),
            move_history: HashMap::new(),
            map_clusters: Vec::new(),
            map_cluster_meta: Vec::new(),
            peek_available: false,
            interrupt: Arc::new(AtomicBool::new(false)),
            overlay_active: false,
            overlay_data: None,
            sandbox_active: false,
            move_count: 0,
        })
    }

    pub fn data(&self) -> &CartridgeData {
        self.overlay_data
            .as_ref()
            .unwrap_or(&self.cartridge.data)
    }

    pub fn bead_full_text(&self, id: usize) -> Result<String> {
        if let Some(text) = self.data().transient_full_text(id) {
            return Ok(text.to_string());
        }
        self.cartridge.bead_full_text(id)
    }

    pub fn bead_full_texts(&self, ids: &[usize]) -> Result<Vec<String>> {
        let data = self.data();
        let mut out = vec![String::new(); ids.len()];
        let mut missing_ids = Vec::new();
        let mut missing_pos = Vec::new();
        for (pos, &id) in ids.iter().enumerate() {
            if let Some(text) = data.transient_full_text(id) {
                out[pos] = text.to_string();
            } else {
                missing_ids.push(id);
                missing_pos.push(pos);
            }
        }
        if !missing_ids.is_empty() {
            let got = self.cartridge.bead_full_texts(&missing_ids)?;
            for (pos, text) in missing_pos.into_iter().zip(got) {
                out[pos] = text;
            }
        }
        Ok(out)
    }

    pub fn is_replay_scope(&self) -> bool {
        self.overlay_active
    }

    pub(crate) fn snapshot_working_state(&self) -> EngineStateSnapshot {
        EngineStateSnapshot {
            symbols: self.symbols.clone(),
            poles: self.poles.clone(),
            lenses: self.lenses.clone(),
            literals: self.literals.clone(),
            last: self.last.clone(),
            last_witnesses: self.last_witnesses.clone(),
            move_history: self.move_history.clone(),
            map_clusters: self.map_clusters.clone(),
            map_cluster_meta: self.map_cluster_meta.clone(),
            peek_available: self.peek_available,
            overlay_active: self.overlay_active,
            overlay_data: self.overlay_data.clone(),
            sandbox_active: self.sandbox_active,
            move_count: self.move_count,
        }
    }

    pub(crate) fn restore_working_state(&mut self, snapshot: EngineStateSnapshot) {
        self.symbols = snapshot.symbols;
        self.poles = snapshot.poles;
        self.lenses = snapshot.lenses;
        self.literals = snapshot.literals;
        self.last = snapshot.last;
        self.last_witnesses = snapshot.last_witnesses;
        self.move_history = snapshot.move_history;
        self.map_clusters = snapshot.map_clusters;
        self.map_cluster_meta = snapshot.map_cluster_meta;
        self.peek_available = snapshot.peek_available;
        self.overlay_active = snapshot.overlay_active;
        self.overlay_data = snapshot.overlay_data;
        self.sandbox_active = snapshot.sandbox_active;
        self.move_count = snapshot.move_count;
    }

    fn memory_only(&self) -> bool {
        self.overlay_active || self.sandbox_active
    }

    pub fn is_sandbox_active(&self) -> bool {
        self.sandbox_active
    }

    /// Start a fresh session-only replay scope from the persistent cartridge
    /// state. Writes (definitions, cultivation, notes, lenses) go to memory
    /// only and cannot mutate personal data. Repeated replays therefore start
    /// from the same persistent baseline.
    pub fn begin_replay_scope(&mut self) -> Result<()> {
        let (symbols, poles, lenses) = Self::load_persistent_state(&self.cartridge)?;
        self.symbols = symbols;
        self.poles = poles;
        self.lenses = lenses;
        self.overlay_data = Some((*self.cartridge.data).clone());
        self.overlay_active = true;
        self.last = None;
        self.last_witnesses.clear();
        self.map_clusters.clear();
        self.map_cluster_meta.clear();
        self.peek_available = false;
        Ok(())
    }

    /// Enter sandbox mode without reloading symbols: used by the reader to
    /// clone the current in-memory symbol/pole/function state while keeping
    /// the cartridge's shared embedding buffers untouched.
    pub fn begin_sandbox_in_place(&mut self) -> Result<()> {
        self.overlay_active = false;
        self.overlay_data = None;
        self.sandbox_active = true;
        self.peek_available = false;
        Ok(())
    }

    /// Export the persistent SQLite symbol/pole baseline without touching the
    /// current in-memory sandbox.
    pub fn persistent_symbol_state(&self) -> Result<SymbolStateExport> {
        let mut rows = self.cartridge.load_symbols()?;
        rows.sort_by(|a, b| a.name.cmp(&b.name));
        let symbols = rows
            .into_iter()
            .map(|r| (r.name, r.expr_source))
            .collect();
        let mut poles: Vec<PoleRow> = self
            .cartridge
            .load_poles()?
            .into_values()
            .flatten()
            .collect();
        poles.sort_by(|a, b| {
            a.symbol
                .cmp(&b.symbol)
                .then_with(|| a.bead_id.cmp(&b.bead_id))
        });
        Ok(SymbolStateExport { symbols, poles })
    }

    /// Reload persistent symbols/poles/lenses into memory while leaving the
    /// rest of the REPL runtime (move tree, `_`, witnesses) intact.
    pub fn reload_persistent_symbols(&mut self) -> Result<()> {
        let (symbols, poles, lenses) = Self::load_persistent_state(&self.cartridge)?;
        self.symbols = symbols;
        self.poles = poles;
        self.lenses = lenses;
        self.overlay_active = false;
        self.overlay_data = None;
        self.sandbox_active = false;
        Ok(())
    }

    /// Start an isolated reader sandbox from the persistent SQLite baseline.
    /// The sandbox clones symbols/poles/functions in memory, never duplicates
    /// the embedding matrix, and writes nothing to `meta.sqlite`.
    pub fn begin_sandbox_scope(&mut self) -> Result<()> {
        let (symbols, poles, lenses) = Self::load_persistent_state(&self.cartridge)?;
        self.symbols = symbols;
        self.poles = poles;
        self.lenses = lenses;
        self.overlay_active = false;
        self.overlay_data = None;
        self.sandbox_active = true;
        self.last = None;
        self.last_witnesses.clear();
        self.move_history.clear();
        self.map_clusters.clear();
        self.map_cluster_meta.clear();
        self.peek_available = false;
        self.move_count = 0;
        Ok(())
    }

    pub fn export_symbol_state(&self) -> SymbolStateExport {
        let mut names: Vec<&String> = self.symbols.keys().collect();
        names.sort();
        let symbols: Vec<(String, Option<String>)> = names
            .into_iter()
            .map(|name| {
                let sym = &self.symbols[name];
                let source = match &sym.kind {
                    SymbolKind::PolesOnly => None,
                    SymbolKind::Snapshot(core) => Some(format!(
                        "snap:{}",
                        serde_json::to_string(core).unwrap_or_default()
                    )),
                    SymbolKind::Function { params, body, .. } => {
                        Some(format!("fn:{} = {}", params.join(", "), body))
                    }
                };
                (name.clone(), source)
            })
            .collect();
        let mut poles: Vec<PoleRow> = self.poles.values().flatten().cloned().collect();
        poles.sort_by(|a, b| {
            a.symbol
                .cmp(&b.symbol)
                .then_with(|| a.bead_id.cmp(&b.bead_id))
        });
        SymbolStateExport { symbols, poles }
    }

    /// Replace the sandbox's in-memory symbols/poles with an exported state.
    pub fn import_symbol_state(&mut self, state: &SymbolStateExport) -> Result<()> {
        let mut symbols = HashMap::new();
        for (name, source) in &state.symbols {
            symbols.insert(
                name.clone(),
                Self::parse_symbol_def(name.clone(), source.clone())?,
            );
        }
        let mut poles: HashMap<String, Vec<PoleRow>> = HashMap::new();
        for pole in &state.poles {
            poles
                .entry(pole.symbol.clone())
                .or_default()
                .push(pole.clone());
        }
        for ps in poles.values_mut() {
            ps.sort_by_key(|p| p.bead_id);
        }
        self.symbols = symbols;
        self.poles = poles;
        self.overlay_active = false;
        self.overlay_data = None;
        self.sandbox_active = true;
        self.last = None;
        self.last_witnesses.clear();
        self.move_history.clear();
        self.map_clusters.clear();
        self.map_cluster_meta.clear();
        self.peek_available = false;
        self.move_count = 0;
        Ok(())
    }

    /// Persist the current in-memory symbol table and poles to `meta.sqlite`.
    /// Used by explicit sandbox commit only; ordinary sandbox edits never call
    /// this.
    pub fn persist_symbol_state(&self) -> Result<()> {
        if self.overlay_active {
            return Err(GlasError::msg(
                "cannot persist symbols during a :load replay overlay",
            ));
        }
        let persistent = self.cartridge.load_symbols()?;
        for row in persistent {
            if !self.symbols.contains_key(&row.name) {
                self.cartridge.delete_symbol(&row.name)?;
            }
        }
        let now = now_secs();
        for name in self.symbol_names() {
            let sym = &self.symbols[&name];
            let source = match &sym.kind {
                SymbolKind::PolesOnly => None,
                SymbolKind::Snapshot(core) => {
                    Some(format!("snap:{}", serde_json::to_string(core)?))
                }
                SymbolKind::Function { params, body, .. } => {
                    Some(format!("fn:{} = {}", params.join(", "), body))
                }
            };
            self.cartridge
                .upsert_symbol(&name, source.as_deref(), now)?;
            self.cartridge.clear_poles(&name)?;
            if let Some(ps) = self.poles.get(&name) {
                for p in ps {
                    self.cartridge
                        .set_pole(&name, p.bead_id, p.polarity, p.weight, now)?;
                }
            }
        }
        Ok(())
    }

    /// Exit sandbox mode and reload the persistent SQLite symbol baseline.
    pub fn leave_sandbox(&mut self) -> Result<()> {
        let (symbols, poles, lenses) = Self::load_persistent_state(&self.cartridge)?;
        self.symbols = symbols;
        self.poles = poles;
        self.lenses = lenses;
        self.overlay_active = false;
        self.overlay_data = None;
        self.sandbox_active = false;
        self.last = None;
        self.last_witnesses.clear();
        self.move_history.clear();
        self.map_clusters.clear();
        self.map_cluster_meta.clear();
        self.peek_available = false;
        self.move_count = 0;
        Ok(())
    }

    pub fn interrupt_flag(&self) -> Arc<AtomicBool> {
        self.interrupt.clone()
    }

    pub fn set_interrupt_flag(&mut self, flag: Arc<AtomicBool>) {
        self.interrupt = flag;
    }

    pub fn is_interrupted(&self) -> bool {
        self.interrupt.load(Ordering::Relaxed)
    }

    pub fn clear_interrupt(&self) {
        self.interrupt.store(false, Ordering::Relaxed);
    }

    pub fn last_value(&self) -> Option<&Value> {
        self.last.as_ref()
    }

    pub fn last_witnesses(&self) -> &[ScoredBead] {
        &self.last_witnesses
    }

    pub fn is_peek_available(&self) -> bool {
        self.peek_available
    }

    pub fn last_peek(&self) -> &[ScoredBead] {
        match &self.last {
            Some(Value::Crystal(c)) => &c.peek,
            Some(Value::Rotor(r)) => &r.to.peek,
            None => &[],
        }
    }

    pub fn restore_last(&mut self, value: Option<Value>, witnesses: Vec<ScoredBead>) {
        self.last = value;
        self.last_witnesses = witnesses;
    }

    pub fn set_move_history(&mut self, history: HashMap<usize, (Value, Vec<ScoredBead>)>) {
        self.move_history = history;
    }

    pub fn record_move(&mut self, move_no: usize, value: Value, witnesses: Vec<ScoredBead>) {
        self.move_history.insert(move_no, (value, witnesses));
    }

    pub fn move_snapshot(&self, move_no: usize) -> Option<&(Value, Vec<ScoredBead>)> {
        self.move_history.get(&move_no)
    }

    /// Replace the ephemeral `^1..^K` cluster operands (from `:map`).
    pub fn set_map_clusters(&mut self, clusters: Vec<Crystal>) {
        self.map_clusters = clusters;
        self.map_cluster_meta.clear();
    }

    /// Replace ephemeral cluster operands together with lightweight summaries
    /// used by map cluster summaries.
    pub fn set_map_clusters_with_summaries(
        &mut self,
        clusters: Vec<Crystal>,
        summaries: Vec<MapClusterSummary>,
    ) {
        self.map_clusters = clusters;
        self.map_cluster_meta = summaries;
    }

    pub fn clear_map_clusters(&mut self) {
        self.map_clusters.clear();
        self.map_cluster_meta.clear();
    }

    pub fn map_clusters(&self) -> &[Crystal] {
        &self.map_clusters
    }

    pub fn map_cluster_summary(&self, index: usize) -> Option<&MapClusterSummary> {
        if index == 0 {
            return None;
        }
        self.map_cluster_meta.get(index - 1)
    }

    pub fn symbol_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.symbols.keys().cloned().collect();
        v.sort();
        v
    }

    /// Names offered by Tab completion: explicitly defined user symbols
    /// (including functions) and Jev lenses. Corpus titles are intentionally
    /// excluded so completion never suggests un-named documents.
    pub fn completion_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.symbols.keys().cloned().collect();
        v.extend(self.lenses.keys().cloned());
        v.sort();
        v.dedup();
        v
    }

    pub fn symbol(&self, name: &str) -> Option<&SymbolDef> {
        self.symbols.get(name)
    }

    pub fn poles_for(&self, name: &str) -> &[PoleRow] {
        self.poles
            .get(name)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    fn base_ctx(&self) -> EvalCtx<'_> {
        EvalCtx {
            data: self.data(),
            law: self.law,
            symbols: &self.symbols,
            poles: &self.poles,
            lenses: &self.lenses,
            literals: &self.literals,
            last: self.last.as_ref(),
            last_witnesses: &self.last_witnesses,
            move_history: &self.move_history,
            map_clusters: &self.map_clusters,
            const_docs: None,
            horizon_cache: None,
            locals: HashMap::new(),
            call_depth: 0,
        }
    }

    pub fn eval_ast(&mut self, expr: &Expr) -> Result<Value> {
        self.prepare_literals(&[expr], false)?;
        let ctx = self.base_ctx();
        eval_expr(&ctx, expr)
    }

    /// Evaluate a reading-lens expression without materializing the full
    /// 114k-bead witness scan when it is a simple poles/snapshot symbol.
    /// Frontier and periphery only need the lens core, so this cuts cold-open
    /// latency on large personal symbols from seconds to milliseconds.
    pub fn eval_lens_fast(&mut self, expr: &str) -> Result<Crystal> {
        let ast = parser::parse_expr_str(expr)?;
        if let Expr::Ident(name) = &ast {
            if let Some(sym) = self.symbols.get(name) {
                if let Some(core) = build_symbol_core(self.data(), &self.poles, sym) {
                    return Ok(lens_stub_crystal(core));
                }
            }
        }
        match self.eval_ast(&ast)? {
            Value::Crystal(c) => Ok(c),
            Value::Rotor(r) => Ok(r.to),
        }
    }

    fn set_last_value(&mut self, value: Value) {
        self.last_witnesses = value.witnesses().to_vec();
        self.last = Some(value);
    }

    fn collect_literals_walk(
        symbols: &HashMap<String, SymbolDef>,
        expr: &Expr,
        out: &mut Vec<String>,
        seen_texts: &mut BTreeSet<String>,
        visited_symbols: &mut BTreeSet<String>,
    ) {
        match expr {
            Expr::Str(s) => {
                if seen_texts.insert(s.clone()) {
                    out.push(s.clone());
                }
            }
            Expr::Call { name, args } => {
                for a in args {
                    Self::collect_literals_walk(symbols, a, out, seen_texts, visited_symbols);
                }
                if let Some(SymbolDef {
                    kind: SymbolKind::Function { body, .. }, ..
                }) = symbols.get(name)
                {
                    if visited_symbols.insert(name.clone()) {
                        Self::collect_literals_walk(symbols, body, out, seen_texts, visited_symbols);
                    }
                }
            }
            Expr::Ident(name) => {
                if let Some(SymbolDef {
                    kind: SymbolKind::Function { body, .. }, ..
                }) = symbols.get(name)
                {
                    if visited_symbols.insert(name.clone()) {
                        Self::collect_literals_walk(symbols, body, out, seen_texts, visited_symbols);
                    }
                }
            }
            Expr::List(items) => {
                for e in items {
                    Self::collect_literals_walk(symbols, e, out, seen_texts, visited_symbols);
                }
            }
            Expr::Probe(e) | Expr::TimeFilter { target: e, .. } | Expr::Scale { expr: e, .. } => {
                Self::collect_literals_walk(symbols, e, out, seen_texts, visited_symbols);
            }
            Expr::Binary { lhs, rhs, .. } => {
                Self::collect_literals_walk(symbols, lhs, out, seen_texts, visited_symbols);
                Self::collect_literals_walk(symbols, rhs, out, seen_texts, visited_symbols);
            }
            _ => {}
        }
    }

    fn prepare_literals(&mut self, roots: &[&Expr], include_all_functions: bool) -> Result<()> {
        let mut texts: Vec<String> = Vec::new();
        {
            let mut seen_texts: BTreeSet<String> = BTreeSet::new();
            let mut visited_symbols: BTreeSet<String> = BTreeSet::new();
            for root in roots {
                Self::collect_literals_walk(
                    &self.symbols,
                    root,
                    &mut texts,
                    &mut seen_texts,
                    &mut visited_symbols,
                );
            }
            if include_all_functions {
                for name in self.symbol_names() {
                    if visited_symbols.contains(&name) {
                        continue;
                    }
                    if let Some(SymbolDef {
                        kind: SymbolKind::Function { body, .. }, ..
                    }) = self.symbols.get(&name)
                    {
                        visited_symbols.insert(name.clone());
                        Self::collect_literals_walk(
                            &self.symbols,
                            body,
                            &mut texts,
                            &mut seen_texts,
                            &mut visited_symbols,
                        );
                    }
                }
            }
        }

        let mut missing: Vec<String> = Vec::new();
        let dim = self.data().dim;
        for text in texts {
            if self.literals.contains_key(&text) {
                continue;
            }
            // A previously cultivated note bead already carries the vector.
            let note_key = ingest::note_doc_key(&text);
            let found = self
                .data()
                .beads
                .iter()
                .find(|b| b.doc_key == note_key)
                .map(|b| (b.id, b.model.clone()));
            if let Some((bead_id, model)) = found {
                let vector = algebra::normalize(self.data().raw_vector(bead_id).as_ref());
                self.literals.insert(
                    text.clone(),
                    LiteralEmbedding {
                        text,
                        vector,
                        model,
                        dim,
                    },
                );
                continue;
            }
            missing.push(text);
        }
        if missing.is_empty() {
            return Ok(());
        }
        let model = self.data().model.clone();
        let resolved = ingest::resolve_text_literals(
            &self.cartridge.dir,
            dim,
            &model,
            &missing,
        )?;
        for lit in resolved {
            self.literals.insert(lit.text.clone(), lit);
        }
        Ok(())
    }

    pub fn execute(&mut self, line: &str) -> Result<RunResult> {
        let trimmed = line.trim();
        if trimmed.is_empty() || parser::is_comment_line(trimmed) {
            return Ok(RunResult::Empty);
        }
        let stmt = parser::parse_statement(trimmed)?;
        self.execute_stmt(stmt)
    }

    fn execute_stmt(&mut self, stmt: Stmt) -> Result<RunResult> {
        if matches!(
            &stmt,
            Stmt::Solve(_) | Stmt::Every(_) | Stmt::CheckMember { .. }
        ) {
            // solve/every/check evaluations do not expose crystal-move :peek;
            // clear before they run so errors also leave :peek unavailable.
            self.peek_available = false;
        }
        {
            let (roots, all_functions): (Vec<&Expr>, bool) = match &stmt {
                Stmt::Let { .. } | Stmt::LetEmpty { .. } => (Vec::new(), false),
                Stmt::LetStatic { expr, .. } => (vec![expr], false),
                Stmt::Cultivate { rhs, .. } => {
                    if matches!(rhs, Expr::Str(_)) {
                        (Vec::new(), false)
                    } else {
                        (vec![rhs], false)
                    }
                }
                Stmt::Solve(kind) => {
                    let mut roots = Vec::new();
                    match kind {
                        SolveKind::Equation { lhs, rhs } => {
                            roots.push(lhs);
                            roots.push(rhs);
                        }
                        SolveKind::Existence { lhs } => roots.push(lhs),
                        SolveKind::OpSearch { a, b, c } => {
                            roots.push(a);
                            roots.push(b);
                            roots.push(c);
                        }
                        SolveKind::System(system) => {
                            if let Some(h) = &system.horizon {
                                roots.push(h);
                            }
                            for c in &system.constraints {
                                roots.extend(c.exprs());
                            }
                        }
                    }
                    (roots, true)
                }
                Stmt::Every(system) => (system.all_exprs(), true),
                Stmt::CheckMember { lhs, rhs, .. } => (vec![lhs, rhs], false),
                Stmt::Expr(expr) => (vec![expr], false),
            };
            self.prepare_literals(&roots, all_functions)?;
        }
        match stmt {
            Stmt::Let {
                name,
                params,
                body,
                is_live,
            } => {
                if ast::contains_move_ref(&body) {
                    return Err(GlasError::msg(format!(
                        "function body for {} cannot reference move history (%N / %N#K); use a top-level `let x = %N` snapshot instead",
                        name
                    )));
                }
                if ast::contains_cluster_ref(&body) {
                    return Err(GlasError::msg(format!(
                        "function body for {} cannot reference ephemeral clusters (^N); use a top-level `let x = ^N` snapshot instead",
                        name
                    )));
                }
                let source = format!("fn:{} = {}", params.join(", "), body);
                if !self.memory_only() {
                    let now = now_secs();
                    self.cartridge.upsert_symbol(&name, Some(&source), now)?;
                    self.cartridge.clear_poles(&name)?;
                }
                self.poles.remove(&name);
                self.symbols.insert(
                    name.clone(),
                    SymbolDef {
                        name: name.clone(),
                        kind: SymbolKind::Function {
                            params: params.clone(),
                            body: body.clone(),
                            live: is_live,
                        },
                        source: Some(source),
                    },
                );
                Ok(RunResult::Defined {
                    name: name.clone(),
                    detail: format!("let {}({}) = {}", name, params.join(", "), body),
                })
            }
            Stmt::LetStatic { name, expr } => {
                let value = {
                    let ctx = self.base_ctx();
                    eval_expr(&ctx, &expr)?
                };
                let crystal = value
                    .into_crystal()
                    .map_err(|e| GlasError::msg(format!("let {}: {}", name, e)))?;
                let core = crystal.core.clone();
                let src = format!("snap:{}", serde_json::to_string(&core)?);
                if !self.memory_only() {
                    let now = now_secs();
                    self.cartridge.upsert_symbol(&name, Some(&src), now)?;
                    self.cartridge.clear_poles(&name)?;
                }
                self.poles.remove(&name);
                self.symbols.insert(
                    name.clone(),
                    SymbolDef {
                        name: name.clone(),
                        kind: SymbolKind::Snapshot(core),
                        source: Some(src),
                    },
                );
                Ok(RunResult::Defined {
                    name: name.clone(),
                    detail: format!("let {} = {}", name, expr),
                })
            }
            Stmt::LetEmpty { name } => {
                if !self.symbols.contains_key(&name) {
                    if !self.memory_only() {
                        let now = now_secs();
                        self.cartridge.ensure_symbol(&name, now)?;
                    }
                    self.symbols.insert(
                        name.clone(),
                        SymbolDef {
                            name: name.clone(),
                            kind: SymbolKind::PolesOnly,
                            source: None,
                        },
                    );
                    Ok(RunResult::Defined {
                        name: name.clone(),
                        detail: format!("let {}  (empty symbol)", name),
                    })
                } else {
                    Ok(RunResult::Defined {
                        name: name.clone(),
                        detail: format!("let {}  (existing symbol kept)", name),
                    })
                }
            }
            Stmt::Cultivate { name, sign, rhs } => self.cultivate(&name, sign, &rhs),
            Stmt::Solve(kind) => {
                let report = algebra::with_peek(false, || self.run_solve(&kind))?;
                self.last_witnesses = report.winner.witnesses().to_vec();
                self.last = Some(report.winner.clone());
                Ok(RunResult::Solved(report))
            }
            Stmt::Every(system) => {
                let report = algebra::with_peek(false, || self.run_every(&system))?;
                self.last_witnesses = report.witnesses.clone();
                self.last = Some(report.winner.clone());
                Ok(RunResult::Every(report))
            }
            Stmt::CheckMember { lhs, rhs, negated } => {
                let (lc, detail) = algebra::with_peek(false, || -> Result<(Crystal, MembershipDetail)> {
                    let ctx = self.base_ctx();
                    let lc = eval_crystal_as_side(&ctx, &lhs)?;
                    let detail = eval_membership_rhs_detail(&ctx, &lc, &rhs)?;
                    Ok((lc, detail))
                })?;
                let holds = if detail.unscored {
                    false
                } else if negated {
                    !detail.membership
                } else {
                    detail.membership
                };
                let lhs_value = Value::Crystal(lc.clone());
                self.last_witnesses = lc.witnesses.clone();
                self.last = Some(lhs_value.clone());
                Ok(RunResult::CheckMember(CheckMemberReport {
                    lhs: lhs.to_string(),
                    rhs: rhs.to_string(),
                    negated,
                    holds,
                    membership: detail.membership,
                    support: detail.support,
                    threshold: detail.threshold,
                    unscored: detail.unscored,
                    scored_count: detail.scored_count,
                    total_count: detail.total_count,
                    lhs_value,
                }))
            }
            Stmt::Expr(expr) => {
                self.peek_available = false;
                let value = {
                    let ctx = self.base_ctx();
                    eval_expr(&ctx, &expr)?
                };
                self.set_last_value(value.clone());
                self.peek_available = true;
                Ok(RunResult::Value(value))
            }
        }
    }

    // ------------------------------------------------------------------
    // Symbol cultivation & calibrated Jev lenses
    // ------------------------------------------------------------------

    fn ensure_pole_symbol(&mut self, name: &str) -> Result<()> {
        match self.symbols.get(name).map(|s| &s.kind) {
            Some(SymbolKind::Function { .. }) => Err(GlasError::msg(format!(
                "cannot cultivate {}: it is a function definition",
                name
            ))),
            Some(_) => Ok(()),
            None => {
                if !self.memory_only() {
                    let now = now_secs();
                    self.cartridge.ensure_symbol(name, now)?;
                }
                self.symbols.insert(
                    name.to_string(),
                    SymbolDef {
                        name: name.to_string(),
                        kind: SymbolKind::PolesOnly,
                        source: None,
                    },
                );
                Ok(())
            }
        }
    }

    fn remove_pole_row(&mut self, name: &str, bead_id: usize) -> Result<()> {
        if !self.memory_only() {
            self.cartridge.delete_pole(name, bead_id)?;
        }
        if let Some(ps) = self.poles.get_mut(name) {
            ps.retain(|p| p.bead_id != bead_id);
        }
        Ok(())
    }

    /// Attach one bead to a symbol. `desired`: `None` is unweighted membership
    /// (new/repeated same-polarity is idempotent; non-unit weights preserved),
    /// `Some(w)` is an explicit weight assignment (`X * 2.5`, `* 1` resets).
    fn attach_pole(
        &mut self,
        name: &str,
        bead_id: usize,
        sign: i8,
        desired: Option<f32>,
    ) -> Result<f32> {
        if bead_id >= self.data().len() {
            return Err(GlasError::msg(format!(
                "bead ${} does not exist (cartridge has {})",
                bead_id,
                self.data().len()
            )));
        }
        if let Some(w) = desired {
            if !w.is_finite() || w <= 0.0 {
                return Err(GlasError::msg(format!(
                    "invalid pole weight {}: weight must be finite and positive",
                    w
                )));
            }
        }
        // Never let + and - simultaneously hold different chunks of the same
        // document on one symbol: flip the whole document polarity at once.
        let doc_key = self.data().bead(bead_id).doc_key.clone();
        let opposite: Vec<usize> = self
            .poles
            .get(name)
            .map(|ps| {
                ps.iter()
                    .filter(|p| {
                        p.polarity != sign
                            && p.bead_id < self.data().len()
                            && self.data().bead(p.bead_id).doc_key == doc_key
                    })
                    .map(|p| p.bead_id)
                    .collect()
            })
            .unwrap_or_default();
        for id in opposite {
            self.remove_pole_row(name, id)?;
        }
        let old = self
            .poles
            .get(name)
            .and_then(|ps| ps.iter().find(|p| p.bead_id == bead_id))
            .cloned();
        let weight = match (&old, desired) {
            (Some(p), None) if p.polarity == sign => return Ok(p.weight),
            (_, Some(w)) => w,
            _ => 1.0,
        };
        if !self.memory_only() {
            let now = now_secs();
            self.cartridge
                .set_pole(name, bead_id, sign, weight, now)?;
        }
        let entry = self.poles.entry(name.to_string()).or_default();
        entry.retain(|p| p.bead_id != bead_id);
        entry.push(PoleRow {
            symbol: name.to_string(),
            bead_id,
            polarity: sign,
            weight,
        });
        entry.sort_by_key(|p| p.bead_id);
        Ok(weight)
    }

    fn append_note(&mut self, note: &str) -> Result<usize> {
        let doc_key = ingest::note_doc_key(note);
        // Duplicate prevention: identical text reuses the stable note bead.
        if let Some(bead_id) = self
            .data()
            .beads
            .iter()
            .find(|b| b.doc_key == doc_key)
            .map(|b| b.id)
        {
            return Ok(bead_id);
        }
        let dim = self.data().dim;
        let model = self.data().model.clone();
        let literal = if let Some(lit) = self.literals.get(note) {
            lit.clone()
        } else {
            let mut resolved = ingest::resolve_text_literals(
                &self.cartridge.dir,
                dim,
                &model,
                &[note.to_string()],
            )?;
            let lit = resolved.remove(0);
            self.literals.insert(note.to_string(), lit.clone());
            lit
        };
        let title = ingest::note_title(note);
        let snippet: String = note.chars().take(180).collect();
        let source_url = format!("glas://{}", doc_key);
        let bead_id = self.data().len();
        let bead = NewBead {
            doc_key: doc_key.clone(),
            title,
            section: "note".to_string(),
            year: None,
            source_url,
            snippet,
            full_text: note.to_string(),
            model: literal.model,
            vector: literal.vector,
        };
        if self.overlay_active {
            let data = self
                .overlay_data
                .as_mut()
                .ok_or_else(|| GlasError::msg("replay overlay data is missing"))?;
            let id = data.append_bead_in_memory(bead)?;
            let n = data.len();
            for lens in self.lenses.values_mut() {
                if lens.scores.len() < n {
                    lens.scores.resize(n, 0.0);
                }
            }
            return Ok(id);
        }
        if self.sandbox_active {
            return Err(GlasError::msg(
                "new note beads cannot be appended inside the reading sandbox; use existing cartridge beads",
            ));
        }
        self.cartridge.append_beads(&[bead], &[])?;
        self.cartridge = Cartridge::open(&self.cartridge.dir)?;
        let n = self.data().len();
        for lens in self.lenses.values_mut() {
            if lens.scores.len() < n {
                lens.scores.resize(n, 0.0);
            }
        }
        Ok(bead_id)
    }

    fn resolve_cultivation_doc(&self, query: &str) -> Option<String> {
        let data = self.data();
        let norm = query.trim().to_lowercase();
        if norm.is_empty() {
            return None;
        }
        // 1. Exact title or doc_key match only.
        let mut exact: Option<String> = None;
        for b in &data.beads {
            if b.title.to_lowercase() == norm || b.doc_key.to_lowercase() == norm {
                match &exact {
                    Some(dk) if dk <= &b.doc_key => {}
                    _ => exact = Some(b.doc_key.clone()),
                }
            }
        }
        if exact.is_some() {
            return exact;
        }
        // 2. Exact/prefix title (or doc_key) match only. This handles a
        // missing closing parenthesis without fuzzy body/content matching.
        let mut best: Option<(usize, String, String)> = None;
        for b in &data.beads {
            let title = b.title.to_lowercase();
            let dk_lower = b.doc_key.to_lowercase();
            let title_match = title.starts_with(&norm);
            let dk_match = dk_lower.starts_with(&norm);
            if !(title_match || dk_match) {
                continue;
            }
            let diff = if title_match {
                title.len().saturating_sub(norm.len())
            } else {
                dk_lower.len().saturating_sub(norm.len())
            };
            let title_cand = b.title.clone();
            let dk_cand = b.doc_key.clone();
            let better = match &best {
                None => true,
                Some((bd, bt, bdk)) => {
                    diff < *bd || (diff == *bd && (&title_cand, &dk_cand) < (bt, bdk))
                }
            };
            if better {
                best = Some((diff, title_cand, dk_cand));
            }
        }
        best.map(|(_, _, dk)| dk)
    }

    fn doc_cultivation_targets(&self, doc_key: &str, sign: i8, _label: &str) -> Result<Vec<(usize, i8, String, String)>> {
        let data = self.data();
        let doc = data.centroids.get(doc_key).ok_or_else(|| {
            GlasError::msg(format!("no document matches '{}'", doc_key))
        })?;
        let mut ids = doc.bead_ids.clone();
        ids.sort_unstable();
        if ids.is_empty() {
            return Err(GlasError::msg(format!(
                "document {} has no beads to cultivate",
                doc_key
            )));
        }
        Ok(ids
            .into_iter()
            .map(|id| {
                let b = data.bead(id);
                (id, sign, format!("@\"{}\"", b.title), b.title.clone())
            })
            .collect())
    }

    fn snapshot_vec_bead_ids(&self, doc_key: Option<&str>, vec: &[f32]) -> Vec<usize> {
        let data = self.data();
        let mut ids: Vec<usize> = Vec::new();
        if let Some(dk) = doc_key {
            for id in data.doc_bead_ids(dk) {
                let d = data.dot_raw(id, vec);
                if d > 1.0 - 1e-4 {
                    ids.push(id);
                }
            }
            if ids.is_empty() {
                if let Some(doc) = data.centroids.get(dk) {
                    if let Some(&lead) = doc.bead_ids.first() {
                        ids.push(lead);
                    }
                }
            }
        } else {
            for i in 0..data.len() {
                let d = data.dot_raw(i, vec);
                if d > 1.0 - 1e-4 {
                    ids.push(i);
                    break;
                }
            }
        }
        ids
    }

    fn copy_symbol_explicit(
        &self,
        src: &SymbolDef,
        sign: i8,
        factor: Option<f32>,
    ) -> Result<Vec<(usize, i8, String, String, Option<f32>)>> {
        let data = self.data();
        let mut targets: Vec<(usize, i8, String, String, Option<f32>)> = Vec::new();
        let mut push = |id: usize, eff_sign: i8, label: &str, src_weight: f32| -> Result<()> {
            if id < data.len() && !targets.iter().any(|(i, s, _, _, _)| *i == id && *s == eff_sign) {
                let weight = match factor {
                    Some(f) => crate::ast::checked_scale_product(src_weight, f)?,
                    None => src_weight,
                };
                if !weight.is_finite() || weight <= 0.0 {
                    return Err(GlasError::msg(format!(
                        "invalid copied pole weight {} for {}{}",
                        weight, src.name, id
                    )));
                }
                let b = data.bead(id);
                targets.push((
                    id,
                    eff_sign,
                    label.to_string(),
                    b.title.clone(),
                    Some(weight),
                ));
            }
            Ok(())
        };
        match &src.kind {
            SymbolKind::PolesOnly => {
                if let Some(rows) = self.poles.get(&src.name) {
                    for p in rows {
                        if p.bead_id >= data.len() {
                            continue;
                        }
                        let eff = sign * p.polarity;
                        push(p.bead_id, eff, &src.name, p.weight)?;
                    }
                }
            }
            SymbolKind::Snapshot(core) => {
                for w in &core.pos {
                    let base_w = if w.weight.is_finite() && w.weight > 0.0 {
                        w.weight
                    } else {
                        1.0
                    };
                    for id in self.snapshot_vec_bead_ids(w.doc_key.as_deref(), &w.vec) {
                        push(id, sign, &src.name, base_w)?;
                    }
                }
                for w in &core.neg {
                    let base_w = if w.weight.is_finite() && w.weight > 0.0 {
                        w.weight
                    } else {
                        1.0
                    };
                    for id in self.snapshot_vec_bead_ids(w.doc_key.as_deref(), &w.vec) {
                        push(id, -sign, &src.name, base_w)?;
                    }
                }
                if let Some(rows) = self.poles.get(&src.name) {
                    for p in rows {
                        if p.bead_id >= data.len() {
                            continue;
                        }
                        let eff = sign * p.polarity;
                        push(p.bead_id, eff, &src.name, p.weight)?;
                    }
                }
            }
            SymbolKind::Function { .. } => {
                return Err(GlasError::msg(format!(
                    "cannot cultivate from function {}; call it with arguments first",
                    src.name
                )));
            }
        }
        if targets.is_empty() {
            return Err(GlasError::msg(format!(
                "symbol {} has no explicit poles/core to copy",
                src.name
            )));
        }
        Ok(targets)
    }

    fn peel_scale<'a>(expr: &'a Expr) -> Result<(&'a Expr, Option<f32>)> {
        let mut current = expr;
        let mut factor: Option<f32> = None;
        while let Expr::Scale { factor: f, expr: inner } = current {
            let f = crate::ast::validate_scale_factor(*f as f64)?;
            factor = Some(match factor {
                Some(prev) => crate::ast::checked_scale_product(prev, f)?,
                None => f,
            });
            current = inner;
        }
        Ok((current, factor))
    }

    fn cultivate(&mut self, name: &str, sign: i8, rhs: &Expr) -> Result<RunResult> {
        // Validate explicit scaling before any symbol/pole/note mutation.
        let (inner_rhs, explicit_factor) = Self::peel_scale(rhs)?;
        self.ensure_pole_symbol(name)?;
        let verb = if sign > 0 { "+=" } else { "-=" };
        // (bead_id, effective polarity, reference label, title, desired weight)
        // desired=None is idempotent unweighted membership; Some(w) is an
        // explicit weight assignment.
        let mut targets: Vec<(usize, i8, String, String, Option<f32>)> = Vec::new();

        let direct_text_note: Option<String> = match inner_rhs {
            Expr::Str(s) => Some(s.clone()),
            _ => None,
        };

        if let Some(note) = direct_text_note {
            if note.trim().is_empty() {
                return Err(GlasError::msg("empty text literal cannot be cultivated"));
            }
            let bead_id = self.append_note(&note)?;
            let title = self.data().bead(bead_id).title.clone();
            targets.push((
                bead_id,
                sign,
                format!("\"{}\"", ingest::note_title(&note)),
                title,
                explicit_factor,
            ));
        } else {
            match inner_rhs {
                Expr::Doc(title) => {
                    let dk = self.resolve_cultivation_doc(title).ok_or_else(|| {
                        GlasError::msg(format!(
                            "no corpus document matches @\"{0}\" (exact or title prefix required)",
                            title
                        ))
                    })?;
                    targets = self
                        .doc_cultivation_targets(&dk, sign, title)?
                        .into_iter()
                        .map(|(id, s, l, t)| (id, s, l, t, explicit_factor))
                        .collect();
                }
                Expr::Ident(ident) => {
                    if let Some(sym) = self.symbols.get(ident).cloned() {
                        targets = self.copy_symbol_explicit(&sym, sign, explicit_factor)?;
                    } else if let Some(dk) = self.resolve_cultivation_doc(ident) {
                        targets = self
                            .doc_cultivation_targets(&dk, sign, ident)?
                            .into_iter()
                            .map(|(id, s, l, t)| (id, s, l, t, explicit_factor))
                            .collect();
                    } else if self.lenses.contains_key(ident) {
                        let value = {
                            let ctx = self.base_ctx();
                            eval_expr(&ctx, inner_rhs)?
                        };
                        let crystal = value.into_crystal().map_err(|e| {
                            GlasError::msg(format!("cultivation expression {}: {}", rhs, e))
                        })?;
                        let pick_witnesses: Vec<ScoredBead> = {
                            let positive: Vec<ScoredBead> = crystal
                                .witnesses
                                .iter()
                                .filter(|w| w.score > 0.0)
                                .take(4)
                                .cloned()
                                .collect();
                            if positive.is_empty() {
                                crystal
                                    .peek
                                    .iter()
                                    .filter(|w| w.score > 0.0)
                                    .take(4)
                                    .cloned()
                                    .collect()
                            } else {
                                positive
                            }
                        };
                        for w in pick_witnesses {
                            if !targets.iter().any(|(i, s, _, _, _)| *i == w.bead_id && *s == sign) {
                                targets.push((
                                    w.bead_id,
                                    sign,
                                    ident.clone(),
                                    w.title.clone(),
                                    explicit_factor,
                                ));
                            }
                        }
                    } else {
                        return Err(GlasError::msg(format!(
                            "unknown symbol or corpus document '{}'",
                            ident
                        )));
                    }
                }
                Expr::WitnessRef(n) => {
                    if *n == 0 || *n > self.last_witnesses.len() {
                        return Err(GlasError::msg(format!(
                            "witness #{} is not on the current position card (have {})",
                            n,
                            self.last_witnesses.len()
                        )));
                    }
                    let sb = self.last_witnesses[*n - 1].clone();
                    targets.push((
                        sb.bead_id,
                        sign,
                        format!("#{}", n),
                        sb.title,
                        explicit_factor,
                    ));
                }
                Expr::MoveWitnessRef(n, k) => {
                    let wits = self
                        .move_history
                        .get(n)
                        .map(|(_, w)| w)
                        .ok_or_else(|| GlasError::msg(format!(
                            "move %{} is not on the active branch",
                            n
                        )))?;
                    if *k == 0 || *k > wits.len() {
                        return Err(GlasError::msg(format!(
                            "witness %{}#{} is not available (move %{} has {})",
                            n,
                            k,
                            n,
                            wits.len()
                        )));
                    }
                    let sb = wits[*k - 1].clone();
                    targets.push((
                        sb.bead_id,
                        sign,
                        format!("%{}#{}", n, k),
                        sb.title,
                        explicit_factor,
                    ));
                }
                Expr::BeadRef(id) => {
                    if *id >= self.data().len() {
                        return Err(GlasError::msg(format!(
                            "bead ${} does not exist (cartridge has {})",
                            id,
                            self.data().len()
                        )));
                    }
                    let b = self.data().bead(*id);
                    targets.push((
                        *id,
                        sign,
                        format!("${}", id),
                        b.title.clone(),
                        explicit_factor,
                    ));
                }
                _ => {
                    let value = {
                        let ctx = self.base_ctx();
                        eval_expr(&ctx, inner_rhs)?
                    };
                    let crystal = value.into_crystal().map_err(|e| {
                        GlasError::msg(format!("cultivation expression {}: {}", rhs, e))
                    })?;
                    let mut seen_ids: Vec<usize> = Vec::new();
                    for w in crystal.witnesses.iter().filter(|w| w.score > 0.0).take(4) {
                        if !seen_ids.contains(&w.bead_id) {
                            seen_ids.push(w.bead_id);
                            targets.push((
                                w.bead_id,
                                sign,
                                format!("{}", inner_rhs),
                                w.title.clone(),
                                explicit_factor,
                            ));
                        }
                    }
                    if targets.is_empty() {
                        // Fallback for single-source crystals whose witness list
                        // is cleared by strict distinct-source outcome.
                        let data = self.data();
                        for p in crystal.core.pos.iter().take(6) {
                            if let Some(dk) = &p.doc_key {
                                if let Some(doc) = data.centroids.get(dk) {
                                    if let Some(&lead) = doc.bead_ids.first() {
                                        if !seen_ids.contains(&lead) {
                                            seen_ids.push(lead);
                                            let title = data.bead(lead).title.clone();
                                            targets.push((
                                                lead,
                                                sign,
                                                format!("{}", inner_rhs),
                                                title,
                                                explicit_factor,
                                            ));
                                        }
                                    }
                                }
                            }
                            if targets.len() >= 4 {
                                break;
                            }
                        }
                    }
                    if targets.is_empty() {
                        return Err(GlasError::msg(format!(
                            "cultivation expression {} produced no positive witnesses or lead beads",
                            inner_rhs
                        )));
                    }
                }
            }
        }
        if targets.is_empty() {
            return Err(GlasError::msg("cultivation produced no beads"));
        }
        for (id, eff_sign, _, _, desired) in &targets {
            self.attach_pole(name, *id, *eff_sign, *desired)?;
        }
        let detail = if targets.len() == 1 {
            format!(
                "{} {} {}{}  {}",
                name,
                verb,
                targets[0].2,
                match targets[0].4 {
                    Some(w) => format!(" * {}", w),
                    None => String::new(),
                },
                targets[0].3
            )
        } else {
            let mut grouped: Vec<(String, usize)> = Vec::new();
            for (_, _, _, t, _) in &targets {
                if let Some((_, count)) = grouped.iter_mut().find(|(title, _)| title == t) {
                    *count += 1;
                } else {
                    grouped.push((t.clone(), 1));
                }
            }
            let titles: Vec<String> = grouped
                .into_iter()
                .map(|(title, count)| {
                    if count > 1 {
                        format!("{} (×{})", title, count)
                    } else {
                        title
                    }
                })
                .collect();
            format!(
                "{} {} {} bead(s){}  {}",
                name,
                verb,
                targets.len(),
                match explicit_factor {
                    Some(w) => format!(" * {}", w),
                    None => String::new(),
                },
                titles.join(", ")
            )
        };
        Ok(RunResult::Cultivated {
            name: name.to_string(),
            detail,
        })
    }


    /// Delete a personal symbol and/or Jev lens by name from memory and
    /// `meta.sqlite`. Corpus beads, cached text embeddings and the current
    /// move tree are left untouched. Disallowed inside a `:load` replay scope.
    pub fn delete_personal(&mut self, name: &str) -> Result<DeleteReport> {
        let name = name.trim();
        if name.is_empty() {
            return Err(GlasError::msg("usage: :delete <name> [name...]"));
        }
        if self.overlay_active {
            return Err(GlasError::msg(
                ":delete is disabled during :load replay scope (session-only overlay)",
            ));
        }
        let has_symbol = self.symbols.contains_key(name);
        let has_lens = self.lenses.contains_key(name);
        if !has_symbol && !has_lens {
            return Err(GlasError::msg(format!(
                "no symbol or lens named '{}'",
                name
            )));
        }
        let removed_poles = if has_symbol {
            let n = self.poles.get(name).map(|v| v.len()).unwrap_or(0);
            if !self.sandbox_active {
                self.cartridge.delete_symbol(name)?;
            }
            self.symbols.remove(name);
            self.poles.remove(name);
            n
        } else {
            0
        };
        if has_lens {
            if !self.sandbox_active {
                self.cartridge.delete_jev_lens(name)?;
            }
            self.lenses.remove(name);
        }
        Ok(DeleteReport {
            name: name.to_string(),
            removed_symbol: has_symbol,
            removed_lens: has_lens,
            removed_poles,
        })
    }

    pub fn lens_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.lenses.keys().cloned().collect();
        v.sort();
        v
    }

    pub fn lens(&self, name: &str) -> Option<&LensDef> {
        self.lenses.get(name)
    }

    pub fn lens_crystal(&self, name: &str) -> Option<Crystal> {
        self.lenses
            .get(name)
            .map(|l| lens_crystal(self.data(), l, self.law))
    }

    fn rank_by_crystal(&self, crystal: &Crystal, limit: usize) -> Vec<usize> {
        let data = self.data();
        let n = data.len();
        let scorer = algebra::PreparedCrystalScorer::new(crystal, data, self.law);
        let mut ranked: Vec<(f32, usize)> = (0..n)
            .into_par_iter()
            .filter(|&i| {
                let dk = &data.beads[i].doc_key;
                if !dk.starts_with("note:") {
                    return true;
                }
                crystal
                    .core
                    .pos
                    .iter()
                    .chain(crystal.core.neg.iter())
                    .any(|w| w.doc_key.as_deref() == Some(dk.as_str()))
            })
            .map(|i| (scorer.score(data, i), i))
            .collect();
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        // Distinct-document-first selection: at most one best bead per doc_key
        // until every distinct document has been considered.
        let mut out: Vec<usize> = Vec::with_capacity(limit.min(n));
        let mut seen_docs: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut seen_ids: std::collections::HashSet<usize> =
            std::collections::HashSet::new();
        for &(_score, id) in &ranked {
            let dk = data.beads[id].doc_key.clone();
            if seen_docs.insert(dk) {
                out.push(id);
                seen_ids.insert(id);
                if out.len() >= limit {
                    return out;
                }
            }
        }
        for &(_score, id) in &ranked {
            if seen_ids.insert(id) {
                out.push(id);
                if out.len() >= limit {
                    break;
                }
            }
        }
        out
    }

    fn diverse_lens_candidates(&self, limit: usize) -> Vec<usize> {
        let data = self.data();
        let n = data.len();
        let limit = limit.max(1).min(n);
        let mut ids: Vec<usize> = Vec::with_capacity(limit);
        for dk in &data.centroid_order {
            if dk.starts_with("note:") {
                continue;
            }
            if let Some(doc) = data.centroids.get(dk) {
                if let Some(&lead) = doc.bead_ids.first() {
                    ids.push(lead);
                    if ids.len() >= limit {
                        return ids;
                    }
                }
            }
        }
        let mut used: std::collections::HashSet<usize> = ids.iter().copied().collect();
        for i in 0..n {
            if ids.len() >= limit {
                break;
            }
            if used.insert(i) {
                ids.push(i);
            }
        }
        ids
    }

    /// Rank distinct documents by semantic affinity to the rubric text when
    /// an embedding is available (or cached / synthetic local-hash). Falls
    /// back to a diverse lead-bead sample when embedding is unavailable.
    pub fn rubric_lens_candidates(&mut self, rubric: &str, limit: usize) -> Result<Vec<usize>> {
        let n = self.data().len();
        if n == 0 {
            return Err(GlasError::msg("cannot compile a lens on an empty cartridge"));
        }
        let limit = limit.max(1).min(n);
        let expr = Expr::Str(rubric.to_string());
        let embedded = self.prepare_literals(&[&expr], false).is_ok();
        if embedded {
            if let Some(lit) = self.literals.get(rubric).cloned() {
                let mut core = CrystalCore::default();
                core.pos.push(WeightedVec {
                    vec: lit.vector,
                    weight: 1.0,
                    doc_key: None,
                });
                let crystal = algebra::materialize_core(self.data(), &core, self.law);
                let ids = self.rank_by_crystal(&crystal, limit);
                if !ids.is_empty() {
                    return Ok(ids);
                }
            }
        }
        Ok(self.diverse_lens_candidates(limit))
    }

    pub fn lens_candidates(
        &mut self,
        seed_expr: Option<&str>,
        limit: usize,
        around_last: bool,
    ) -> Result<Vec<usize>> {
        let n = self.data().len();
        if n == 0 {
            return Err(GlasError::msg("cannot compile a lens on an empty cartridge"));
        }
        let limit = limit.max(1).min(n);
        if let Some(src) = seed_expr {
            let trimmed = src.trim();
            if !trimmed.is_empty() {
                let expr = parser::parse_expr_str(trimmed)?;
                let val = self.eval_ast(&expr)?;
                let crystal = match val {
                    Value::Crystal(c) => c,
                    Value::Rotor(r) => r.to,
                };
                return Ok(self.rank_by_crystal(&crystal, limit));
            }
        }
        if around_last {
            if let Some(v) = &self.last {
                let crystal = match v {
                    Value::Crystal(c) => c.clone(),
                    Value::Rotor(r) => r.to.clone(),
                };
                return Ok(self.rank_by_crystal(&crystal, limit));
            }
        }
        Ok(self.diverse_lens_candidates(limit))
    }

    pub fn compile_lens(
        &mut self,
        name: &str,
        rubric: &str,
        seed_expr: Option<&str>,
        limit: usize,
        around_last: bool,
    ) -> Result<LensCompileReport> {
        let candidates = self.lens_candidates(seed_expr, limit, around_last)?;
        self.compile_lens_candidates(name, rubric, candidates)
    }

    /// Compile a lens using distinct documents ranked by rubric embedding
    /// affinity, with a diverse lead-bead fallback when offline without a
    /// cached embedding.
    pub fn compile_lens_rubric(
        &mut self,
        name: &str,
        rubric: &str,
        limit: usize,
    ) -> Result<LensCompileReport> {
        let candidates = self.rubric_lens_candidates(rubric, limit)?;
        self.compile_lens_candidates(name, rubric, candidates)
    }

    fn compile_lens_candidates(
        &mut self,
        name: &str,
        rubric: &str,
        candidates: Vec<usize>,
    ) -> Result<LensCompileReport> {
        let name = name.trim();
        if name.is_empty() {
            return Err(GlasError::msg("lens name cannot be empty"));
        }
        let rubric = rubric.trim();
        if rubric.is_empty() {
            return Err(GlasError::msg("lens rubric cannot be empty"));
        }
        let target_model = jev::model_from_env();
        let existing_lens = self.lenses.get(name).cloned();
        let invalidate = existing_lens
            .as_ref()
            .map(|l| {
                l.rubric.trim() != rubric.trim()
                    || (!l.model.trim().is_empty()
                        && l.model.trim() != target_model.trim())
            })
            .unwrap_or(false);

        let mut score_map: HashMap<usize, f32> = if invalidate {
            if !self.memory_only() {
                self.cartridge.delete_jev_scores(name)?;
            }
            self.lenses.remove(name);
            HashMap::new()
        } else if self.memory_only() {
            self.lenses
                .get(name)
                .map(|l| {
                    l.scores
                        .iter()
                        .enumerate()
                        .filter_map(|(i, s)| {
                            if s.is_nan() {
                                None
                            } else {
                                Some((i, *s))
                            }
                        })
                        .collect()
                })
                .unwrap_or_default()
        } else {
            self.cartridge.load_jev_scores(name)?
        };
        let existing = score_map.clone();
        let missing: Vec<usize> = candidates
            .iter()
            .copied()
            .filter(|id| !existing.contains_key(id))
            .collect();
        let cached = candidates.len().saturating_sub(missing.len());
        let mut fetched = 0usize;
        let mut model = target_model;
        let mut fetched_rows: Vec<(usize, f32)> = Vec::new();

        if !missing.is_empty() {
            let client = jev::JevClient::from_env()?;
            model = client.model.clone();
            let missing_texts: HashMap<usize, String> = {
                let texts = self.bead_full_texts(&missing)?;
                missing.iter().copied().zip(texts).collect()
            };
            let data = self.data().clone();
            let rubric_owned = rubric.to_string();
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(8)
                .build()
                .map_err(|e| GlasError::msg(format!("failed to start Jev worker pool: {}", e)))?;
            let total_missing = missing.len();
            let show_progress = io::stderr().is_terminal() || total_missing > 20;
            let progress_visible = AtomicBool::new(false);
            let done = AtomicUsize::new(0);
            let report_progress = |done_now: usize| {
                if show_progress {
                    progress_visible.store(true, Ordering::Relaxed);
                    let mut err = io::stderr();
                    let _ = write!(
                        err,
                        "\r\x1b[2Kscoring lens {} [{}/{}]...",
                        name, done_now, total_missing
                    );
                    let _ = err.flush();
                }
            };
            // Network fetches are slow enough to warrant immediate feedback.
            if show_progress {
                report_progress(0);
            }
            let flag = self.interrupt.clone();
            let results: Result<Vec<(usize, f32)>> = pool.install(|| {
                missing
                    .par_iter()
                    .map(|&id| {
                        if flag.load(Ordering::Relaxed) {
                            return Err(GlasError::msg("interrupted"));
                        }
                        let b = data.bead(id);
                        let text = missing_texts.get(&id).map(String::as_str).unwrap_or("");
                        let prob = client.score(&b.title, text, &rubric_owned)?;
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        report_progress(d);
                        Ok((id, prob))
                    })
                    .collect()
            });
            if progress_visible.swap(false, Ordering::Relaxed) {
                let mut err = io::stderr();
                let _ = write!(err, "\r\x1b[2K");
                let _ = err.flush();
            }
            let results = results?;
            for (id, prob) in results {
                score_map.insert(id, prob);
                fetched_rows.push((id, prob));
            }
            fetched = fetched_rows.len();
        }

        if !self.memory_only() {
            let now = now_secs();
            if invalidate {
                let rows: Vec<(usize, f32)> = score_map
                    .iter()
                    .map(|(id, prob)| (*id, *prob))
                    .collect();
                self.cartridge
                    .replace_jev_scores(name, rubric, &model, now, &rows)?;
            } else {
                for (id, prob) in &fetched_rows {
                    self.cartridge.set_jev_score(name, *id, *prob)?;
                }
                self.cartridge
                    .upsert_jev_lens(name, rubric, &model, now)?;
            }
        }
        let n = self.data().len();
        let mut scores = vec![f32::NAN; n];
        for (id, prob) in score_map {
            if id < n {
                scores[id] = prob;
            }
        }
        let scored_count = scores.iter().filter(|s| !s.is_nan()).count();
        self.lenses.insert(
            name.to_string(),
            LensDef {
                name: name.to_string(),
                rubric: rubric.to_string(),
                model: model.clone(),
                scores,
            },
        );
        let crystal = lens_crystal(
            self.data(),
            self.lenses.get(name).expect("lens just inserted"),
            self.law,
        );
        self.set_last_value(Value::Crystal(crystal.clone()));
        Ok(LensCompileReport {
            name: name.to_string(),
            model,
            evaluated: candidates.len(),
            cached,
            fetched,
            scored_count,
            total_count: n,
            crystal,
        })
    }

    // ------------------------------------------------------------------
    // Real execution-based solve
    // ------------------------------------------------------------------

    fn collect_exclusions(
        &self,
        exprs: &[&Expr],
        fixed_point: bool,
        var: &str,
    ) -> (BTreeSet<String>, BTreeSet<String>) {
        let mut docs = BTreeSet::new();
        let mut syms = BTreeSet::new();
        if fixed_point {
            return (docs, syms);
        }
        let mut idents = Vec::new();
        let mut doc_refs = Vec::new();
        let mut texts = Vec::new();
        for e in exprs {
            ast::collect_idents(e, &mut idents);
            ast::collect_doc_refs(e, &mut doc_refs);
            ast::collect_text_literals(e, &mut texts);
        }
        for name in idents {
            if name == var || name == "x" && var == "x" {
                continue;
            }
            if let Some(sym) = self.symbols.get(&name) {
                syms.insert(name.clone());
                match &sym.kind {
                    SymbolKind::Snapshot(core) => {
                        for p in &core.pos {
                            if let Some(d) = &p.doc_key {
                                docs.insert(d.clone());
                            }
                        }
                        for n in &core.neg {
                            if let Some(d) = &n.doc_key {
                                docs.insert(d.clone());
                            }
                        }
                    }
                    _ => {}
                }
            } else if let Some(dk) = self.data().resolve_title(&name) {
                docs.insert(dk);
            }
        }
        for s in doc_refs {
            if let Some(dk) = self.data().resolve_doc_title(&s) {
                docs.insert(dk);
            }
        }
        // Arbitrary text never resolves a corpus title; avoid echoing an
        // already-cultivated note with the exact literal text.
        for s in texts {
            docs.insert(ingest::note_doc_key(&s));
        }
        // Pole symbols reference beads; include their documents as constants.
        for name in syms.clone() {
            if let Some(ps) = self.poles.get(&name) {
                for p in ps {
                    if p.bead_id < self.data().len() {
                        docs.insert(self.data().beads[p.bead_id].doc_key.clone());
                    }
                }
            }
        }
        (docs, syms)
    }

    fn referenced_note_docs(&self, exprs: &[&Expr], var: &str) -> BTreeSet<String> {
        let mut notes = BTreeSet::new();
        let mut doc_refs = Vec::new();
        let mut idents = Vec::new();
        for e in exprs {
            ast::collect_doc_refs(e, &mut doc_refs);
            ast::collect_idents(e, &mut idents);
        }
        for s in doc_refs {
            if let Some(dk) = self.data().resolve_doc_title(&s) {
                if dk.starts_with("note:") {
                    notes.insert(dk);
                }
            }
        }
        for name in idents {
            if name == var || name == "x" && var == "x" {
                continue;
            }
            if let Some(sym) = self.symbols.get(&name) {
                if let SymbolKind::Snapshot(core) = &sym.kind {
                    // Only positive poles should make a personal note eligible
                    // as a solve candidate; negative poles are exclusions.
                    for w in &core.pos {
                        if let Some(d) = &w.doc_key {
                            if d.starts_with("note:") {
                                notes.insert(d.clone());
                            }
                        }
                    }
                }
            }
            if let Some(ps) = self.poles.get(&name) {
                for p in ps {
                    if p.polarity <= 0 {
                        continue;
                    }
                    if p.bead_id < self.data().len() {
                        let dk = &self.data().beads[p.bead_id].doc_key;
                        if dk.starts_with("note:") {
                            notes.insert(dk.clone());
                        }
                    }
                }
            }
        }
        notes
    }

    /// Expressions that may positively reference a personal note candidate.
    /// Negative constraints (`!in`, `!=`, `= ()`) and negative poles are
    /// exclusions, not candidate sources.
    fn referenced_note_docs_for_system(
        &self,
        horizon: Option<&Expr>,
        constraints: &[SolveConstraint],
        var: &str,
    ) -> BTreeSet<String> {
        let mut positive: Vec<&Expr> = Vec::new();
        if let Some(h) = horizon {
            positive.push(h);
        }
        for c in constraints {
            match c {
                SolveConstraint::Equation { lhs, rhs }
                | SolveConstraint::Member { lhs, rhs } => {
                    positive.push(lhs);
                    positive.push(rhs);
                }
                SolveConstraint::Existence { lhs } => positive.push(lhs),
                SolveConstraint::Silence { .. }
                | SolveConstraint::NonIdentity { .. }
                | SolveConstraint::NotMember { .. } => {}
            }
        }
        self.referenced_note_docs(&positive, var)
    }

    fn alias_doc_for_core(&self, core: &CrystalCore) -> Option<String> {
        if !core.neg.is_empty()
            || !core.guard.is_empty()
            || core.year.is_some()
            || !core.excluded_docs.is_empty()
            || !core.sum_operands.is_empty()
            || core.outer_scale != 1.0
            || core.pos.is_empty()
        {
            return None;
        }
        let mut dk: Option<String> = None;
        for w in &core.pos {
            let d = w.doc_key.as_ref()?;
            if let Some(existing) = &dk {
                if existing != d {
                    return None;
                }
            } else {
                dk = Some(d.clone());
            }
        }
        let dk = dk?;
        let doc = algebra::doc_core(self.data(), &dk);
        if algebra::cores_effectively_equal(core, &doc) {
            Some(dk)
        } else {
            None
        }
    }

    fn collect_symbol_candidates(
        &self,
        excl_syms: &BTreeSet<String>,
        excl_docs: &BTreeSet<String>,
        seed_excluded_cores: bool,
    ) -> (Vec<Candidate>, BTreeSet<String>) {
        let mut symbol_candidates: Vec<Candidate> = Vec::new();
        let mut seen_symbol_cores: Vec<(u64, CrystalCore)> = Vec::new();
        let mut alias_docs: BTreeSet<String> = BTreeSet::new();
        let mut record_core = |core: &CrystalCore| {
            if core.pos.is_empty() && core.neg.is_empty() {
                return;
            }
            let fp = algebra::core_fingerprint(core);
            if !seen_symbol_cores
                .iter()
                .any(|(h, oc)| *h == fp && algebra::cores_effectively_equal(core, oc))
            {
                seen_symbol_cores.push((fp, core.clone()));
            }
        };
        let mut names = self.symbol_names();
        if seed_excluded_cores {
            // Record excluded constant symbols' cores before the main loop so an
            // identical twin defined under another name cannot bypass exclusion.
            for name in &names {
                if !excl_syms.contains(name) {
                    continue;
                }
                let ctx = self.base_ctx();
                if let Ok(Value::Crystal(c)) = eval_expr(&ctx, &Expr::Ident(name.clone())) {
                    record_core(&c.core);
                }
            }
            // Exact alias symbols of constant documents are also not independent.
            for dk in excl_docs {
                let core = algebra::doc_core(self.data(), dk);
                record_core(&core);
            }
        }
        for name in names.drain(..) {
            if let Some(sym) = self.symbols.get(&name) {
                if let SymbolKind::Function { params, .. } = &sym.kind {
                    if !params.is_empty() {
                        continue;
                    }
                }
            }
            if excl_syms.contains(&name) {
                continue;
            }
            let expr = Expr::Ident(name.clone());
            let ctx = self.base_ctx();
            if let Ok(val) = eval_expr(&ctx, &expr) {
                if let Value::Crystal(c) = &val {
                    if c.core.pos.is_empty() && c.core.neg.is_empty() {
                        continue;
                    }
                    let fp = algebra::core_fingerprint(&c.core);
                    if seen_symbol_cores.iter().any(|(h, oc)| {
                        *h == fp && algebra::cores_effectively_equal(&c.core, oc)
                    }) {
                        continue;
                    }
                    seen_symbol_cores.push((fp, c.core.clone()));
                    let alias_doc = self.alias_doc_for_core(&c.core);
                    if let Some(d) = &alias_doc {
                        alias_docs.insert(d.clone());
                    }
                    symbol_candidates.push(Candidate {
                        label: name,
                        value: val,
                        alias_doc,
                        horizon_score: None,
                        web_url: None,
                    });
                }
            }
        }
        (symbol_candidates, alias_docs)
    }

    fn coarse_rank_docs(
        &self,
        doc_keys: Vec<String>,
        seed_docs: &BTreeSet<String>,
        symbol_candidates: &[Candidate],
    ) -> Vec<String> {
        let data = self.data();
        let capacity = 400usize.saturating_sub(symbol_candidates.len());
        if doc_keys.len() <= capacity {
            return doc_keys;
        }
        let mut coarse = vec![0.0f32; data.dim];
        let mut any = false;
        for dk in seed_docs {
            if let Some(c) = data.centroids.get(dk) {
                for d in 0..data.dim {
                    coarse[d] += c.vector[d];
                }
                any = true;
            }
        }
        for c in symbol_candidates {
            if let Value::Crystal(cr) = &c.value {
                if let Some(cen) = cr.centroid() {
                    for d in 0..data.dim.min(cen.len()) {
                        coarse[d] += cen[d];
                    }
                    any = true;
                }
            }
        }
        let coarse = if any {
            algebra::normalize(&coarse)
        } else {
            coarse
        };
        let mut ranked: Vec<(f32, String)> = doc_keys
            .into_iter()
            .map(|dk| {
                let score = data
                    .centroids
                    .get(&dk)
                    .map(|c| algebra::dot(&c.vector, &coarse))
                    .unwrap_or(0.0);
                (score, dk)
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        ranked
            .into_iter()
            .take(capacity)
            .map(|(_, dk)| dk)
            .collect()
    }

    fn build_doc_candidates(&self, doc_keys: Vec<String>) -> Vec<Candidate> {
        let data = self.data();
        let law = self.law;
        if law == LawMode::Glas {
            let prepared = prepare_doc_centroids(data);
            doc_keys
                .into_par_iter()
                .map(|dk| {
                    algebra::with_peek(false, || {
                        let crystal = lightweight_doc_crystal(data, &dk, &prepared);
                        Candidate {
                            label: dk,
                            value: Value::Crystal(crystal),
                            alias_doc: None,
                            horizon_score: None,
                            web_url: None,
                        }
                    })
                })
                .collect()
        } else {
            doc_keys
                .into_par_iter()
                .map(|dk| {
                    algebra::with_peek(false, || {
                        let crystal = algebra::doc_crystal(data, &dk, law);
                        Candidate {
                            label: dk,
                            value: Value::Crystal(crystal),
                            alias_doc: None,
                            horizon_score: None,
                            web_url: None,
                        }
                    })
                })
                .collect()
        }
    }

    fn build_candidates(
        &self,
        kind: &SolveKind,
        extra: &[WebCandidate],
    ) -> Result<(Vec<Candidate>, usize)> {
        let (exprs, fixed): (Vec<&Expr>, bool) = match kind {
            SolveKind::Equation { lhs, rhs } => {
                let fixed = ast::contains_ident(lhs, "x") && ast::contains_ident(rhs, "x");
                (vec![lhs, rhs], fixed)
            }
            SolveKind::Existence { lhs } => (vec![lhs], false),
            SolveKind::OpSearch { .. } | SolveKind::System(_) => return Ok((Vec::new(), 0)),
        };
        let (excl_docs, excl_syms) = self.collect_exclusions(&exprs, fixed, "x");
        let referenced_notes = self.referenced_note_docs(&exprs, "x");
        // For the trivial equation `x = Target`, an exact alias symbol `w = @"Target"`
        // is intentionally the preferred representation of the target; only
        // unbounded systems seed constant-doc cores to block twin masquerades.
        let (symbol_candidates, alias_docs) =
            self.collect_symbol_candidates(&excl_syms, &BTreeSet::new(), false);

        let data = self.data();
        let mut doc_keys: Vec<String> = data
            .centroid_order
            .iter()
            .filter(|dk| fixed || !excl_docs.contains(*dk))
            .filter(|dk| !alias_docs.contains(*dk))
            .filter(|dk| !dk.starts_with("note:") || referenced_notes.contains(*dk))
            .cloned()
            .collect();
        // Deterministic order before coarse ranking and for exact score ties.
        doc_keys.sort();
        // Coarse affinity ranking when the pool is large.
        if symbol_candidates.len() + doc_keys.len() > 400 && !self.solve_full {
            doc_keys = self.coarse_rank_docs(doc_keys, &excl_docs, &symbol_candidates);
        }

        let mut candidates = symbol_candidates;
        let doc_candidates = self.build_doc_candidates(doc_keys);
        candidates.extend(doc_candidates);
        if !extra.is_empty() {
            let extras = build_extra_candidates(extra, data, self.law, None);
            candidates.extend(extras);
        }
        let scanned = candidates.len();
        Ok((candidates, scanned))
    }

    fn collect_const_docs_for_exprs(
        &self,
        exprs: &[&Expr],
        var: &str,
    ) -> Result<HashMap<String, Crystal>> {
        let mut doc_titles = BTreeSet::new();
        let mut idents = BTreeSet::new();
        let mut visited = BTreeSet::new();
        for expr in exprs {
            collect_const_docs_walk(
                &self.symbols,
                expr,
                &mut doc_titles,
                &mut idents,
                &mut visited,
            );
        }
        let mut const_docs = HashMap::new();
        for title in doc_titles {
            if let Some(dk) = self.data().resolve_doc_title(&title) {
                if !const_docs.contains_key(&dk) {
                    let crystal = algebra::doc_crystal(self.data(), &dk, self.law);
                    const_docs.insert(dk, crystal);
                }
            }
        }
        for name in idents {
            if name == var || name == "x" && var == "x" {
                continue;
            }
            if self.symbols.contains_key(&name) || self.lenses.contains_key(&name) {
                continue;
            }
            if let Some(dk) = self.data().resolve_title(&name) {
                if !const_docs.contains_key(&dk) {
                    let crystal = algebra::doc_crystal(self.data(), &dk, self.law);
                    const_docs.insert(dk, crystal);
                }
            }
        }
        Ok(const_docs)
    }

    fn build_system_candidates(
        &self,
        system: &SolveSystem,
        horizon_specs: Option<&[HorizonSpec]>,
        extra: &[WebCandidate],
    ) -> Result<(Vec<Candidate>, usize)> {
        let data = self.data();
        let referenced_notes =
            self.referenced_note_docs_for_system(system.horizon.as_ref(), &system.constraints, &system.var);

        if let Some(specs) = horizon_specs {
            let tau = horizon_tau(self.law);
            let (symbol_candidates, alias_docs) =
                self.collect_symbol_candidates(
                    &BTreeSet::new(),
                    &BTreeSet::new(),
                    false,
                );
            enum HorizonItem {
                Symbol(Candidate),
                Doc(String),
            }
            let mut items: Vec<(f32, String, HorizonItem)> = Vec::new();

            for mut cand in symbol_candidates {
                let mut hscore = 0.0f32;
                let mut allowed_by_source = false;
                for spec in specs {
                    let s = match &cand.value {
                        Value::Crystal(cr) => spec.symbol_score(cr, data, self.law),
                        Value::Rotor(_) => 0.0,
                    };
                    if s > hscore {
                        hscore = s;
                    }
                    if let Some(alias) = cand.alias_doc.as_deref() {
                        if spec.allow_pos_doc(alias) {
                            allowed_by_source = true;
                        }
                    }
                }
                let hscore = if hscore.is_finite() { hscore } else { 0.0 };
                if hscore >= tau || allowed_by_source {
                    cand.horizon_score = Some(hscore);
                    items.push((hscore, cand.label.clone(), HorizonItem::Symbol(cand)));
                }
            }

            for dk in &data.centroid_order {
                if alias_docs.contains(dk) {
                    continue;
                }
                if dk.starts_with("note:") && !referenced_notes.contains(dk) {
                    continue;
                }
                let mut hscore = 0.0f32;
                let mut any_valid = false;
                let mut explicit = false;
                for spec in specs {
                    if spec.doc_excluded(dk) || !spec.doc_year_ok(data, dk) {
                        continue;
                    }
                    any_valid = true;
                    if spec.allow_pos_doc(dk) {
                        explicit = true;
                    }
                    let s = spec.doc_score(data, dk, self.law);
                    if s > hscore {
                        hscore = s;
                    }
                }
                if !any_valid {
                    continue;
                }
                let hscore = if hscore.is_finite() { hscore } else { 0.0 };
                if hscore >= tau || explicit {
                    items.push((hscore, dk.clone(), HorizonItem::Doc(dk.clone())));
                }
            }

            items.sort_by(|a, b| {
                b.0.partial_cmp(&a.0)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.1.cmp(&b.1))
            });
            if !self.solve_full && items.len() > 400 {
                items.truncate(400);
            }

            let selected_docs: Vec<String> = items
                .iter()
                .filter_map(|(_, _, item)| match item {
                    HorizonItem::Doc(dk) => Some(dk.clone()),
                    _ => None,
                })
                .collect();
            let doc_map: HashMap<String, Crystal> = if selected_docs.is_empty() {
                HashMap::new()
            } else if self.law == LawMode::Glas {
                let prepared = prepare_doc_centroids(data);
                selected_docs
                    .into_par_iter()
                    .map(|dk| {
                        algebra::with_peek(false, || {
                            let crystal = lightweight_doc_crystal(data, &dk, &prepared);
                            (dk, crystal)
                        })
                    })
                    .collect()
            } else {
                let law = self.law;
                selected_docs
                    .into_par_iter()
                    .map(|dk| {
                        algebra::with_peek(false, || {
                            let crystal = algebra::doc_crystal(data, &dk, law);
                            (dk, crystal)
                        })
                    })
                    .collect()
            };

            let mut out = Vec::with_capacity(items.len());
            for (hscore, _label, item) in items {
                match item {
                    HorizonItem::Symbol(mut cand) => {
                        cand.horizon_score = Some(hscore);
                        out.push(cand);
                    }
                    HorizonItem::Doc(dk) => {
                        if let Some(crystal) = doc_map.get(&dk) {
                            out.push(Candidate {
                                label: dk,
                                value: Value::Crystal(crystal.clone()),
                                alias_doc: None,
                                horizon_score: Some(hscore),
                                web_url: None,
                            });
                        }
                    }
                }
            }
            if !extra.is_empty() {
                let extras = build_extra_candidates(extra, data, self.law, Some(specs));
                out.extend(extras);
            }
            let scanned = out.len();
            return Ok((out, scanned));
        }

        // Unbounded system: only exclude bare target docs for the trivial
        // single `x = Target` echo; other constraints gate explicitly.
        let constraint_exprs: Vec<&Expr> = system
            .constraints
            .iter()
            .flat_map(|c| c.exprs())
            .collect();
        let (seed_docs, seed_syms) =
            self.collect_exclusions(&constraint_exprs, false, &system.var);
        let (excl_docs, _excl_syms) = if system.constraints.len() == 1 {
            match &system.constraints[0] {
                SolveConstraint::Equation { lhs, rhs }
                    if matches!(lhs, Expr::Ident(s) if s == &system.var) =>
                {
                    if ast::contains_ident(rhs, &system.var) {
                        (BTreeSet::new(), BTreeSet::new())
                    } else {
                        self.collect_exclusions(&[rhs], false, &system.var)
                    }
                }
                _ => (BTreeSet::new(), BTreeSet::new()),
            }
        } else {
            (BTreeSet::new(), BTreeSet::new())
        };

        let (symbol_candidates, alias_docs) =
            self.collect_symbol_candidates(&seed_syms, &seed_docs, true);
        let mut doc_keys: Vec<String> = data
            .centroid_order
            .iter()
            .filter(|dk| !excl_docs.contains(*dk))
            .filter(|dk| !alias_docs.contains(*dk))
            .filter(|dk| !dk.starts_with("note:") || referenced_notes.contains(*dk))
            .cloned()
            .collect();
        doc_keys.sort();
        if symbol_candidates.len() + doc_keys.len() > 400 && !self.solve_full {
            doc_keys = self.coarse_rank_docs(doc_keys, &seed_docs, &symbol_candidates);
        }
        let mut candidates = symbol_candidates;
        let doc_candidates = self.build_doc_candidates(doc_keys);
        candidates.extend(doc_candidates);
        if !extra.is_empty() {
            let extras = build_extra_candidates(extra, data, self.law, None);
            candidates.extend(extras);
        }
        let scanned = candidates.len();
        Ok((candidates, scanned))
    }

    fn build_every_horizon_members(
        &self,
        system: &EverySystem,
        horizons: &[Crystal],
    ) -> Result<Vec<Candidate>> {
        let data = self.data();
        let referenced_notes = self.referenced_note_docs_for_system(
            Some(&system.horizon),
            &system.constraints,
            &system.var,
        );
        let specs: Vec<HorizonSpec> = horizons
            .iter()
            .map(|h| HorizonSpec::new(h, data, self.law))
            .collect();
        let horizon_idents: BTreeSet<String> = match &system.horizon {
            Expr::Ident(name) if self.symbols.contains_key(name) => {
                let mut s = BTreeSet::new();
                s.insert(name.clone());
                s
            }
            Expr::List(items) => items
                .iter()
                .filter_map(|e| match e {
                    Expr::Ident(name) if self.symbols.contains_key(name) => Some(name.clone()),
                    _ => None,
                })
                .collect(),
            _ => BTreeSet::new(),
        };
        let lens_cov: Vec<(usize, usize)> = horizons
            .iter()
            .filter_map(lens_override_coverage)
            .collect();
        let lens_note = if lens_cov.len() == 1 {
            format!(" (lens {}/{} scored)", lens_cov[0].0, lens_cov[0].1)
        } else if !lens_cov.is_empty() {
            format!(
                " (lens coverage {})",
                lens_cov
                    .iter()
                    .map(|(s, t)| format!("{}/{}", s, t))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        } else {
            String::new()
        };

        let category_for = |e: &Expr| -> Option<String> {
            match e {
                Expr::Str(s) | Expr::Doc(s) => Some(s.trim().to_lowercase()),
                Expr::Ident(name)
                    if !self.symbols.contains_key(name)
                        && !self.lenses.contains_key(name) =>
                {
                    Some(name.trim().to_lowercase())
                }
                _ => None,
            }
        };
        let category_names: Vec<String> = match &system.horizon {
            Expr::List(items) => items.iter().filter_map(category_for).collect(),
            other => category_for(other).into_iter().collect(),
        };
        let is_meta_echo = |dk: &str| -> bool {
            if category_names.is_empty() {
                return false;
            }
            let title = data
                .centroids
                .get(dk)
                .and_then(|doc| doc.bead_ids.first())
                .map(|id| data.beads[*id].title.as_str())
                .unwrap_or("");
            let nt = title.trim().to_lowercase();
            let nk = dk.replace('_', " ").trim().to_lowercase();
            category_names.iter().any(|cat| {
                nt == *cat
                    || nk == *cat
                    || nt.starts_with("outline of ")
                    || nt.starts_with("list of ")
                    || nt.starts_with("index of ")
                    || nk.starts_with("outline of ")
                    || nk.starts_with("list of ")
                    || nk.starts_with("index of ")
            })
        };

        #[derive(Clone)]
        enum HorizonItem {
            Symbol(Candidate),
            Doc(String),
        }
        #[derive(Clone)]
        struct RawItem {
            hscore: f32,
            explicit: bool,
            meta_echo: bool,
            label: String,
            item: HorizonItem,
        }
        let mut items: Vec<RawItem> = Vec::new();

        let (symbol_candidates, alias_docs) =
            self.collect_symbol_candidates(&BTreeSet::new(), &BTreeSet::new(), false);
        for cand in symbol_candidates {
            if horizon_idents.contains(&cand.label) && cand.alias_doc.is_none() {
                // The horizon symbol names the domain; its constituent
                // documents/notes are the members, not the container itself.
                continue;
            }
            let mut explicit = false;
            let mut hscore = 0.0f32;
            for spec in &specs {
                if let Some(alias) = cand.alias_doc.as_deref() {
                    if spec.allow_pos_doc(alias) {
                        explicit = true;
                    }
                }
                let s = match &cand.value {
                    Value::Crystal(cr) => spec.symbol_score(cr, data, self.law),
                    Value::Rotor(_) => 0.0,
                };
                if s > hscore {
                    hscore = s;
                }
            }
            if explicit {
                hscore = hscore.max(0.85);
            }
            let hscore = if hscore.is_finite() {
                hscore.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let meta_echo = cand
                .alias_doc
                .as_deref()
                .map(&is_meta_echo)
                .unwrap_or(false);
            items.push(RawItem {
                hscore,
                explicit,
                meta_echo,
                label: cand.label.clone(),
                item: HorizonItem::Symbol(cand),
            });
        }

        for dk in &data.centroid_order {
            if alias_docs.contains(dk) {
                continue;
            }
            let mut explicit = false;
            let mut hscore = 0.0f32;
            let mut any_valid = false;
            for spec in &specs {
                if spec.doc_excluded(dk) || !spec.doc_year_ok(data, dk) {
                    continue;
                }
                any_valid = true;
                if spec.allow_pos_doc(dk) {
                    explicit = true;
                }
                let s = spec.every_doc_score(data, dk, self.law);
                if s > hscore {
                    hscore = s;
                }
            }
            if !any_valid {
                continue;
            }
            if dk.starts_with("note:") && !referenced_notes.contains(dk) && !explicit {
                continue;
            }
            if explicit {
                hscore = hscore.max(0.85);
            }
            let hscore = if hscore.is_finite() {
                hscore.clamp(0.0, 1.0)
            } else {
                0.0
            };
            items.push(RawItem {
                hscore,
                explicit,
                meta_echo: is_meta_echo(dk),
                label: dk.clone(),
                item: HorizonItem::Doc(dk.clone()),
            });
        }

        if items.is_empty() {
            return Err(GlasError::msg(format!(
                "every horizon '{}' has no qualifying members{}",
                system.horizon, lens_note
            )));
        }
        let tau_floor = horizon_tau(self.law);
        let tau_named = every_tau_named(self.law);
        let solve_full = self.solve_full;
        let select_members = |pool: Vec<RawItem>| -> Vec<RawItem> {
            if pool.is_empty() {
                return Vec::new();
            }
            let max_h = pool
                .iter()
                .map(|it| it.hscore)
                .fold(0.0f32, f32::max);
            let (threshold, cap) = if max_h >= tau_named {
                let mut non_explicit: Vec<f32> = pool
                    .iter()
                    .filter(|it| !it.explicit && it.hscore > tau_floor)
                    .map(|it| it.hscore)
                    .collect();
                non_explicit.sort_by(|a, b| {
                    b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal)
                });
                let anchor_h = if non_explicit.len() >= 10 {
                    non_explicit[9]
                } else {
                    max_h
                };
                (0.20_f32.max(0.55 * anchor_h), 300usize)
            } else if max_h >= tau_floor {
                (tau_floor.max(0.75 * max_h), 40usize)
            } else {
                (f32::INFINITY, 0usize)
            };
            let mut qualifying: Vec<RawItem> = pool
                .into_iter()
                .filter(|it| it.explicit || it.hscore >= threshold)
                .collect();
            qualifying.sort_by(|a, b| {
                b.hscore
                    .partial_cmp(&a.hscore)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.label.cmp(&b.label))
            });
            if solve_full || qualifying.len() <= cap {
                qualifying
            } else {
                let explicit_count = qualifying.iter().filter(|it| it.explicit).count();
                let mut room = cap.saturating_sub(explicit_count);
                let mut out = Vec::with_capacity(cap.max(explicit_count));
                for it in qualifying {
                    if it.explicit {
                        out.push(it);
                    } else if room > 0 {
                        room -= 1;
                        out.push(it);
                    }
                }
                out
            }
        };
        let has_meta_echo = items.iter().any(|it| it.meta_echo);
        let selected: Vec<RawItem> = if has_meta_echo {
            let non_meta: Vec<RawItem> =
                items.iter().filter(|it| !it.meta_echo).cloned().collect();
            let sel_non_meta = select_members(non_meta);
            if sel_non_meta.is_empty() {
                // Tiny fixture fallback: never let self/index exclusion empty H.
                select_members(items)
            } else {
                sel_non_meta
            }
        } else {
            select_members(items)
        };
        if selected.is_empty() {
            return Err(GlasError::msg(format!(
                "every horizon '{}' has no qualifying members{}",
                system.horizon, lens_note
            )));
        }

        let selected_docs: Vec<String> = selected
            .iter()
            .filter_map(|it| match &it.item {
                HorizonItem::Doc(dk) => Some(dk.clone()),
                _ => None,
            })
            .collect();
        let doc_map: HashMap<String, Crystal> = if selected_docs.is_empty() {
            HashMap::new()
        } else if self.law == LawMode::Glas {
            let prepared = prepare_doc_centroids(data);
            selected_docs
                .into_par_iter()
                .map(|dk| {
                    algebra::with_peek(false, || {
                        let crystal = lightweight_doc_crystal(data, &dk, &prepared);
                        (dk, crystal)
                    })
                })
                .collect()
        } else {
            let law = self.law;
            selected_docs
                .into_par_iter()
                .map(|dk| {
                    algebra::with_peek(false, || {
                        let crystal = algebra::doc_crystal(data, &dk, law);
                        (dk, crystal)
                    })
                })
                .collect()
        };
        let mut out = Vec::with_capacity(selected.len());
        for raw in selected {
            match raw.item {
                HorizonItem::Symbol(mut cand) => {
                    cand.horizon_score = Some(raw.hscore);
                    out.push(cand);
                }
                HorizonItem::Doc(dk) => {
                    if let Some(crystal) = doc_map.get(&dk) {
                        out.push(Candidate {
                            label: dk,
                            value: Value::Crystal(crystal.clone()),
                            alias_doc: None,
                            horizon_score: Some(raw.hscore),
                            web_url: None,
                        });
                    }
                }
            }
        }
        if out.is_empty() {
            return Err(GlasError::msg(format!(
                "every horizon '{}' has no qualifying members{}",
                system.horizon, lens_note
            )));
        }
        Ok(out)
    }

    fn run_every(&mut self, system: &EverySystem) -> Result<EveryReport> {
        let horizon_str = system.horizon.to_string();
        let all_exprs = system.all_exprs();
        let const_docs = self.collect_const_docs_for_exprs(&all_exprs, &system.var)?;
        let horizon_crystals = {
            let mut hctx = self.base_ctx();
            hctx.const_docs = Some(&const_docs);
            eval_horizon_crystals(&hctx, &system.horizon, "every", &horizon_str)?
        };
        let members = self.build_every_horizon_members(system, &horizon_crystals)?;
        if self.is_interrupted() {
            return Err(GlasError::msg("interrupted"));
        }
        let scanned = members.len();
        let data = self.data().clone();
        let flag = self.interrupt.clone();
        let start = Instant::now();
        let show_progress = io::stderr().is_terminal() || scanned > 50;
        let progress_visible = AtomicBool::new(false);
        let done = AtomicUsize::new(0);
        let report_progress = |done_now: usize| {
            if show_progress && start.elapsed() >= Duration::from_millis(250) {
                if !progress_visible.load(Ordering::Relaxed)
                    || done_now == 1
                    || done_now % 16 == 0
                    || done_now == scanned
                {
                    progress_visible.store(true, Ordering::Relaxed);
                    let mut err = io::stderr();
                    let _ = write!(
                        err,
                        "\r\x1b[2Kchecking [{}/{}]... · {}",
                        done_now,
                        scanned,
                        format_elapsed_short(start.elapsed())
                    );
                    let _ = err.flush();
                }
            }
        };
        let results: Vec<(usize, EveryItem, bool)> = {
            let horizon_cache = algebra::HorizonCache::new();
            let base = EvalCtx {
                data: &data,
                law: self.law,
                symbols: &self.symbols,
                poles: &self.poles,
                lenses: &self.lenses,
                literals: &self.literals,
                last: self.last.as_ref(),
                last_witnesses: &self.last_witnesses,
                move_history: &self.move_history,
                map_clusters: &self.map_clusters,
                const_docs: Some(&const_docs),
                horizon_cache: Some(&horizon_cache),
                locals: HashMap::new(),
                call_depth: 0,
            };
            members
                .par_iter()
                .enumerate()
                .filter_map(|(idx, cand)| {
                    if flag.load(Ordering::Relaxed) {
                        return None;
                    }
                    let mut ctx = base.clone();
                    ctx.locals.insert(system.var.clone(), cand.value.clone());
                    ctx.call_depth += 1;
                    let (holds, satisfaction, severity, failed) = algebra::with_peek(false, || {
                        evaluate_every_member(&ctx, &system.constraints)
                    });
                    let h = cand.horizon_score.unwrap_or(0.0).clamp(0.0, 1.0);
                    let (score, condition_score) = if holds {
                        let s = (0.50 * h + 0.50 * satisfaction).clamp(0.0, 1.0);
                        (s, satisfaction)
                    } else {
                        let s = (h.sqrt() * (0.35 + 0.65 * severity)).clamp(0.0, 1.0);
                        (s, severity)
                    };
                    let item = EveryItem {
                        label: cand.label.clone(),
                        score,
                        h_score: h,
                        condition_score,
                        failed,
                        alias_doc: cand.alias_doc.clone(),
                        value: cand.value.clone(),
                    };
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    report_progress(d);
                    Some((idx, item, holds))
                })
                .collect()
        };
        if progress_visible.swap(false, Ordering::Relaxed) {
            let mut err = io::stderr();
            let _ = write!(err, "\r\x1b[2K");
            let _ = err.flush();
        }
        if flag.load(Ordering::Relaxed) {
            return Err(GlasError::msg("interrupted"));
        }
        let mut counter: Vec<(usize, EveryItem)> = Vec::new();
        let mut holding: Vec<(usize, EveryItem)> = Vec::new();
        for (idx, item, holds) in results {
            if holds {
                holding.push((idx, item));
            } else {
                counter.push((idx, item));
            }
        }
        let sort_items = |a: &(usize, EveryItem), b: &(usize, EveryItem)| {
            b.1.score
                .partial_cmp(&a.1.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.label.cmp(&b.1.label))
                .then_with(|| a.0.cmp(&b.0))
        };
        counter.sort_by(sort_items);
        holding.sort_by(sort_items);
        let counterexamples: Vec<EveryItem> = counter.into_iter().map(|(_, i)| i).collect();
        let holding: Vec<EveryItem> = holding.into_iter().map(|(_, i)| i).collect();
        let held = holding.len();
        let total = scanned;
        if held == 0 && counterexamples.is_empty() {
            return Err(GlasError::msg(format!(
                "every x: {} found no qualifying members",
                horizon_str
            )));
        }
        let winner_is_counterexample = !counterexamples.is_empty();
        let winner_entry = if winner_is_counterexample {
            &counterexamples[0]
        } else {
            &holding[0]
        };
        let winner = winner_entry.value.clone();
        let winner_label = winner_entry.label.clone();
        let witnesses: Vec<ScoredBead> = if winner_is_counterexample {
            counterexamples
                .iter()
                .take(4)
                .filter_map(|it| every_lead_bead(&data, it))
                .collect()
        } else {
            holding
                .iter()
                .take(4)
                .filter_map(|it| every_lead_bead(&data, it))
                .collect()
        };
        Ok(EveryReport {
            var: system.var.clone(),
            horizon: horizon_str,
            held,
            total,
            counterexamples,
            holding,
            winner,
            winner_label,
            winner_is_counterexample,
            witnesses,
            scanned,
            lens_coverage: if horizon_crystals.len() == 1 {
                lens_override_coverage(&horizon_crystals[0])
            } else {
                None
            },
        })
    }

    fn run_solve_system_with_extra(
        &mut self,
        system: &SolveSystem,
        extra: &[WebCandidate],
    ) -> Result<SolveReport> {
        let equation = system.summary();
        let all_exprs = system.all_exprs();
        let const_docs = self.collect_const_docs_for_exprs(&all_exprs, &system.var)?;
        let horizon_crystals = if let Some(h_expr) = &system.horizon {
            let mut hctx = self.base_ctx();
            hctx.const_docs = Some(&const_docs);
            let label = system.horizon.as_ref().map(|e| e.to_string()).unwrap_or_default();
            Some(eval_horizon_crystals(&hctx, h_expr, "solve", &label)?)
        } else {
            None
        };

        let lens_coverage = horizon_crystals
            .as_ref()
            .and_then(|hs| if hs.len() == 1 { lens_override_coverage(&hs[0]) } else { None });
        let horizon_specs = horizon_crystals
            .as_ref()
            .map(|hs| hs.iter().map(|h| HorizonSpec::new(h, &self.data(), self.law)).collect::<Vec<_>>());
        let (candidates, scanned) =
            self.build_system_candidates(system, horizon_specs.as_deref(), extra)?;
        if candidates.is_empty() {
            if let Some((scored, total)) = lens_coverage {
                return Err(GlasError::msg(format!(
                    "solve horizon lens has {}/{} scored members: {}",
                    scored, total, equation
                )));
            }
            return Err(GlasError::msg(format!(
                "solve found no candidates for system: {}",
                equation
            )));
        }
        if self.is_interrupted() {
            return Err(GlasError::msg("interrupted"));
        }

        let data = self.data().clone();
        let flag = self.interrupt.clone();
        let start = Instant::now();
        let show_progress = io::stderr().is_terminal() || scanned > 50;
        let progress_visible = AtomicBool::new(false);
        let done = AtomicUsize::new(0);
        let report_progress = |done_now: usize| {
            if show_progress && start.elapsed() >= Duration::from_millis(250) {
                if !progress_visible.load(Ordering::Relaxed)
                    || done_now % 16 == 0
                    || done_now == scanned
                {
                    progress_visible.store(true, Ordering::Relaxed);
                    let mut err = io::stderr();
                    let _ = write!(
                        err,
                        "\r\x1b[2Ksolving [{}/{}]... · {}",
                        done_now,
                        scanned,
                        format_elapsed_short(start.elapsed())
                    );
                    let _ = err.flush();
                }
            }
        };

        let solutions: Vec<SolveSolution> = {
            let horizon_cache = algebra::HorizonCache::new();
            let base = EvalCtx {
                data: &data,
                law: self.law,
                symbols: &self.symbols,
                poles: &self.poles,
                lenses: &self.lenses,
                literals: &self.literals,
                last: self.last.as_ref(),
                last_witnesses: &self.last_witnesses,
                move_history: &self.move_history,
                map_clusters: &self.map_clusters,
                const_docs: Some(&const_docs),
                horizon_cache: Some(&horizon_cache),
                locals: HashMap::new(),
                call_depth: 0,
            };
            let results: Vec<(usize, SolveSolution)> = candidates
                .par_iter()
                .enumerate()
                .filter_map(|(idx, cand)| {
                    if flag.load(Ordering::Relaxed) {
                        return None;
                    }
                    let outcome: Option<f32> = algebra::with_peek(false, || {
                        let mut ctx = base.clone();
                        ctx.locals.insert(system.var.clone(), cand.value.clone());
                        ctx.call_depth += 1;
                        let mut pos: Vec<f32> = Vec::new();
                        let mut neg: Vec<f32> = Vec::new();
                        for constraint in &system.constraints {
                            if flag.load(Ordering::Relaxed) {
                                return None;
                            }
                            let s = evaluate_system_constraint(&ctx, constraint)?;
                            match s {
                                ConstraintScore::Positive(p) => pos.push(p),
                                ConstraintScore::Margin(m) => neg.push(m),
                            }
                        }
                        Some(combine_system_scores(
                            &pos,
                            &neg,
                            cand.horizon_score,
                        ))
                    });
                    let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                    report_progress(d);
                    let score = outcome?;
                    Some((
                        idx,
                        SolveSolution {
                            label: cand.label.clone(),
                            score,
                            value: cand.value.clone(),
                            alias_doc: cand.alias_doc.clone(),
                            web_url: cand.web_url.clone(),
                        },
                    ))
                })
                .collect();
            if progress_visible.swap(false, Ordering::Relaxed) {
                let mut err = io::stderr();
                let _ = write!(err, "\r\x1b[2K");
                let _ = err.flush();
            }
            if flag.load(Ordering::Relaxed) {
                return Err(GlasError::msg("interrupted"));
            }
            let mut results = results;
            results.sort_by(|a, b| {
                b.1.score
                    .partial_cmp(&a.1.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            results
                .into_iter()
                .take(12)
                .map(|(_, s)| s)
                .collect()
        };
        if solutions.is_empty() {
            return Err(GlasError::msg(format!(
                "solve found no solution: {}",
                equation
            )));
        }
        let winner = solutions[0].value.clone();
        Ok(SolveReport {
            kind: "system".to_string(),
            equation,
            var: system.var.clone(),
            solutions,
            winner,
            scanned,
            lens_coverage,
        })
    }

    fn run_solve(&mut self, kind: &SolveKind) -> Result<SolveReport> {
        self.run_solve_with_extra(kind, &[])
    }

    fn run_solve_with_extra(
        &mut self,
        kind: &SolveKind,
        extra: &[WebCandidate],
    ) -> Result<SolveReport> {
        if let SolveKind::System(system) = kind {
            return self.run_solve_system_with_extra(system, extra);
        }
        let equation = match kind {
            SolveKind::Equation { lhs, rhs } => format!("{} = {}", lhs, rhs),
            SolveKind::Existence { lhs } => format!("{} != ∅", lhs),
            SolveKind::OpSearch { a, b, c } => format!("{} ?op {} = {}", a, b, c),
            SolveKind::System(system) => system.summary(),
        };
        let kind_name = match kind {
            SolveKind::Equation { .. } => "equation",
            SolveKind::Existence { .. } => "existence",
            SolveKind::OpSearch { .. } => "op-search",
            SolveKind::System(_) => "system",
        };

        if let SolveKind::OpSearch { a, b, c } = kind {
            let base = self.base_ctx();
            let c_val = eval_expr(&base, c)?;
            let c_crystal = c_val
                .into_crystal()
                .map_err(|_| GlasError::msg("solve ?op: right-hand side must be a crystal"))?;
            let mut sols: Vec<SolveSolution> = Vec::new();
            let ops = [
                ("+", BinOp::Add),
                ("-", BinOp::Sub),
                ("&", BinOp::And),
                (">>", BinOp::Shuffle),
                (":", BinOp::Rotor),
            ];
            for (label, op) in ops {
                let expr = Expr::Binary {
                    op,
                    lhs: Box::new(a.clone()),
                    rhs: Box::new(b.clone()),
                };
                if let Ok(val) = eval_expr(&base, &expr) {
                    let score = match &val {
                        Value::Crystal(cr) => {
                            algebra::crystal_similarity(base.data, cr, &c_crystal)
                        }
                        Value::Rotor(r) => {
                            algebra::crystal_similarity(base.data, &r.to, &c_crystal)
                        }
                    };
                    sols.push(SolveSolution {
                        label: label.to_string(),
                        score,
                        value: val,
                        alias_doc: None,
                        web_url: None,
                    });
                }
            }
            if sols.is_empty() {
                return Err(GlasError::msg("solve ?op found no valid operator evaluations"));
            }
            sols.sort_by(|x, y| {
                y.score
                    .partial_cmp(&x.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let winner = sols[0].value.clone();
            return Ok(SolveReport {
                kind: kind_name.to_string(),
                equation,
                var: "x".to_string(),
                solutions: sols,
                winner,
                scanned: 5,
                lens_coverage: None,
            });
        }

        let (candidates, scanned) = self.build_candidates(kind, extra)?;
        if candidates.is_empty() {
            return Err(GlasError::msg("solve: no candidate crystals in cartridge"));
        }
        if self.is_interrupted() {
            return Err(GlasError::msg("interrupted"));
        }

        // Materialize every constant document expression once, not once per
        // candidate inside the parallel solver.
        let mut const_docs: HashMap<String, Crystal> = HashMap::new();
        {
            let mut doc_titles = BTreeSet::new();
            let mut idents = BTreeSet::new();
            let mut visited = BTreeSet::new();
            match kind {
                SolveKind::Equation { lhs, rhs } => {
                    collect_const_docs_walk(
                        &self.symbols,
                        lhs,
                        &mut doc_titles,
                        &mut idents,
                        &mut visited,
                    );
                    collect_const_docs_walk(
                        &self.symbols,
                        rhs,
                        &mut doc_titles,
                        &mut idents,
                        &mut visited,
                    );
                }
                SolveKind::Existence { lhs } => {
                    collect_const_docs_walk(
                        &self.symbols,
                        lhs,
                        &mut doc_titles,
                        &mut idents,
                        &mut visited,
                    );
                }
                SolveKind::OpSearch { .. } | SolveKind::System(_) => {}
            }
            for title in doc_titles {
                if let Some(dk) = self.data().resolve_doc_title(&title) {
                    if !const_docs.contains_key(&dk) {
                        let crystal =
                            algebra::doc_crystal(self.data(), &dk, self.law);
                        const_docs.insert(dk, crystal);
                    }
                }
            }
            for name in idents {
                if name == "x"
                    || self.symbols.contains_key(&name)
                    || self.lenses.contains_key(&name)
                {
                    continue;
                }
                if let Some(dk) = self.data().resolve_title(&name) {
                    if !const_docs.contains_key(&dk) {
                        let crystal =
                            algebra::doc_crystal(self.data(), &dk, self.law);
                        const_docs.insert(dk, crystal);
                    }
                }
            }
        }

        let data = self.data().clone();
        let flag = self.interrupt.clone();
        let start = Instant::now();
        let show_progress = io::stderr().is_terminal() || scanned > 50;
        let progress_visible = AtomicBool::new(false);
        let done = AtomicUsize::new(0);
        let report_progress = |done_now: usize| {
            if show_progress && start.elapsed() >= Duration::from_millis(250) {
                if !progress_visible.load(Ordering::Relaxed)
                    || done_now % 16 == 0
                    || done_now == scanned
                {
                    progress_visible.store(true, Ordering::Relaxed);
                    let mut err = io::stderr();
                    let _ = write!(
                        err,
                        "\r\x1b[2Ksolving [{}/{}]... · {}",
                        done_now,
                        scanned,
                        format_elapsed_short(start.elapsed())
                    );
                    let _ = err.flush();
                }
            }
        };
        let solutions: Vec<SolveSolution> = {
            let horizon_cache = algebra::HorizonCache::new();
            let base = EvalCtx {
                data: &data,
                law: self.law,
                symbols: &self.symbols,
                poles: &self.poles,
                lenses: &self.lenses,
                literals: &self.literals,
                last: self.last.as_ref(),
                last_witnesses: &self.last_witnesses,
                move_history: &self.move_history,
                map_clusters: &self.map_clusters,
                const_docs: Some(&const_docs),
                horizon_cache: Some(&horizon_cache),
                locals: HashMap::new(),
                call_depth: 0,
            };
            let results: Vec<(usize, SolveSolution)> = match kind {
                SolveKind::Equation { lhs, rhs } => candidates
                    .par_iter()
                    .enumerate()
                    .filter_map(|(idx, cand)| {
                        if flag.load(Ordering::Relaxed) {
                            return None;
                        }
                        let mut ctx = base.clone();
                        ctx.locals.insert("x".to_string(), cand.value.clone());
                        ctx.call_depth += 1;
                        let lhs_val = algebra::with_peek(false, || eval_expr(&ctx, lhs)).ok()?;
                        let lhs_c = match lhs_val {
                            Value::Crystal(c) => c,
                            _ => return None,
                        };
                        if lhs_c.is_empty() {
                            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                            report_progress(d);
                            return None;
                        }
                        let rhs_val = algebra::with_peek(false, || eval_expr(&ctx, rhs)).ok()?;
                        let rhs_c = match rhs_val {
                            Value::Crystal(c) => c,
                            _ => return None,
                        };
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        report_progress(d);
                        if rhs_c.is_empty() || flag.load(Ordering::Relaxed) {
                            return None;
                        }
                        let score = algebra::crystal_similarity(base.data, &lhs_c, &rhs_c);
                        Some((
                            idx,
                            SolveSolution {
                                label: cand.label.clone(),
                                score,
                                value: cand.value.clone(),
                                alias_doc: cand.alias_doc.clone(),
                                web_url: cand.web_url.clone(),
                            },
                        ))
                    })
                    .collect(),
                SolveKind::Existence { lhs } => candidates
                    .par_iter()
                    .enumerate()
                    .filter_map(|(idx, cand)| {
                        if flag.load(Ordering::Relaxed) {
                            return None;
                        }
                        let mut ctx = base.clone();
                        ctx.locals.insert("x".to_string(), cand.value.clone());
                        ctx.call_depth += 1;
                        let lhs_val = algebra::with_peek(false, || eval_expr(&ctx, lhs)).ok()?;
                        let lhs_c = match lhs_val {
                            Value::Crystal(c) => c,
                            _ => return None,
                        };
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        report_progress(d);
                        if lhs_c.is_empty() || flag.load(Ordering::Relaxed) {
                            return None;
                        }
                        let mut score = lhs_c.fit() * lhs_c.coherence();
                        if matches!(lhs, Expr::Ident(s) if s == "x") {
                            score *= 0.01;
                        }
                        Some((
                            idx,
                            SolveSolution {
                                label: cand.label.clone(),
                                score,
                                value: cand.value.clone(),
                                alias_doc: cand.alias_doc.clone(),
                                web_url: cand.web_url.clone(),
                            },
                        ))
                    })
                    .collect(),
                SolveKind::OpSearch { .. } | SolveKind::System(_) => unreachable!(),
            };
            if progress_visible.swap(false, Ordering::Relaxed) {
                let mut err = io::stderr();
                let _ = write!(err, "\r\x1b[2K");
                let _ = err.flush();
            }
            if flag.load(Ordering::Relaxed) {
                return Err(GlasError::msg("interrupted"));
            }
            let mut results = results;
            results.sort_by(|a, b| {
                b.1.score
                    .partial_cmp(&a.1.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            results
                .into_iter()
                .take(12)
                .map(|(_, s)| s)
                .collect()
        };

        if solutions.is_empty() {
            return Err(GlasError::msg(format!(
                "solve found no solution: {}",
                equation
            )));
        }
        let winner = solutions[0].value.clone();
        Ok(SolveReport {
            kind: kind_name.to_string(),
            equation,
            var: "x".to_string(),
            solutions,
            winner,
            scanned,
            lens_coverage: None,
        })
    }
}

// ----------------------------------------------------------------------
// Evaluator
// ----------------------------------------------------------------------

fn expect_crystal(v: Value, what: &str) -> Result<Crystal> {
    v.into_crystal()
        .map_err(|e| GlasError::msg(format!("{}: {}", what, e)))
}

fn eval_expr(ctx: &EvalCtx<'_>, expr: &Expr) -> Result<Value> {
    match expr {
        Expr::Ident(name) => eval_ident(ctx, name),
        Expr::Doc(s) => {
            if let Some(dk) = ctx.data.resolve_doc_title(s) {
                if let Some(c) = ctx.const_docs.and_then(|m| m.get(&dk)) {
                    return Ok(Value::Crystal(c.clone()));
                }
                Ok(Value::Crystal(algebra::doc_crystal(ctx.data, &dk, ctx.law)))
            } else {
                Err(GlasError::msg(format!(
                    "no bead/document matches title '{}'",
                    s
                )))
            }
        }
        Expr::Str(s) => {
            let lit = ctx.literals.get(s).ok_or_else(|| {
                GlasError::msg(format!(
                    "text literal \"{}\" was not materialized before evaluation (internal pre-materialization error)",
                    ingest::note_title(s)
                ))
            })?;
            let mut core = CrystalCore::default();
            core.pos.push(WeightedVec {
                vec: algebra::normalize(&lit.vector),
                weight: 1.0,
                doc_key: None,
            });
            // Avoid echoing an already-cultivated note of the exact same text.
            core.excluded_docs.insert(ingest::note_doc_key(s));
            Ok(Value::Crystal(algebra::materialize_core(
                ctx.data, &core, ctx.law,
            )))
        }
        Expr::Number(n) => Err(GlasError::msg(format!(
            "{} is a number, not a first-class value (use it with @ for time)",
            n
        ))),
        Expr::Underscore => ctx
            .last
            .cloned()
            .ok_or_else(|| GlasError::msg("`_` has no previous position yet")),
        Expr::WitnessRef(n) => {
            if *n == 0 || *n > ctx.last_witnesses.len() {
                return Err(GlasError::msg(format!(
                    "witness #{} is not available",
                    n
                )));
            }
            let id = ctx.last_witnesses[*n - 1].bead_id;
            Ok(Value::Crystal(algebra::bead_crystal(ctx.data, id, ctx.law)))
        }
        Expr::BeadRef(id) => {
            if *id >= ctx.data.len() {
                return Err(GlasError::msg(format!(
                    "bead ${} does not exist (cartridge has {})",
                    id,
                    ctx.data.len()
                )));
            }
            Ok(Value::Crystal(algebra::bead_crystal(ctx.data, *id, ctx.law)))
        }
        Expr::MoveRef(n) => ctx
            .move_history
            .get(n)
            .map(|(v, _)| v.clone())
            .ok_or_else(|| GlasError::msg(format!(
                "move %{} is not on the active branch",
                n
            ))),
        Expr::MoveWitnessRef(n, k) => {
            let (_, wits) = ctx.move_history.get(n).ok_or_else(|| {
                GlasError::msg(format!("move %{} is not on the active branch", n))
            })?;
            if *k == 0 || *k > wits.len() {
                return Err(GlasError::msg(format!(
                    "witness %{}#{} is not available (move %{} has {})",
                    n,
                    k,
                    n,
                    wits.len()
                )));
            }
            let id = wits[*k - 1].bead_id;
            Ok(Value::Crystal(algebra::bead_crystal(ctx.data, id, ctx.law)))
        }
        Expr::ClusterRef(n) => {
            let count = ctx.map_clusters.len();
            if *n == 0 || *n > count {
                let hint = if count == 0 {
                    " (run :map first)"
                } else {
                    ""
                };
                return Err(GlasError::msg(format!(
                    "cluster ^{} out of range (1..={}){}",
                    n, count, hint
                )));
            }
            Ok(Value::Crystal(ctx.map_clusters[*n - 1].clone()))
        }
        Expr::EmptySet => Ok(Value::Crystal(algebra::empty_crystal(ctx.data, ctx.law))),
        Expr::QuestionMark => Err(GlasError::msg(
            "unexpected '?' (use ?A for a probe or A >> ? for distant search)",
        )),
        Expr::Call { name, args } => eval_call(ctx, name, args),
        Expr::Probe(inner) => {
            let c = if let Expr::Ident(name) = inner.as_ref() {
                if let Some(sym) = ctx.symbols.get(name) {
                    if let Some(core) = build_symbol_core(ctx.data, ctx.poles, sym) {
                        lens_stub_crystal(core)
                    } else {
                        expect_crystal(eval_expr(ctx, inner)?, "probe")?
                    }
                } else {
                    expect_crystal(eval_expr(ctx, inner)?, "probe")?
                }
            } else {
                expect_crystal(eval_expr(ctx, inner)?, "probe")?
            };
            let report = frontier::sharp_frontier(ctx.data, &c, 4);
            if report.multi_pole {
                if let Some(frontier_crystal) =
                    frontier::frontier_to_crystal(ctx.data, &report, &c)
                {
                    return Ok(Value::Crystal(frontier_crystal));
                }
            }
            Ok(Value::Crystal(algebra::probe(ctx.data, &c, ctx.law)))
        }
        Expr::TimeFilter { target, lo, hi } => {
            let v = eval_expr(ctx, target)?;
            let c = expect_crystal(v, "time filter")?;
            Ok(Value::Crystal(algebra::time_filter(
                ctx.data, &c, *lo, *hi, ctx.law,
            )))
        }
        Expr::Scale { factor, expr } => {
            let f = crate::ast::validate_scale_factor(*factor as f64)?;
            let v = eval_expr(ctx, expr)?;
            let mut c = expect_crystal(v, "scale")?;
            let scale = crate::ast::checked_scale_product(c.core.outer_scale, f)?;
            c.core.outer_scale = scale;
            Ok(Value::Crystal(c))
        }
        Expr::List(_) => Err(GlasError::msg(
            "list literal [ ... ] is only valid as RHS of in/!in, a horizon (solve/every), or :links/:crawl seeds",
        )),
        Expr::Binary { op, lhs, rhs } => eval_binary(ctx, *op, lhs, rhs),
    }
}

fn eval_ident(ctx: &EvalCtx<'_>, name: &str) -> Result<Value> {
    if let Some(v) = ctx.locals.get(name) {
        return Ok(v.clone());
    }
    if let Some(sym) = ctx.symbols.get(name) {
        return eval_symbol(ctx, sym);
    }
    if let Some(lens) = ctx.lenses.get(name) {
        return Ok(Value::Crystal(lens_crystal(ctx.data, lens, ctx.law)));
    }
    if let Some(dk) = ctx.data.resolve_title(name) {
        if let Some(c) = ctx.const_docs.and_then(|m| m.get(&dk)) {
            return Ok(Value::Crystal(c.clone()));
        }
        return Ok(Value::Crystal(algebra::doc_crystal(
            ctx.data, &dk, ctx.law,
        )));
    }
    Err(GlasError::msg(format!(
        "unknown symbol or title '{}'",
        name
    )))
}

/// Build the offline Crystal view of a Jev-calibrated lens.
/// Cached probabilities are the bead resonance weights (override scores).
/// `f32::NAN` marks unscored beads; explicit `0.0` is a real evaluated score.
pub fn lens_crystal(data: &CartridgeData, lens: &LensDef, mode: LawMode) -> Crystal {
    let n = data.len();
    let mut scores = vec![f32::NAN; n];
    for (i, p) in lens.scores.iter().enumerate().take(n) {
        if !p.is_nan() {
            scores[i] = p.clamp(0.0, 1.0);
        }
    }

    let mut high: Vec<(f32, usize)> = scores
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_finite() && **s >= 0.50)
        .map(|(i, s)| (*s, i))
        .collect();
    let mut picks = if high.is_empty() {
        scores
            .iter()
            .enumerate()
            .filter(|(_, s)| s.is_finite() && **s >= algebra::TAU_FLOOR)
            .map(|(i, s)| (*s, i))
            .collect()
    } else {
        high.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
        high
    };
    if picks.is_empty() {
        picks = Vec::new();
    } else {
        picks.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });
    }
    let mut core = CrystalCore::default();
    let mut pos_docs: BTreeSet<String> = BTreeSet::new();
    for (_s, id) in picks {
        let dk = data.beads[id].doc_key.clone();
        if pos_docs.insert(dk.clone()) {
            core.pos.push(WeightedVec {
                vec: data.raw_vector(id).into_owned(),
                weight: 1.0,
                doc_key: Some(dk),
            });
            if pos_docs.len() >= 6 {
                break;
            }
        }
    }

    // Strong Jev misses become negative evidence for derived geometric moves.
    let mut misses: Vec<(f32, usize)> = scores
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_finite() && **s <= 0.20)
        .map(|(i, s)| (*s, i))
        .collect();
    misses.sort_by(|a, b| {
        a.0.partial_cmp(&b.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut neg_docs: BTreeSet<String> = BTreeSet::new();
    for (_s, id) in misses {
        let dk = data.beads[id].doc_key.clone();
        if pos_docs.contains(&dk) || !neg_docs.insert(dk.clone()) {
            continue;
        }
        core.neg.push(WeightedVec {
            vec: data.raw_vector(id).into_owned(),
            weight: 1.0,
            doc_key: Some(dk),
        });
        if neg_docs.len() >= 6 {
            break;
        }
    }

    let mut crystal = algebra::materialize(data, &core, mode, Some(&scores), false);
    crystal.from_lens = true;
    crystal
}

fn lens_stub_crystal(core: CrystalCore) -> Crystal {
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

fn add_neg_poles_to_core_leaves(core: &mut CrystalCore, negs: &[WeightedVec]) {
    if core.sum_operands.is_empty() {
        core.neg.extend(negs.iter().cloned());
    } else {
        for op in &mut core.sum_operands {
            add_neg_poles_to_core_leaves(op, negs);
        }
        core.neg.extend(negs.iter().cloned());
    }
}

fn build_symbol_core(
    data: &CartridgeData,
    poles: &HashMap<String, Vec<PoleRow>>,
    sym: &SymbolDef,
) -> Option<CrystalCore> {
    match &sym.kind {
        SymbolKind::PolesOnly | SymbolKind::Snapshot(_) => {
            let mut pos_poles = Vec::new();
            let mut neg_poles = Vec::new();
            if let Some(ps) = poles.get(&sym.name) {
                for p in ps {
                    if p.bead_id < data.len() {
                        let b = data.bead(p.bead_id);
                        let w = WeightedVec {
                            vec: data.raw_vector(p.bead_id).into_owned(),
                            weight: p.weight,
                            doc_key: Some(b.doc_key.clone()),
                        };
                        if p.polarity > 0 {
                            pos_poles.push(w);
                        } else {
                            neg_poles.push(w);
                        }
                    }
                }
            }
            match &sym.kind {
                SymbolKind::Snapshot(c) if !c.sum_operands.is_empty() => {
                    if pos_poles.is_empty() && neg_poles.is_empty() {
                        return Some(c.clone());
                    }
                    // Preserve the original balanced-addition tree for
                    // unmodified snapshots, and fold accumulated poles on top.
                    let mut base_snapshot = c.clone();
                    if !neg_poles.is_empty() {
                        add_neg_poles_to_core_leaves(&mut base_snapshot, &neg_poles);
                    }
                    let mut core = base_snapshot.clone();
                    if pos_poles.is_empty() {
                        return Some(core);
                    }
                    let mut pole_core = CrystalCore::default();
                    pole_core.pos = pos_poles.clone();
                    pole_core.neg = neg_poles.clone();
                    core.pos.extend(pos_poles);
                    core.sum_operands = vec![base_snapshot, pole_core];
                    Some(core)
                }
                SymbolKind::Snapshot(c) => {
                    let mut core = c.clone();
                    core.pos.extend(pos_poles);
                    core.neg.extend(neg_poles);
                    Some(core)
                }
                SymbolKind::PolesOnly => {
                    let mut core = CrystalCore::default();
                    core.pos = pos_poles;
                    core.neg = neg_poles;
                    Some(core)
                }
                SymbolKind::Function { .. } => None,
            }
        }
        SymbolKind::Function { .. } => None,
    }
}

fn eval_symbol(ctx: &EvalCtx<'_>, sym: &SymbolDef) -> Result<Value> {
    match &sym.kind {
        SymbolKind::PolesOnly | SymbolKind::Snapshot(_) => {
            let core = build_symbol_core(ctx.data, ctx.poles, sym)
                .unwrap_or_default();
            Ok(Value::Crystal(algebra::materialize_core(
                ctx.data, &core, ctx.law,
            )))
        }
        SymbolKind::Function {
            params,
            body,
            live,
        } => {
            if params.is_empty() && *live {
                if ctx.call_depth >= 32 {
                    return Err(GlasError::msg(format!(
                        "recursion limit reached evaluating {}",
                        sym.name
                    )));
                }
                let mut next = ctx.clone();
                next.call_depth += 1;
                eval_expr(&next, body)
            } else {
                Err(GlasError::msg(format!(
                    "function {} expects {} argument(s); call it as {}(...)",
                    sym.name,
                    params.len(),
                    sym.name
                )))
            }
        }
    }
}

fn eval_call(ctx: &EvalCtx<'_>, name: &str, args: &[Expr]) -> Result<Value> {
    if name == "bridge" {
        if args.len() != 2 {
            return Err(GlasError::msg(format!(
                "bridge(A, B) expects 2 arguments, got {}",
                args.len()
            )));
        }
        let ca = expect_crystal(eval_expr(ctx, &args[0])?, "bridge first argument")?;
        let cb = expect_crystal(eval_expr(ctx, &args[1])?, "bridge second argument")?;
        let res = algebra::bridge(ctx.data, &ca, &cb, ctx.law);
        return Ok(Value::Crystal(res));
    }
    let sym = ctx
        .symbols
        .get(name)
        .ok_or_else(|| GlasError::msg(format!("unknown function '{}'", name)))?;
    match &sym.kind {
        SymbolKind::Function { params, body, .. } => {
            if params.len() != args.len() {
                return Err(GlasError::msg(format!(
                    "{} expects {} argument(s), got {}",
                    name,
                    params.len(),
                    args.len()
                )));
            }
            if ctx.call_depth >= 32 {
                return Err(GlasError::msg(format!(
                    "recursion limit reached calling {}",
                    name
                )));
            }
            let mut next = ctx.clone();
            next.call_depth += 1;
            for (p, a) in params.iter().zip(args.iter()) {
                let v = eval_expr(ctx, a)?;
                next.locals.insert(p.clone(), v);
            }
            eval_expr(&next, body)
        }
        _ => Err(GlasError::msg(format!(
            "'{}' is a symbol, not a function",
            name
        ))),
    }
}

fn eval_binary(ctx: &EvalCtx<'_>, op: BinOp, lhs: &Expr, rhs: &Expr) -> Result<Value> {
    match op {
        BinOp::Desugar => {
            let l = eval_expr(ctx, lhs)?;
            let rc = expect_crystal(eval_expr(ctx, rhs)?, ":: right side")?;
            match l {
                Value::Rotor(rotor) => algebra::shuffle_value_with_cache(
                    ctx.data,
                    &Value::Crystal(rc),
                    &Value::Rotor(rotor),
                    ctx.law,
                    ctx.horizon_cache,
                ),
                _ => Err(GlasError::msg(
                    "`::` expects a rotor (A : B) on the left and a crystal C on the right",
                )),
            }
        }
        BinOp::Rotor => {
            let a = expect_crystal(eval_expr(ctx, lhs)?, "rotor source")?;
            if matches!(rhs, Expr::QuestionMark) {
                return Err(GlasError::msg(
                    "rotor target '?' is only valid in A : B :: C : ? form",
                ));
            }
            let b = expect_crystal(eval_expr(ctx, rhs)?, "rotor target")?;
            let a_hat = a
                .pos_centroid()
                .or_else(|| a.centroid())
                .unwrap_or_default();
            let b_hat = b
                .pos_centroid()
                .or_else(|| b.centroid())
                .unwrap_or_default();
            let mut delta = vec![0.0f32; b_hat.len()];
            if !a_hat.is_empty() && a_hat.len() == b_hat.len() {
                let proj = algebra::dot(&b_hat, &a_hat);
                for i in 0..delta.len() {
                    delta[i] = b_hat[i] - proj * a_hat[i];
                }
                delta = algebra::normalize(&delta);
            }
            Ok(Value::Rotor(Rotor {
                from: a,
                to: b,
                delta,
            }))
        }
        BinOp::Shuffle => {
            if let Expr::Ident(s) = rhs {
                if s == "links" || s == "~links" {
                    let a = expect_crystal(eval_expr(ctx, lhs)?, "links source")?;
                    let res = algebra::shuffle_links(ctx.data, &a, s == "~links", ctx.law);
                    return Ok(Value::Crystal(res));
                }
            }
            if matches!(rhs, Expr::QuestionMark) {
                let a = expect_crystal(eval_expr(ctx, lhs)?, "distant source")?;
                return Ok(Value::Crystal(algebra::shuffle_unknown(
                    ctx.data, &a, ctx.law,
                )));
            }
            let l = eval_expr(ctx, lhs)?;
            let r = eval_expr(ctx, rhs)?;
            algebra::shuffle_value_with_cache(ctx.data, &l, &r, ctx.law, ctx.horizon_cache)
        }
        BinOp::Add | BinOp::Sub | BinOp::And => {
            let l = expect_crystal(eval_expr(ctx, lhs)?, op.symbol())?;
            let r = expect_crystal(eval_expr(ctx, rhs)?, op.symbol())?;
            let res = match op {
                BinOp::Add => algebra::add(ctx.data, &l, &r, ctx.law),
                BinOp::Sub => algebra::subtract(ctx.data, &l, &r, ctx.law),
                BinOp::And => algebra::harmonic(ctx.data, &l, &r, ctx.law),
                _ => unreachable!(),
            };
            Ok(Value::Crystal(res))
        }
    }
}

/// Convenience for rendering outcomes without importing algebra internals everywhere.
pub fn outcome_label(outcome: &Outcome) -> &'static str {
    match outcome {
        Outcome::Named { .. } => "●",
        Outcome::Unnamed { .. } => "◇",
        Outcome::Empty { .. } => "∅",
    }
}
