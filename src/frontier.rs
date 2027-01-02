use std::collections::{HashMap, HashSet};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::algebra::{
    self, center_and_normalize, dot, Crystal, CrystalCore, Outcome, ScoredBead, WeightedVec,
};
use crate::cartridge::CartridgeData;

/// Documents with a top-pole score at or above this are familiar clones and
/// never belong to the sharp frontier.
pub const T_FAMILIAR: f32 = 0.45;
/// Lower bound of the accessible sharp-frontier band.
pub const T_EDGE_MIN: f32 = 0.24;
/// Documents below this are "wall" (distant) documents.
pub const T_WALL: f32 = 0.14;
/// Required score for the second independent constituent pole.
pub const T_SECOND_POLE: f32 = 0.20;
/// Required score for a third mutually independent pole.
pub const T_THIRD_POLE: f32 = 0.18;
/// Constituent poles closer than this are not considered genuinely distant.
pub const T_POLE_DISTANCE: f32 = 0.22;

fn pole_label(data: &CartridgeData, doc_key: &str) -> String {
    if let Some(doc) = data.centroids.get(doc_key) {
        if let Some(id) = doc.bead_ids.first() {
            let title = &data.beads[*id].title;
            if !title.trim().is_empty() {
                return title.clone();
            }
        }
    }
    doc_key.to_string()
}

#[derive(Clone, Debug)]
pub struct PoleGroup {
    pub label: String,
    pub doc_key: Option<String>,
    /// Corpus-centered, normalized pole centroid.
    pub vector: Vec<f32>,
    /// Constituent beads inside this pole (for provenance jumps).
    pub member_beads: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct LensPoles {
    pub groups: Vec<PoleGroup>,
    /// True when at least two constituent poles are genuinely distant.
    pub multi_pole: bool,
    /// Corpus-centered, normalized vectors of negated/guarded poles.
    pub neg_vectors: Vec<Vec<f32>>,
}

impl LensPoles {
    pub fn summaries(&self) -> Vec<PoleSummary> {
        self.groups
            .iter()
            .map(|g| PoleSummary {
                label: g.label.clone(),
                doc_key: g.doc_key.clone(),
                bead_count: g.member_beads.len(),
            })
            .collect()
    }

    fn pairwise(&self, i: usize, j: usize) -> f32 {
        dot(&self.groups[i].vector, &self.groups[j].vector)
    }
}

#[derive(Clone, Debug)]
pub struct PoleSummary {
    pub label: String,
    pub doc_key: Option<String>,
    pub bead_count: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PoleMatch {
    pub label: String,
    pub doc_key: Option<String>,
    pub score: f32,
    /// Best matching constituent bead inside this pole, when available.
    pub bead_id: Option<usize>,
    pub bead_title: Option<String>,
}

#[derive(Clone, Debug)]
pub struct FrontierHit {
    pub doc_key: String,
    pub title: String,
    pub year: Option<i32>,
    /// Best target bead inside the candidate document.
    pub bead_id: usize,
    pub best_bead_id: usize,
    pub s1: f32,
    pub score: f32,
    pub independent_poles: usize,
    pub poles: Vec<PoleMatch>,
}

impl FrontierHit {
    pub fn provenance_line(&self) -> String {
        self.poles
            .iter()
            .map(|p| format!("{} {:.2}", p.label, p.score))
            .collect::<Vec<_>>()
            .join(" · ")
    }
}

#[derive(Clone, Debug)]
pub struct SharpFrontierReport {
    pub poles: Vec<PoleSummary>,
    pub hits: Vec<FrontierHit>,
    pub fallback: bool,
    pub multi_pole: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PeripheryMode {
    Horizon,
    Bridge,
}

impl PeripheryMode {
    pub fn as_str(self) -> &'static str {
        match self {
            PeripheryMode::Horizon => "horizon",
            PeripheryMode::Bridge => "bridge",
        }
    }

    pub fn toggled(self) -> Self {
        match self {
            PeripheryMode::Horizon => PeripheryMode::Bridge,
            PeripheryMode::Bridge => PeripheryMode::Horizon,
        }
    }
}

#[derive(Clone, Debug)]
pub struct PeripheryHit {
    pub doc_key: String,
    pub title: String,
    pub year: Option<i32>,
    pub best_bead_id: usize,
    pub score: f32,
    pub target_score: f32,
    pub poles: Vec<PoleMatch>,
    /// True when this link was absent from the previous top periphery.
    pub diff_added: bool,
}

impl PeripheryHit {
    pub fn provenance_line(&self) -> String {
        self.poles
            .iter()
            .map(|p| format!("{} {:.2}", p.label, p.score))
            .collect::<Vec<_>>()
            .join(" · ")
    }
}

#[derive(Clone, Debug)]
pub struct PeripheryReport {
    pub mode: PeripheryMode,
    pub poles: Vec<PoleSummary>,
    pub hits: Vec<PeripheryHit>,
    pub dropped: Vec<PeripheryHit>,
}

#[derive(Clone, Debug)]
pub struct WallUnlock {
    pub doc_key: String,
    pub title: String,
    pub old_score: f32,
    pub new_score: f32,
}

#[derive(Clone, Debug)]
pub struct FrontierDelta {
    pub new_frontier_count: usize,
    pub new_frontier: Vec<FrontierHit>,
    pub wall_unlocked_count: usize,
    pub wall_unlocked: Vec<WallUnlock>,
}

fn is_note_doc(doc_key: &str) -> bool {
    doc_key.starts_with("note:")
}

fn doc_centered(data: &CartridgeData, doc_key: &str) -> Option<Vec<f32>> {
    let doc = data.centroids.get(doc_key)?;
    let v = center_and_normalize(&doc.vector, &data.corpus_mean);
    if algebra::norm(&v) > 1e-6 {
        Some(v)
    } else {
        None
    }
}

fn doc_meta(data: &CartridgeData, doc_key: &str) -> Option<(String, Option<i32>, usize)> {
    let doc = data.centroids.get(doc_key)?;
    let first = doc.bead_ids.first().copied()?;
    let b = data.bead(first);
    Some((b.title.clone(), b.year, first))
}

/// Positive pole group whose centered vector aligns this closely with a
/// negated/subtracted vector is considered amputated.
pub const T_NEG_POLE_AMPUTATE: f32 = 0.85;

/// Decompose a lens crystal into distinct constituent sources grouped by
/// `doc_key`; anonymous/text poles each remain their own group.
pub fn analyze_lens(data: &CartridgeData, lens: &Crystal) -> LensPoles {
    let mean = &data.corpus_mean;
    let dim = data.dim;
    let mut neg_docs: HashSet<String> = HashSet::new();
    let mut neg_vectors: Vec<Vec<f32>> = Vec::new();
    // `core.neg` holds explicit negative poles (negative symbol poles /
    // negation); `core.guard` holds subtracted operand vectors from algebra
    // `-`. Both amputate a matching positive pole in the frontier optics.
    for w in lens.core.neg.iter().chain(lens.core.guard.iter()) {
        if !w.weight.is_finite() || w.weight <= 0.0 || w.vec.len() != dim {
            continue;
        }
        if let Some(dk) = &w.doc_key {
            neg_docs.insert(dk.clone());
        }
        let centered = center_and_normalize(&w.vec, mean);
        if algebra::norm(&centered) > 1e-6 {
            neg_vectors.push(centered);
        }
    }
    let is_negated_vector = |v: &[f32]| -> bool {
        neg_vectors
            .iter()
            .any(|nv| dot(v, nv) >= T_NEG_POLE_AMPUTATE)
    };
    let mut doc_order: Vec<String> = Vec::new();
    let mut doc_acc: HashMap<String, (Vec<f32>, f32)> = HashMap::new();
    let mut anonymous: Vec<Vec<f32>> = Vec::new();
    for w in &lens.core.pos {
        if !w.weight.is_finite() || w.weight <= 0.0 || w.vec.len() != dim {
            continue;
        }
        if let Some(dk) = &w.doc_key {
            let entry = doc_acc.entry(dk.clone()).or_insert_with(|| {
                doc_order.push(dk.clone());
                (vec![0.0f32; dim], 0.0f32)
            });
            for d in 0..dim {
                entry.0[d] += w.vec[d] * w.weight;
            }
            entry.1 += w.weight;
        } else {
            anonymous.push(w.vec.clone());
        }
    }
    let mut groups: Vec<PoleGroup> = Vec::new();
    for dk in doc_order {
        // Prefer the stored corpus centroid for a document pole; fall back to
        // the weighted average of the crystal's pole vectors.
        let raw = if let Some(doc) = data.centroids.get(&dk) {
            doc.vector.clone()
        } else if let Some((sum, total)) = doc_acc.get(&dk) {
            if *total > 0.0 {
                sum.iter().map(|x| *x / *total).collect()
            } else {
                continue;
            }
        } else {
            continue;
        };
        if neg_docs.contains(&dk) {
            continue;
        }
        let centered = center_and_normalize(&raw, mean);
        if algebra::norm(&centered) <= 1e-6 || is_negated_vector(&centered) {
            continue;
        }
        let member_beads = data
            .centroids
            .get(&dk)
            .map(|d| d.bead_ids.clone())
            .unwrap_or_default();
        groups.push(PoleGroup {
            label: pole_label(data, &dk),
            doc_key: Some(dk),
            vector: centered,
            member_beads,
        });
    }
    // Arbitrary text poles keep their own group, in deterministic order.
    anonymous.sort_by(|a, b| {
        a.iter()
            .partial_cmp(b.iter())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (idx, raw) in anonymous.into_iter().enumerate() {
        let centered = center_and_normalize(&raw, mean);
        if algebra::norm(&centered) <= 1e-6 || is_negated_vector(&centered) {
            continue;
        }
        groups.push(PoleGroup {
            label: format!("text #{}", idx + 1),
            doc_key: None,
            vector: centered,
            member_beads: Vec::new(),
        });
    }
    let multi_pole = groups.len() >= 2
        && (0..groups.len()).any(|i| {
            ((i + 1)..groups.len()).any(|j| dot(&groups[i].vector, &groups[j].vector) < T_POLE_DISTANCE)
        });
    LensPoles {
        groups,
        multi_pole,
        neg_vectors,
    }
}

fn best_member_bead(data: &CartridgeData, member_beads: &[usize], target: &[f32]) -> Option<usize> {
    let mut best: Option<(f32, usize)> = None;
    for &id in member_beads {
        if id >= data.len() {
            continue;
        }
        let s = dot(data.centered_vector(id), target);
        if !s.is_finite() {
            continue;
        }
        let better = match best {
            None => true,
            Some((bs, bid)) => s > bs || (s == bs && id < bid),
        };
        if better {
            best = Some((s, id));
        }
    }
    best.map(|(_, id)| id)
}

fn pole_match(data: &CartridgeData, group: &PoleGroup, score: f32, target_doc: &[f32]) -> PoleMatch {
    let bead_id = best_member_bead(data, &group.member_beads, target_doc);
    PoleMatch {
        label: group.label.clone(),
        doc_key: group.doc_key.clone(),
        score,
        bead_title: bead_id.map(|id| data.bead(id).title.clone()),
        bead_id,
    }
}

fn excluded_docs(lens: &Crystal, poles: &LensPoles) -> HashSet<String> {
    let mut excluded: HashSet<String> = lens.core.excluded_docs.iter().cloned().collect();
    for group in &poles.groups {
        if let Some(dk) = &group.doc_key {
            excluded.insert(dk.clone());
        }
    }
    for w in &lens.core.neg {
        if let Some(dk) = &w.doc_key {
            excluded.insert(dk.clone());
        }
    }
    for w in &lens.core.guard {
        if let Some(dk) = &w.doc_key {
            excluded.insert(dk.clone());
        }
    }
    excluded
}

fn doc_allowed(data: &CartridgeData, doc_key: &str, excluded: &HashSet<String>, year: Option<(i32, i32)>) -> bool {
    if excluded.contains(doc_key) || is_note_doc(doc_key) {
        return false;
    }
    let Some((_, doc_year, _)) = doc_meta(data, doc_key) else {
        return false;
    };
    if let Some((lo, hi)) = year {
        return doc_year.map(|y| y >= lo && y <= hi).unwrap_or(false);
    }
    true
}

#[derive(Clone, Debug)]
struct RawFrontierHit {
    doc_key: String,
    title: String,
    year: Option<i32>,
    beads: usize,
    scores: Vec<f32>,
    selected: Vec<usize>,
    s1: f32,
    score: f32,
    independent_poles: usize,
}

fn scan_frontier_raw(
    data: &CartridgeData,
    lens: &Crystal,
    poles: &LensPoles,
) -> (Vec<RawFrontierHit>, HashMap<String, f32>) {
    let excluded = excluded_docs(lens, poles);
    let docs: Vec<&String> = data.centroid_order.iter().collect();
    let results: Vec<(Option<RawFrontierHit>, Option<(String, f32)>)> = docs
        .par_iter()
        .map(|doc_key| {
            if !doc_allowed(data, doc_key, &excluded, lens.core.year) {
                return (None, None);
            }
            let doc_vec = match doc_centered(data, doc_key) {
                Some(v) => v,
                None => return (None, None),
            };
            // Suppress territory strongly aligned with a negated / subtracted
            // pole so `?(me - pole)` does not return the same frontier as `?me`.
            let max_neg_sim = poles
                .neg_vectors
                .iter()
                .map(|nv| dot(&doc_vec, nv))
                .filter(|s| s.is_finite())
                .fold(0.0f32, f32::max);
            let neg_penalty = 0.5 * max_neg_sim.max(0.0);
            let mut scores: Vec<f32> = poles
                .groups
                .iter()
                .map(|g| {
                    let s = dot(&doc_vec, &g.vector);
                    if s.is_finite() {
                        s
                    } else {
                        f32::NEG_INFINITY
                    }
                })
                .collect();
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|a, b| {
                scores[*b]
                    .partial_cmp(&scores[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(b))
            });
            let s1 = scores.get(*order.first().unwrap_or(&0)).copied().unwrap_or(0.0);
            if !s1.is_finite() {
                return (None, None);
            }
            if s1 < T_WALL {
                if let Some((_title, _, _)) = doc_meta(data, doc_key) {
                    return (None, Some(((*doc_key).clone(), s1)));
                }
                return (None, None);
            }
            if s1 >= T_FAMILIAR || s1 < T_EDGE_MIN {
                return (None, Some(((*doc_key).clone(), s1)));
            }
            let p1 = *order.first().unwrap_or(&0);
            // Find the strongest second pole that is genuinely distant from p1.
            let mut second: Option<usize> = None;
            for &j in order.iter().skip(1) {
                if scores[j] >= T_SECOND_POLE && poles.pairwise(p1, j) < T_POLE_DISTANCE {
                    second = Some(j);
                    break;
                }
            }
            let Some(p2) = second else {
                return (None, Some(((*doc_key).clone(), s1)));
            };
            // Prefer a third mutually independent pole once present.
            let mut third: Option<usize> = None;
            for &k in &order {
                if k == p1 || k == p2 {
                    continue;
                }
                if scores[k] >= T_THIRD_POLE
                    && poles.pairwise(p1, k) < T_POLE_DISTANCE
                    && poles.pairwise(p2, k) < T_POLE_DISTANCE
                {
                    third = Some(k);
                    break;
                }
            }
            let independent = if third.is_some() { 3 } else { 2 };
            let mut selected = vec![p1, p2];
            if let Some(p3) = third {
                selected.push(p3);
            }
            let (title, year, beads) = match doc_meta(data, doc_key) {
                Some(v) => v,
                None => return (None, Some(((*doc_key).clone(), s1))),
            };
            let score =
                (s1 + if independent >= 3 { 0.04 } else { 0.0 }) - neg_penalty;
            // Keep score order aligned with selected pole order (p1, p2, p3).
            let _ = &mut scores;
            (
                Some(RawFrontierHit {
                    doc_key: (*doc_key).clone(),
                    title,
                    year,
                    beads,
                    scores,
                    selected,
                    s1,
                    score,
                    independent_poles: independent,
                }),
                Some(((*doc_key).clone(), s1)),
            )
        })
        .collect();
    let mut hits = Vec::new();
    let mut walls = HashMap::new();
    for (hit, wall) in results {
        if let Some(h) = hit {
            hits.push(h);
        }
        if let Some((dk, score)) = wall {
            walls.insert(dk, score);
        }
    }
    hits.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_key.cmp(&b.doc_key))
    });
    (hits, walls)
}

fn enrich_frontier_hit(data: &CartridgeData, poles: &LensPoles, raw: &RawFrontierHit) -> Option<FrontierHit> {
    let doc_vec = doc_centered(data, &raw.doc_key)?;
    let mut matches = Vec::with_capacity(raw.selected.len());
    for &idx in &raw.selected {
        let g = poles.groups.get(idx)?;
        matches.push(pole_match(data, g, raw.scores[idx], &doc_vec));
    }
    // Best target bead inside the candidate document: the bead that best
    // combines with the selected constituent poles.
    let doc = data.centroids.get(&raw.doc_key)?;
    let mut best: Option<(f32, usize)> = None;
    for &bid in &doc.bead_ids {
        let bv = data.centered_vector(bid);
        let mut s = f32::NEG_INFINITY;
        for &idx in &raw.selected {
            let v = &poles.groups[idx].vector;
            let d = dot(bv, v);
            if d > s {
                s = d;
            }
        }
        if !s.is_finite() {
            continue;
        }
        let better = match best {
            None => true,
            Some((bs, bi)) => s > bs || (s == bs && bid < bi),
        };
        if better {
            best = Some((s, bid));
        }
    }
    let bead_id = best.map(|(_, id)| id).unwrap_or(raw.beads);
    Some(FrontierHit {
        doc_key: raw.doc_key.clone(),
        title: raw.title.clone(),
        year: raw.year,
        bead_id,
        best_bead_id: bead_id,
        s1: raw.s1,
        score: raw.score,
        independent_poles: raw.independent_poles,
        poles: matches,
    })
}

/// Compute the Sharp Frontier (`?L`) over corpus-centered document centroids.
pub fn sharp_frontier(data: &CartridgeData, lens: &Crystal, limit: usize) -> SharpFrontierReport {
    let poles = analyze_lens(data, lens);
    let summaries = poles.summaries();
    if !poles.multi_pole {
        return SharpFrontierReport {
            poles: summaries,
            hits: Vec::new(),
            fallback: true,
            multi_pole: false,
        };
    }
    let (raw_hits, _) = scan_frontier_raw(data, lens, &poles);
    let mut hits: Vec<FrontierHit> = raw_hits
        .iter()
        .take(limit)
        .filter_map(|raw| enrich_frontier_hit(data, &poles, raw))
        .collect();
    hits.truncate(limit);
    SharpFrontierReport {
        poles: summaries,
        hits,
        fallback: false,
        multi_pole: true,
    }
}

/// Convert a sharp frontier report into a first-class probe crystal so `?L`
/// keeps `#1..#4` and `_` intact. Returns `None` when the fallback should run.
pub fn frontier_to_crystal(
    data: &CartridgeData,
    report: &SharpFrontierReport,
    lens: &Crystal,
) -> Option<Crystal> {
    if report.fallback || report.hits.is_empty() {
        return None;
    }
    let mut core = CrystalCore::default();
    core.neg = lens.core.neg.clone();
    core.guard = lens.core.guard.clone();
    core.excluded_docs = lens.core.excluded_docs.clone();
    core.year = lens.core.year;
    let mut witnesses = Vec::new();
    for hit in report.hits.iter().take(6) {
        if hit.bead_id >= data.len() {
            continue;
        }
        let b = data.bead(hit.bead_id);
        core.pos.push(WeightedVec {
            vec: data.raw_vector(hit.bead_id).into_owned(),
            weight: 1.0,
            doc_key: Some(hit.doc_key.clone()),
        });
        witnesses.push(ScoredBead {
            bead_id: hit.bead_id,
            doc_key: hit.doc_key.clone(),
            title: hit.title.clone(),
            year: hit.year,
            section: b.section.clone(),
            score: hit.s1,
            snippet: b.snippet.clone(),
            provenance: hit
                .poles
                .iter()
                .map(|p| format!("{} {:.2}", p.label, p.score))
                .collect(),
        });
    }
    if witnesses.is_empty() {
        return None;
    }
    let fit = witnesses[0].score;
    let outcome = Outcome::Unnamed { fit, coherence: 0.0 };
    let max_score = fit;
    Some(Crystal {
        core,
        witnesses,
        outcome,
        max_score,
        override_scores: None,
        peek: Vec::new(),
        is_probe: true,
        from_lens: false,
    })
}

/// Behind you: top constituent poles of `lens` that anchor a specific bead.
pub fn behind_bead(data: &CartridgeData, lens: &Crystal, bead_id: usize, limit: usize) -> Vec<PoleMatch> {
    if bead_id >= data.len() {
        return Vec::new();
    }
    let poles = analyze_lens(data, lens);
    let bv = data.centered_vector(bead_id);
    let mut matches: Vec<PoleMatch> = poles
        .groups
        .iter()
        .map(|g| {
            let score = dot(bv, &g.vector);
            pole_match(data, g, score, bv)
        })
        .filter(|m| m.score.is_finite())
        .collect();
    matches.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.label.cmp(&b.label))
    });
    matches.truncate(limit);
    matches
}

#[derive(Clone, Debug)]
struct RawPeriphery {
    doc_key: String,
    title: String,
    year: Option<i32>,
    score: f32,
    anchors: Vec<(usize, f32)>,
    bridge_pole: Option<usize>,
}

fn bridge_score(a: f32, b: f32) -> f32 {
    if a <= 0.0 || b <= 0.0 {
        0.0
    } else {
        2.0 * a * b / (a + b)
    }
}

fn centered_doc_into(data: &CartridgeData, doc_key: &str, out: &mut Vec<f32>) -> bool {
    let Some(doc) = data.centroids.get(doc_key) else {
        return false;
    };
    let dim = data.dim;
    if doc.vector.len() != dim {
        return false;
    }
    out.resize(dim, 0.0);
    let mean = &data.corpus_mean;
    let mut norm_sq = 0.0f32;
    for d in 0..dim {
        let c = doc.vector[d] - mean.get(d).copied().unwrap_or(0.0);
        out[d] = c;
        norm_sq += c * c;
    }
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return false;
    }
    let inv = 1.0 / norm_sq.sqrt();
    for x in out.iter_mut() {
        *x *= inv;
    }
    true
}

fn dot_doc_centered_with(data: &CartridgeData, doc_key: &str, rhs: &[f32]) -> Option<f32> {
    let doc = data.centroids.get(doc_key)?;
    let dim = data.dim;
    if doc.vector.len() != dim || rhs.len() != dim {
        return None;
    }
    let mean = &data.corpus_mean;
    let mut dot_sum = 0.0f32;
    let mut norm_sq = 0.0f32;
    for d in 0..dim {
        let c = doc.vector[d] - mean.get(d).copied().unwrap_or(0.0);
        dot_sum += c * rhs[d];
        norm_sq += c * c;
    }
    if !norm_sq.is_finite() || norm_sq <= 1e-12 {
        return None;
    }
    let s = dot_sum / norm_sq.sqrt();
    if s.is_finite() {
        Some(s)
    } else {
        None
    }
}

#[derive(Clone, Debug)]
struct IndexedDoc {
    doc_key: String,
    title: String,
    year: Option<i32>,
    pole_scores: Vec<f32>,
    top2: Vec<(usize, f32)>,
    max_idx: usize,
    max_pole: f32,
}

/// Cached lens-vs-corpus pole scores. Built once per lens/mode world and
/// reused while the player scrolls between beads; this does not duplicate the
/// bead embedding matrix (only one f32 score per document × constituent pole).
#[derive(Clone, Debug)]
pub struct LensDocIndex {
    poles: LensPoles,
    entries: Vec<IndexedDoc>,
}

impl LensDocIndex {
    pub fn build(data: &CartridgeData, lens: &Crystal) -> Self {
        let poles = analyze_lens(data, lens);
        if poles.groups.is_empty() {
            return LensDocIndex {
                poles,
                entries: Vec::new(),
            };
        }
        let excluded = excluded_docs(lens, &poles);
        let docs: Vec<&String> = data.centroid_order.iter().collect();
        let dim = data.dim;
        let entries: Vec<IndexedDoc> = docs
            .par_iter()
            .map_init(
                || vec![0.0f32; dim],
                |buf, doc_key| -> Option<IndexedDoc> {
                    if !doc_allowed(data, doc_key, &excluded, lens.core.year) {
                        return None;
                    }
                    if !centered_doc_into(data, doc_key, buf) {
                        return None;
                    }
                    if poles
                        .neg_vectors
                        .iter()
                        .any(|nv| dot(buf, nv) >= T_FAMILIAR)
                    {
                        return None;
                    }
                    let pole_scores: Vec<f32> = poles
                        .groups
                        .iter()
                        .map(|g| {
                            let s = dot(buf, &g.vector);
                            if s.is_finite() {
                                s
                            } else {
                                f32::NEG_INFINITY
                            }
                        })
                        .collect();
                    let (max_idx, max_pole) = pole_scores
                        .iter()
                        .copied()
                        .enumerate()
                        .fold((0usize, f32::NEG_INFINITY), |(bi, bv), (i, s)| {
                            if s > bv || (s == bv && i < bi) {
                                (i, s)
                            } else {
                                (bi, bv)
                            }
                        });
                    if !max_pole.is_finite() {
                        return None;
                    }
                    let mut order: Vec<usize> = (0..pole_scores.len()).collect();
                    order.sort_by(|a, b| {
                        pole_scores[*b]
                            .partial_cmp(&pole_scores[*a])
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.cmp(b))
                    });
                    let top2: Vec<(usize, f32)> = order
                        .into_iter()
                        .take(2)
                        .map(|i| (i, pole_scores[i]))
                        .collect();
                    let (title, year, _) = doc_meta(data, doc_key)?;
                    Some(IndexedDoc {
                        doc_key: (*doc_key).clone(),
                        title,
                        year,
                        pole_scores,
                        top2,
                        max_idx,
                        max_pole,
                    })
                },
            )
            .collect::<Vec<_>>()
            .into_iter()
            .flatten()
            .collect();
        LensDocIndex { poles, entries }
    }

    pub fn summaries(&self) -> Vec<PoleSummary> {
        self.poles.summaries()
    }
}

/// Ahead of you: computable links from the active bead through the active lens.
pub fn living_periphery(
    data: &CartridgeData,
    lens: &Crystal,
    active_bead_id: usize,
    mode: PeripheryMode,
    limit: usize,
) -> PeripheryReport {
    let index = LensDocIndex::build(data, lens);
    living_periphery_indexed(data, &index, active_bead_id, mode, limit)
}

/// Fast periphery update using a cached lens-document pole index. Only the
/// active bead-to-document similarity is recomputed; pole scores are reused.
pub fn living_periphery_indexed(
    data: &CartridgeData,
    index: &LensDocIndex,
    active_bead_id: usize,
    mode: PeripheryMode,
    limit: usize,
) -> PeripheryReport {
    let poles = &index.poles;
    let summaries = index.summaries();
    if active_bead_id >= data.len() || poles.groups.is_empty() || limit == 0 {
        return PeripheryReport {
            mode,
            poles: summaries,
            hits: Vec::new(),
            dropped: Vec::new(),
        };
    }
    let active_doc = data.bead(active_bead_id).doc_key.as_str();
    let active_vec = data.centered_vector(active_bead_id);
    let distant: Vec<usize> = if mode == PeripheryMode::Bridge {
        poles
            .groups
            .iter()
            .enumerate()
            .filter(|(_, g)| {
                let bp = dot(active_vec, &g.vector);
                bp.is_finite() && bp < T_POLE_DISTANCE
            })
            .map(|(i, _)| i)
            .collect()
    } else {
        Vec::new()
    };
    let raw_candidates: Vec<RawPeriphery> = index
        .entries
        .par_iter()
        .filter_map(|e| {
            if e.doc_key == active_doc
                || !e.max_pole.is_finite()
                || e.max_pole >= T_FAMILIAR
            {
                return None;
            }
            let sim_b = dot_doc_centered_with(data, &e.doc_key, active_vec)?;
            if !sim_b.is_finite() || sim_b <= 0.0 {
                return None;
            }
            let (score, anchors, bridge_pole) = match mode {
                PeripheryMode::Horizon => {
                    if e.max_pole < T_EDGE_MIN {
                        return None;
                    }
                    (sim_b, e.top2.clone(), None)
                }
                PeripheryMode::Bridge => {
                    let mut best: Option<(f32, usize)> = None;
                    for &idx in &distant {
                        let dp = e
                            .pole_scores
                            .get(idx)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        let s = bridge_score(sim_b, dp);
                        if s <= 0.0 {
                            continue;
                        }
                        let better = match best {
                            None => true,
                            Some((bs, bi)) => s > bs || (s == bs && idx < bi),
                        };
                        if better {
                            best = Some((s, idx));
                        }
                    }
                    let Some((s, pidx)) = best else {
                        return None;
                    };
                    let mut anchors = vec![(pidx, e.pole_scores.get(pidx).copied().unwrap_or(0.0))];
                    if e.max_idx != pidx {
                        anchors.push((e.max_idx, e.max_pole));
                    }
                    (s, anchors, Some(pidx))
                }
            };
            Some(RawPeriphery {
                doc_key: e.doc_key.clone(),
                title: e.title.clone(),
                year: e.year,
                score,
                anchors,
                bridge_pole,
            })
        })
        .collect();
    let mut raw_candidates = raw_candidates;
    raw_candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_key.cmp(&b.doc_key))
    });
    raw_candidates.truncate(limit);

    let mut hits = Vec::with_capacity(raw_candidates.len());
    for raw in raw_candidates {
        let Some(doc_vec) = doc_centered(data, &raw.doc_key) else {
            continue;
        };
        let Some(doc) = data.centroids.get(&raw.doc_key) else {
            continue;
        };
        let mut best: Option<(f32, usize)> = None;
        for &bid in &doc.bead_ids {
            let bv = data.centered_vector(bid);
            let s = match mode {
                PeripheryMode::Horizon => dot(bv, active_vec),
                PeripheryMode::Bridge => {
                    let sb = dot(bv, active_vec);
                    raw.bridge_pole
                        .map(|pi| bridge_score(sb, dot(bv, &poles.groups[pi].vector)))
                        .unwrap_or(0.0)
                }
            };
            if !s.is_finite() {
                continue;
            }
            let better = match best {
                None => true,
                Some((bs, bi)) => s > bs || (s == bs && bid < bi),
            };
            if better {
                best = Some((s, bid));
            }
        }
        let Some((target_score, best_bead_id)) = best else {
            continue;
        };
        let pole_matches: Vec<PoleMatch> = raw
            .anchors
            .iter()
            .filter_map(|&(idx, score)| {
                poles
                    .groups
                    .get(idx)
                    .map(|g| pole_match(data, g, score, &doc_vec))
            })
            .collect();
        hits.push(PeripheryHit {
            doc_key: raw.doc_key,
            title: raw.title,
            year: raw.year,
            best_bead_id,
            score: raw.score,
            target_score,
            poles: pole_matches,
            diff_added: false,
        });
    }
    PeripheryReport {
        mode,
        poles: summaries,
        hits,
        dropped: Vec::new(),
    }
}

/// Annotate the current periphery against the previous one and return links
/// that dropped out of the top set.
pub fn diff_periphery(previous: &[PeripheryHit], current: &mut [PeripheryHit]) -> Vec<PeripheryHit> {
    let prev_docs: HashSet<&str> = previous.iter().map(|h| h.doc_key.as_str()).collect();
    let cur_docs: HashSet<String> = current.iter().map(|h| h.doc_key.clone()).collect();
    for hit in current.iter_mut() {
        hit.diff_added = !prev_docs.contains(hit.doc_key.as_str());
    }
    previous
        .iter()
        .filter(|h| !cur_docs.contains(&h.doc_key))
        .cloned()
        .collect()
}

/// Counterfactual preview: `Frontier(S ∪ added) \ Frontier(S)` plus newly
/// unlocked wall documents. Strictly in memory.
pub fn what_if_delta(data: &CartridgeData, lens: &Crystal, added_bead_ids: &[usize]) -> FrontierDelta {
    let base_poles = analyze_lens(data, lens);
    let (base_raw, base_scores) = if base_poles.groups.is_empty() {
        (Vec::new(), HashMap::new())
    } else {
        scan_frontier_raw(data, lens, &base_poles)
    };
    let base_docs: HashSet<String> = base_raw.iter().map(|h| h.doc_key.clone()).collect();

    let mut modified = lens.clone();
    for &id in added_bead_ids {
        if id >= data.len() {
            continue;
        }
        let b = data.bead(id);
        modified.core.pos.push(WeightedVec {
            vec: data.raw_vector(id).into_owned(),
            weight: 1.0,
            doc_key: Some(b.doc_key.clone()),
        });
    }
    let new_poles = analyze_lens(data, &modified);
    if !new_poles.multi_pole {
        return FrontierDelta {
            new_frontier_count: 0,
            new_frontier: Vec::new(),
            wall_unlocked_count: 0,
            wall_unlocked: Vec::new(),
        };
    }
    let (new_raw, _) = scan_frontier_raw(data, &modified, &new_poles);
    let mut new_docs: Vec<&RawFrontierHit> = new_raw
        .iter()
        .filter(|h| !base_docs.contains(&h.doc_key))
        .collect();
    let new_frontier_count = new_docs.len();
    new_docs.truncate(5);
    let new_frontier: Vec<FrontierHit> = new_docs
        .iter()
        .filter_map(|raw| enrich_frontier_hit(data, &new_poles, raw))
        .collect();
    let mut wall_unlocked: Vec<WallUnlock> = Vec::new();
    for hit in &new_raw {
        if base_docs.contains(&hit.doc_key) {
            continue;
        }
        let old = base_scores.get(&hit.doc_key).copied().unwrap_or(0.0);
        wall_unlocked.push(WallUnlock {
            doc_key: hit.doc_key.clone(),
            title: hit.title.clone(),
            old_score: old,
            new_score: hit.s1,
        });
    }
    wall_unlocked.sort_by(|a, b| {
        b.new_score
            .partial_cmp(&a.new_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.doc_key.cmp(&b.doc_key))
    });
    let wall_unlocked_count = wall_unlocked.len();
    wall_unlocked.truncate(5);
    FrontierDelta {
        new_frontier_count,
        new_frontier,
        wall_unlocked_count,
        wall_unlocked,
    }
}

/// Build a synthetic crystal core from `(doc_key, weight)` pairs. Useful for
/// tests and for composing frontier lenses without touching SQLite.
pub fn crystal_from_docs(data: &CartridgeData, docs: &[(&str, f32)]) -> Option<Crystal> {
    let mut core = CrystalCore::default();
    for (dk, weight) in docs {
        let doc = data.centroids.get(*dk)?;
        core.pos.push(WeightedVec {
            vec: doc.vector.clone(),
            weight: *weight,
            doc_key: Some((*dk).to_string()),
        });
    }
    if core.pos.is_empty() {
        return None;
    }
    Some(Crystal {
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
    })
}
