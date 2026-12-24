use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cartridge::{CartridgeData, Bead};
use crate::{GlasError, Result};

thread_local! {
    static COLLECT_PEEK: Cell<bool> = const { Cell::new(true) };
}

struct PeekFlagGuard(bool);
impl Drop for PeekFlagGuard {
    fn drop(&mut self) {
        COLLECT_PEEK.with(|c| c.set(self.0));
    }
}

/// Temporarily enable/disable top-3 peek collection in `materialize_with_floor`.
/// Solve and every candidate/constraint evaluations run with `false` so no
/// peek bookkeeping is performed inside parallel hot loops.
pub fn with_peek<R>(enabled: bool, f: impl FnOnce() -> R) -> R {
    let old = COLLECT_PEEK.with(|c| c.replace(enabled));
    let _guard = PeekFlagGuard(old);
    f()
}

fn collect_peek_enabled() -> bool {
    COLLECT_PEEK.with(|c| c.get())
}

// Calibrated for corpus-centered normalized embeddings (see score_bead_centered).
// In centered space unrelated passages have expected cosine ~0.00 instead of
// the ~0.18-0.22 anisotropic baseline of raw embedding vectors.
pub const TAU_FLOOR: f32 = 0.14;
pub const TAU_NAMED: f32 = 0.38;
pub const TAU_MIN: f32 = 0.06;
pub const COHERENCE_MIN: f32 = 0.10;
pub const MMR_LAMBDA: f32 = 0.78;
pub const WITNESS_LIMIT: usize = 6;
pub const HORIZON_LIMIT: usize = 250;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LawMode {
    Glas,
    Naive,
}

impl LawMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "glas" => Some(LawMode::Glas),
            "naive" => Some(LawMode::Naive),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            LawMode::Glas => "glas",
            LawMode::Naive => "naive",
        }
    }
}

pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        s += a[i] * b[i];
    }
    s
}

pub fn norm(a: &[f32]) -> f32 {
    dot(a, a).max(0.0).sqrt()
}

pub fn normalize(a: &[f32]) -> Vec<f32> {
    let n = norm(a);
    if n > 1e-12 {
        a.iter().map(|x| x / n).collect()
    } else {
        vec![0.0; a.len()]
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightedVec {
    pub vec: Vec<f32>,
    pub weight: f32,
    #[serde(default)]
    pub doc_key: Option<String>,
}

fn default_outer_scale() -> f32 {
    1.0
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CrystalCore {
    #[serde(default)]
    pub pos: Vec<WeightedVec>,
    #[serde(default)]
    pub neg: Vec<WeightedVec>,
    #[serde(default)]
    pub excluded_docs: BTreeSet<String>,
    #[serde(default)]
    pub year: Option<(i32, i32)>,
    /// Directional subtraction guard: penalized only when a candidate aligns
    /// more with this guard direction than with the positive poles.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub guard: Vec<WeightedVec>,
    /// Explicit outer expression factor (`2 * A`). Ignored for a standalone
    /// card; used as relative influence when this crystal is an operand.
    #[serde(default = "default_outer_scale")]
    pub outer_scale: f32,
    /// For balanced sums (`A + B`), the nested operand cores. Source-balanced
    /// scoring combines these separately; `pos`/`neg` remain the merged
    /// provenance view for filtering, subtraction and similarity.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sum_operands: Vec<CrystalCore>,
}

impl Default for CrystalCore {
    fn default() -> Self {
        CrystalCore {
            pos: Vec::new(),
            neg: Vec::new(),
            excluded_docs: BTreeSet::new(),
            year: None,
            guard: Vec::new(),
            outer_scale: 1.0,
            sum_operands: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Named {
        title: String,
        fit: f32,
        coherence: f32,
    },
    Unnamed {
        fit: f32,
        coherence: f32,
    },
    Empty {
        max_score: f32,
    },
}

#[derive(Clone, Debug)]
pub struct ScoredBead {
    pub bead_id: usize,
    pub doc_key: String,
    pub title: String,
    pub year: Option<i32>,
    pub section: String,
    pub score: f32,
    pub snippet: String,
}

#[derive(Clone, Debug)]
pub struct Crystal {
    pub core: CrystalCore,
    pub witnesses: Vec<ScoredBead>,
    pub outcome: Outcome,
    pub max_score: f32,
    pub override_scores: Option<Vec<f32>>,
    /// Top few candidate witnesses before thresholding, for `:peek` diagnostics.
    pub peek: Vec<ScoredBead>,
    pub is_probe: bool,
    /// True only for calibrated Jev lens crystals; their override scores are
    /// probabilities that must also drive refraction and distant search.
    pub from_lens: bool,
}

impl Crystal {
    pub fn is_empty(&self) -> bool {
        matches!(self.outcome, Outcome::Empty { .. })
    }

    pub fn fit(&self) -> f32 {
        match &self.outcome {
            Outcome::Named { fit, .. } => *fit,
            Outcome::Unnamed { fit, .. } => *fit,
            Outcome::Empty { max_score } => *max_score,
        }
    }

    /// `(scored beads, total beads)` for a calibrated lens crystal; `None`
    /// for ordinary crystals.
    pub fn lens_coverage(&self) -> Option<(usize, usize)> {
        if !self.from_lens {
            return None;
        }
        let ov = self.override_scores.as_deref().unwrap_or(&[]);
        Some((
            ov.iter().filter(|v| !v.is_nan()).count(),
            ov.len(),
        ))
    }

    pub fn coherence(&self) -> f32 {
        match &self.outcome {
            Outcome::Named { coherence, .. } => *coherence,
            Outcome::Unnamed { coherence, .. } => *coherence,
            Outcome::Empty { .. } => 0.0,
        }
    }

    pub fn pos_centroid(&self) -> Option<Vec<f32>> {
        crystal_pos_centroid(&self.core)
    }

    pub fn centroid(&self) -> Option<Vec<f32>> {
        crystal_centroid(&self.core)
    }

    pub fn witness_docs(&self) -> BTreeSet<String> {
        let mut set = BTreeSet::new();
        for w in &self.witnesses {
            set.insert(w.doc_key.clone());
        }
        for p in &self.core.pos {
            if let Some(d) = &p.doc_key {
                set.insert(d.clone());
            }
        }
        for n in &self.core.neg {
            if let Some(d) = &n.doc_key {
                set.insert(d.clone());
            }
        }
        set
    }
}

#[derive(Clone, Debug)]
pub struct Rotor {
    pub from: Crystal,
    pub to: Crystal,
    pub delta: Vec<f32>,
}

#[derive(Clone, Debug)]
pub enum Value {
    Crystal(Crystal),
    Rotor(Rotor),
}

impl Value {
    pub fn as_crystal(&self) -> Option<&Crystal> {
        match self {
            Value::Crystal(c) => Some(c),
            Value::Rotor(_) => None,
        }
    }

    pub fn into_crystal(self) -> std::result::Result<Crystal, String> {
        match self {
            Value::Crystal(c) => Ok(c),
            Value::Rotor(_) => Err("expected a crystal, found a rotor".to_string()),
        }
    }

    pub fn witnesses(&self) -> &[ScoredBead] {
        match self {
            Value::Crystal(c) => &c.witnesses,
            Value::Rotor(r) => &r.to.witnesses,
        }
    }
}

pub fn crystal_centroid(core: &CrystalCore) -> Option<Vec<f32>> {
    let dim = core
        .pos
        .first()
        .map(|v| v.vec.len())
        .or_else(|| core.neg.first().map(|v| v.vec.len()))?;
    if dim == 0 {
        return None;
    }
    let mut p_mean = vec![0.0f32; dim];
    let mut n_mean = vec![0.0f32; dim];
    if !core.pos.is_empty() {
        for p in &core.pos {
            for d in 0..dim.min(p.vec.len()) {
                p_mean[d] += p.vec[d];
            }
        }
        let inv = 1.0 / core.pos.len() as f32;
        for x in p_mean.iter_mut() {
            *x *= inv;
        }
    }
    if !core.neg.is_empty() {
        for n in &core.neg {
            for d in 0..dim.min(n.vec.len()) {
                n_mean[d] += n.vec[d];
            }
        }
        let inv = 1.0 / core.neg.len() as f32;
        for x in n_mean.iter_mut() {
            *x *= inv;
        }
    }
    let mut diff = vec![0.0f32; dim];
    for d in 0..dim {
        diff[d] = p_mean[d] - n_mean[d];
    }
    if norm(&diff) < 1e-9 {
        None
    } else {
        Some(normalize(&diff))
    }
}

pub fn crystal_pos_centroid(core: &CrystalCore) -> Option<Vec<f32>> {
    let dim = core.pos.first().map(|v| v.vec.len())?;
    if dim == 0 || core.pos.is_empty() {
        return None;
    }
    let mut mean = vec![0.0f32; dim];
    for p in &core.pos {
        for d in 0..dim.min(p.vec.len()) {
            mean[d] += p.vec[d];
        }
    }
    if norm(&mean) < 1e-9 {
        None
    } else {
        Some(normalize(&mean))
    }
}

/// Weighted positive centroid in centered space, used by Glas-mode rotor transport.
fn centered_pos_centroid(data: &CartridgeData, core: &CrystalCore) -> Option<Vec<f32>> {
    let dim = data.dim;
    if dim == 0 || core.pos.is_empty() {
        return None;
    }
    let mut sum = vec![0.0f32; dim];
    let mut total_w = 0.0f32;
    for p in &core.pos {
        let w = if p.weight.is_finite() && p.weight > 0.0 {
            p.weight
        } else {
            0.0
        };
        if w <= 0.0 {
            continue;
        }
        let v = center_and_normalize(&p.vec, &data.corpus_mean);
        if norm(&v) <= 1e-9 {
            continue;
        }
        for d in 0..dim.min(v.len()) {
            sum[d] += v[d] * w;
        }
        total_w += w;
    }
    if total_w <= 0.0 || norm(&sum) <= 1e-9 {
        None
    } else {
        Some(normalize(&sum))
    }
}

fn centered_pole_basis(core: &CrystalCore, mean: &[f32], max: usize) -> Vec<Vec<f32>> {
    let mut vecs = Vec::new();
    for p in &core.pos {
        let w = if p.weight.is_finite() && p.weight > 0.0 {
            p.weight
        } else {
            0.0
        };
        if w <= 0.0 {
            continue;
        }
        let v = center_and_normalize(&p.vec, mean);
        if norm(&v) > 1e-6 {
            vecs.push(v);
        }
    }
    orthonormal_basis_from_vectors(&vecs, max)
}

/// Parent documents explicitly named by a crystal's positive/negative vectors.
/// Witnesses are *related* documents, not inputs, so they are not excluded
/// from downstream horizons.
pub fn crystal_doc_keys(c: &Crystal) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for p in &c.core.pos {
        if let Some(d) = &p.doc_key {
            set.insert(d.clone());
        }
    }
    for n in &c.core.neg {
        if let Some(d) = &n.doc_key {
            set.insert(d.clone());
        }
    }
    set
}

fn intersect_year(a: Option<(i32, i32)>, b: Option<(i32, i32)>) -> Option<(i32, i32)> {
    match (a, b) {
        (Some((a0, a1)), Some((b0, b1))) => {
            let lo = a0.max(b0);
            let hi = a1.min(b1);
            if lo <= hi {
                Some((lo, hi))
            } else {
                None
            }
        }
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

pub fn score_bead_glas(u: &[f32], core: &CrystalCore) -> f32 {
    if core.pos.is_empty() && core.neg.is_empty() {
        return 0.0;
    }
    let mut top1 = 0.0f32;
    let mut top2 = 0.0f32;
    for p in &core.pos {
        let d = dot(u, &p.vec).max(0.0);
        if d >= top1 {
            top2 = top1;
            top1 = d;
        } else if d > top2 {
            top2 = d;
        }
    }
    let pos_mean = match core.pos.len() {
        0 => 0.0,
        1 => top1,
        _ => 0.5 * (top1 + top2),
    };
    let mut neg_max = 0.0f32;
    for n in &core.neg {
        let d = dot(u, &n.vec).max(0.0);
        if d > neg_max {
            neg_max = d;
        }
    }
    pos_mean - 0.85 * neg_max
}

pub fn center_and_normalize(v: &[f32], mean: &[f32]) -> Vec<f32> {
    let dim = v.len();
    let mut c = vec![0.0f32; dim];
    for d in 0..dim {
        c[d] = v[d] - mean.get(d).copied().unwrap_or(0.0);
    }
    if norm(&c) < 1e-9 {
        normalize(v)
    } else {
        normalize(&c)
    }
}

#[inline]
fn finite_score(s: f32) -> f32 {
    if s.is_finite() {
        s.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn balanced_combine(sa: f32, sb: f32, fa: f32, fb: f32) -> f32 {
    let fa = if fa.is_finite() && fa > 0.0 { fa } else { 1.0 };
    let fb = if fb.is_finite() && fb > 0.0 { fb } else { 1.0 };
    let m = fa.max(fb);
    let fa = fa / m;
    let fb = fb / m;
    let a = finite_score(sa) * fa;
    let b = finite_score(sb) * fb;
    let hi = a.max(b);
    let lo = a.min(b);
    finite_score((hi + 0.25 * lo) / 1.25)
}

#[inline]
fn source_key(w: &WeightedVec, centered: &[f32]) -> (Option<String>, Vec<u32>) {
    match &w.doc_key {
        Some(dk) => (Some(dk.clone()), Vec::new()),
        None => (None, centered.iter().map(|v| v.to_bits()).collect()),
    }
}

/// Prepare positive/negative/guard poles once per core in corpus-centered
/// space. Positive weights are normalized by max positive weight; negative
/// penalties are normalized by max(max positive, max negative). Poles are
/// balanced by source (`doc_key`; anonymous notes retain vector identity) so
/// extra chunks of one document do not multiply that source's influence.
fn prepare_operand_entries(
    ws: &[WeightedVec],
    mean: &[f32],
    denom: f32,
) -> Vec<(Vec<f32>, f32)> {
    if denom <= 0.0 {
        return Vec::new();
    }
    let mut groups: BTreeMap<(Option<String>, Vec<u32>), (Vec<f32>, f32, usize)> = BTreeMap::new();
    for w in ws {
        let raw_w = w.weight;
        if !raw_w.is_finite() || raw_w <= 0.0 {
            continue;
        }
        let norm_w = raw_w / denom;
        if !norm_w.is_finite() || norm_w <= 0.0 {
            continue;
        }
        let centered = center_and_normalize(&w.vec, mean);
        if norm(&centered) <= 1e-9 {
            continue;
        }
        let key = source_key(w, &centered);
        let entry = groups
            .entry(key)
            .or_insert_with(|| (vec![0.0f32; centered.len()], 0.0f32, 0usize));
        for d in 0..centered.len() {
            entry.0[d] += centered[d] * norm_w;
        }
        entry.1 += norm_w;
        entry.2 += 1;
    }
    let mut out: Vec<(Vec<f32>, f32)> = Vec::with_capacity(groups.len());
    for (_, (mut sum, total_w, count)) in groups {
        if total_w <= 0.0 || count == 0 {
            continue;
        }
        for x in sum.iter_mut() {
            *x /= total_w;
        }
        let v = normalize(&sum);
        if norm(&v) <= 1e-9 {
            continue;
        }
        let source_weight = (total_w / count as f32).clamp(0.0, 1.0);
        out.push((v, source_weight));
    }
    out
}

#[derive(Clone, Debug, Default)]
struct PreparedOperand {
    pos: Vec<(Vec<f32>, f32)>,
    neg: Vec<(Vec<f32>, f32)>,
    guard: Vec<(Vec<f32>, f32)>,
}

impl PreparedOperand {
    fn new(core: &CrystalCore, mean: &[f32]) -> Self {
        let max_pos = core
            .pos
            .iter()
            .map(|w| if w.weight.is_finite() && w.weight > 0.0 { w.weight } else { 0.0 })
            .fold(0.0f32, f32::max);
        let max_neg = core
            .neg
            .iter()
            .map(|w| if w.weight.is_finite() && w.weight > 0.0 { w.weight } else { 0.0 })
            .fold(0.0f32, f32::max);
        let max_guard = core
            .guard
            .iter()
            .map(|w| if w.weight.is_finite() && w.weight > 0.0 { w.weight } else { 0.0 })
            .fold(0.0f32, f32::max);
        let neg_denom = max_pos.max(max_neg);
        let guard_denom = max_pos.max(max_neg).max(max_guard);
        PreparedOperand {
            pos: prepare_operand_entries(&core.pos, mean, max_pos),
            neg: prepare_operand_entries(&core.neg, mean, neg_denom),
            guard: prepare_operand_entries(&core.guard, mean, guard_denom),
        }
    }

    #[inline]
    fn score_raw(&self, u: &[f32]) -> f32 {
        if self.pos.is_empty() && self.neg.is_empty() {
            return 0.0;
        }
        let mut top1 = 0.0f32;
        let mut top2 = 0.0f32;
        for (p, w) in &self.pos {
            let d = dot(u, p).max(0.0) * *w;
            if d >= top1 {
                top2 = top1;
                top1 = d;
            } else if d > top2 {
                top2 = d;
            }
        }
        let pos_mean = match self.pos.len() {
            0 => 0.0,
            1 => top1,
            _ => 0.5 * (top1 + top2),
        };
        let mut neg_max = 0.0f32;
        for (n, w) in &self.neg {
            let d = dot(u, n).max(0.0) * *w;
            if d > neg_max {
                neg_max = d;
            }
        }
        let mut guard_penalty = 0.0f32;
        for (g, w) in &self.guard {
            let d = dot(u, g).max(0.0) * *w;
            if d > top1 {
                guard_penalty = guard_penalty.max(0.25 * (d - top1));
            }
        }
        pos_mean - 0.65 * neg_max - guard_penalty
    }

    fn disagreement(&self, u: &[f32]) -> f32 {
        if self.pos.len() < 2 {
            return 0.0;
        }
        let mut sum = 0.0f32;
        let mut sum_sq = 0.0f32;
        for (pole, w) in &self.pos {
            let d = dot(u, pole).max(0.0) * *w;
            sum += d;
            sum_sq += d * d;
        }
        let count = self.pos.len() as f32;
        let mean = sum / count;
        (sum_sq / count - mean * mean).max(0.0).sqrt()
    }

    fn summary(&self) -> Option<Vec<f32>> {
        let dim = self
            .pos
            .first()
            .or_else(|| self.neg.first())
            .or_else(|| self.guard.first())
            .map(|(v, _)| v.len())?;
        let mut sum = vec![0.0f32; dim];
        if !self.pos.is_empty() {
            let inv = 1.0 / self.pos.len() as f32;
            for (v, w) in &self.pos {
                for d in 0..dim.min(v.len()) {
                    sum[d] += v[d] * *w * inv;
                }
            }
        }
        if !self.neg.is_empty() {
            let inv = 1.0 / self.neg.len() as f32;
            for (v, w) in &self.neg {
                for d in 0..dim.min(v.len()) {
                    sum[d] -= 0.65 * v[d] * *w * inv;
                }
            }
        }
        if !self.guard.is_empty() {
            let inv = 1.0 / self.guard.len() as f32;
            for (v, w) in &self.guard {
                for d in 0..dim.min(v.len()) {
                    sum[d] -= 0.25 * v[d] * *w * inv;
                }
            }
        }
        if norm(&sum) < 1e-9 {
            None
        } else {
            Some(normalize(&sum))
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PreparedCenteredCore {
    own: Option<PreparedOperand>,
    operands: Vec<(PreparedCenteredCore, f32)>,
}

impl PreparedCenteredCore {
    pub(crate) fn new(core: &CrystalCore, mean: &[f32]) -> Self {
        if !core.sum_operands.is_empty() {
            let operands = core
                .sum_operands
                .iter()
                .map(|op| (PreparedCenteredCore::new(op, mean), op.outer_scale))
                .collect();
            PreparedCenteredCore {
                own: None,
                operands,
            }
        } else {
            PreparedCenteredCore {
                own: Some(PreparedOperand::new(core, mean)),
                operands: Vec::new(),
            }
        }
    }

    #[inline]
    pub(crate) fn score(&self, u: &[f32]) -> f32 {
        if !self.operands.is_empty() {
            let (first, first_scale) = &self.operands[0];
            let mut acc_score = first.score_raw_clamped(u);
            let mut acc_scale = *first_scale;
            for (op, scale) in self.operands.iter().skip(1) {
                acc_score = balanced_combine(
                    acc_score,
                    op.score_raw_clamped(u),
                    acc_scale,
                    *scale,
                );
                acc_scale = acc_scale.max(*scale);
            }
            return finite_score(acc_score);
        }
        match &self.own {
            Some(o) => finite_score(o.score_raw(u)),
            None => 0.0,
        }
    }

    #[inline]
    fn score_raw_clamped(&self, u: &[f32]) -> f32 {
        self.score(u)
    }

    pub(crate) fn disagreement(&self, u: &[f32]) -> f32 {
        if let Some(own) = &self.own {
            return own.disagreement(u);
        }
        let vals: Vec<f32> = self
            .operands
            .iter()
            .map(|(op, _)| op.score(u))
            .collect();
        if vals.len() < 2 {
            return 0.0;
        }
        let mean = vals.iter().sum::<f32>() / vals.len() as f32;
        let var = vals
            .iter()
            .map(|v| {
                let d = *v - mean;
                d * d
            })
            .sum::<f32>()
            / vals.len() as f32;
        var.sqrt()
    }

    pub(crate) fn summary_vec(&self) -> Option<Vec<f32>> {
        if !self.operands.is_empty() {
            let max_scale = self
                .operands
                .iter()
                .map(|(_, s)| if s.is_finite() && *s > 0.0 { *s } else { 1.0 })
                .fold(0.0f32, f32::max);
            if max_scale <= 0.0 {
                return None;
            }
            let mut acc: Option<Vec<f32>> = None;
            for (op, scale) in &self.operands {
                let Some(v) = op.summary_vec() else { continue };
                let factor = if scale.is_finite() && *scale > 0.0 {
                    *scale / max_scale
                } else {
                    1.0 / max_scale
                };
                match &mut acc {
                    Some(a) => {
                        for d in 0..a.len().min(v.len()) {
                            a[d] += v[d] * factor;
                        }
                    }
                    None => {
                        acc = Some(v.iter().map(|x| *x * factor).collect());
                    }
                }
            }
            let mut v = acc?;
            if norm(&v) < 1e-9 {
                None
            } else {
                v = normalize(&v);
                Some(v)
            }
        } else {
            self.own.as_ref().and_then(|o| o.summary())
        }
    }
}

#[inline]
fn same_source_key(ws: &[WeightedVec], i: usize, j: usize) -> bool {
    match (&ws[i].doc_key, &ws[j].doc_key) {
        (Some(a), Some(b)) => a == b,
        (None, None) => {
            ws[i].vec.len() == ws[j].vec.len()
                && ws[i]
                    .vec
                    .iter()
                    .zip(ws[j].vec.iter())
                    .all(|(x, y)| f32_eq(*x, *y))
        }
        _ => false,
    }
}

#[inline]
fn centered_norm_stats(v: &[f32], mean: &[f32]) -> (f32, f32) {
    let mut n2 = 0.0f32;
    let mut r2 = 0.0f32;
    for d in 0..v.len() {
        let m = mean.get(d).copied().unwrap_or(0.0);
        let c = v[d] - m;
        n2 += c * c;
        r2 += v[d] * v[d];
    }
    (n2.max(0.0).sqrt(), r2.max(0.0).sqrt())
}

#[inline]
fn centered_dot_u_noalloc(u: &[f32], v: &[f32], mean: &[f32]) -> f32 {
    let (cn, rn) = centered_norm_stats(v, mean);
    if cn < 1e-9 {
        if rn <= 1e-12 {
            return 0.0;
        }
        let mut uv = 0.0f32;
        for d in 0..u.len().min(v.len()) {
            uv += u[d] * v[d];
        }
        return uv / rn;
    }
    let mut num = 0.0f32;
    for d in 0..u.len().min(v.len()) {
        let m = mean.get(d).copied().unwrap_or(0.0);
        num += u[d] * (v[d] - m);
    }
    num / cn
}

#[inline]
fn centered_dot_pair_noalloc(a: &[f32], b: &[f32], mean: &[f32]) -> f32 {
    let (can, ran) = centered_norm_stats(a, mean);
    let (cbn, rbn) = centered_norm_stats(b, mean);
    let a_center = can >= 1e-9;
    let b_center = cbn >= 1e-9;
    let a_scale = if a_center {
        can
    } else if ran > 1e-12 {
        ran
    } else {
        return 0.0;
    };
    let b_scale = if b_center {
        cbn
    } else if rbn > 1e-12 {
        rbn
    } else {
        return 0.0;
    };
    let mut num = 0.0f32;
    for d in 0..a.len().min(b.len()) {
        let m = mean.get(d).copied().unwrap_or(0.0);
        let av = if a_center { a[d] - m } else { a[d] };
        let bv = if b_center { b[d] - m } else { b[d] };
        num += av * bv;
    }
    num / (a_scale * b_scale)
}

#[inline]
fn source_norm_weight(w: &WeightedVec, denom: f32) -> f32 {
    if denom <= 0.0 || !w.weight.is_finite() || w.weight <= 0.0 {
        return 0.0;
    }
    let nw = w.weight / denom;
    if nw.is_finite() && nw > 0.0 {
        nw
    } else {
        0.0
    }
}

/// No-allocation source-balanced support for one source group.
fn source_group_support(
    u: &[f32],
    ws: &[WeightedVec],
    mean: &[f32],
    denom: f32,
    rep: usize,
    only_dot: bool,
) -> Option<f32> {
    let mut total_w = 0.0f32;
    let mut count = 0usize;
    let mut du = 0.0f32;
    for i in 0..ws.len() {
        if !same_source_key(ws, rep, i) {
            continue;
        }
        let nw = source_norm_weight(&ws[i], denom);
        if nw <= 0.0 {
            continue;
        }
        total_w += nw;
        count += 1;
        du += nw * centered_dot_u_noalloc(u, &ws[i].vec, mean);
    }
    if total_w <= 0.0 || count == 0 {
        return None;
    }
    if only_dot {
        // Guard compares raw unnormalized directional alignment magnitude;
        // normalize as the centroid like pos/neg groups.
    }
    let mut norm_sq = 0.0f32;
    for i in 0..ws.len() {
        if !same_source_key(ws, rep, i) {
            continue;
        }
        let nw_i = source_norm_weight(&ws[i], denom);
        if nw_i <= 0.0 {
            continue;
        }
        norm_sq += nw_i * nw_i;
        for j in (i + 1)..ws.len() {
            if !same_source_key(ws, rep, j) {
                continue;
            }
            let nw_j = source_norm_weight(&ws[j], denom);
            if nw_j <= 0.0 {
                continue;
            }
            norm_sq += 2.0 * nw_i * nw_j * centered_dot_pair_noalloc(&ws[i].vec, &ws[j].vec, mean);
        }
    }
    let n = norm_sq.max(0.0).sqrt();
    if n <= 1e-9 {
        return None;
    }
    let source_weight = (total_w / count as f32).clamp(0.0, 1.0);
    Some((du / n).max(0.0) * source_weight)
}

fn score_operand_noalloc(data: &CartridgeData, u: &[f32], core: &CrystalCore) -> f32 {
    let mean = &data.corpus_mean;
    let max_pos = core.pos.iter().fold(0.0f32, |m, w| {
        if w.weight.is_finite() && w.weight > 0.0 {
            m.max(w.weight)
        } else {
            m
        }
    });
    let max_neg = core.neg.iter().fold(0.0f32, |m, w| {
        if w.weight.is_finite() && w.weight > 0.0 {
            m.max(w.weight)
        } else {
            m
        }
    });
    let max_guard = core.guard.iter().fold(0.0f32, |m, w| {
        if w.weight.is_finite() && w.weight > 0.0 {
            m.max(w.weight)
        } else {
            m
        }
    });

    let mut top1 = 0.0f32;
    let mut top2 = 0.0f32;
    let mut pos_groups = 0usize;
    for i in 0..core.pos.len() {
        if (0..i).any(|j| same_source_key(&core.pos, j, i)) {
            continue;
        }
        let Some(s) = source_group_support(u, &core.pos, mean, max_pos, i, false) else {
            continue;
        };
        pos_groups += 1;
        if s >= top1 {
            top2 = top1;
            top1 = s;
        } else if s > top2 {
            top2 = s;
        }
    }
    if pos_groups == 0 && core.neg.is_empty() {
        return 0.0;
    }
    let pos_mean = match pos_groups {
        0 => 0.0,
        1 => top1,
        _ => 0.5 * (top1 + top2),
    };

    let neg_denom = max_pos.max(max_neg);
    let mut neg_max = 0.0f32;
    for i in 0..core.neg.len() {
        if (0..i).any(|j| same_source_key(&core.neg, j, i)) {
            continue;
        }
        if let Some(s) = source_group_support(u, &core.neg, mean, neg_denom, i, false) {
            neg_max = neg_max.max(s);
        }
    }

    let guard_denom = max_pos.max(max_neg).max(max_guard);
    let mut guard_penalty = 0.0f32;
    for i in 0..core.guard.len() {
        if (0..i).any(|j| same_source_key(&core.guard, j, i)) {
            continue;
        }
        if let Some(s) = source_group_support(u, &core.guard, mean, guard_denom, i, true) {
            if s > top1 {
                guard_penalty = guard_penalty.max(0.25 * (s - top1));
            }
        }
    }
    pos_mean - 0.65 * neg_max - guard_penalty
}

fn score_core_noalloc(data: &CartridgeData, u: &[f32], core: &CrystalCore) -> f32 {
    if !core.sum_operands.is_empty() {
        let first = &core.sum_operands[0];
        let mut acc = score_core_noalloc(data, u, first);
        let mut acc_scale = first.outer_scale;
        for op in core.sum_operands.iter().skip(1) {
            acc = balanced_combine(
                acc,
                score_core_noalloc(data, u, op),
                acc_scale,
                op.outer_scale,
            );
            acc_scale = acc_scale.max(op.outer_scale);
        }
        finite_score(acc)
    } else {
        finite_score(score_operand_noalloc(data, u, core))
    }
}

/// Score an arbitrary normalized external embedding vector against an evaluated
/// Crystal under the given LawMode. Used by algebra-steered crawling; never
/// allocates per candidate beyond the single centered vector.
pub fn score_external_vector(
    c: &Crystal,
    data: &CartridgeData,
    raw_vec: &[f32],
    mode: LawMode,
) -> f32 {
    if raw_vec.is_empty() || data.dim == 0 || raw_vec.len() != data.dim {
        return 0.0;
    }
    let value = match mode {
        LawMode::Glas => {
            let centered = center_and_normalize(raw_vec, &data.corpus_mean);
            finite_score(score_core_noalloc(data, &centered, &c.core))
        }
        LawMode::Naive => {
            let Some(cent) = crystal_centroid(&c.core) else {
                return 0.0;
            };
            dot(raw_vec, &cent).max(0.0).clamp(0.0, 1.0)
        }
    };
    finite_score(apply_lens_outer_scale(c, value)).clamp(0.0, 1.0)
}

/// Allocation-free per-bead scoring (source-balanced, normalized, bounded).
pub fn score_bead_centered(data: &CartridgeData, bead_id: usize, core: &CrystalCore) -> f32 {
    score_core_noalloc(data, data.centered_vector(bead_id), core)
}

#[inline]
fn raw_override_probability(ov: &[f32], bead_id: usize) -> f32 {
    ov.get(bead_id)
        .copied()
        .filter(|v| !v.is_nan())
        .unwrap_or(0.0)
}

#[inline]
fn apply_lens_outer_scale(c: &Crystal, value: f32) -> f32 {
    if c.from_lens {
        let f = c.core.outer_scale;
        if f.is_finite() && f > 0.0 {
            value * f
        } else {
            value
        }
    } else {
        value
    }
}

pub fn score_crystal(c: &Crystal, data: &CartridgeData, bead_id: usize) -> f32 {
    if let Some(ov) = &c.override_scores {
        return apply_lens_outer_scale(c, raw_override_probability(ov, bead_id));
    }
    score_bead_centered(data, bead_id, &c.core)
}

pub fn score_crystal_mode(c: &Crystal, data: &CartridgeData, bead_id: usize, mode: LawMode) -> f32 {
    score_crystal_prepared_all(c, data, bead_id, mode, None)
}

/// Precomputed scorer for scanning many beads against the same crystal.
/// Mirrors `score_crystal_mode`: override scores, lens outer scale, prepared
/// centered scoring for `Glas`, and a precomputed centroid for `Naive`.
pub struct PreparedCrystalScorer<'a> {
    override_scores: Option<&'a [f32]>,
    outer_scale: Option<f32>,
    prepared: Option<PreparedCenteredCore>,
    naive_centroid: Option<Vec<f32>>,
}

impl<'a> PreparedCrystalScorer<'a> {
    pub fn new(c: &'a Crystal, data: &CartridgeData, mode: LawMode) -> Self {
        let override_scores = c.override_scores.as_deref();
        let outer_scale = if c.from_lens {
            let f = c.core.outer_scale;
            if f.is_finite() && f > 0.0 {
                Some(f)
            } else {
                None
            }
        } else {
            None
        };
        let prepared = if override_scores.is_none() && mode == LawMode::Glas {
            Some(PreparedCenteredCore::new(&c.core, &data.corpus_mean))
        } else {
            None
        };
        let naive_centroid = if override_scores.is_none() && mode == LawMode::Naive {
            crystal_centroid(&c.core)
        } else {
            None
        };
        Self {
            override_scores,
            outer_scale,
            prepared,
            naive_centroid,
        }
    }

    #[inline]
    pub fn score(&self, data: &CartridgeData, bead_id: usize) -> f32 {
        let raw = if let Some(ov) = self.override_scores {
            raw_override_probability(ov, bead_id)
        } else {
            match &self.prepared {
                Some(p) => p.score(data.centered_vector(bead_id)),
                None => match &self.naive_centroid {
                    Some(cen) => dot(data.vector(bead_id), cen).max(0.0),
                    None => 0.0,
                },
            }
        };
        match self.outer_scale {
            Some(f) => raw * f,
            None => raw,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MapCluster {
    pub index: usize,
    pub sources: Vec<String>,
    pub source_count: usize,
    pub share_percent: f32,
    pub coherence: f32,
    pub singleton: bool,
    pub external_pulls: Vec<String>,
    pub crystal: Crystal,
}

#[derive(Clone, Debug)]
pub struct MapClusterReport {
    pub total_sources: usize,
    pub cluster_count: usize,
    pub threshold: f32,
    pub neg_count: usize,
    pub clusters: Vec<MapCluster>,
}

#[derive(Clone, Debug)]
struct ClusterSource {
    vec: Vec<f32>,
    total_weight: f32,
    norm_weight: f32,
    label: String,
    doc_key: Option<String>,
    member_indices: Vec<usize>,
}

fn cluster_source_label(
    data: &CartridgeData,
    doc_key: Option<&str>,
    centered_vec: &[f32],
) -> String {
    if let Some(dk) = doc_key {
        if let Some(doc) = data.centroids.get(dk) {
            if let Some(&lead) = doc.bead_ids.first() {
                let t = data.bead(lead).title.trim();
                if !t.is_empty() {
                    return t.to_string();
                }
            }
        }
        return dk.to_string();
    }
    // Anonymous poles (notes / ephemeral text literals) have no doc_key.
    // Try to recover the human title from a matching personal note bead.
    let mean = &data.corpus_mean;
    let mut best: Option<(f32, String)> = None;
    for b in &data.beads {
        if !b.doc_key.starts_with("note:") {
            continue;
        }
        let v = center_and_normalize(data.vector(b.id), mean);
        let sim = dot(centered_vec, &v);
        if sim > 0.9995 && best.as_ref().map(|(s, _)| sim > *s).unwrap_or(true) {
            let label = if !b.title.trim().is_empty() {
                b.title.trim().to_string()
            } else if !b.snippet.trim().is_empty() {
                b.snippet.trim().to_string()
            } else {
                b.doc_key.clone()
            };
            best = Some((sim, label));
        }
    }
    best.map(|(_, l)| l).unwrap_or_else(|| "note/text".to_string())
}

fn extract_lens_cluster_sources(data: &CartridgeData, crystal: &Crystal) -> Vec<ClusterSource> {
    let Some(scores) = &crystal.override_scores else {
        return Vec::new();
    };
    let mean = &data.corpus_mean;
    let mut picks: Vec<(f32, usize)> = scores
        .iter()
        .enumerate()
        .take(data.len())
        .filter(|(_, s)| s.is_finite() && **s >= 0.50)
        .map(|(i, s)| (*s, i))
        .collect();
    picks.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut seen_docs: HashSet<String> = HashSet::new();
    let mut out: Vec<ClusterSource> = Vec::new();
    let mut max_prob = 0.0f32;
    for (prob, id) in picks {
        let dk = data.beads[id].doc_key.clone();
        if !seen_docs.insert(dk.clone()) {
            continue;
        }
        let vec = match data.centroids.get(&dk) {
            Some(doc) => center_and_normalize(&doc.vector, mean),
            None => center_and_normalize(data.vector(id), mean),
        };
        if norm(&vec) <= 1e-9 {
            continue;
        }
        max_prob = max_prob.max(prob);
        let label = cluster_source_label(data, Some(&dk), &vec);
        out.push(ClusterSource {
            vec,
            total_weight: prob.max(0.0),
            norm_weight: prob.max(0.0),
            label,
            doc_key: Some(dk),
            member_indices: Vec::new(),
        });
        if out.len() >= 40 {
            break;
        }
    }
    if max_prob > 0.0 {
        for s in out.iter_mut() {
            s.norm_weight = (s.total_weight / max_prob).clamp(0.0, 1.0);
        }
    }
    out
}

fn extract_core_cluster_sources(
    data: &CartridgeData,
    crystal: &Crystal,
) -> Vec<ClusterSource> {
    let mean = &data.corpus_mean;
    let dim = data.dim;
    let mut groups: BTreeMap<(Option<String>, Vec<u32>), (Vec<f32>, f32, Vec<usize>)> =
        BTreeMap::new();
    for (idx, w) in crystal.core.pos.iter().enumerate() {
        let raw_w = w.weight;
        if !raw_w.is_finite() || raw_w <= 0.0 {
            continue;
        }
        let centered = center_and_normalize(&w.vec, mean);
        if norm(&centered) <= 1e-9 {
            continue;
        }
        let key = source_key(w, &centered);
        let entry = groups
            .entry(key)
            .or_insert_with(|| (vec![0.0f32; dim], 0.0f32, Vec::new()));
        for d in 0..dim.min(centered.len()) {
            entry.0[d] += centered[d] * raw_w;
        }
        entry.1 += raw_w;
        entry.2.push(idx);
    }
    let mut out: Vec<ClusterSource> = Vec::new();
    let mut max_total = 0.0f32;
    for (key, (mut sum, total_w, members)) in groups {
        if total_w <= 0.0 || members.is_empty() {
            continue;
        }
        for x in sum.iter_mut() {
            *x /= total_w;
        }
        let v = normalize(&sum);
        if norm(&v) <= 1e-9 {
            continue;
        }
        max_total = max_total.max(total_w);
        let doc_key = key.0.clone();
        let label = cluster_source_label(data, doc_key.as_deref(), &v);
        out.push(ClusterSource {
            vec: v,
            total_weight: total_w,
            norm_weight: total_w,
            label,
            doc_key,
            member_indices: members,
        });
    }
    if max_total > 0.0 {
        for s in out.iter_mut() {
            s.norm_weight = (s.total_weight / max_total).clamp(0.0, 1.0);
        }
    }
    out
}

fn average_linkage_similarity(
    a: &[usize],
    b: &[usize],
    sources: &[ClusterSource],
) -> f32 {
    let mut total = 0.0f32;
    let mut pairs = 0usize;
    for &i in a {
        for &j in b {
            total += dot(&sources[i].vec, &sources[j].vec);
            pairs += 1;
        }
    }
    if pairs == 0 {
        0.0
    } else {
        total / pairs as f32
    }
}

fn cluster_internal_coherence(members: &[usize], sources: &[ClusterSource]) -> f32 {
    if members.len() < 2 {
        return 0.0;
    }
    let mut total = 0.0f32;
    let mut pairs = 0usize;
    for i in 0..members.len() {
        for j in (i + 1)..members.len() {
            total += dot(&sources[members[i]].vec, &sources[members[j]].vec);
            pairs += 1;
        }
    }
    if pairs == 0 {
        0.0
    } else {
        (total / pairs as f32).clamp(-1.0, 1.0)
    }
}

/// Deterministically cluster the positive sources of an evaluated crystal
/// using average-linkage cosine agglomerative clustering. Returns per-cluster
/// crystals (usable as ephemeral `^N` operands) plus reported statistics.
pub fn cluster_crystal(
    data: &CartridgeData,
    crystal: &Crystal,
    mode: LawMode,
    threshold: f32,
) -> MapClusterReport {
    let mut lens_mode = false;
    let mut sources = if crystal.from_lens && crystal.override_scores.is_some() {
        let lens = extract_lens_cluster_sources(data, crystal);
        if lens.is_empty() {
            extract_core_cluster_sources(data, crystal)
        } else {
            lens_mode = true;
            lens
        }
    } else {
        extract_core_cluster_sources(data, crystal)
    };
    let total_sources = sources.len();
    let neg_count = crystal.core.neg.len();
    if total_sources == 0 {
        return MapClusterReport {
            total_sources: 0,
            cluster_count: 0,
            threshold,
            neg_count,
            clusters: Vec::new(),
        };
    }
    // Ensure normalized weights are consistent even when fallback/paths differ.
    let max_w = sources
        .iter()
        .map(|s| s.total_weight)
        .fold(0.0f32, f32::max);
    if max_w > 0.0 {
        for s in sources.iter_mut() {
            s.norm_weight = (s.total_weight / max_w).clamp(0.0, 1.0);
        }
    }

    let mut groups: Vec<Vec<usize>> = (0..total_sources).map(|i| vec![i]).collect();
    loop {
        let mut best: Option<(f32, usize, usize)> = None;
        for i in 0..groups.len() {
            for j in (i + 1)..groups.len() {
                let sim = average_linkage_similarity(&groups[i], &groups[j], &sources);
                let better = match best {
                    None => true,
                    Some((bs, _, _)) => sim > bs,
                };
                if better {
                    best = Some((sim, i, j));
                }
            }
        }
        let Some((sim, i, j)) = best else {
            break;
        };
        if !sim.is_finite() || sim < threshold {
            break;
        }
        let merged = groups.remove(j);
        groups[i].extend(merged);
        groups[i].sort_unstable();
    }

    let cluster_weight = |g: &[usize]| -> f32 {
        g.iter().map(|&i| sources[i].norm_weight).sum()
    };
    let cluster_first_label = |g: &[usize]| -> String {
        g.first()
            .map(|&i| sources[i].label.clone())
            .unwrap_or_default()
    };
    groups.sort_by(|a, b| {
        b.len()
            .cmp(&a.len())
            .then_with(|| {
                cluster_weight(b)
                    .partial_cmp(&cluster_weight(a))
                    .unwrap_or(Ordering::Equal)
            })
            .then_with(|| cluster_first_label(a).cmp(&cluster_first_label(b)))
    });

    let parent_docs: HashSet<String> = sources
        .iter()
        .filter_map(|s| s.doc_key.clone())
        .collect();

    let mut clusters: Vec<MapCluster> = Vec::with_capacity(groups.len());
    for (ci, members) in groups.into_iter().enumerate() {
        let labels: Vec<String> = members.iter().map(|&i| sources[i].label.clone()).collect();
        let coherence = cluster_internal_coherence(&members, &sources);
        let share_percent = 100.0 * members.len() as f32 / total_sources as f32;

        let mut sub_core = CrystalCore::default();
        sub_core.neg = crystal.core.neg.clone();
        sub_core.guard = crystal.core.guard.clone();
        sub_core.excluded_docs = crystal.core.excluded_docs.clone();
        sub_core.year = crystal.core.year;
        if lens_mode {
            for &si in &members {
                if let Some(dk) = &sources[si].doc_key {
                    for id in data.doc_bead_ids(dk) {
                        sub_core.pos.push(WeightedVec {
                            vec: data.vector(id).to_vec(),
                            weight: 1.0,
                            doc_key: Some(dk.clone()),
                        });
                    }
                }
            }
        } else {
            let mut idxs: Vec<usize> = members
                .iter()
                .flat_map(|&si| sources[si].member_indices.iter().copied())
                .collect();
            idxs.sort_unstable();
            idxs.dedup();
            for idx in idxs {
                if let Some(w) = crystal.core.pos.get(idx) {
                    sub_core.pos.push(w.clone());
                }
            }
        }
        let crystal_out = with_peek(false, || {
            materialize_with_floor_inner(data, &sub_core, mode, None, false, TAU_FLOOR, true)
        });
        let mut pulls: Vec<String> = Vec::new();
        let mut seen_pulls: HashSet<String> = HashSet::new();
        for w in &crystal_out.witnesses {
            if parent_docs.contains(&w.doc_key) || !seen_pulls.insert(w.doc_key.clone()) {
                continue;
            }
            pulls.push(w.title.clone());
            if pulls.len() >= 2 {
                break;
            }
        }
        if pulls.len() < 2 {
            // Dense clusters can fill every witness slot with their own parent
            // documents. Re-score with all parent sources excluded so external
            // pulls are guaranteed to surface when the cartridge has any.
            let mut pull_core = sub_core.clone();
            pull_core
                .excluded_docs
                .extend(parent_docs.iter().cloned());
            let pull_crystal = with_peek(false, || {
                materialize_with_floor_inner(data, &pull_core, mode, None, false, 0.0, true)
            });
            for w in &pull_crystal.witnesses {
                if parent_docs.contains(&w.doc_key) || !seen_pulls.insert(w.doc_key.clone()) {
                    continue;
                }
                pulls.push(w.title.clone());
                if pulls.len() >= 2 {
                    break;
                }
            }
        }
        clusters.push(MapCluster {
            index: ci + 1,
            source_count: members.len(),
            singleton: members.len() == 1,
            share_percent,
            coherence,
            sources: labels,
            external_pulls: pulls,
            crystal: crystal_out,
        });
    }

    MapClusterReport {
        total_sources,
        cluster_count: clusters.len(),
        threshold,
        neg_count,
        clusters,
    }
}

fn score_crystal_prepared_all_raw(
    c: &Crystal,
    data: &CartridgeData,
    bead_id: usize,
    mode: LawMode,
    prepared: Option<&PreparedCenteredCore>,
) -> f32 {
    if let Some(ov) = &c.override_scores {
        return raw_override_probability(ov, bead_id);
    }
    match mode {
        LawMode::Glas => match prepared {
            Some(p) => p.score(data.centered_vector(bead_id)),
            None => score_bead_centered(data, bead_id, &c.core),
        },
        LawMode::Naive => match crystal_centroid(&c.core) {
            Some(cen) => dot(data.vector(bead_id), &cen).max(0.0),
            None => 0.0,
        },
    }
}

fn score_crystal_prepared_all(
    c: &Crystal,
    data: &CartridgeData,
    bead_id: usize,
    mode: LawMode,
    prepared: Option<&PreparedCenteredCore>,
) -> f32 {
    apply_lens_outer_scale(
        c,
        score_crystal_prepared_all_raw(c, data, bead_id, mode, prepared),
    )
}

fn score_crystal_prepared_lens_raw(
    c: &Crystal,
    data: &CartridgeData,
    bead_id: usize,
    mode: LawMode,
    prepared: Option<&PreparedCenteredCore>,
) -> f32 {
    if c.from_lens {
        if let Some(ov) = &c.override_scores {
            return raw_override_probability(ov, bead_id);
        }
    }
    match mode {
        LawMode::Glas => match prepared {
            Some(p) => p.score(data.centered_vector(bead_id)),
            None => score_bead_centered(data, bead_id, &c.core),
        },
        LawMode::Naive => match crystal_centroid(&c.core) {
            Some(cen) => dot(data.vector(bead_id), &cen).max(0.0),
            None => 0.0,
        },
    }
}

fn score_crystal_prepared_lens(
    c: &Crystal,
    data: &CartridgeData,
    bead_id: usize,
    mode: LawMode,
    prepared: Option<&PreparedCenteredCore>,
) -> f32 {
    apply_lens_outer_scale(
        c,
        score_crystal_prepared_lens_raw(c, data, bead_id, mode, prepared),
    )
}

fn core_references_doc(core: &CrystalCore, doc_key: &str) -> bool {
    core.pos
        .iter()
        .chain(core.neg.iter())
        .any(|w| w.doc_key.as_deref() == Some(doc_key))
}

fn is_unreferenced_note(bead: &Bead, core: &CrystalCore) -> bool {
    bead.doc_key.starts_with("note:") && !core_references_doc(core, &bead.doc_key)
}

fn is_unreferenced_note_any(bead: &Bead, cores: &[&CrystalCore]) -> bool {
    bead.doc_key.starts_with("note:")
        && !cores
            .iter()
            .any(|c| core_references_doc(c, &bead.doc_key))
}

fn allowed_by_core(bead: &Bead, core: &CrystalCore) -> bool {
    if core.excluded_docs.contains(&bead.doc_key) {
        return false;
    }
    // Cultivated personal notes remain accessible through symbols, explicit
    // references and provenance, but never dominate unrelated discovery.
    if is_unreferenced_note(bead, core) {
        return false;
    }
    if let Some((lo, hi)) = core.year {
        match bead.year {
            Some(y) if y >= lo && y <= hi => true,
            _ => false,
        }
    } else {
        true
    }
}

pub fn materialize(
    data: &CartridgeData,
    core: &CrystalCore,
    mode: LawMode,
    override_scores: Option<&[f32]>,
    is_probe: bool,
) -> Crystal {
    materialize_with_floor(data, core, mode, override_scores, is_probe, TAU_FLOOR)
}

fn materialize_with_floor(
    data: &CartridgeData,
    core: &CrystalCore,
    mode: LawMode,
    override_scores: Option<&[f32]>,
    is_probe: bool,
    floor: f32,
) -> Crystal {
    materialize_with_floor_inner(data, core, mode, override_scores, is_probe, floor, false)
}

#[allow(clippy::too_many_arguments)]
fn materialize_with_floor_inner(
    data: &CartridgeData,
    core: &CrystalCore,
    mode: LawMode,
    override_scores: Option<&[f32]>,
    is_probe: bool,
    floor: f32,
    allow_single: bool,
) -> Crystal {
    let naive_centroid = if mode == LawMode::Naive && override_scores.is_none() {
        crystal_centroid(core)
    } else {
        None
    };
    let prepared = if mode == LawMode::Glas && override_scores.is_none() {
        Some(PreparedCenteredCore::new(core, &data.corpus_mean))
    } else {
        None
    };
    let n = data.len();
    let collect_peek = collect_peek_enabled();
    let mut max_score = 0.0f32;
    let mut candidates: Vec<(f32, usize)> = Vec::new();
    // Bounded inline top-3 distinct-doc buffer; avoids N-element allocation
    // and O(N log N) sort for :peek.
    let mut peek_best: Vec<(f32, usize)> = Vec::with_capacity(3);
    for i in 0..n {
        let bead = &data.beads[i];
        if !allowed_by_core(bead, core) {
            continue;
        }
        let s = if let Some(ov) = override_scores {
            let raw = raw_override_probability(ov, i);
            if core.outer_scale.is_finite() && core.outer_scale > 0.0 {
                raw * core.outer_scale
            } else {
                raw
            }
        } else if mode == LawMode::Naive {
            match &naive_centroid {
                Some(c) => dot(data.vector(i), c).max(0.0),
                None => 0.0,
            }
        } else if let Some(p) = &prepared {
            p.score(data.centered_vector(i))
        } else {
            score_bead_centered(data, i, core)
        };
        let s = if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 };
        if s > max_score {
            max_score = s;
        }
        if collect_peek {
            let existing = peek_best
                .iter()
                .position(|(_, j)| data.beads[*j].doc_key == bead.doc_key);
            let mut changed = false;
            if let Some(pos) = existing {
                let old = peek_best[pos];
                if s > old.0 || (s == old.0 && i < old.1) {
                    peek_best[pos] = (s, i);
                    changed = true;
                }
            } else if peek_best.len() < 3 {
                peek_best.push((s, i));
                changed = true;
            } else {
                let worst = *peek_best.last().unwrap();
                if s > worst.0 || (s == worst.0 && i < worst.1) {
                    *peek_best.last_mut().unwrap() = (s, i);
                    changed = true;
                }
            }
            if changed {
                peek_best.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap_or(Ordering::Equal)
                        .then_with(|| a.1.cmp(&b.1))
                });
            }
        }
        if s >= floor {
            candidates.push((s, i));
        }
    }
    candidates.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut seen: HashSet<String> = HashSet::new();
    let mut distinct: Vec<(f32, usize)> = Vec::new();
    for (s, i) in candidates {
        let dk = &data.beads[i].doc_key;
        if seen.insert(dk.clone()) {
            distinct.push((s, i));
        }
    }

    let peek: Vec<ScoredBead> = peek_best
        .into_iter()
        .map(|(s, i)| {
            let b = &data.beads[i];
            ScoredBead {
                bead_id: i,
                doc_key: b.doc_key.clone(),
                title: b.title.clone(),
                year: b.year,
                section: b.section.clone(),
                score: s,
                snippet: b.snippet.clone(),
            }
        })
        .collect();

    let coh_n = distinct.len().min(5);
    let mut coherence = 0.0f32;
    if coh_n >= 2 {
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        for a in 0..coh_n {
            for b in (a + 1)..coh_n {
                sum += dot(data.vector(distinct[a].1), data.vector(distinct[b].1));
                cnt += 1;
            }
        }
        coherence = sum / cnt as f32;
    }

    // MMR diversification over distinct-source candidates.
    let mut remaining = distinct.clone();
    let mut selected: Vec<(f32, usize)> = Vec::new();
    while selected.len() < WITNESS_LIMIT && !remaining.is_empty() {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (idx, (s, i)) in remaining.iter().enumerate() {
            let max_sim = selected
                .iter()
                .map(|(_, j)| dot(data.vector(*i), data.vector(*j)))
                .fold(f32::NEG_INFINITY, f32::max);
            let sim = if max_sim.is_finite() { max_sim } else { 0.0 };
            let val = MMR_LAMBDA * *s - (1.0 - MMR_LAMBDA) * sim;
            if val > best_val {
                best_val = val;
                best_idx = idx;
            }
        }
        let picked = remaining.remove(best_idx);
        selected.push(picked);
    }

    let mut witnesses: Vec<ScoredBead> = selected
        .iter()
        .map(|(s, i)| {
            let b = &data.beads[*i];
            ScoredBead {
                bead_id: *i,
                doc_key: b.doc_key.clone(),
                title: b.title.clone(),
                year: b.year,
                section: b.section.clone(),
                score: *s,
                snippet: b.snippet.clone(),
            }
        })
        .collect();

    let n_distinct = distinct.len();
    let outcome = if is_probe {
        Outcome::Named {
            title: witnesses
                .first()
                .map(|w| w.title.clone())
                .unwrap_or_else(|| "boundary".to_string()),
            fit: max_score,
            coherence,
        }
    } else if n_distinct == 0 || max_score < floor {
        Outcome::Empty { max_score }
    } else if max_score >= TAU_NAMED
        && (n_distinct >= 2 || allow_single)
        && (coherence >= COHERENCE_MIN || allow_single)
    {
        Outcome::Named {
            title: witnesses
                .first()
                .map(|w| w.title.clone())
                .unwrap_or_else(|| "crystal".to_string()),
            fit: max_score,
            coherence,
        }
    } else if (n_distinct >= 2 || allow_single) && (coherence >= COHERENCE_MIN || allow_single) {
        Outcome::Unnamed {
            fit: max_score,
            coherence,
        }
    } else {
        Outcome::Empty { max_score }
    };

    if matches!(outcome, Outcome::Empty { .. }) && !is_probe {
        witnesses.clear();
    }

    Crystal {
        core: core.clone(),
        witnesses,
        outcome,
        max_score,
        override_scores: override_scores.map(|s| s.to_vec()),
        peek,
        is_probe,
        from_lens: false,
    }
}

pub fn materialize_core(data: &CartridgeData, core: &CrystalCore, mode: LawMode) -> Crystal {
    materialize(data, core, mode, None, false)
}

pub fn empty_crystal(data: &CartridgeData, mode: LawMode) -> Crystal {
    materialize_core(data, &CrystalCore::default(), mode)
}

pub fn doc_core(data: &CartridgeData, doc_key: &str) -> CrystalCore {
    let mut core = CrystalCore::default();
    if let Some(c) = data.centroids.get(doc_key) {
        for id in &c.bead_ids {
            core.pos.push(WeightedVec {
                vec: data.vector(*id).to_vec(),
                weight: 1.0,
                doc_key: Some(doc_key.to_string()),
            });
        }
    }
    core
}

pub fn doc_crystal(data: &CartridgeData, doc_key: &str, mode: LawMode) -> Crystal {
    materialize_core(data, &doc_core(data, doc_key), mode)
}

pub fn bead_candle_core(data: &CartridgeData, bead_id: usize) -> CrystalCore {
    let mut core = CrystalCore::default();
    if bead_id < data.len() {
        core.pos.push(WeightedVec {
            vec: data.vector(bead_id).to_vec(),
            weight: 1.0,
            doc_key: Some(data.beads[bead_id].doc_key.clone()),
        });
    }
    core
}

pub fn bead_crystal(data: &CartridgeData, bead_id: usize, mode: LawMode) -> Crystal {
    materialize_core(data, &bead_candle_core(data, bead_id), mode)
}

fn naive_combine(
    data: &CartridgeData,
    a: &Crystal,
    b: &Crystal,
    op: BinOpNaive,
) -> Crystal {
    let ca = crystal_centroid(&a.core);
    let cb = crystal_centroid(&b.core);
    let result = match op {
        BinOpNaive::Add => match (ca, cb) {
            (Some(x), Some(y)) => {
                let s: Vec<f32> = x.iter().zip(y.iter()).map(|(u, v)| u + v).collect();
                normalize(&s)
            }
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => return empty_crystal(data, LawMode::Naive),
        },
        BinOpNaive::Sub => match (ca, cb) {
            (Some(x), Some(y)) => {
                let s: Vec<f32> = x.iter().zip(y.iter()).map(|(u, v)| u - v).collect();
                normalize(&s)
            }
            (Some(x), None) => x,
            _ => return empty_crystal(data, LawMode::Naive),
        },
        BinOpNaive::And => match (ca, cb) {
            (Some(x), Some(y)) => {
                if dot(&x, &y) < TAU_MIN {
                    return empty_crystal(data, LawMode::Naive);
                }
                let s: Vec<f32> = x.iter().zip(y.iter()).map(|(u, v)| u + v).collect();
                normalize(&s)
            }
            _ => return empty_crystal(data, LawMode::Naive),
        },
    };
    let mut core = CrystalCore::default();
    core.pos.push(WeightedVec {
        vec: result,
        weight: 1.0,
        doc_key: None,
    });
    core.excluded_docs = a
        .core
        .excluded_docs
        .union(&b.core.excluded_docs)
        .cloned()
        .collect();
    core.year = intersect_year(a.core.year, b.core.year);
    materialize_core(data, &core, LawMode::Naive)
}

enum BinOpNaive {
    Add,
    Sub,
    And,
}

/// Balanced addition in `LawMode::Glas`.
///
/// Each operand is source-balanced internally, then combined with
/// `(max(sa, sb) + 0.25 * min(sa, sb)) / 1.25`. Outer expression factors
/// (`2 * A`) are normalized to their relative ratio before combining, so a
/// global rescale of the whole expression leaves results unchanged while
/// `2 * A + B` differs from `A + 2 * B`. Nested sums compose as a binary tree:
/// `(A + B) + C` gives the `A + B` group and `C` equal initial influence.
pub fn add(data: &CartridgeData, a: &Crystal, b: &Crystal, mode: LawMode) -> Crystal {
    if mode == LawMode::Naive {
        return naive_combine(data, a, b, BinOpNaive::Add);
    }
    let mut core = CrystalCore::default();
    // Merged provenance view for downstream filters, subtraction and aliases.
    core.pos.extend(a.core.pos.iter().cloned());
    core.pos.extend(b.core.pos.iter().cloned());
    core.neg.extend(a.core.neg.iter().cloned());
    core.neg.extend(b.core.neg.iter().cloned());
    core.guard.extend(a.core.guard.iter().cloned());
    core.guard.extend(b.core.guard.iter().cloned());
    // The scoring tree preserves operand identity and explicit outer factors.
    core.sum_operands = vec![a.core.clone(), b.core.clone()];
    core.excluded_docs = a
        .core
        .excluded_docs
        .union(&b.core.excluded_docs)
        .cloned()
        .collect();
    core.year = intersect_year(a.core.year, b.core.year);
    materialize_core(data, &core, mode)
}

pub fn orthonormal_basis(vectors: &[WeightedVec], max: usize) -> Vec<Vec<f32>> {
    let mut basis: Vec<Vec<f32>> = Vec::new();
    for w in vectors {
        let mut v = normalize(&w.vec);
        if norm(&v) < 1e-9 {
            continue;
        }
        for q in &basis {
            let d = dot(&v, q);
            for i in 0..v.len() {
                v[i] -= d * q[i];
            }
        }
        let n = norm(&v);
        if n > 1e-6 {
            for x in v.iter_mut() {
                *x /= n;
            }
            basis.push(v);
            if basis.len() >= max {
                break;
            }
        }
    }
    basis
}

pub fn project_orthogonal(v: &[f32], basis: &[Vec<f32>]) -> Option<Vec<f32>> {
    let mut out = v.to_vec();
    for q in basis {
        let d = dot(&out, q);
        for i in 0..out.len() {
            out[i] -= d * q[i];
        }
    }
    let n = norm(&out);
    if n < 1e-5 {
        None
    } else {
        Some(out.into_iter().map(|x| x / n).collect())
    }
}

fn orthonormal_basis_from_vectors(vectors: &[Vec<f32>], max: usize) -> Vec<Vec<f32>> {
    let mut basis: Vec<Vec<f32>> = Vec::new();
    for v in vectors {
        let mut u = normalize(v);
        if norm(&u) < 1e-9 {
            continue;
        }
        for q in &basis {
            let d = dot(&u, q);
            for i in 0..u.len() {
                u[i] -= d * q[i];
            }
        }
        let n = norm(&u);
        if n > 1e-6 {
            for x in u.iter_mut() {
                *x /= n;
            }
            basis.push(u);
            if basis.len() >= max {
                break;
            }
        }
    }
    basis
}

/// Build an orthonormal basis in centered space across distinct sources in
/// `core.pos`: one centroid per `doc_key` (so multi-chunk works such as `me`
/// contribute every constituent work) plus every `doc_key: None` pole.
fn centered_source_basis(core: &CrystalCore, mean: &[f32], max: usize) -> Vec<Vec<f32>> {
    let dim = core
        .pos
        .first()
        .map(|w| w.vec.len())
        .or_else(|| core.neg.first().map(|w| w.vec.len()))
        .unwrap_or(0);
    if dim == 0 {
        return Vec::new();
    }
    let mut doc_order: Vec<String> = Vec::new();
    let mut doc_acc: HashMap<String, (Vec<f32>, f32)> = HashMap::new();
    let mut none_vecs: Vec<Vec<f32>> = Vec::new();
    for w in &core.pos {
        let weight = w.weight.max(0.0);
        if weight <= 0.0 {
            continue;
        }
        if let Some(dk) = &w.doc_key {
            let entry = doc_acc.entry(dk.clone()).or_insert_with(|| {
                doc_order.push(dk.clone());
                (vec![0.0f32; dim], 0.0f32)
            });
            for d in 0..dim.min(w.vec.len()) {
                entry.0[d] += w.vec[d] * weight;
            }
            entry.1 += weight;
        } else {
            let v = center_and_normalize(&w.vec, mean);
            if norm(&v) > 1e-6 {
                none_vecs.push(v);
            }
        }
    }
    let mut candidates: Vec<Vec<f32>> = Vec::new();
    for dk in doc_order {
        if let Some((sum, total)) = doc_acc.get(&dk) {
            if *total > 0.0 {
                let avg: Vec<f32> = sum.iter().map(|x| *x / *total).collect();
                let c = center_and_normalize(&avg, mean);
                if norm(&c) > 1e-6 {
                    candidates.push(c);
                }
            }
        }
    }
    // Distinct doc_key sources first, then anonymous/note-style poles.
    candidates.extend(none_vecs);
    orthonormal_basis_from_vectors(&candidates, max)
}

pub fn subtract(data: &CartridgeData, a: &Crystal, b: &Crystal, mode: LawMode) -> Crystal {
    if mode == LawMode::Naive {
        return naive_combine(data, a, b, BinOpNaive::Sub);
    }
    let mean = &data.corpus_mean;
    // Reject B in centered space across every distinct source in B, not only
    // the first six chunks in insertion order.
    let basis = centered_source_basis(&b.core, mean, 12);
    let mut core = CrystalCore::default();
    if basis.is_empty() {
        core.pos.extend(a.core.pos.iter().cloned());
    } else {
        for p in &a.core.pos {
            let ac = center_and_normalize(&p.vec, mean);
            if let Some(pp) = project_orthogonal(&ac, &basis) {
                // Store mean + proj so centered scoring recovers `pp` exactly.
                let mut raw = vec![0.0f32; pp.len()];
                for d in 0..pp.len() {
                    raw[d] = mean.get(d).copied().unwrap_or(0.0) + pp[d];
                }
                core.pos.push(WeightedVec {
                    vec: raw,
                    weight: p.weight,
                    doc_key: p.doc_key.clone(),
                });
            }
        }
    }
    core.neg.extend(a.core.neg.iter().cloned());
    core.outer_scale = a.core.outer_scale;
    // Orthogonal rejection already removed B's direction in centered space;
    // keep only a directional guard penalized if a candidate aligns more with
    // B than with the remaining positive A direction.
    core.guard.extend(b.core.pos.iter().cloned());
    let mut excluded = a
        .core
        .excluded_docs
        .union(&b.core.excluded_docs)
        .cloned()
        .collect::<BTreeSet<_>>();
    for d in crystal_doc_keys(b) {
        excluded.insert(d);
    }
    core.excluded_docs = excluded;
    core.year = a.core.year.or(b.core.year);
    materialize_core(data, &core, mode)
}

pub fn harmonic(data: &CartridgeData, a: &Crystal, b: &Crystal, mode: LawMode) -> Crystal {
    if mode == LawMode::Naive {
        return naive_combine(data, a, b, BinOpNaive::And);
    }
    let n = data.len();
    let mut scores = vec![0.0f32; n];
    let mut excluded = a
        .core
        .excluded_docs
        .union(&b.core.excluded_docs)
        .cloned()
        .collect::<BTreeSet<_>>();
    // Harmonic resonance does not inherently exclude, but preserve parent filters.
    let year = intersect_year(a.core.year, b.core.year);
    let mut core = CrystalCore::default();
    let mut picks: Vec<(f32, usize)> = Vec::new();
    let prep_a = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&a.core, &data.corpus_mean))
    } else {
        None
    };
    let prep_b = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&b.core, &data.corpus_mean))
    } else {
        None
    };
    for i in 0..n {
        let bead = &data.beads[i];
        if excluded.contains(&bead.doc_key) {
            continue;
        }
        if is_unreferenced_note_any(bead, &[&a.core, &b.core]) {
            continue;
        }
        if let Some((lo, hi)) = year {
            match bead.year {
                Some(y) if y >= lo && y <= hi => {}
                _ => continue,
            }
        }
        let mut ra = score_crystal_prepared_all_raw(a, data, i, mode, prep_a.as_ref());
        let mut rb = score_crystal_prepared_all_raw(b, data, i, mode, prep_b.as_ref());
        if mode == LawMode::Glas {
            let fa = if a.core.outer_scale.is_finite() && a.core.outer_scale > 0.0 {
                a.core.outer_scale
            } else {
                1.0
            };
            let fb = if b.core.outer_scale.is_finite() && b.core.outer_scale > 0.0 {
                b.core.outer_scale
            } else {
                1.0
            };
            let m = fa.max(fb);
            ra = finite_score(ra * (fa / m));
            rb = finite_score(rb * (fb / m));
        }
        let raw_positive = |c: &Crystal| {
            c.from_lens
                || c.core.pos.is_empty()
                || c.core
                    .pos
                    .iter()
                    .any(|p| dot(data.vector(i), &p.vec) > 0.0)
        };
        if ra > TAU_MIN && rb > TAU_MIN && raw_positive(a) && raw_positive(b) {
            let s = (2.0 * ra * rb / (ra + rb)).clamp(0.0, 1.0);
            scores[i] = s;
            if s >= TAU_FLOOR {
                picks.push((s, i));
            }
        }
    }
    picks.sort_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
    });
    let mut seen = HashSet::new();
    for (_s, i) in picks {
        let dk = &data.beads[i].doc_key;
        if seen.insert(dk.clone()) {
            core.pos.push(WeightedVec {
                vec: data.vector(i).to_vec(),
                weight: 1.0,
                doc_key: Some(dk.clone()),
            });
            if seen.len() >= 6 {
                break;
            }
        }
    }
    core.neg.extend(a.core.neg.iter().cloned());
    core.neg.extend(b.core.neg.iter().cloned());
    core.guard.extend(a.core.guard.iter().cloned());
    core.guard.extend(b.core.guard.iter().cloned());
    core.excluded_docs = std::mem::take(&mut excluded);
    core.year = year;
    materialize(data, &core, mode, Some(&scores), false)
}

/// Per-solve cache of corpus-wide ranking tables for `A >> B` horizons.
/// Keyed by the exact content of B (core, witnesses, lens overrides, law mode)
/// so every solve candidate that evaluates the same constant `B` scans the
/// 90k-bead corpus once instead of once per candidate.
#[derive(Default)]
pub struct HorizonCache {
    entries: Mutex<HashMap<u64, Arc<CachedHorizon>>>,
}

struct CachedHorizon {
    /// `(rank score, bead_id)` sorted by score desc then bead id asc. Only
    /// B-intrinsic filters (unreferenced notes, `B.core.year`) are applied;
    /// per-candidate `exclude_docs` are filtered when the horizon is built.
    ranked: Vec<(f32, usize)>,
    /// `score_crystal_centered_mode(b, data, id, mode, Some(prep_b))` for
    /// every bead (empty in `LawMode::Naive`, where the loop uses a centroid).
    inner: Vec<f32>,
}

impl HorizonCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.lock().map(|m| m.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn get_or_build(
        &self,
        data: &CartridgeData,
        b: &Crystal,
        mode: LawMode,
    ) -> Arc<CachedHorizon> {
        let key = crystal_cache_fingerprint(b, mode);
        if let Ok(map) = self.entries.lock() {
            if let Some(found) = map.get(&key) {
                return Arc::clone(found);
            }
        }
        let built = Arc::new(build_cached_horizon(data, b, mode));
        if let Ok(mut map) = self.entries.lock() {
            map.insert(key, Arc::clone(&built));
        }
        built
    }
}

#[inline]
fn hc_fold(h: &mut u64, v: u64) {
    *h ^= v;
    *h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    *h = h.rotate_left(27);
}

fn hc_bytes(h: &mut u64, bytes: &[u8]) {
    let mut i = 0;
    while i + 8 <= bytes.len() {
        let mut chunk = [0u8; 8];
        chunk.copy_from_slice(&bytes[i..i + 8]);
        hc_fold(h, u64::from_le_bytes(chunk));
        i += 8;
    }
    let mut tail: u64 = bytes.len() as u64;
    while i < bytes.len() {
        tail = tail.wrapping_mul(257).wrapping_add(bytes[i] as u64);
        i += 1;
    }
    hc_fold(h, tail);
}

fn hc_f32_slice(h: &mut u64, vals: &[f32]) {
    hc_fold(h, vals.len() as u64);
    for &v in vals {
        let bits = if v.is_nan() { f32::NAN.to_bits() } else { v.to_bits() };
        hc_fold(h, bits as u64);
    }
}

fn hc_weighted_vecs(h: &mut u64, list: &[WeightedVec]) {
    hc_fold(h, list.len() as u64);
    for w in list {
        let wbits = if w.weight.is_nan() {
            f32::NAN.to_bits()
        } else {
            w.weight.to_bits()
        };
        hc_fold(h, wbits as u64);
        match &w.doc_key {
            Some(dk) => {
                hc_fold(h, 1);
                hc_bytes(h, dk.as_bytes());
            }
            None => hc_fold(h, 0),
        }
        hc_f32_slice(h, &w.vec);
    }
}

fn hc_core(h: &mut u64, core: &CrystalCore) {
    hc_weighted_vecs(h, &core.pos);
    hc_weighted_vecs(h, &core.neg);
    hc_weighted_vecs(h, &core.guard);
    hc_fold(h, core.excluded_docs.len() as u64);
    for dk in &core.excluded_docs {
        hc_bytes(h, dk.as_bytes());
        hc_fold(h, 0xff);
    }
    match core.year {
        None => hc_fold(h, 0xdead_beef),
        Some((lo, hi)) => {
            hc_fold(h, 1);
            hc_fold(h, lo as i64 as u64);
            hc_fold(h, hi as i64 as u64);
        }
    }
    let sbits = if core.outer_scale.is_nan() {
        f32::NAN.to_bits()
    } else {
        core.outer_scale.to_bits()
    };
    hc_fold(h, sbits as u64);
    hc_fold(h, core.sum_operands.len() as u64);
    for op in &core.sum_operands {
        hc_core(h, op);
    }
}

fn crystal_cache_fingerprint(b: &Crystal, mode: LawMode) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    hc_fold(
        &mut h,
        match mode {
            LawMode::Glas => 1,
            LawMode::Naive => 2,
        },
    );
    hc_core(&mut h, &b.core);
    hc_fold(&mut h, b.from_lens as u64);
    match &b.override_scores {
        None => hc_fold(&mut h, 0),
        Some(ov) => {
            hc_fold(&mut h, 1);
            hc_f32_slice(&mut h, ov);
        }
    }
    hc_fold(&mut h, b.witnesses.len() as u64);
    for w in &b.witnesses {
        hc_fold(&mut h, w.bead_id as u64);
        hc_bytes(&mut h, w.doc_key.as_bytes());
    }
    h
}

fn build_cached_horizon(data: &CartridgeData, b: &Crystal, mode: LawMode) -> CachedHorizon {
    let n = data.len();
    let prep_b = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&b.core, &data.corpus_mean))
    } else {
        None
    };
    let centroid = if mode == LawMode::Naive {
        crystal_centroid(&b.core)
    } else {
        None
    };
    let mut ranked: Vec<(f32, usize)> = Vec::with_capacity(n);
    let mut inner: Vec<f32> = if mode == LawMode::Glas {
        vec![0.0; n]
    } else {
        Vec::new()
    };
    for i in 0..n {
        // Geometry score once; both ranking (`score_crystal_prepared_all`) and
        // the inner loop (`score_crystal_centered_mode`) share it unless a
        // lens override score applies.
        let geo = match mode {
            LawMode::Glas => prep_b
                .as_ref()
                .map(|p| p.score(data.centered_vector(i)))
                .unwrap_or_else(|| score_bead_centered(data, i, &b.core)),
            LawMode::Naive => centroid
                .as_ref()
                .map(|cen| dot(data.vector(i), cen).max(0.0))
                .unwrap_or(0.0),
        };
        let rank_raw = match &b.override_scores {
            Some(ov) => raw_override_probability(ov, i),
            None => geo,
        };
        let rank_score = apply_lens_outer_scale(b, rank_raw);
        if mode == LawMode::Glas {
            let inner_raw = if b.from_lens {
                match &b.override_scores {
                    Some(ov) => raw_override_probability(ov, i),
                    None => geo,
                }
            } else {
                geo
            };
            inner[i] = apply_lens_outer_scale(b, inner_raw);
        }
        let bead = &data.beads[i];
        if is_unreferenced_note(bead, &b.core) {
            continue;
        }
        if let Some((lo, hi)) = b.core.year {
            match bead.year {
                Some(y) if y >= lo && y <= hi => {}
                _ => continue,
            }
        }
        ranked.push((rank_score, i));
    }
    ranked.sort_unstable_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
    });
    CachedHorizon { ranked, inner }
}

fn horizon_beads_from_cache(
    data: &CartridgeData,
    b: &Crystal,
    exclude_docs: &BTreeSet<String>,
    cached: &CachedHorizon,
) -> Vec<usize> {
    let n = data.len();
    let mut include: Vec<usize> = Vec::with_capacity(HORIZON_LIMIT + 64);
    let mut top_ids: Vec<usize> = Vec::with_capacity(6);
    let need_top = b.witnesses.is_empty();
    for &(_, i) in &cached.ranked {
        let bead = &data.beads[i];
        if exclude_docs.contains(&bead.doc_key) {
            continue;
        }
        if include.len() < HORIZON_LIMIT {
            include.push(i);
        }
        if need_top && top_ids.len() < 6 {
            top_ids.push(i);
        }
        if include.len() >= HORIZON_LIMIT && (!need_top || top_ids.len() >= 6) {
            break;
        }
    }
    let mut link_sources: Vec<usize> = Vec::new();
    let mut seen_src = HashSet::new();
    if !b.witnesses.is_empty() {
        for w in &b.witnesses {
            for id in data.doc_bead_ids(&w.doc_key) {
                if seen_src.insert(id) {
                    link_sources.push(id);
                }
            }
            if seen_src.insert(w.bead_id) {
                link_sources.push(w.bead_id);
            }
        }
    } else {
        for id in top_ids {
            if seen_src.insert(id) {
                link_sources.push(id);
            }
        }
    }
    for id in link_sources {
        for l in data.out_links(id) {
            if l.to_id < n && !exclude_docs.contains(&data.beads[l.to_id].doc_key) {
                include.push(l.to_id);
            }
        }
        for l in data.in_links(id) {
            if l.from_id < n && !exclude_docs.contains(&data.beads[l.from_id].doc_key) {
                include.push(l.from_id);
            }
        }
    }
    include.sort_unstable();
    include.dedup();
    include
}

fn horizon_beads(
    data: &CartridgeData,
    b: &Crystal,
    exclude_docs: &BTreeSet<String>,
    mode: LawMode,
) -> Vec<usize> {
    let n = data.len();
    let mut scored: Vec<(f32, usize)> = Vec::new();
    let prep_b = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&b.core, &data.corpus_mean))
    } else {
        None
    };
    for i in 0..n {
        let bead = &data.beads[i];
        if exclude_docs.contains(&bead.doc_key) {
            continue;
        }
        if is_unreferenced_note(bead, &b.core) {
            continue;
        }
        if let Some((lo, hi)) = b.core.year {
            match bead.year {
                Some(y) if y >= lo && y <= hi => {}
                _ => continue,
            }
        }
        let s = score_crystal_prepared_all(b, data, i, mode, prep_b.as_ref());
        scored.push((s, i));
    }
    let cmp = |x: &(f32, usize), y: &(f32, usize)| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
    };
    let keep = HORIZON_LIMIT.min(scored.len());
    if scored.len() > keep {
        scored.select_nth_unstable_by(keep, cmp);
        scored.truncate(keep);
    }
    scored.sort_unstable_by(cmp);
    let mut include: Vec<usize> = scored.iter().map(|(_, i)| *i).collect();

    // 1-hop links of B's witnesses (or top cone beads when B is unnamed/silent).
    let mut link_sources: Vec<usize> = Vec::new();
    let mut seen_src = HashSet::new();
    if !b.witnesses.is_empty() {
        for w in &b.witnesses {
            for id in data.doc_bead_ids(&w.doc_key) {
                if seen_src.insert(id) {
                    link_sources.push(id);
                }
            }
            if seen_src.insert(w.bead_id) {
                link_sources.push(w.bead_id);
            }
        }
    } else {
        for id in scored.iter().take(6).map(|(_, i)| *i) {
            if seen_src.insert(id) {
                link_sources.push(id);
            }
        }
    }
    for id in link_sources {
        for l in data.out_links(id) {
            if l.to_id < n && !exclude_docs.contains(&data.beads[l.to_id].doc_key) {
                include.push(l.to_id);
            }
        }
        for l in data.in_links(id) {
            if l.from_id < n && !exclude_docs.contains(&data.beads[l.from_id].doc_key) {
                include.push(l.from_id);
            }
        }
    }
    include.sort_unstable();
    include.dedup();
    include
}

fn top_core_pos_from_scores(
    data: &CartridgeData,
    scores: &[f32],
    core: &mut CrystalCore,
    max_items: usize,
) {
    let mut picks: Vec<(f32, usize)> = scores
        .iter()
        .enumerate()
        .filter(|(_, s)| **s >= TAU_FLOOR)
        .map(|(i, s)| (*s, i))
        .collect();
    picks.sort_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
    });
    let mut seen = HashSet::new();
    for (_s, i) in picks {
        let dk = &data.beads[i].doc_key;
        if seen.insert(dk.clone()) {
            core.pos.push(WeightedVec {
                vec: data.vector(i).to_vec(),
                weight: 1.0,
                // Derived witnesses are not input documents; keep them out of
                // crystal_doc_keys so downstream moves do not self-exclude.
                doc_key: None,
            });
            let _ = dk;
            if seen.len() >= max_items {
                break;
            }
        }
    }
}

fn score_crystal_centered_mode(
    c: &Crystal,
    data: &CartridgeData,
    bead_id: usize,
    mode: LawMode,
    prepared: Option<&PreparedCenteredCore>,
) -> f32 {
    score_crystal_prepared_lens(c, data, bead_id, mode, prepared)
}

pub fn shuffle_crystal(
    data: &CartridgeData,
    a: &Crystal,
    b: &Crystal,
    mode: LawMode,
) -> Crystal {
    shuffle_crystal_with_cache(data, a, b, mode, None)
}

pub fn shuffle_crystal_with_cache(
    data: &CartridgeData,
    a: &Crystal,
    b: &Crystal,
    mode: LawMode,
    cache: Option<&HorizonCache>,
) -> Crystal {
    let n = data.len();
    let mut exclude = BTreeSet::new();
    for d in crystal_doc_keys(a) {
        exclude.insert(d);
    }
    for d in &a.core.excluded_docs {
        exclude.insert(d.clone());
    }
    let mut scores = vec![0.0f32; n];
    let mut core = CrystalCore::default();
    // Exclusions are scoped to this move's horizon; do not poison future moves
    // with stale exclusions. Excluded candidates score 0 here anyway.
    core.excluded_docs = BTreeSet::new();
    core.year = a.core.year.or(b.core.year);

    let cached = cache.map(|c| c.get_or_build(data, b, mode));
    let horizon = match &cached {
        Some(c) => horizon_beads_from_cache(data, b, &exclude, c),
        None => horizon_beads(data, b, &exclude, mode),
    };
    let prep_b = if cached.is_none() && mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&b.core, &data.corpus_mean))
    } else {
        None
    };

    match mode {
        LawMode::Naive => {
            let a_cent = match crystal_centroid(&a.core) {
                Some(c) => c,
                None => return empty_crystal(data, mode),
            };
            for i in horizon {
                let bead = &data.beads[i];
                if exclude.contains(&bead.doc_key) {
                    continue;
                }
                scores[i] = dot(data.vector(i), &a_cent).max(0.0);
            }
            top_core_pos_from_scores(data, &scores, &mut core, 6);
        }
        LawMode::Glas => {
            let prep_a = PreparedCenteredCore::new(&a.core, &data.corpus_mean);
            for i in horizon {
                let bead = &data.beads[i];
                if exclude.contains(&bead.doc_key) {
                    continue;
                }
                let rb = match &cached {
                    Some(c) => c.inner[i],
                    None => score_crystal_centered_mode(b, data, i, mode, prep_b.as_ref()),
                }
                .max(0.0);
                let ra = score_crystal_centered_mode(a, data, i, mode, Some(&prep_a)).max(0.0);
                if rb > TAU_MIN && ra > TAU_MIN {
                    scores[i] = 2.0 * ra * rb / (ra + rb);
                }
            }
            top_core_pos_from_scores(data, &scores, &mut core, 6);
        }
    }
    core.neg.extend(a.core.neg.iter().cloned());
    core.neg.extend(b.core.neg.iter().cloned());
    core.guard.extend(a.core.guard.iter().cloned());
    core.guard.extend(b.core.guard.iter().cloned());
    materialize(data, &core, mode, Some(&scores), false)
}

pub fn shuffle_rotor(
    data: &CartridgeData,
    c: &Crystal,
    rotor: &Rotor,
    mode: LawMode,
) -> Crystal {
    let n = data.len();
    let mut exclude = BTreeSet::new();
    for src in [&rotor.from, &rotor.to, c] {
        for d in crystal_doc_keys(src) {
            exclude.insert(d);
        }
        for d in &src.core.excluded_docs {
            exclude.insert(d.clone());
        }
    }
    let mut core = CrystalCore::default();
    core.excluded_docs = exclude.clone();
    core.year = c.core.year;

    if mode == LawMode::Naive {
        let ca = match crystal_centroid(&c.core) {
            Some(v) => v,
            None => return empty_crystal(data, mode),
        };
        let aa = match crystal_centroid(&rotor.from.core) {
            Some(v) => v,
            None => return empty_crystal(data, mode),
        };
        let bb = match crystal_centroid(&rotor.to.core) {
            Some(v) => v,
            None => return empty_crystal(data, mode),
        };
        let mut combo = vec![0.0f32; ca.len()];
        for i in 0..ca.len() {
            combo[i] = bb[i] - aa[i] + ca[i];
        }
        core.pos.push(WeightedVec {
            vec: normalize(&combo),
            weight: 1.0,
            doc_key: None,
        });
        return materialize_core(data, &core, mode);
    }

    let a_hat = match centered_pos_centroid(data, &rotor.from.core) {
        Some(v) => v,
        None => return empty_crystal(data, mode),
    };
    let b_hat = match centered_pos_centroid(data, &rotor.to.core) {
        Some(v) => v,
        None => return empty_crystal(data, mode),
    };
    let c_hat = match centered_pos_centroid(data, &c.core) {
        Some(v) => v,
        None => return empty_crystal(data, mode),
    };
    let basis_a = centered_pole_basis(&rotor.from.core, &data.corpus_mean, 6);
    let c_perp = match project_orthogonal(&c_hat, &basis_a) {
        Some(v) => v,
        None => return empty_crystal(data, mode),
    };
    let proj = dot(&b_hat, &a_hat);
    let mut delta = vec![0.0f32; b_hat.len()];
    for i in 0..delta.len() {
        delta[i] = b_hat[i] - proj * a_hat[i];
    }
    if norm(&delta) < 1e-9 {
        return empty_crystal(data, mode);
    }
    let delta = normalize(&delta);
    let mut transport = vec![0.0f32; c_perp.len()];
    for i in 0..transport.len() {
        transport[i] = c_perp[i] + delta[i];
    }
    let target = normalize(&transport);

    let mut scores = vec![0.0f32; n];
    for i in 0..n {
        let bead = &data.beads[i];
        if exclude.contains(&bead.doc_key) {
            continue;
        }
        if !allowed_by_core(bead, &c.core) {
            continue;
        }
        if is_unreferenced_note_any(
            bead,
            &[&rotor.from.core, &rotor.to.core, &c.core],
        ) {
            continue;
        }
        let u = data.centered_vector(i);
        let cos_a = ((1.0 + dot(u, &a_hat).clamp(-1.0, 1.0)) * 0.5).max(0.0);
        let cos_b = ((1.0 + dot(u, &b_hat).clamp(-1.0, 1.0)) * 0.5).max(0.0);
        let cos_c = ((1.0 + dot(u, &c_hat).clamp(-1.0, 1.0)) * 0.5).max(0.0);
        let cos_t = ((1.0 + dot(u, &target).clamp(-1.0, 1.0)) * 0.5).max(0.0);
        scores[i] = ((cos_b * cos_c / (cos_a + 1e-3)) * cos_t).min(1.0);
    }
    top_core_pos_from_scores(data, &scores, &mut core, 6);
    core.neg.extend(c.core.neg.iter().cloned());
    materialize(data, &core, mode, Some(&scores), false)
}

pub fn shuffle_value(
    data: &CartridgeData,
    lhs: &Value,
    rhs: &Value,
    mode: LawMode,
) -> Result<Value> {
    shuffle_value_with_cache(data, lhs, rhs, mode, None)
}

pub fn shuffle_value_with_cache(
    data: &CartridgeData,
    lhs: &Value,
    rhs: &Value,
    mode: LawMode,
    cache: Option<&HorizonCache>,
) -> Result<Value> {
    match (lhs, rhs) {
        (Value::Crystal(a), Value::Crystal(b)) => {
            Ok(Value::Crystal(shuffle_crystal_with_cache(data, a, b, mode, cache)))
        }
        (Value::Crystal(c), Value::Rotor(r)) => {
            Ok(Value::Crystal(shuffle_rotor(data, c, r, mode)))
        }
        (Value::Rotor(r), Value::Crystal(_)) => {
            // Reversing a rotor is not defined as refraction; keep the error explicit.
            Err(GlasError::msg(format!(
                "cannot refract a rotor through a crystal (rotor delta len {})",
                r.delta.len()
            )))
        }
        (Value::Rotor(_), Value::Rotor(_)) => {
            Err(GlasError::msg("cannot refract a rotor through a rotor"))
        }
    }
}

pub fn shuffle_links(
    data: &CartridgeData,
    a: &Crystal,
    incoming: bool,
    mode: LawMode,
) -> Crystal {
    let n = data.len();
    let mut target_ids: Vec<usize> = Vec::new();
    let mut sources: Vec<usize> = Vec::new();
    let mut seen_src = HashSet::new();
    // Ingest attaches wikilinks to a document's lead bead, while a non-lead
    // chunk can surface as the top witness. Expand every witness/fallback bead
    // to all beads of its doc_key so graph edges are never missed.
    let push_doc_beads = |id: usize, sources: &mut Vec<usize>, seen: &mut HashSet<usize>| {
        if seen.insert(id) {
            sources.push(id);
        }
        if let Some(bead) = data.beads.get(id) {
            if let Some(cent) = data.centroids.get(&bead.doc_key) {
                for &bid in &cent.bead_ids {
                    if seen.insert(bid) {
                        sources.push(bid);
                    }
                }
            }
        }
    };
    let scorer = PreparedCrystalScorer::new(a, data, mode);
    if !a.witnesses.is_empty() {
        for w in &a.witnesses {
            push_doc_beads(w.bead_id, &mut sources, &mut seen_src);
        }
    } else {
        // Fallback: top cone beads of A.
        let mut scored: Vec<(f32, usize)> = (0..n)
            .into_par_iter()
            .filter(|&i| !is_unreferenced_note(&data.beads[i], &a.core))
            .map(|i| (scorer.score(data, i), i))
            .collect();
        scored.sort_by(|x, y| {
            y.0.partial_cmp(&x.0)
                .unwrap_or(Ordering::Equal)
                .then_with(|| x.1.cmp(&y.1))
        });
        for (_, i) in scored.into_iter().take(6) {
            push_doc_beads(i, &mut sources, &mut seen_src);
        }
    }
    for id in sources {
        if incoming {
            for l in data.in_links(id) {
                target_ids.push(l.from_id);
            }
        } else {
            for l in data.out_links(id) {
                target_ids.push(l.to_id);
            }
        }
    }
    target_ids.sort_unstable();
    target_ids.dedup();
    // Never return the source document(s) itself: `p9 >> links` must not
    // surface `Plan 9` through a self-link or a link from constituent docs.
    let mut excluded_docs = a.core.excluded_docs.clone();
    for dk in crystal_doc_keys(a) {
        excluded_docs.insert(dk);
    }
    let mut scores = vec![0.0f32; n];
    let target_scores: Vec<f32> = target_ids
        .par_iter()
        .map(|&i| {
            if i < n && !excluded_docs.contains(&data.beads[i].doc_key) {
                scorer.score(data, i)
            } else {
                0.0
            }
        })
        .collect();
    for (&i, &score) in target_ids.iter().zip(target_scores.iter()) {
        if i < n {
            scores[i] = score;
        }
    }
    let mut core = CrystalCore::default();
    core.excluded_docs = excluded_docs;
    core.year = a.core.year;
    top_core_pos_from_scores(data, &scores, &mut core, 6);
    // Graph links are an explicitly restricted target set; use the gentler
    // centered resonance floor so weak-but-real links remain inspectable.
    materialize_with_floor_inner(data, &core, mode, Some(&scores), false, TAU_MIN, true)
}

pub fn shuffle_unknown(data: &CartridgeData, a: &Crystal, mode: LawMode) -> Crystal {
    let n = data.len();
    let scorer = PreparedCrystalScorer::new(a, data, mode);
    let mut scored: Vec<(f32, usize)> = (0..n)
        .into_par_iter()
        .filter(|&i| !is_unreferenced_note(&data.beads[i], &a.core))
        .map(|i| (scorer.score(data, i), i))
        .collect();
    scored.sort_by(|x, y| {
        y.0.partial_cmp(&x.0)
            .unwrap_or(Ordering::Equal)
            .then_with(|| x.1.cmp(&y.1))
    });
    let mut excluded = a.core.excluded_docs.clone();
    for d in crystal_doc_keys(a) {
        excluded.insert(d);
    }
    // Scale the near-neighborhood exclusion radius instead of wiping out all
    // top-80 beads and all their links (which starves small/medium cartridges).
    let num_docs = data.centroids.len();
    let radius = (num_docs / 5).clamp(3, 35);
    let base_len = excluded.len();
    let mut added_docs: HashSet<String> = HashSet::new();
    for (_, i) in scored.iter() {
        let dk = &data.beads[*i].doc_key;
        if excluded.contains(dk) {
            continue;
        }
        if !added_docs.contains(dk) {
            if added_docs.len() >= radius {
                break;
            }
            added_docs.insert(dk.clone());
            excluded.insert(dk.clone());
        }
        if excluded.len().saturating_sub(base_len) >= radius {
            break;
        }
    }
    let mut secondary = a.core.clone();
    if secondary.pos.len() > 1 {
        secondary.pos.remove(0);
    }
    let prep_secondary = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&secondary, &data.corpus_mean))
    } else {
        None
    };
    let scores: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let bead = &data.beads[i];
            if excluded.contains(&bead.doc_key) {
                return 0.0;
            }
            if is_unreferenced_note(bead, &a.core) {
                return 0.0;
            }
            if let Some((lo, hi)) = a.core.year {
                match bead.year {
                    Some(y) if y >= lo && y <= hi => {}
                    _ => return 0.0,
                }
            }
            if a.from_lens && a.override_scores.is_some() {
                scorer.score(data, i)
            } else {
                match mode {
                    LawMode::Glas => match &prep_secondary {
                        Some(p) => p.score(data.centered_vector(i)),
                        None => score_bead_centered(data, i, &secondary),
                    },
                    LawMode::Naive => scorer.score(data, i),
                }
            }
        })
        .collect();
    let mut core = CrystalCore::default();
    core.excluded_docs = excluded;
    core.year = a.core.year;
    core.neg = a.core.neg.clone();
    top_core_pos_from_scores(data, &scores, &mut core, 6);
    materialize(data, &core, mode, Some(&scores), false)
}

pub fn time_filter(
    data: &CartridgeData,
    c: &Crystal,
    lo: i32,
    hi: i32,
    mode: LawMode,
) -> Crystal {
    if lo > hi {
        return empty_crystal(data, mode);
    }
    let mut core = c.core.clone();
    core.year = match core.year {
        Some((a, b)) => {
            let l = a.max(lo);
            let h = b.min(hi);
            if l > h {
                return empty_crystal(data, mode);
            }
            Some((l, h))
        }
        None => Some((lo, hi)),
    };
    let mut mat = materialize(data, &core, mode, c.override_scores.as_deref(), c.is_probe);
    if !mat.witnesses.is_empty() {
        let mut new_pos = Vec::new();
        for w in mat.witnesses.iter().take(6) {
            if w.bead_id < data.len() {
                new_pos.push(WeightedVec {
                    vec: data.vector(w.bead_id).to_vec(),
                    weight: 1.0,
                    doc_key: Some(w.doc_key.clone()),
                });
            }
        }
        if !new_pos.is_empty() {
            mat.core.pos = new_pos;
            mat.core.year = core.year;
            mat.core.neg = core.neg.clone();
        }
    }
    mat
}

pub fn probe(data: &CartridgeData, a: &Crystal, mode: LawMode) -> Crystal {
    let n = data.len();
    let mut best: Option<(f32, usize, f32)> = None;
    let prep = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&a.core, &data.corpus_mean))
    } else {
        None
    };
    for i in 0..n {
        let bead = &data.beads[i];
        if !allowed_by_core(bead, &a.core) {
            continue;
        }
        let s = score_crystal_prepared_all(a, data, i, mode, prep.as_ref());
        let disagreement = if let Some(p) = &prep {
            p.disagreement(data.centered_vector(i))
        } else {
            0.0
        };
        let dist = (s - TAU_FLOOR).abs().min((s - TAU_NAMED).abs());
        let uncertainty = disagreement + (1.0 - dist.min(1.0));
        let better = match best {
            None => true,
            Some((bu, bi, _)) => {
                uncertainty > bu || (uncertainty == bu && i < bi)
            }
        };
        if better {
            best = Some((uncertainty, i, s));
        }
    }
    let (_, bead_id, s) = match best {
        Some(v) => v,
        None => return empty_crystal(data, mode),
    };
    let b = &data.beads[bead_id];
    let mut core = CrystalCore::default();
    core.pos.push(WeightedVec {
        vec: data.vector(bead_id).to_vec(),
        weight: 1.0,
        doc_key: Some(b.doc_key.clone()),
    });
    core.neg = a.core.neg.clone();
    core.guard = a.core.guard.clone();
    core.excluded_docs = a.core.excluded_docs.clone();
    core.year = a.core.year;
    let witness = ScoredBead {
        bead_id,
        doc_key: b.doc_key.clone(),
        title: b.title.clone(),
        year: b.year,
        section: b.section.clone(),
        score: s,
        snippet: b.snippet.clone(),
    };
    Crystal {
        core,
        witnesses: vec![witness],
        outcome: Outcome::Unnamed {
            fit: s,
            coherence: 0.0,
        },
        max_score: s,
        override_scores: None,
        peek: vec![],
        is_probe: true,
        from_lens: false,
    }
}

pub fn bridge(
    data: &CartridgeData,
    a: &Crystal,
    b: &Crystal,
    mode: LawMode,
) -> Crystal {
    let n = data.len();
    let mut exclude = BTreeSet::new();
    for src in [a, b] {
        for d in crystal_doc_keys(src) {
            exclude.insert(d);
        }
        for d in &src.core.excluded_docs {
            exclude.insert(d.clone());
        }
    }
    let mut scores = vec![0.0f32; n];
    let prep_a = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&a.core, &data.corpus_mean))
    } else {
        None
    };
    let prep_b = if mode == LawMode::Glas {
        Some(PreparedCenteredCore::new(&b.core, &data.corpus_mean))
    } else {
        None
    };
    for i in 0..n {
        let bead = &data.beads[i];
        if exclude.contains(&bead.doc_key) {
            continue;
        }
        if is_unreferenced_note_any(bead, &[&a.core, &b.core]) {
            continue;
        }
        if let Some((lo, hi)) = a.core.year.or(b.core.year) {
            match bead.year {
                Some(y) if y >= lo && y <= hi => {}
                _ => continue,
            }
        }
        let sa = score_crystal_prepared_all(a, data, i, mode, prep_a.as_ref());
        let sb = score_crystal_prepared_all(b, data, i, mode, prep_b.as_ref());
        let m = sa.min(sb);
        if m > 0.0 {
            scores[i] = m;
        }
    }
    let mut core = CrystalCore::default();
    core.excluded_docs = exclude;
    core.year = a.core.year.or(b.core.year);
    core.neg.extend(a.core.neg.iter().cloned());
    core.neg.extend(b.core.neg.iter().cloned());
    core.guard.extend(a.core.guard.iter().cloned());
    core.guard.extend(b.core.guard.iter().cloned());
    top_core_pos_from_scores(data, &scores, &mut core, 6);
    materialize(data, &core, mode, Some(&scores), false)
}

/// Centered, source-balanced, weighted summary of a crystal core.
/// `None` means the core has no usable directional evidence.
pub fn core_summary_centered(data: &CartridgeData, core: &CrystalCore) -> Option<Vec<f32>> {
    PreparedCenteredCore::new(core, &data.corpus_mean)
        .summary_vec()
        .filter(|v| norm(v) > 1e-9)
}

#[inline]
fn cosine_clamped(a: &[f32], b: &[f32]) -> f32 {
    let d = dot(a, b);
    if !d.is_finite() {
        0.0
    } else {
        d.clamp(0.0, 1.0)
    }
}

fn witness_centroid_centered(data: &CartridgeData, c: &Crystal) -> Option<Vec<f32>> {
    let dim = data.dim;
    if dim == 0 || c.witnesses.is_empty() {
        return None;
    }
    let mut sum = vec![0.0f32; dim];
    let mut total_w = 0.0f32;
    for w in &c.witnesses {
        if w.bead_id >= data.len() {
            continue;
        }
        let weight = if w.score.is_finite() {
            w.score.max(0.0)
        } else {
            0.0
        };
        if weight <= 0.0 {
            continue;
        }
        let v = data.centered_vector(w.bead_id);
        for d in 0..dim.min(v.len()) {
            sum[d] += v[d] * weight;
        }
        total_w += weight;
    }
    if total_w <= 0.0 || norm(&sum) < 1e-9 {
        None
    } else {
        Some(normalize(&sum))
    }
}

/// Core-aware similarity with experimental coefficients:
///   0.50 * cosine(source-balanced centered core summaries)
/// + 0.35 * cosine(score-weighted centered witness centroids)
/// + 0.15 * Jaccard overlap of distinct witness doc_keys
///
/// Negative cosine is treated as 0 similarity. Missing components are omitted
/// from the weighted average; two missing components never count as agreement.
/// If no component is available (e.g. two empty crystals), similarity is 0.
pub fn crystal_similarity(data: &CartridgeData, a: &Crystal, b: &Crystal) -> f32 {
    let mut score = 0.0f32;
    let mut total_w = 0.0f32;

    if let (Some(ca), Some(cb)) = (
        core_summary_centered(data, &a.core),
        core_summary_centered(data, &b.core),
    ) {
        score += 0.50 * cosine_clamped(&ca, &cb);
        total_w += 0.50;
    }

    if let (Some(wa), Some(wb)) = (
        witness_centroid_centered(data, a),
        witness_centroid_centered(data, b),
    ) {
        score += 0.35 * cosine_clamped(&wa, &wb);
        total_w += 0.35;
    }

    let da: BTreeSet<String> = a.witnesses.iter().map(|w| w.doc_key.clone()).collect();
    let db: BTreeSet<String> = b.witnesses.iter().map(|w| w.doc_key.clone()).collect();
    if !da.is_empty() || !db.is_empty() {
        let inter = da.intersection(&db).count() as f32;
        let union = da.union(&db).count() as f32;
        let jaccard = if union > 0.0 { inter / union } else { 0.0 };
        score += 0.15 * jaccard;
        total_w += 0.15;
    }

    if total_w > 0.0 {
        (score / total_w).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

#[inline]
fn f32_eq(a: f32, b: f32) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn wvec_cmp(a: &WeightedVec, b: &WeightedVec) -> Ordering {
    a.doc_key
        .cmp(&b.doc_key)
        .then_with(|| a.weight.to_bits().cmp(&b.weight.to_bits()))
        .then_with(|| {
            for (x, y) in a.vec.iter().zip(b.vec.iter()) {
                let c = x.to_bits().cmp(&y.to_bits());
                if c != Ordering::Equal {
                    return c;
                }
            }
            a.vec.len().cmp(&b.vec.len())
        })
}

fn wvec_equal(a: &WeightedVec, b: &WeightedVec) -> bool {
    a.doc_key == b.doc_key
        && f32_eq(a.weight, b.weight)
        && a.vec.len() == b.vec.len()
        && a.vec.iter().zip(b.vec.iter()).all(|(x, y)| f32_eq(*x, *y))
}

fn sorted_wvecs(ws: &[WeightedVec]) -> Vec<&WeightedVec> {
    let mut refs: Vec<&WeightedVec> = ws.iter().collect();
    refs.sort_by(|a, b| wvec_cmp(a, b));
    refs
}

fn wvec_lists_equal(a: &[WeightedVec], b: &[WeightedVec]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let sa = sorted_wvecs(a);
    let sb = sorted_wvecs(b);
    sa.iter()
        .zip(sb.iter())
        .all(|(x, y)| wvec_equal(x, y))
}

/// Exact effective-state equality for alias deduplication: membership,
/// vectors, weights, polarity, exclusions, year filter, outer factor and
/// nested sum structure all must match. Shared doc_key or close centroids are
/// not enough.
pub fn cores_effectively_equal(a: &CrystalCore, b: &CrystalCore) -> bool {
    if a.excluded_docs != b.excluded_docs
        || a.year != b.year
        || !f32_eq(a.outer_scale, b.outer_scale)
        || a.sum_operands.len() != b.sum_operands.len()
    {
        return false;
    }
    if !wvec_lists_equal(&a.pos, &b.pos)
        || !wvec_lists_equal(&a.neg, &b.neg)
        || !wvec_lists_equal(&a.guard, &b.guard)
    {
        return false;
    }
    a.sum_operands
        .iter()
        .zip(b.sum_operands.iter())
        .all(|(x, y)| cores_effectively_equal(x, y))
}

fn hash_u64(h: &mut u64, v: u64) {
    *h ^= v;
    *h = h.wrapping_mul(0x100000001b3);
}

fn hash_bytes(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        hash_u64(h, *b as u64);
    }
}

fn hash_wvec(h: &mut u64, w: &WeightedVec) {
    match &w.doc_key {
        Some(dk) => {
            hash_u64(h, 1);
            hash_bytes(h, dk.as_bytes());
        }
        None => hash_u64(h, 0),
    }
    hash_u64(h, w.weight.to_bits() as u64);
    hash_u64(h, w.vec.len() as u64);
    for x in &w.vec {
        hash_u64(h, x.to_bits() as u64);
    }
}

fn hash_wvec_list(h: &mut u64, ws: &[WeightedVec]) {
    hash_u64(h, ws.len() as u64);
    for w in sorted_wvecs(ws) {
        hash_wvec(h, w);
    }
}

fn hash_core(h: &mut u64, core: &CrystalCore) {
    hash_u64(h, core.outer_scale.to_bits() as u64);
    hash_u64(h, core.year.map(|(a, b)| ((a as u32 as u64) << 32) | b as u32 as u64).unwrap_or(u64::MAX));
    hash_u64(h, core.excluded_docs.len() as u64);
    for d in &core.excluded_docs {
        hash_bytes(h, d.as_bytes());
    }
    hash_wvec_list(h, &core.pos);
    hash_wvec_list(h, &core.neg);
    hash_wvec_list(h, &core.guard);
    hash_u64(h, core.sum_operands.len() as u64);
    for op in &core.sum_operands {
        hash_core(h, op);
    }
}

/// Fast hash for bucket lookup; collisions must be confirmed with
/// `cores_effectively_equal`.
pub fn core_fingerprint(core: &CrystalCore) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    hash_core(&mut h, core);
    h
}
