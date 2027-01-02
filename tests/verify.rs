use std::collections::{BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use glas::algebra::{
    self, dot, materialize_core, normalize, Crystal, CrystalCore, LawMode, Outcome, Value,
    WeightedVec, TAU_FLOOR,
};
use glas::cartridge::{Cartridge, NewBead, NewLink};
use glas::config;
use glas::crawl;
use glas::engine::{Engine, RunResult};
use glas::frontier::{self, PeripheryMode};
use glas::grid::{self, Board, Cell, GridOp, Pos, StepperMode};
use glas::ingest;
use glas::jev;
use glas::parser::parse_expr_str;
use glas::prepare::{self, ChatCompleter, JevScorer, PrepareOptions};
use glas::repl::{run_play, Session};

fn dim() -> usize {
    8
}

fn unit(i: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; dim()];
    v[i] = 1.0;
    v
}

fn mixture(parts: &[(usize, f32)]) -> Vec<f32> {
    let mut v = vec![0.0f32; dim()];
    for (i, w) in parts {
        v[*i] += *w;
    }
    normalize(&v)
}

fn add_doc(
    items: &mut Vec<NewBead>,
    doc_key: &str,
    title: &str,
    year: Option<i32>,
    chunks: Vec<Vec<f32>>,
) -> Vec<usize> {
    let mut ids = Vec::new();
    for (i, ch) in chunks.into_iter().enumerate() {
        ids.push(items.len());
        items.push(NewBead {
            doc_key: doc_key.to_string(),
            title: title.to_string(),
            section: if i == 0 {
                "Lead".to_string()
            } else {
                format!("Section {}", i + 1)
            },
            year,
            source_url: format!("test://{}/{}", doc_key, i),
            snippet: format!("{} excerpt {}", title, i + 1),
            full_text: format!(
                "{} passage {} with enough words to look like a real bead.",
                title,
                i + 1
            ),
            model: "test".to_string(),
            vector: ch,
        });
    }
    ids
}

fn build_general() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("canon");
    let mut items: Vec<NewBead> = Vec::new();
    let e0 = unit(0);
    let e1 = unit(1);
    let e2 = unit(2);
    let e3 = unit(3);
    let e4 = unit(4);
    let e6 = unit(6);
    let e7 = unit(7);

    add_doc(
        &mut items,
        "alpha_1",
        "Alpha One",
        Some(1900),
        vec![e0.clone(), e0.clone(), e0.clone()],
    );
    let a2_mix = mixture(&[(0, 0.69), (1, 0.72)]);
    add_doc(
        &mut items,
        "alpha_2",
        "Alpha Two",
        Some(1901),
        vec![e0.clone(), a2_mix],
    );
    let b1_mix = mixture(&[(0, 0.72), (1, 0.69)]);
    add_doc(
        &mut items,
        "beta_1",
        "Beta One",
        Some(1910),
        vec![e1.clone(), b1_mix],
    );
    add_doc(
        &mut items,
        "beta_2",
        "Beta Two",
        Some(1911),
        vec![e1.clone(), e1.clone()],
    );
    let bridge_ab = mixture(&[(0, 0.5), (1, 0.85)]);
    let bridge_ab_ids = add_doc(
        &mut items,
        "bridge_ab",
        "Bridge AB",
        Some(1920),
        vec![bridge_ab],
    );
    add_doc(
        &mut items,
        "gamma_1",
        "Gamma One",
        Some(1930),
        vec![e2.clone(), e2.clone()],
    );
    add_doc(
        &mut items,
        "gamma_2",
        "Gamma Two",
        Some(1931),
        vec![e2.clone(), e2.clone()],
    );
    add_doc(
        &mut items,
        "delta_1",
        "Delta One",
        Some(1940),
        vec![e3.clone(), e3.clone()],
    );
    add_doc(
        &mut items,
        "delta_2",
        "Delta Two",
        Some(1941),
        vec![e3.clone()],
    );
    let abc = mixture(&[(0, 1.0), (1, 1.0), (2, 1.0)]);
    add_doc(
        &mut items,
        "bridge_abc_1",
        "Bridge ABC One",
        Some(1950),
        vec![abc.clone()],
    );
    add_doc(
        &mut items,
        "bridge_abc_2",
        "Bridge ABC Two",
        Some(1951),
        vec![abc.clone()],
    );
    let abcd = mixture(&[(0, 1.0), (1, 1.0), (2, 1.0), (3, 1.0)]);
    add_doc(
        &mut items,
        "bridge_abcd_1",
        "Bridge ABCD One",
        Some(1960),
        vec![abcd.clone()],
    );
    add_doc(
        &mut items,
        "bridge_abcd_2",
        "Bridge ABCD Two",
        Some(1961),
        vec![abcd.clone()],
    );
    let abcda = mixture(&[(0, 2.0), (1, 1.0), (2, 1.0), (3, 1.0)]);
    add_doc(
        &mut items,
        "bridge_abcda_1",
        "Bridge ABCDA One",
        Some(1962),
        vec![abcda.clone()],
    );
    add_doc(
        &mut items,
        "bridge_abcda_2",
        "Bridge ABCDA Two",
        Some(1963),
        vec![abcda.clone()],
    );
    add_doc(
        &mut items,
        "ortho_a1",
        "Ortho A1",
        Some(1970),
        vec![e6.clone()],
    );
    add_doc(
        &mut items,
        "ortho_a2",
        "Ortho A2",
        Some(1971),
        vec![e6.clone()],
    );
    add_doc(
        &mut items,
        "ortho_b1",
        "Ortho B1",
        Some(1972),
        vec![e7.clone()],
    );
    add_doc(
        &mut items,
        "ortho_b2",
        "Ortho B2",
        Some(1973),
        vec![e7.clone()],
    );
    add_doc(
        &mut items,
        "dup_doc",
        "Duplicate Doc",
        Some(1980),
        vec![e4.clone(), e4.clone()],
    );
    let other = mixture(&[(4, 0.6), (5, 0.8)]);
    add_doc(
        &mut items,
        "other_doc",
        "Other Doc",
        Some(1981),
        vec![other],
    );

    // Wikilinks from alpha_1's lead bead to bridge_ab and to alpha_2's lead bead.
    let alpha2_lead = items
        .iter()
        .position(|b| b.doc_key == "alpha_2")
        .unwrap();
    let links = vec![
        NewLink {
            from_id: 0,
            to_id: bridge_ab_ids[0],
            kind: "wikilink".to_string(),
        },
        NewLink {
            from_id: 0,
            to_id: alpha2_lead,
            kind: "wikilink".to_string(),
        },
    ];

    Cartridge::create(&dir, &items, &links).unwrap();
    (tmp, dir)
}

fn build_solve_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("solve_canon");
    let mut items: Vec<NewBead> = Vec::new();
    let e0 = unit(0);
    let e1 = unit(1);
    let e2 = unit(2);

    add_doc(
        &mut items,
        "sa1",
        "Seed A",
        Some(1900),
        vec![e0.clone(), e0.clone()],
    );
    let m01 = mixture(&[(0, 1.0), (1, 1.0)]);
    add_doc(
        &mut items,
        "planted_b",
        "Planted B",
        Some(1910),
        vec![e1.clone(), m01],
    );
    add_doc(
        &mut items,
        "sc1",
        "Seed C",
        Some(1920),
        vec![e2.clone(), e2.clone()],
    );
    let m012 = mixture(&[(0, 1.0), (1, 1.0), (2, 1.0)]);
    add_doc(
        &mut items,
        "dt1",
        "Target One",
        Some(1930),
        vec![m012.clone()],
    );
    add_doc(
        &mut items,
        "dt2",
        "Target Two",
        Some(1931),
        vec![m012.clone()],
    );
    add_doc(&mut items, "noise1", "Noise 1", Some(2000), vec![unit(4)]);
    add_doc(&mut items, "noise2", "Noise 2", Some(2001), vec![unit(5)]);
    add_doc(&mut items, "noise3", "Noise 3", Some(2002), vec![unit(6)]);
    add_doc(&mut items, "noise4", "Noise 4", Some(2003), vec![unit(7)]);

    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

fn build_fixedpoint_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("fp_canon");
    let mut items: Vec<NewBead> = Vec::new();
    let e0 = unit(0);
    let e2 = unit(2);
    let e3 = unit(3);
    add_doc(
        &mut items,
        "alpha_1",
        "Alpha One",
        Some(1900),
        vec![e0.clone(), e0.clone()],
    );
    add_doc(
        &mut items,
        "alpha_2",
        "Alpha Two",
        Some(1901),
        vec![e0.clone(), e0.clone()],
    );
    add_doc(
        &mut items,
        "gamma_1",
        "Gamma One",
        Some(1930),
        vec![e2.clone(), e2.clone()],
    );
    add_doc(
        &mut items,
        "gamma_2",
        "Gamma Two",
        Some(1931),
        vec![e2.clone(), e2.clone()],
    );
    add_doc(
        &mut items,
        "gamma_3",
        "Gamma Three",
        Some(1932),
        vec![e2.clone(), e2.clone()],
    );
    add_doc(
        &mut items,
        "delta_1",
        "Delta One",
        Some(1940),
        vec![e3.clone(), e3.clone()],
    );
    add_doc(
        &mut items,
        "delta_2",
        "Delta Two",
        Some(1941),
        vec![e3.clone(), e3.clone()],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

fn build_literal_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("literal_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_doc(
        &mut items,
        "solaris_title",
        "Solaris",
        Some(1961),
        vec![mixture(&[(0, 1.0), (3, 1.0)])],
    );
    add_doc(
        &mut items,
        "solaris_film",
        "Solaris (1972 film)",
        Some(1972),
        vec![mixture(&[(1, 1.0), (2, 1.0)])],
    );
    add_doc(
        &mut items,
        "engelbart",
        "Douglas Engelbart",
        Some(1962),
        vec![unit(3)],
    );
    let knowledge = ingest::hash_embed_dim("Knowledge", dim());
    add_doc(
        &mut items,
        "knowledge_1",
        "Knowledge Doc One",
        Some(1990),
        vec![knowledge.clone()],
    );
    add_doc(
        &mut items,
        "knowledge_2",
        "Knowledge Doc Two",
        Some(1991),
        vec![knowledge.clone()],
    );
    add_doc(
        &mut items,
        "anchor_1",
        "Anchor One",
        Some(2000),
        vec![unit(5)],
    );
    add_doc(
        &mut items,
        "anchor_2",
        "Anchor Two",
        Some(2001),
        vec![unit(5)],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

fn assert_vec_close(a: &[f32], b: &[f32], eps: f32) {
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert!(
            (a[i] - b[i]).abs() < eps,
            "vector mismatch at {}: {} vs {}",
            i,
            a[i],
            b[i]
        );
    }
}

fn literal_rows(dir: &Path, text: &str) -> Vec<(String, i64, Vec<f32>)> {
    let conn = rusqlite::Connection::open(dir.join("embed_cache.sqlite")).unwrap();
    let mut stmt = conn
        .prepare("SELECT model, dim, vector FROM literal_embeddings WHERE text=?1")
        .unwrap();
    let rows = stmt
        .query_map([text], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, i64>(1)?,
                r.get::<_, rusqlite::types::Value>(2)?,
            ))
        })
        .unwrap();
    let mut out = Vec::new();
    for row in rows {
        let (model, d, value) = row.unwrap();
        let vals = match value {
            rusqlite::types::Value::Blob(bytes) => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect::<Vec<f32>>(),
            other => panic!("unexpected vector type {:?}", other),
        };
        out.push((model, d, vals));
    }
    out
}

fn eval_crystal(engine: &mut Engine, line: &str) -> Crystal {
    let expr = parse_expr_str(line).unwrap();
    engine
        .eval_ast(&expr)
        .unwrap()
        .into_crystal()
        .unwrap()
}

fn find_bead_id_by_full_text(engine: &Engine, text: &str) -> Option<usize> {
    engine.data().beads.iter().find_map(|b| {
        if engine.bead_full_text(b.id).ok().as_deref() == Some(text) {
            Some(b.id)
        } else {
            None
        }
    })
}

fn count_beads_by_full_text(engine: &Engine, text: &str) -> usize {
    engine
        .data()
        .beads
        .iter()
        .filter(|b| engine.bead_full_text(b.id).ok().as_deref() == Some(text))
        .count()
}

fn find_cartridge_bead_by_full_text(cart: &Cartridge, text: &str) -> Option<usize> {
    cart.data.beads.iter().find_map(|b| {
        if cart.bead_full_text(b.id).ok().as_deref() == Some(text) {
            Some(b.id)
        } else {
            None
        }
    })
}

fn run_script(dir: &Path, lines: &[&str]) -> Vec<Vec<String>> {
    let engine = Engine::open(dir).unwrap();
    let mut session = Session::new(engine);
    lines
        .iter()
        .map(|l| session.handle_line(l, false).unwrap())
        .collect()
}

#[test]
fn determinism_bit_identical_across_runs() {
    let (_tmp, dir) = build_general();
    let script = [
        "let a = alpha_1",
        "let b = beta_1",
        "a + b",
        "a & b",
        "a >> b",
        "b >> a",
        "ortho_a1 & ortho_b1",
        "bridge(alpha_1, beta_1)",
        "alpha_1 @ 1900",
    ];
    let out1 = run_script(&dir, &script);
    let out2 = run_script(&dir, &script);
    assert_eq!(out1, out2);

    // Also compare raw witness scores bit-for-bit within one engine.
    let mut engine = Engine::open(&dir).unwrap();
    let c1 = eval_crystal(&mut engine, "alpha_1 >> beta_1");
    let c2 = eval_crystal(&mut engine, "alpha_1 >> beta_1");
    assert_eq!(c1.witnesses.len(), c2.witnesses.len());
    for (a, b) in c1.witnesses.iter().zip(c2.witnesses.iter()) {
        assert_eq!(a.bead_id, b.bead_id);
        assert_eq!(a.doc_key, b.doc_key);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
    }
}

#[test]
fn doc_key_dedup_and_distinct_source_coherence() {
    let (_tmp, dir) = build_general();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data();

    // Query aligned with dup_doc's two identical chunks (e4) and other_doc (0.6 e4 + 0.8 e5).
    let q = mixture(&[(4, 1.0), (4, 0.6), (5, 0.8)]);
    let mut core = CrystalCore::default();
    core.pos.push(WeightedVec {
        vec: q,
        weight: 1.0,
        doc_key: None,
    });
    let crystal = materialize_core(data, &core, LawMode::Glas);

    let docs: std::collections::BTreeSet<String> =
        crystal.witnesses.iter().map(|w| w.doc_key.clone()).collect();
    assert_eq!(
        docs.len(),
        crystal.witnesses.len(),
        "witnesses must be strictly deduplicated by doc_key"
    );
    assert_eq!(docs.len(), 2, "expected exactly dup_doc and other_doc");
    assert!(docs.contains("dup_doc"));
    assert!(docs.contains("other_doc"));
    assert!(
        crystal.witnesses.iter().filter(|w| w.doc_key == "dup_doc").count() == 1,
        "at most one witness per parent article"
    );

    let coh = match &crystal.outcome {
        Outcome::Named { coherence, .. } => *coherence,
        Outcome::Unnamed { coherence, .. } => *coherence,
        other => panic!("expected a named/unnamed crystal, got {:?}", other),
    };
    // Distinct-source coherence is cos(e4, 0.6 e4 + 0.8 e5) = 0.6.
    assert!(
        (coh - 0.6).abs() < 1e-3,
        "coherence should only span distinct doc_keys (got {})",
        coh
    );
}

#[test]
fn orthogonal_rejection_glas() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();

    // bridge_ab has a component along beta_2 (e1) plus an orthogonal e0 component.
    let a = algebra::doc_crystal(&data, "bridge_ab", LawMode::Glas);
    let b = algebra::doc_crystal(&data, "beta_2", LawMode::Glas);
    assert!(!b.core.pos.is_empty());

    let rej = algebra::subtract(&data, &a, &b, LawMode::Glas);
    assert!(
        !rej.core.pos.is_empty(),
        "glas rejection should leave the orthogonal e0 component"
    );
    let mean = &data.corpus_mean;
    for p in &rej.core.pos {
        let pc = algebra::center_and_normalize(&p.vec, mean);
        for q in &b.core.pos {
            let qc = algebra::center_and_normalize(&q.vec, mean);
            let projection = dot(&pc, &qc).abs();
            assert!(
                projection < 1e-5,
                "centered projection onto B must be < 1e-5, got {}",
                projection
            );
        }
    }

    // The same difference via the live engine.
    let g = eval_crystal(&mut engine, "bridge_ab - beta_2");
    assert!(g.core.pos.iter().all(|p| {
        let pc = algebra::center_and_normalize(&p.vec, &data.corpus_mean);
        b.core.pos.iter().all(|q| {
            let qc = algebra::center_and_normalize(&q.vec, &data.corpus_mean);
            dot(&pc, &qc).abs() < 1e-5
        })
    }));
}

#[test]
fn orth_intersection_empty_noncommutative_and_nonstarving_chain() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    // Honest ∅ on orthogonal A & B.
    let inter = eval_crystal(&mut engine, "ortho_a1 & ortho_b1");
    assert!(inter.is_empty(), "orthogonal & must be honest silence");
    assert!(inter.witnesses.is_empty());
    assert!(inter.max_score < TAU_FLOOR);

    // Non-commutativity of refraction.
    let ab = eval_crystal(&mut engine, "alpha_1 >> beta_1");
    let ba = eval_crystal(&mut engine, "beta_1 >> alpha_1");
    assert!(!ab.is_empty(), "alpha >> beta should be non-empty");
    assert!(!ba.is_empty(), "beta >> alpha should be non-empty");
    let ab_top = ab.witnesses.first().map(|w| w.doc_key.clone());
    let ba_top = ba.witnesses.first().map(|w| w.doc_key.clone());
    assert!(
        ab_top != ba_top,
        "A >> B must differ from B >> A (got {:?} vs {:?})",
        ab_top,
        ba_top
    );

    // Non-starvation over a 6-move >> chain.
    let data = engine.data().clone();
    let mut cur = algebra::doc_crystal(&data, "alpha_1", LawMode::Glas);
    let steps = ["beta_1", "gamma_1", "delta_1", "alpha_1", "beta_1", "gamma_1"];
    for (i, next) in steps.iter().enumerate() {
        let rhs = algebra::doc_crystal(&data, next, LawMode::Glas);
        let next_crystal = algebra::shuffle_crystal(&data, &cur, &rhs, LawMode::Glas);
        assert!(
            !next_crystal.is_empty(),
            "chain starved at step {} ({}): max {}",
            i + 1,
            next,
            next_crystal.max_score
        );
        cur = next_crystal;
    }

    // A >> links uses outgoing SQLite links.
    let linked = eval_crystal(&mut engine, "alpha_1 >> links");
    assert!(
        linked.witnesses.iter().any(|w| w.doc_key == "bridge_ab"),
        "alpha_1 >> links should surface the linked bridge_ab bead"
    );
}

#[test]
fn live_zero_arg_dynamic_vs_static_snapshot() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    engine.execute("let b = alpha_1").unwrap();
    engine.execute("let a = ortho_a1").unwrap();
    engine.execute("let live_x() = a & b").unwrap();
    engine.execute("let snap_x = a & b").unwrap();

    let before_live = eval_crystal(&mut engine, "live_x()");
    let before_snap = eval_crystal(&mut engine, "snap_x");
    assert!(before_live.is_empty());
    assert!(before_snap.is_empty());

    // Get a card for alpha_1, then cultivate its #1 witness into symbol a.
    engine.execute("alpha_1").unwrap();
    let res = engine.execute("a += #1").unwrap();
    assert!(matches!(res, RunResult::Cultivated { .. }));
    assert_eq!(engine.poles_for("a").len(), 1);

    let after_live = eval_crystal(&mut engine, "live_x()");
    let after_snap = eval_crystal(&mut engine, "snap_x");
    assert!(
        !after_live.is_empty(),
        "0-arg live symbol must re-evaluate after a += #1"
    );
    assert!(
        after_snap.is_empty(),
        "static snapshot must remain frozen after a += #1"
    );

    // Bare reference to a 0-arg live symbol resolves the same way as live_x().
    let bare_live = eval_crystal(&mut engine, "live_x");
    assert!(!bare_live.is_empty());
}

#[test]
fn real_execution_solve_equation_and_fixed_point() {
    // 1. Planted intermediate crystal B: solve (A >> x) >> C = D.
    let (_tmp, dir) = build_solve_fixture();
    let mut engine = Engine::open(&dir).unwrap();
    let equation = "solve (sa1 >> x) >> sc1 = (dt1 + dt2)";
    let res = engine.execute(equation).unwrap();
    let report = match res {
        RunResult::Solved(r) => r,
        other => panic!("expected solve report, got {:?}", other),
    };
    assert!(!report.solutions.is_empty());
    assert_eq!(
        report.solutions[0].label, "planted_b",
        "solve should recover the planted intermediate crystal, got {:?}",
        report.solutions
            .iter()
            .take(5)
            .map(|s| (&s.label, s.score))
            .collect::<Vec<_>>()
    );
    assert!(
        report.solutions[0].score > 0.5,
        "winning similarity too low: {}",
        report.solutions[0].score
    );
    // `_` is bound to the winning x.
    let underscore = eval_crystal(&mut engine, "_");
    assert_eq!(underscore.core.pos.len(), 2);

    // Repeated parallel runs produce identical solution order and scores.
    let res2 = engine.execute(equation).unwrap();
    let report2 = match res2 {
        RunResult::Solved(r) => r,
        _ => panic!("expected solve report"),
    };
    assert_eq!(
        report
            .solutions
            .iter()
            .map(|s| (&s.label, s.score.to_bits()))
            .collect::<Vec<_>>(),
        report2
            .solutions
            .iter()
            .map(|s| (&s.label, s.score.to_bits()))
            .collect::<Vec<_>>()
    );

    // 2. Fixed point: solve f(x) = x.
    let (_tmp2, dir2) = build_fixedpoint_fixture();
    let mut engine2 = Engine::open(&dir2).unwrap();
    engine2.execute("let fp(x) = x & gamma_1").unwrap();
    let res = engine2.execute("solve fp(x) = x").unwrap();
    let report = match res {
        RunResult::Solved(r) => r,
        other => panic!("expected solve report, got {:?}", other),
    };
    let top = &report.solutions[0];
    assert!(
        top.label.starts_with("gamma_"),
        "fixed-point solve should find the planted gamma cluster, got {:?}",
        report
            .solutions
            .iter()
            .take(5)
            .map(|s| (&s.label, s.score))
            .collect::<Vec<_>>()
    );
    assert!(top.score > 0.99, "fixed point similarity {}", top.score);

    // 3. Existence solve: solve lhs(x) != ∅.
    let res = engine2.execute("solve (gamma_1 >> x) != ∅").unwrap();
    match res {
        RunResult::Solved(r) => assert!(!r.solutions.is_empty()),
        other => panic!("expected solve report, got {:?}", other),
    }
}

#[test]
fn time_filter_and_probe_basics() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    let old = eval_crystal(&mut engine, "alpha_1 @ 1900..1901");
    assert!(!old.is_empty(), "time slice spanning both alpha docs should be named");
    let future = eval_crystal(&mut engine, "alpha_1 @ 2000..2010");
    assert!(future.is_empty(), "a time slice with no beads must be silent");

    // ?A returns a boundary witness for refinement via #1.
    let probe = eval_crystal(&mut engine, "?alpha_1");
    assert_eq!(probe.witnesses.len(), 1);
    assert!(probe.is_probe);
    let _ = Value::Crystal(probe);
}


#[test]
fn empty_let_flexible_cultivation_text_note_and_persistence() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let initial_len = engine.data().len();

    // `let a` declares an empty PolesOnly symbol.
    engine.execute("let a").unwrap();
    let sym = engine.symbol("a").expect("symbol a declared");
    assert_eq!(sym.kind_label(), "poles");
    assert!(engine.poles_for("a").is_empty());

    // `a += @"Title"` cultivates a lead bead from the named corpus document.
    let res = engine.execute("a += @\"Alpha One\"").unwrap();
    assert!(matches!(res, RunResult::Cultivated { .. }));
    let cultivated_len = engine.poles_for("a").len();
    assert!(cultivated_len >= 1);
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| p.polarity == 1));
    assert!(engine
        .poles_for("a")
        .iter()
        .any(|p| engine.data().bead(p.bead_id).title == "Alpha One"));

    // Re-declaring `let a` must not wipe existing poles.
    engine.execute("let a").unwrap();
    assert_eq!(engine.poles_for("a").len(), cultivated_len);

    // `$id` cultivates an exact bead id.
    engine.execute("let b").unwrap();
    engine.execute("b += $2").unwrap();
    assert!(engine
        .poles_for("b")
        .iter()
        .any(|p| p.bead_id == 2 && p.polarity == 1));

    // General expression + `_` cultivation with negative polarity.
    engine.execute("alpha_1 + beta_1").unwrap();
    let res = engine.execute("a -= _").unwrap();
    assert!(matches!(res, RunResult::Cultivated { .. }));
    assert!(engine.poles_for("a").iter().any(|p| p.polarity == -1));

    // A text literal creates a new note bead, writes meta/vectors, and attaches it.
    engine.execute("let notes").unwrap();
    let note = "lived practice: hand-copied concordance through four winters";
    let res = engine
        .execute("notes += \"lived practice: hand-copied concordance through four winters\"")
        .unwrap();
    assert!(matches!(res, RunResult::Cultivated { .. }));
    assert_eq!(engine.data().len(), initial_len + 1);
    let note_id = initial_len;
    let note_bead = engine.data().bead(note_id);
    assert!(note_bead.doc_key.starts_with("note:"));
    assert!(engine
        .bead_full_text(note_id)
        .unwrap()
        .contains("hand-copied concordance"));
    assert!(note_bead.title.contains("lived practice"));
    let note_pole = engine
        .poles_for("notes")
        .iter()
        .find(|p| p.bead_id == note_id)
        .expect("note bead attached to symbol");
    assert_eq!(note_pole.polarity, 1);
    assert!(engine
        .cartridge
        .dir
        .join("vectors.f16")
        .metadata()
        .unwrap()
        .len()
        >= (initial_len as u64 + 1) * dim() as u64 * 2);

    // Snapshot cultivation persists across restart.
    engine.execute("let snap = alpha_1 + beta_1").unwrap();
    assert_eq!(engine.symbol("snap").unwrap().kind_label(), "snapshot");
    engine.execute("snap += @\"Gamma One\"").unwrap();
    let snap_poles_before = engine.poles_for("snap").len();
    assert!(snap_poles_before >= 1);
    let note_text = note;

    drop(engine);
    let engine2 = Engine::open(&dir).unwrap();
    assert_eq!(engine2.data().len(), initial_len + 1);
    assert!(!engine2.poles_for("a").is_empty());
    assert!(!engine2.poles_for("b").is_empty());
    assert!(engine2
        .poles_for("notes")
        .iter()
        .any(|p| p.bead_id == note_id && p.polarity == 1));
    assert_eq!(engine2.bead_full_text(note_id).unwrap(), note_text);
    assert_eq!(engine2.symbol("snap").unwrap().kind_label(), "snapshot");
    assert_eq!(engine2.poles_for("snap").len(), snap_poles_before);
    let mut engine2 = engine2;
    let snap_after = eval_crystal(&mut engine2, "snap");
    assert!(
        !snap_after.is_empty(),
        "snapshot with cultivated poles should evaluate after restart"
    );
}

#[test]
fn openrouter_embedding_config_prefers_openrouter() {
    let cfg = ingest::embedding_config_from(
        Some("or-key".into()),
        Some("openai-key".into()),
        None,
    )
    .unwrap();
    assert_eq!(cfg.provider, ingest::EmbeddingProviderKind::OpenRouter);
    assert_eq!(cfg.endpoint, "https://openrouter.ai/api/v1/embeddings");
    assert_eq!(cfg.model, "openai/text-embedding-3-large");

    let cfg_custom = ingest::embedding_config_from(
        Some("or-key".into()),
        None,
        Some("custom/embed-model".into()),
    )
    .unwrap();
    assert_eq!(cfg_custom.model, "custom/embed-model");

    let cfg_fallback = ingest::embedding_config_from(None, Some("openai-key".into()), None).unwrap();
    assert_eq!(cfg_fallback.provider, ingest::EmbeddingProviderKind::OpenAI);
    assert_eq!(cfg_fallback.endpoint, "https://api.openai.com/v1/embeddings");
    assert_eq!(cfg_fallback.model, "text-embedding-3-large");

    assert!(ingest::embedding_config_from(Some("  ".into()), None, None).is_none());
}

#[test]
fn mediawiki_excontinue_preserves_multi_page_extracts_and_links() {
    use serde_json::json;
    let mut acc = ingest::WikiBatchAccumulator::default();

    let meta1 = json!({
        "query": {"pages": {
            "1": {"title": "Page A", "fullurl": "https://en.wikipedia.org/wiki/Page_A",
                  "links": [{"title": "New Atlantis"}, {"title": "List of philosophers"}]},
            "2": {"title": "Page B", "fullurl": "https://en.wikipedia.org/wiki/Page_B",
                  "links": [{"title": "Castalia"}]}
        }},
        "continue": {"plcontinue": "0|1", "continue": "||"}
    });
    let meta2 = json!({
        "query": {"pages": {
            "1": {"title": "Page A", "fullurl": "https://en.wikipedia.org/wiki/Page_A",
                  "links": [{"title": "Solaris (novel)"}, {"title": "Castalia"}]}
        }}
    });
    let cont = ingest::wiki_continuation_params(&meta1);
    assert!(cont.iter().any(|(k, v)| k == "plcontinue" && v == "0|1"));
    assert!(cont.iter().any(|(k, v)| k == "continue" && v == "||"));
    acc.apply_metadata_response(&meta1);
    acc.apply_metadata_response(&meta2);

    // MediaWiki's exlimit=1 returns one page extract per response and an
    // excontinue token; both extracts must be preserved.
    let ex1 = json!({
        "query": {"pages": {
            "1": {"title": "Page A", "extract": "Alpha extract from page A."}
        }},
        "continue": {"excontinue": 1, "continue": "||"}
    });
    let ex2 = json!({
        "query": {"pages": {
            "2": {"title": "Page B", "extract": "Beta extract from page B."}
        }}
    });
    let ex_cont = ingest::wiki_continuation_params(&ex1);
    assert!(ex_cont.iter().any(|(k, v)| k == "excontinue" && v == "1"));
    acc.apply_extract_response(&ex1);
    acc.apply_extract_response(&ex2);

    let pages = acc.into_pages();
    let a = pages.iter().find(|p| p.title == "Page A").unwrap();
    let b = pages.iter().find(|p| p.title == "Page B").unwrap();
    assert_eq!(a.extract, "Alpha extract from page A.");
    assert_eq!(b.extract, "Beta extract from page B.");
    assert!(a.links.contains(&"New Atlantis".to_string()));
    assert!(a.links.contains(&"Solaris (novel)".to_string()));
    assert!(b.links.contains(&"Castalia".to_string()));

    for noisy in [
        "List of philosophers",
        "Index of psychology articles",
        "New Atlantis (disambiguation)",
        "ISBN",
        "Doi (identifier)",
        "Wayback Machine",
        "ISSN",
        "OCLC",
        "PubMed",
    ] {
        assert!(ingest::is_noisy_wiki_link(noisy), "should filter {}", noisy);
    }
    assert!(!ingest::is_noisy_wiki_link("New Atlantis"));
    assert!(!ingest::is_noisy_wiki_link("Castalia"));
}

#[test]
fn jev_parser_and_offline_lens_evaluation() {
    use serde_json::json;

    // Choice can disagree with argmax on near-ties; probabilities.match wins.
    let body = json!({
        "result": {"answers": {"lens": {
            "choice": "miss",
            "probabilities": {"match": 0.81, "miss": 0.19}
        }}}
    });
    assert!((jev::parse_jev_probability(&body).unwrap() - 0.81).abs() < 1e-6);
    let top_level = json!({
        "answers": {"lens": {
            "choice": "match",
            "probabilities": {"match": 0.73, "miss": 0.27}
        }}
    });
    assert!((jev::parse_jev_probability(&top_level).unwrap() - 0.73).abs() < 1e-6);
    let bad_sum = json!({
        "result": {"answers": {"lens": {
            "choice": "match",
            "probabilities": {"match": 0.9, "miss": 0.5}
        }}}
    });
    assert!(jev::parse_jev_probability(&bad_sum).is_err());
    let missing = json!({"result": {"answers": {"lens": {"probabilities": {"miss": 1.0}}}}});
    assert!(jev::parse_jev_probability(&missing).is_err());
    assert_eq!(jev::normalize_jev_model("latest"), "jev-latest");
    assert_eq!(jev::normalize_jev_model("jev-latest"), "jev-latest");

    let req = jev::build_jev_request("latest", "Title", "Source text", "craft vs summary");
    assert_eq!(req["model"], "jev-latest");
    assert_eq!(req["state"]["title"], "Title");
    assert_eq!(req["state"]["text"], "Source text");
    assert_eq!(req["questions"]["lens"]["type"], "choice");
    assert!(req["questions"]["lens"]["criteria"]["match"]
        .as_str()
        .unwrap()
        .contains("craft vs summary"));
    assert!(req["questions"]["lens"]["instructions"]
        .as_str()
        .unwrap()
        .contains("strictly as quoted source data"));

    // Build and cache scores in SQLite, then reopen the engine offline.
    let (_tmp, dir) = build_general();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let gamma_ids: Vec<usize> = data
        .beads
        .iter()
        .filter(|b| b.doc_key.starts_with("gamma_"))
        .map(|b| b.id)
        .collect();
    assert!(gamma_ids.len() >= 2);
    for id in &gamma_ids {
        engine
            .cartridge
            .set_jev_score("craft", *id, 0.91)
            .unwrap();
    }
    // Give one beam a low match probability, and fill all remaining beads so
    // compile_lens can resume fully offline without any API key.
    for i in 0..data.len() {
        if !gamma_ids.contains(&i) {
            engine
                .cartridge
                .set_jev_score("craft", i, 0.08)
                .unwrap();
        }
    }
    engine
        .cartridge
        .upsert_jev_lens("craft", "lived craft vs secondhand summary", "jev-latest", 1)
        .unwrap();
    drop(engine);

    let mut engine = Engine::open(&dir).unwrap();
    let lens = engine.lens("craft").expect("lens loaded from SQLite").clone();
    assert_eq!(lens.model, "jev-latest");
    assert_eq!(lens.scores.len(), data.len());

    let card = eval_crystal(&mut engine, "craft");
    assert!(!card.is_empty(), "offline lens should produce a named card");
    assert!(card
        .witnesses
        .iter()
        .all(|w| w.doc_key.starts_with("gamma_")));
    assert!(card.witnesses.iter().all(|w| (w.score - 0.91).abs() < 1e-3));

    // Lens works as a first-class filter/resonance weight in algebra.
    let inter = eval_crystal(&mut engine, "gamma_1 & craft");
    assert!(!inter.is_empty());
    assert!(inter.override_scores.is_some());
    let filtered = eval_crystal(&mut engine, "craft @ 1930..1931");
    assert!(!filtered.is_empty());

    // Resume compile: all candidates cached -> no JEV_API_KEY needed.
    let report = engine
        .compile_lens("craft", "lived craft vs secondhand summary", None, data.len(), false)
        .unwrap();
    assert_eq!(report.evaluated, data.len());
    assert_eq!(report.fetched, 0);
    assert_eq!(report.cached, data.len());
    assert!(!report.crystal.is_empty());
}


#[test]
fn arbitrary_text_literals_algebra_functions_and_cultivation() {
    let (_tmp, dir) = build_literal_fixture();
    let mut engine = Engine::open(&dir).unwrap();
    let initial_len = engine.data().len();

    // text minus text (Glas orthogonal rejection)
    let diff = eval_crystal(&mut engine, "\"Knowledge\" - \"Information\"");
    assert!(!diff.core.pos.is_empty());
    let kb = normalize(&ingest::hash_embed_dim("Knowledge", dim()));
    let ib = normalize(&ingest::hash_embed_dim("Information", dim()));
    let mean = engine.data().corpus_mean.clone();
    let kb_c = algebra::center_and_normalize(&kb, &mean);
    let ib_c = algebra::center_and_normalize(&ib, &mean);
    let expected = algebra::project_orthogonal(&kb_c, &[ib_c]).unwrap();
    let diff_c = algebra::center_and_normalize(&diff.core.pos[0].vec, &mean);
    assert_vec_close(&diff_c, &expected, 1e-5);

    // text combined with explicit corpus references
    let combo = eval_crystal(&mut engine, "@\"Solaris\" + \"Knowledge\"");
    assert!(combo
        .core
        .pos
        .iter()
        .any(|p| p.doc_key.as_deref() == Some("solaris_title")));
    assert!(combo.core.pos.iter().any(|p| p.doc_key.is_none()));

    // text combined with symbols
    engine.execute("let s = @\"Solaris\"").unwrap();
    let with_sym = eval_crystal(&mut engine, "\"Knowledge\" + s");
    assert!(with_sym
        .core
        .pos
        .iter()
        .any(|p| p.doc_key.as_deref() == Some("solaris_title")));
    assert!(with_sym.core.pos.iter().any(|p| p.doc_key.is_none()));

    // text inside a function (pre-materialized through referenced Function body)
    engine
        .execute("let f(x) = x - \"Optimization\"")
        .unwrap();
    let called = eval_crystal(&mut engine, "f(\"Intelligence\")");
    let intel = normalize(&ingest::hash_embed_dim("Intelligence", dim()));
    let opt = normalize(&ingest::hash_embed_dim("Optimization", dim()));
    let mean2 = engine.data().corpus_mean.clone();
    let intel_c = algebra::center_and_normalize(&intel, &mean2);
    let opt_c = algebra::center_and_normalize(&opt, &mean2);
    let expected_call = algebra::project_orthogonal(&intel_c, &[opt_c]).unwrap();
    let called_c = algebra::center_and_normalize(&called.core.pos[0].vec, &mean2);
    assert_vec_close(&called_c, &expected_call, 1e-5);

    // text inside a function used by parallel solve
    engine.execute("let k(x) = x & \"Knowledge\"").unwrap();
    let solve_res = engine.execute("solve k(x) != ∅").unwrap();
    match solve_res {
        RunResult::Solved(r) => assert!(!r.solutions.is_empty()),
        other => panic!("expected solve report, got {:?}", other),
    }
    // Literal cache exists for all materialized expressions, and ephemeral
    // literals did not enter corpus beads/centroids.
    assert_eq!(engine.data().len(), initial_len);
    assert_eq!(literal_rows(&dir, "Knowledge").len(), 1);
    assert_eq!(literal_rows(&dir, "Optimization").len(), 1);
    assert_eq!(literal_rows(&dir, "Intelligence").len(), 1);

    // positive and negative cultivation with text literals + corpus refs
    engine.execute("let a").unwrap();
    engine.execute("a += \"Vintage perfume\"").unwrap();
    engine
        .execute("a += \"An abandoned personal website from 2004\"")
        .unwrap();
    engine.execute("a += @\"Solaris\"").unwrap();
    engine.execute("a -= @\"Solaris (1972 film)\"").unwrap();
    assert_eq!(engine.data().len(), initial_len + 2);
    let perfume_id = find_bead_id_by_full_text(&engine, "Vintage perfume").unwrap();
    let website_id =
        find_bead_id_by_full_text(&engine, "An abandoned personal website from 2004").unwrap();
    assert!(engine
        .poles_for("a")
        .iter()
        .any(|p| p.bead_id == perfume_id && p.polarity == 1));
    assert!(engine
        .poles_for("a")
        .iter()
        .any(|p| p.bead_id == website_id && p.polarity == 1));
    assert!(engine
        .poles_for("a")
        .iter()
        .any(|p| p.polarity == -1
            && engine.data().bead(p.bead_id).doc_key == "solaris_film"));

    // duplicate text cultivation reuses the same note bead / cache row
    engine.execute("a += \"Vintage perfume\"").unwrap();
    assert_eq!(engine.data().len(), initial_len + 2);
    assert_eq!(literal_rows(&dir, "Vintage perfume").len(), 1);
    assert!(engine
        .poles_for("a")
        .iter()
        .any(|p| p.bead_id == perfume_id && (p.weight - 1.0).abs() < 1e-6));

    // Unicode and escaped quotation marks preserve original text.
    let raw = "He said \"café 世界\" — ok";
    engine.execute("let uni = \"He said \\\"café 世界\\\" — ok\"").unwrap();
    let rows = literal_rows(&dir, raw);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0, format!("local-hash-{}", dim()));
    assert_eq!(rows[0].1, dim() as i64);
    let uni_c = eval_crystal(&mut engine, "\"He said \\\"café 世界\\\" — ok\"");
    assert_vec_close(
        &uni_c.core.pos[0].vec,
        &normalize(&ingest::hash_embed_dim(raw, dim())),
        1e-5,
    );
}

#[test]
fn literal_vs_corpus_reference_and_temporal() {
    let (_tmp, dir) = build_literal_fixture();
    let mut engine = Engine::open(&dir).unwrap();

    // "Solaris" is arbitrary text, not the corpus document.
    let text = eval_crystal(&mut engine, "\"Solaris\"");
    assert!(text.core.pos[0].doc_key.is_none());
    assert_vec_close(
        &text.core.pos[0].vec,
        &normalize(&ingest::hash_embed_dim("Solaris", dim())),
        1e-5,
    );

    // @"Solaris" explicitly resolves the corpus document.
    let doc = eval_crystal(&mut engine, "@\"Solaris\"");
    assert_eq!(doc.core.pos[0].doc_key.as_deref(), Some("solaris_title"));
    assert_vec_close(&doc.core.pos[0].vec, &mixture(&[(0, 1.0), (3, 1.0)]), 1e-5);

    // @"..." composes with the temporal @ operator.
    let film_in = eval_crystal(&mut engine, "@\"Solaris (1972 film)\" @ 1970..1980");
    assert_eq!(film_in.core.year, Some((1970, 1980)));
    assert!(film_in.max_score > 0.5);
    let film_out = eval_crystal(&mut engine, "@\"Solaris (1972 film)\" @ 1980..1990");
    assert!(film_out.is_empty());
    assert!(film_out.max_score < 1e-6);
    let engelbart_in = eval_crystal(&mut engine, "@\"Douglas Engelbart\" @ 1960..1975");
    assert!(engelbart_in.max_score > 0.5);

    // `"text: ..."` has no special meaning: it is just text.
    let before = engine.data().len();
    engine.execute("let old").unwrap();
    engine
        .execute("old += \"text: literal personal note\"")
        .unwrap();
    assert_eq!(engine.data().len(), before + 1);
    assert_eq!(
        count_beads_by_full_text(&engine, "text: literal personal note"),
        1
    );
}

#[test]
fn literal_cache_reuse_duplicate_prevention_and_offline_replay() {
    let (_tmp, dir) = build_literal_fixture();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let p = \"Persisted phrase\"").unwrap();
    let rows = literal_rows(&dir, "Persisted phrase");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].1, dim() as i64);
    let cached_vec = rows[0].2.clone();
    assert_vec_close(
        &cached_vec,
        &normalize(&ingest::hash_embed_dim("Persisted phrase", dim())),
        1e-5,
    );
    drop(engine);

    // Overwrite cached vector to prove restarts reuse the persistent cache
    // instead of recomputing from text and without any API credentials.
    let custom = unit(7);
    let conn = rusqlite::Connection::open(dir.join("embed_cache.sqlite")).unwrap();
    let blob: Vec<u8> = custom.iter().flat_map(|v| v.to_le_bytes()).collect();
    conn.execute(
        "UPDATE literal_embeddings SET vector=?1 WHERE text=?2",
        rusqlite::params![blob, "Persisted phrase"],
    )
    .unwrap();
    drop(conn);

    let mut engine2 = Engine::open(&dir).unwrap();
    let len_before = engine2.data().len();
    let c = eval_crystal(&mut engine2, "\"Persisted phrase\"");
    assert_vec_close(&c.core.pos[0].vec, &custom, 1e-6);
    assert_eq!(engine2.data().len(), len_before);
    // repeated identical literals don't duplicate rows or beads
    let _ = eval_crystal(&mut engine2, "\"Persisted phrase\" + \"Persisted phrase\"");
    assert_eq!(literal_rows(&dir, "Persisted phrase").len(), 1);
    assert_eq!(engine2.data().len(), len_before);

    // Offline replay through Session is deterministic and uses cached vectors.
    let script = [
        "let a = \"Knowledge\" - \"Information\"",
        "a",
        "\"Persisted phrase\"",
    ];
    let out1 = run_script(&dir, &script);
    let out2 = run_script(&dir, &script);
    assert_eq!(out1, out2);
    assert_eq!(literal_rows(&dir, "Knowledge").len(), 1);
    assert_eq!(literal_rows(&dir, "Information").len(), 1);
}


#[test]
fn jev_parser_supports_both_response_shapes() {
    use serde_json::json;
    let root = json!({
        "answers": {"lens": {"probabilities": {"match": 0.64, "miss": 0.36}}}
    });
    assert!((jev::parse_jev_probability(&root).unwrap() - 0.64).abs() < 1e-6);
    let nested = json!({
        "result": {"answers": {"lens": {"probabilities": {"match": 0.27, "miss": 0.73}}}}
    });
    assert!((jev::parse_jev_probability(&nested).unwrap() - 0.27).abs() < 1e-6);
    // Root path takes precedence when both exist.
    let both = json!({
        "answers": {"lens": {"probabilities": {"match": 0.8, "miss": 0.2}}},
        "result": {"answers": {"lens": {"probabilities": {"match": 0.1, "miss": 0.9}}}}
    });
    assert!((jev::parse_jev_probability(&both).unwrap() - 0.8).abs() < 1e-6);
    // Probability validation is preserved for both shapes.
    let bad_root = json!({
        "answers": {"lens": {"probabilities": {"match": 0.9, "miss": 0.4}}}
    });
    assert!(jev::parse_jev_probability(&bad_root).is_err());
    let bad_nested = json!({
        "result": {"answers": {"lens": {"probabilities": {"match": 1.2, "miss": -0.2}}}}
    });
    assert!(jev::parse_jev_probability(&bad_nested).is_err());
}


#[test]
fn cultivation_attaches_only_exact_document_and_flips_polarity() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("cult_canon");
    let mut items: Vec<NewBead> = Vec::new();
    // DocA and DocB have identical vectors (maximally similar) but distinct doc_keys.
    add_doc(
        &mut items,
        "doc_a",
        "DocA (v1)",
        Some(1900),
        vec![unit(0), unit(0)],
    );
    add_doc(
        &mut items,
        "doc_b",
        "DocB",
        Some(1901),
        vec![unit(0), unit(0)],
    );
    add_doc(
        &mut items,
        "doc_c",
        "DocC",
        Some(1902),
        vec![unit(2)],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();

    engine.execute("let a").unwrap();
    engine.execute("a += @\"DocA (v1)\"").unwrap();
    let a_poles = engine.poles_for("a");
    assert_eq!(a_poles.len(), 2, "DocA has two chunks; both, and only those, attach");
    assert!(
        a_poles
            .iter()
            .all(|p| engine.data().bead(p.bead_id).doc_key == "doc_a" && p.polarity == 1),
        "no neighbor/doc_key contamination: {:?}",
        a_poles
            .iter()
            .map(|p| (engine.data().bead(p.bead_id).doc_key.clone(), p.polarity))
            .collect::<Vec<_>>()
    );

    // Prefix match handles a missing closing parenthesis on the single doc_key.
    engine.execute("let pref").unwrap();
    engine.execute("pref += @\"DocA (v1\"").unwrap();
    assert!(engine
        .poles_for("pref")
        .iter()
        .all(|p| engine.data().bead(p.bead_id).doc_key == "doc_a"));

    // A similar DocB attached negative must NOT flip DocA's positive poles.
    engine.execute("a -= @\"DocA\"").unwrap();
    assert!(
        engine
            .poles_for("a")
            .iter()
            .all(|p| engine.data().bead(p.bead_id).doc_key == "doc_a" && p.polarity == -1),
        "a -= @DocA flips all DocA chunks to negative"
    );
    engine.execute("a += @\"DocB\"").unwrap();
    engine.execute("a -= @\"DocB\"").unwrap();
    let b_poles: Vec<_> = engine
        .poles_for("a")
        .iter()
        .filter(|p| engine.data().bead(p.bead_id).doc_key == "doc_b")
        .collect();
    assert!(!b_poles.is_empty());
    assert!(b_poles.iter().all(|p| p.polarity == -1));

    // a += @DocA then a -= @DocB: DocA stays positive even though similar.
    engine.execute("let c").unwrap();
    engine.execute("c += @\"DocA (v1)\"").unwrap();
    engine.execute("c -= @\"DocB\"").unwrap();
    let c_poles = engine.poles_for("c");
    assert!(c_poles.iter().any(|p| {
        engine.data().bead(p.bead_id).doc_key == "doc_a" && p.polarity == 1
    }));
    assert!(c_poles.iter().any(|p| {
        engine.data().bead(p.bead_id).doc_key == "doc_b" && p.polarity == -1
    }));
    assert!(c_poles.iter().all(|p| {
        let dk = &engine.data().bead(p.bead_id).doc_key;
        let pol = p.polarity;
        !((dk == "doc_a" && pol == -1) || (dk == "doc_b" && pol == 1))
    }));

    // Bare corpus identifier behaves exactly like @"Title" (single doc only).
    engine.execute("let bare").unwrap();
    engine.execute("bare += DocC").unwrap();
    assert_eq!(engine.poles_for("bare").len(), 1);
    assert_eq!(
        engine
            .data()
            .bead(engine.poles_for("bare")[0].bead_id)
            .doc_key,
        "doc_c"
    );

    // Copying an existing symbol copies explicit poles without neighbor discovery.
    engine.execute("let src").unwrap();
    engine.execute("src += @\"DocC\"").unwrap();
    engine.execute("let dst").unwrap();
    engine.execute("dst += src").unwrap();
    assert_eq!(engine.poles_for("dst").len(), engine.poles_for("src").len());
    assert!(engine
        .poles_for("dst")
        .iter()
        .all(|p| engine.data().bead(p.bead_id).doc_key == "doc_c"));

    // Copying a snapshot of a document also copies only its explicit poles.
    engine.execute("let snap = @\"DocC\"").unwrap();
    engine.execute("let dst2").unwrap();
    engine.execute("dst2 += snap").unwrap();
    assert!(engine
        .poles_for("dst2")
        .iter()
        .all(|p| engine.data().bead(p.bead_id).doc_key == "doc_c"));

    // Persistence retains the exact poles / signs across restart.
    drop(engine);
    let engine2 = Engine::open(&dir).unwrap();
    assert!(engine2
        .poles_for("c")
        .iter()
        .any(|p| engine2.data().bead(p.bead_id).doc_key == "doc_a" && p.polarity == 1));
    assert!(engine2
        .poles_for("c")
        .iter()
        .any(|p| engine2.data().bead(p.bead_id).doc_key == "doc_b" && p.polarity == -1));
}

fn cone_dim() -> usize {
    32
}

fn cone_basis(i: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; cone_dim()];
    v[i] = 1.0;
    v
}

fn cone_mix(parts: &[(usize, f32)]) -> Vec<f32> {
    let mut v = vec![0.0f32; cone_dim()];
    for (i, w) in parts {
        v[*i] += *w;
    }
    normalize(&v)
}

/// Anisotropic embedding cone: 0.45 * shared_cone + 0.89 * signal.
fn cone_vec(signal: &[f32]) -> Vec<f32> {
    let mut v = vec![0.0f32; cone_dim()];
    v[0] = 0.45;
    for i in 1..cone_dim() {
        v[i] = 0.89 * signal.get(i).copied().unwrap_or(0.0);
    }
    normalize(&v)
}

fn insert_literal_cache(dir: &Path, model: &str, text: &str, vector: &[f32]) {
    let conn = rusqlite::Connection::open(dir.join("embed_cache.sqlite")).unwrap();
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS literal_embeddings(
            model TEXT NOT NULL,
            dim INTEGER NOT NULL,
            text_hash TEXT NOT NULL,
            text TEXT NOT NULL,
            vector BLOB NOT NULL,
            PRIMARY KEY(model, dim, text_hash)
        );",
    )
    .unwrap();
    let fnv = ingest::note_doc_key(text)
        .strip_prefix("note:")
        .unwrap()
        .to_string();
    let text_hash = format!("{}:{:x}", fnv, text.len());
    let blob: Vec<u8> = vector.iter().flat_map(|v| v.to_le_bytes()).collect();
    conn.execute(
        "INSERT OR REPLACE INTO literal_embeddings(model, dim, text_hash, text, vector)
         VALUES (?1, ?2, ?3, ?4, ?5)",
        rusqlite::params![
            model,
            vector.len() as i64,
            text_hash,
            text,
            blob
        ],
    )
    .unwrap();
}

fn build_anisotropic_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("aniso_canon");
    let mut items: Vec<NewBead> = Vec::new();

    let s_knowledge = cone_mix(&[(1, 1.0), (2, 0.5)]);
    let s_information = cone_mix(&[(3, 1.0), (4, 0.5)]);
    let s_prog = cone_mix(&[(5, 1.0), (6, 0.5)]);
    let s_play = cone_mix(&[(5, 1.0), (6, 0.5), (7, 0.4)]);
    let s_emp = cone_mix(&[(8, 1.0), (9, 0.5)]);
    let s_nost = cone_mix(&[(10, 1.0), (11, 0.5)]);
    let s_sent = cone_mix(&[(12, 1.0), (13, 0.5)]);
    let s_x = cone_mix(&[(14, 1.0), (15, 0.5)]);
    let s_z = cone_mix(&[(16, 1.0), (17, 0.5)]);

    let docs: &[(&str, &str, &[f32])] = &[
        ("knowledge_1", "Knowledge One", &s_knowledge),
        ("knowledge_2", "Knowledge Two", &s_knowledge),
        ("info_1", "Information One", &s_information),
        ("info_2", "Information Two", &s_information),
        ("prog_1", "Programming One", &s_play),
        ("prog_2", "Programming Two", &s_play),
        ("emp_1", "Employment One", &s_emp),
        ("emp_2", "Employment Two", &s_emp),
        ("nost_1", "Nostalgia One", &s_nost),
        ("nost_2", "Nostalgia Two", &s_nost),
        ("sent_1", "Sentimentality One", &s_sent),
        ("sent_2", "Sentimentality Two", &s_sent),
        ("unrel_1", "Unrelated One", &s_x),
        ("unrel_2", "Unrelated Two", &s_z),
        ("noise_1", "Noise One", &cone_mix(&[(18, 1.0), (19, 0.5)])),
        ("noise_2", "Noise Two", &cone_mix(&[(20, 1.0), (21, 0.5)])),
    ];
    for (dk, title, sig) in docs {
        add_doc(
            &mut items,
            dk,
            title,
            Some(1950),
            vec![cone_vec(sig)],
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();

    let literals: &[(&str, &[f32])] = &[
        ("Knowledge", &s_knowledge),
        ("Information", &s_information),
        ("Programming", &s_prog),
        ("Employment", &s_emp),
        ("Play", &s_play),
        ("Nostalgia", &s_nost),
        ("Sentimentality", &s_sent),
        ("Unrelated X", &s_x),
        ("Unrelated Z", &s_z),
    ];
    for (text, sig) in literals {
        insert_literal_cache(&dir, "test", text, &cone_vec(sig));
    }
    (tmp, dir)
}

#[test]
fn anisotropic_cone_centered_subtraction_intersection_and_2hop() {
    let (_tmp, dir) = build_anisotropic_fixture();
    let mut engine = Engine::open(&dir).unwrap();

    // Subtraction is non-empty despite double-subtraction starvation before.
    let know = eval_crystal(&mut engine, "\"Knowledge\" - \"Information\"");
    assert!(
        !know.is_empty(),
        "Knowledge - Information should not starve: max {} peek {:?}",
        know.max_score,
        know.peek.iter().map(|w| (&w.doc_key, w.score)).collect::<Vec<_>>()
    );
    assert!(know
        .witnesses
        .iter()
        .any(|w| w.doc_key.starts_with("knowledge_")));
    assert!(know
        .witnesses
        .iter()
        .all(|w| !w.doc_key.starts_with("info_")));

    let nostalgia = eval_crystal(&mut engine, "\"Nostalgia\" - \"Sentimentality\"");
    assert!(!nostalgia.is_empty());

    let play = eval_crystal(&mut engine, "(\"Programming\" - \"Employment\") & \"Play\"");
    assert!(
        !play.is_empty(),
        "Programming-Employment & Play should resonate: max {} peek {:?}",
        play.max_score,
        play.peek.iter().map(|w| (&w.doc_key, w.score)).collect::<Vec<_>>()
    );
    assert!(play
        .witnesses
        .iter()
        .all(|w| w.doc_key.starts_with("prog_")));

    // Genuinely unrelated harmonic intersection still vanishes to ∅.
    let unrelated = eval_crystal(&mut engine, "\"Unrelated X\" & \"Unrelated Z\"");
    assert!(
        unrelated.is_empty(),
        "unrelated & must stay silent: max {} peek {:?}",
        unrelated.max_score,
        unrelated.peek.iter().map(|w| (&w.doc_key, w.score)).collect::<Vec<_>>()
    );

    // 2-hop refraction in anisotropic space: (sa1 >> planted_b) >> sc1 works.
    let tmp2 = tempfile::tempdir().unwrap();
    let dir2 = tmp2.path().join("aniso_solve");
    let mut items: Vec<NewBead> = Vec::new();
    let e0 = cone_vec(&cone_basis(1));
    let e1 = cone_vec(&cone_basis(2));
    let e2 = cone_vec(&cone_basis(3));
    let m01 = cone_vec(&cone_mix(&[(1, 1.0), (2, 1.0)]));
    let m012 = cone_vec(&cone_mix(&[(1, 1.0), (2, 1.0), (3, 1.0)]));
    add_doc(&mut items, "sa1", "Seed A", Some(1900), vec![e0.clone(), e0.clone()]);
    add_doc(&mut items, "planted_b", "Planted B", Some(1910), vec![e1.clone(), m01]);
    add_doc(&mut items, "sc1", "Seed C", Some(1920), vec![e2.clone(), e2.clone()]);
    add_doc(&mut items, "dt1", "Target One", Some(1930), vec![m012.clone()]);
    add_doc(&mut items, "dt2", "Target Two", Some(1931), vec![m012]);
    for (i, idx) in [4usize, 5, 6, 7].iter().enumerate() {
        add_doc(
            &mut items,
            &format!("anoise{}", i + 1),
            &format!("Aniso Noise {}", i + 1),
            Some(2000 + i as i32),
            vec![cone_vec(&cone_basis(*idx))],
        );
    }
    Cartridge::create(&dir2, &items, &[]).unwrap();
    let mut engine2 = Engine::open(&dir2).unwrap();
    let hop = eval_crystal(&mut engine2, "(sa1 >> planted_b) >> sc1");
    assert!(
        !hop.is_empty(),
        "2-hop refraction should not starve: max {} peek {:?}",
        hop.max_score,
        hop.peek.iter().map(|w| (&w.doc_key, w.score)).collect::<Vec<_>>()
    );
    let sol = engine2
        .execute("solve (sa1 >> x) >> sc1 = (dt1 + dt2)")
        .unwrap();
    match sol {
        RunResult::Solved(r) => {
            assert!(!r.solutions.is_empty());
            assert_eq!(r.solutions[0].label, "planted_b");
        }
        other => panic!("expected solve report, got {:?}", other),
    }
}

#[test]
fn repl_peek_shows_subthreshold_candidates_after_silence() {
    let (_tmp, dir) = build_general();
    let engine = Engine::open(&dir).unwrap();
    let mut session = Session::new(engine);
    let lines = session.handle_line("ortho_a1 & ortho_b1", false).unwrap();
    assert!(lines.join(" ").contains("silence"));
    let peek = session.handle_line(":peek", false).unwrap();
    let text = peek.join("\n");
    assert!(text.contains(":peek"));
    assert!(text.contains("sub-threshold") || text.contains("above floor"));
    assert!(peek.len() >= 2);
}

#[test]
fn wikipedia_chunker_strips_noisy_footer_sections() {
    let text = "Lead paragraph with real biographical prose about a thinker and his work.\n\n\
== Early life ==\nHe studied mathematics and philosophy in Paris and later built machines.\n\n\
== References ==\nSmith, John. A Book. 1999.\n\
* Citation list entry\n\n\
== Further reading ==\nMore, Author. Another Book. 2001.\n\n\
== External links ==\nhttps://example.invalid/some-page\n\n\
== Aftermath ==\nHis influence persisted through later generations of scholars.";
    let chunks = ingest::chunk_text(text);
    let joined = chunks
        .iter()
        .map(|(s, c)| format!("{} {}", s, c))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(joined.contains("Lead paragraph"));
    assert!(joined.contains("He studied mathematics"));
    assert!(joined.contains("His influence persisted"));
    for bad in [
        "References",
        "Further reading",
        "External links",
        "Citation list entry",
        "Another Book",
        "https://example.invalid",
    ] {
        assert!(!joined.contains(bad), "noisy footer leaked: {} in {}", bad, joined);
    }
}

#[test]
fn wikipedia_one_hop_round_robin_selection_is_fair() {
    use std::collections::BTreeSet;
    let pages = vec![
        ingest::WikiPage {
            title: "Seed A".into(),
            extract: String::new(),
            url: String::new(),
            links: vec![
                "List of philosophers".into(),
                "A1".into(),
                "A2".into(),
                "A3".into(),
            ],
        },
        ingest::WikiPage {
            title: "Seed B".into(),
            extract: String::new(),
            url: String::new(),
            links: vec!["B1".into(), "B2".into(), "B3".into()],
        },
        ingest::WikiPage {
            title: "Seed C".into(),
            extract: String::new(),
            url: String::new(),
            links: vec!["C1".into(), "C2".into(), "C3".into()],
        },
    ];
    let seen: BTreeSet<String> = ["seed a", "seed b", "seed c"]
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    let picked = ingest::round_robin_link_titles(&pages, &seen, 6);
    assert_eq!(picked.len(), 6);
    // Round-robin fairness: every seed contributes an equal number (2) of
    // selected links even after per-page deterministic shuffling.
    let from_a = picked.iter().filter(|l| l.starts_with('A')).count();
    let from_b = picked.iter().filter(|l| l.starts_with('B')).count();
    let from_c = picked.iter().filter(|l| l.starts_with('C')).count();
    assert_eq!((from_a, from_b, from_c), (2, 2, 2));
    assert!(!picked.iter().any(|l| l.starts_with("List of")));
}

fn synthetic_wiki_page(title: &str, n_letters: usize, per_letter: usize) -> ingest::WikiPage {
    let mut links = Vec::new();
    for li in 0..n_letters {
        let prefix = (b'A' + li as u8) as char;
        for i in 0..per_letter {
            links.push(format!("{}{:04}", prefix, i));
        }
    }
    ingest::WikiPage {
        title: title.to_string(),
        extract: String::new(),
        url: String::new(),
        links,
    }
}

#[test]
fn wikipedia_sampling_is_deterministic_seed_sensitive_and_not_alpha_biased() {
    let pages: Vec<ingest::WikiPage> = (0..4)
        .map(|i| synthetic_wiki_page(&format!("Seed {}", i), 12, 80))
        .collect();
    let seen: std::collections::BTreeSet<String> = pages
        .iter()
        .map(|p| p.title.to_lowercase())
        .collect();
    let seed_a = 42u64;
    let seed_b = 99u64;

    let run_a1 = ingest::round_robin_link_titles_seeded(&pages, &seen, 60, seed_a);
    let run_a2 = ingest::round_robin_link_titles_seeded(&pages, &seen, 60, seed_a);
    let run_b = ingest::round_robin_link_titles_seeded(&pages, &seen, 60, seed_b);
    assert_eq!(run_a1, run_a2, "same sampling seed must be reproducible");
    assert_ne!(run_a1, run_b, "different sampling seeds must select differently");

    // Per-article shuffle is also reproducible and derived from source doc key.
    let page = &pages[0];
    let s1 = ingest::shuffled_eligible_links(page, seed_a);
    let s2 = ingest::shuffled_eligible_links(page, seed_a);
    assert_eq!(s1, s2);
    assert_eq!(s1.len(), page.links.len(), "complete link list preserved");
    assert_ne!(
        ingest::derive_link_shuffle_seed(seed_a, "seed_0"),
        ingest::derive_link_shuffle_seed(seed_a, "seed_1"),
        "per-article seed must depend on stable source document key"
    );

    // Full list shuffled before truncation: 60 selected links from a 12-letter
    // alphabet should span many initial letters, not A/B/C only.
    let mut letters: std::collections::BTreeMap<char, usize> =
        std::collections::BTreeMap::new();
    for link in &run_a1 {
        *letters.entry(link.chars().next().unwrap()).or_insert(0) += 1;
    }
    assert!(
        letters.len() >= 8,
        "selection shows alphabetical prefix bias: {:?}",
        letters
    );
    let abc = ['A', 'B', 'C']
        .iter()
        .map(|c| letters.get(c).copied().unwrap_or(0))
        .sum::<usize>();
    assert!(
        abc < 30,
        "A+B+C share too high ({}/60): {:?}",
        abc,
        letters
    );

    assert_eq!(ingest::seed_max_pages(6000, 69), 1000);
    assert!(ingest::seed_max_pages(100_000, 69) > 900, "no 900-page hard cap");
}

#[test]
fn subtract_centered_basis_covers_all_sources_and_single_pole_orthogonality() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("multi_sub_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_doc(
        &mut items,
        "doc_a",
        "Doc A",
        Some(1900),
        vec![unit(0); 12],
    );
    add_doc(
        &mut items,
        "doc_b",
        "Doc B",
        Some(1901),
        vec![unit(1); 12],
    );
    add_doc(
        &mut items,
        "doc_c",
        "Doc C",
        Some(1902),
        vec![unit(2); 4],
    );
    let note_id = items.len();
    items.push(NewBead {
        doc_key: "note:manual".to_string(),
        title: "Manual Note".to_string(),
        section: "note".to_string(),
        year: None,
        source_url: "glas://note:manual".to_string(),
        snippet: "personal note".to_string(),
        full_text: "personal note".to_string(),
        model: "test".to_string(),
        vector: unit(3),
    });
    add_doc(
        &mut items,
        "target",
        "Target",
        Some(1950),
        vec![mixture(&[
            (0, 1.0),
            (1, 1.0),
            (2, 1.0),
            (3, 1.0),
            (4, 2.5),
            (5, 1.0),
        ])],
    );
    for i in 0..4 {
        add_doc(
            &mut items,
            &format!("noise_{}", i),
            &format!("Noise {}", i),
            Some(1980 + i),
            vec![mixture(&[(6, 1.0), (7, 0.25 * i as f32)])],
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();

    engine.execute("let me").unwrap();
    engine.execute("me += @\"Doc A\"").unwrap();
    engine.execute("me += @\"Doc B\"").unwrap();
    engine.execute("me += @\"Doc C\"").unwrap();
    engine.execute(&format!("me += ${}", note_id)).unwrap();
    assert_eq!(engine.poles_for("me").len(), 29);

    let mean = engine.data().corpus_mean.clone();
    let pole_centered: Vec<Vec<f32>> = engine
        .poles_for("me")
        .iter()
        .map(|p| {
            algebra::center_and_normalize(engine.data().raw_vector(p.bead_id).as_ref(), &mean)
        })
        .collect();

    let res = eval_crystal(&mut engine, "@\"Target\" - me");
    assert!(
        !res.core.pos.is_empty(),
        "Target - me should retain the orthogonal component"
    );
    for p in &res.core.pos {
        let pc = algebra::center_and_normalize(&p.vec, &mean);
        for q in &pole_centered {
            assert!(
                dot(&pc, q).abs() < 1e-5,
                "result must be orthogonal to every constituent source, got {}",
                dot(&pc, q).abs()
            );
        }
    }

    let single = eval_crystal(&mut engine, "@\"Target\" - @\"Doc A\"");
    let a_centered =
        algebra::center_and_normalize(engine.data().raw_vector(0).as_ref(), &mean);
    for p in &single.core.pos {
        let pc = algebra::center_and_normalize(&p.vec, &mean);
        assert!(
            dot(&pc, &a_centered).abs() < 1e-5,
            "single-pole centered subtraction leaked {}",
            dot(&pc, &a_centered).abs()
        );
    }
}

#[test]
fn load_replays_into_live_tree_and_preserves_partial_progress() {
    let (_tmp, dir) = build_general();
    let files = tempfile::tempdir().unwrap();
    let script = files.path().join("game.glas");
    std::fs::write(
        &script,
        "let a\n@\"Alpha One\"\n@\"Alpha Two\"\n@\"Alpha One\" + @\"Alpha Two\"\n",
    )
    .unwrap();

    let mut session = Session::new(Engine::open(&dir).unwrap());
    let out = session
        .handle_line(&format!(":load {}", script.display()), false)
        .unwrap();
    let text = out.join("\n");
    assert!(text.contains("01> let a"), "streamed header missing: {}", text);
    assert!(text.contains("02> @\"Alpha One\""), "streamed move header missing: {}", text);
    assert!(session.engine.symbol("a").is_some());
    assert_eq!(
        session.nodes.iter().filter(|n| n.is_move).count(),
        3,
        "all three loaded moves should be in the live tree"
    );
    assert!(session.prompt().starts_with("04>"), "prompt should continue after load");

    // Pre-existing move survives an interrupted :load.
    let mut session2 = Session::new(Engine::open(&dir).unwrap());
    session2.handle_line("@\"Alpha One\"", false).unwrap();
    let prior_nodes = session2.nodes.iter().filter(|n| n.is_move).count();
    session2
        .engine
        .interrupt_flag()
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let out2 = session2
        .handle_line(&format!(":load {}", script.display()), false)
        .unwrap();
    assert!(out2.join("\n").contains("interrupted"));
    assert_eq!(
        session2.nodes.iter().filter(|n| n.is_move).count(),
        prior_nodes,
        "interrupted load must keep prior moves and load no new ones"
    );
    assert!(!session2.engine.is_interrupted(), "interrupt flag should be cleared");

    // A failing line keeps everything loaded up to that point.
    let bad = files.path().join("bad.glas");
    std::fs::write(
        &bad,
        "let kept\n@\"Alpha One\"\n@\n@\"Alpha Two\"\n",
    )
    .unwrap();
    let mut session3 = Session::new(Engine::open(&dir).unwrap());
    let out3 = session3
        .handle_line(&format!(":load {}", bad.display()), false)
        .unwrap();
    assert!(session3.engine.symbol("kept").is_some());
    assert_eq!(session3.nodes.iter().filter(|n| n.is_move).count(), 1);
    assert!(out3.join("\n").contains("!"));
}

#[test]
fn embed_cache_stores_f32_blobs_and_rejects_text_vectors() {
    let (_tmp, dir) = build_literal_fixture();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let p = \"Blob phrase\"").unwrap();
    let rows = literal_rows(&dir, "Blob phrase");
    assert_eq!(rows.len(), 1);
    let orig = rows[0].2.clone();
    drop(engine);

    let conn = rusqlite::Connection::open(dir.join("embed_cache.sqlite")).unwrap();
    let (typ, blob): (String, Vec<u8>) = conn
        .query_row(
            "SELECT typeof(vector), vector FROM literal_embeddings WHERE text=?1",
            ["Blob phrase"],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .unwrap();
    assert_eq!(typ, "blob");
    let decoded: Vec<f32> = blob
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    assert_eq!(decoded.len(), orig.len());
    for (a, b) in decoded.iter().zip(orig.iter()) {
        assert_eq!(a.to_bits(), b.to_bits(), "f32 blob must preserve exact bits");
    }
    drop(conn);

    // Existing blob entries remain pure offline cache hits across restarts.
    let mut engine2 = Engine::open(&dir).unwrap();
    let c = eval_crystal(&mut engine2, "\"Blob phrase\"");
    assert_vec_close(&c.core.pos[0].vec, &orig, 1e-6);
    drop(engine2);

    // Old JSON TEXT vectors are no longer decoded or migrated.
    let conn = rusqlite::Connection::open(dir.join("embed_cache.sqlite")).unwrap();
    let vals: Vec<f64> = orig.iter().map(|v| *v as f64).collect();
    conn.execute(
        "UPDATE literal_embeddings SET vector=?1 WHERE text=?2",
        rusqlite::params![serde_json::to_string(&vals).unwrap(), "Blob phrase"],
    )
    .unwrap();
    drop(conn);

    let mut engine3 = Engine::open(&dir).unwrap();
    let res = engine3.eval_ast(&parse_expr_str("\"Blob phrase\"").unwrap());
    assert!(res.is_err(), "legacy TEXT cache vectors must be rejected");
    let conn = rusqlite::Connection::open(dir.join("embed_cache.sqlite")).unwrap();
    let still_type: String = conn
        .query_row(
            "SELECT typeof(vector) FROM literal_embeddings WHERE text='Blob phrase'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(still_type, "text", "rejected TEXT row must remain untouched");
}

fn raw_test_bead(
    doc_key: &str,
    title: &str,
    section: &str,
    year: Option<i32>,
    source_url: &str,
    snippet: &str,
    full_text: &str,
    model: &str,
    vector: Vec<f32>,
) -> NewBead {
    NewBead {
        doc_key: doc_key.to_string(),
        title: title.to_string(),
        section: section.to_string(),
        year,
        source_url: source_url.to_string(),
        snippet: snippet.to_string(),
        full_text: full_text.to_string(),
        model: model.to_string(),
        vector,
    }
}

#[test]
fn reseed_preserves_symbols_poles_notes_lenses_and_handles_interrupt() {
    use glas::cartridge::rebuild_cartridge_preserving;
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("preserve_canon");
    let old_items = vec![
        raw_test_bead(
            "doc_a",
            "Doc A",
            "Lead",
            Some(1900),
            "old://a",
            "Original A",
            "Original A passage",
            "test",
            unit(0),
        ),
        raw_test_bead(
            "doc_b",
            "Doc B",
            "Lead",
            Some(1901),
            "old://b",
            "Original B",
            "Original B passage",
            "test",
            unit(1),
        ),
        raw_test_bead(
            "doc_c",
            "Doc C",
            "Lead",
            Some(1902),
            "old://c",
            "Original C",
            "Original C passage",
            "test",
            unit(2),
        ),
        raw_test_bead(
            "note:lived",
            "Lived Note",
            "note",
            None,
            "glas://note:lived",
            "my lived note",
            "my lived note",
            "local-hash-8",
            unit(4),
        ),
    ];
    let cart = Cartridge::create(&dir, &old_items, &[]).unwrap();
    cart.upsert_symbol("me", None, 100).unwrap();
    cart.set_pole("me", 0, 1, 2.5, 101).unwrap();
    cart.set_pole("me", 1, -1, 0.75, 102).unwrap();
    cart.set_pole("me", 2, -1, 1.25, 103).unwrap();
    cart.set_pole("me", 3, 1, 3.0, 104).unwrap();
    cart.upsert_symbol("saved_fn", Some("fn:x = @\"Doc A\""), 200)
        .unwrap();
    let snap_core = CrystalCore::default();
    let snap_src = format!("snap:{}", serde_json::to_string(&snap_core).unwrap());
    cart.upsert_symbol("freeze", Some(&snap_src), 201).unwrap();
    cart.upsert_jev_lens("craft", "lived craft vs summary", "jev-latest", 300)
        .unwrap();
    cart.set_jev_score("craft", 1, 0.77).unwrap();
    cart.set_jev_score("craft", 3, 0.91).unwrap();
    drop(cart);

    // New corpus: B moved/reused id 0, A edited (must not absorb old A),
    // C removed, note removed.
    let new_items = vec![
        raw_test_bead(
            "doc_b",
            "Doc B",
            "Lead",
            Some(1901),
            "old://b",
            "Original B",
            "Original B passage",
            "test",
            unit(1),
        ),
        raw_test_bead(
            "doc_a",
            "Doc A",
            "Lead",
            Some(1900),
            "old://a",
            "Edited A",
            "Edited A passage",
            "test",
            unit(5),
        ),
        raw_test_bead(
            "doc_d",
            "Doc D",
            "Lead",
            Some(1999),
            "old://d",
            "New D",
            "Fresh D passage",
            "test",
            unit(6),
        ),
    ];
    let rebuilt = rebuild_cartridge_preserving(&dir, &new_items, &[]).unwrap();
    assert_eq!(rebuilt.data.len(), 6, "3 new + 3 preserved personal beads");
    let engine = Engine::open(&dir).unwrap();
    let poles = engine.poles_for("me");
    assert_eq!(poles.len(), 4);
    let by_full = |text: &str| -> usize {
        find_bead_id_by_full_text(&engine, text).expect(text)
    };
    let old_a_id = by_full("Original A passage");
    let old_b_id = by_full("Original B passage");
    let old_c_id = by_full("Original C passage");
    let note_id = by_full("my lived note");
    let edited_a_id = by_full("Edited A passage");
    assert_ne!(old_a_id, edited_a_id);
    let find_pole = |id: usize| poles.iter().find(|p| p.bead_id == id).cloned();
    assert_eq!(find_pole(old_a_id).unwrap().polarity, 1);
    assert!((find_pole(old_a_id).unwrap().weight - 2.5).abs() < 1e-6);
    assert_eq!(find_pole(old_b_id).unwrap().polarity, -1);
    assert_eq!(find_pole(old_c_id).unwrap().polarity, -1);
    assert_eq!(find_pole(note_id).unwrap().polarity, 1);
    assert!(find_pole(edited_a_id).is_none(), "old pole must not bind edited A");
    assert_vec_close(
        engine.data().raw_vector(old_a_id).as_ref(),
        &unit(0),
        1e-2,
    );
    assert_vec_close(
        engine.data().raw_vector(note_id).as_ref(),
        &unit(4),
        1e-2,
    );

    let lens = engine.lens("craft").unwrap();
    assert_eq!(lens.rubric, "lived craft vs summary");
    assert_eq!(lens.model, "jev-latest");
    assert!((lens.scores[old_b_id] - 0.77).abs() < 1e-6);
    assert!((lens.scores[note_id] - 0.91).abs() < 1e-6);
    assert!(lens.scores[edited_a_id].is_nan(), "old lens score must not bind edited A");
    assert_eq!(
        engine.symbol("saved_fn").unwrap().source.as_deref(),
        Some("fn:x = @\"Doc A\"")
    );
    assert_eq!(
        engine.symbol("freeze").unwrap().source.as_deref(),
        Some(snap_src.as_str())
    );

    // Backup remains recoverable and contains the pre-reseed material.
    let backups = std::fs::read_dir(dir.join("seed_backups"))
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.join("meta.sqlite").exists())
        .collect::<Vec<_>>();
    assert!(!backups.is_empty());
    let backup_cart = Cartridge::open(&backups[0]).unwrap();
    assert_eq!(backup_cart.data.len(), 4);
    assert!(find_cartridge_bead_by_full_text(&backup_cart, "Original A passage").is_some());

    // Repeated reseed preserves once and does not duplicate personal beads.
    let rebuilt2 = rebuild_cartridge_preserving(&dir, &new_items, &[]).unwrap();
    assert_eq!(rebuilt2.data.len(), 6);
    for text in [
        "Original A passage",
        "Original C passage",
        "my lived note",
        "Edited A passage",
    ] {
        assert_eq!(
            rebuilt2.data.beads.iter().filter(|b| {
                rebuilt2.bead_full_text(b.id).ok().as_deref() == Some(text)
            }).count(),
            1,
            "repeated reseed duplicated {}",
            text
        );
    }
    drop(rebuilt2);
    let engine2 = Engine::open(&dir).unwrap();
    assert_eq!(engine2.poles_for("me").len(), 4);
    let lens2 = engine2.lens("craft").unwrap();
    assert!((lens2.scores[old_b_id] - 0.77).abs() < 1e-6);

    // Interrupted rebuild leaves the live cartridge usable and unchanged.
    let before_len = engine2.data().len();
    let before_a = find_bead_id_by_full_text(&engine2, "Original A passage").unwrap();
    drop(engine2);
    glas::interrupt::global_flag().store(true, std::sync::atomic::Ordering::SeqCst);
    let interrupted = rebuild_cartridge_preserving(&dir, &new_items, &[]);
    glas::interrupt::global_flag().store(false, std::sync::atomic::Ordering::SeqCst);
    assert!(interrupted.is_err());
    let live = Cartridge::open(&dir).unwrap();
    assert_eq!(live.data.len(), before_len);
    assert_eq!(
        find_cartridge_bead_by_full_text(&live, "Original A passage").unwrap(),
        before_a
    );
}

fn pole_tuples(e: &Engine, sym: &str) -> Vec<(usize, i8, i64)> {
    e.poles_for(sym)
        .iter()
        .map(|p| (p.bead_id, p.polarity, (p.weight * 1e6).round() as i64))
        .collect()
}

fn card_signature(c: &Crystal) -> (String, i64, i64, Vec<(String, i64)>) {
    let (kind, fit, coh) = match &c.outcome {
        Outcome::Named { fit, coherence, .. } => ("named", *fit, *coherence),
        Outcome::Unnamed { fit, coherence } => ("unnamed", *fit, *coherence),
        Outcome::Empty { max_score } => ("empty", *max_score, 0.0),
    };
    (
        kind.to_string(),
        (fit * 1e6).round() as i64,
        (coh * 1e6).round() as i64,
        c.witnesses
            .iter()
            .map(|w| (w.doc_key.clone(), (w.score * 1e6).round() as i64))
            .collect(),
    )
}

#[test]
fn integrity_replay_scope_declarations_and_persistent_state() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let me").unwrap();
    engine.execute("me += @\"Alpha One\" * 2.5").unwrap();
    let alpha_ids = engine.data().doc_bead_ids("alpha_1");
    assert!(!alpha_ids.is_empty());
    assert!(engine
        .poles_for("me")
        .iter()
        .all(|p| alpha_ids.contains(&p.bead_id) && (p.weight - 2.5).abs() < 1e-6));

    // Bare `let` preserves an existing symbol including weights and snapshot definition.
    engine.execute("let me").unwrap();
    assert!(engine
        .poles_for("me")
        .iter()
        .all(|p| (p.weight - 2.5).abs() < 1e-6));
    engine.execute("let frozen = @\"Alpha Two\"").unwrap();
    let frozen_source = engine.symbol("frozen").unwrap().source.clone();
    engine.execute("let frozen").unwrap();
    assert_eq!(engine.symbol("frozen").unwrap().source, frozen_source);
    let persistent_poles_before = pole_tuples(&engine, "me");
    drop(engine);

    let script = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(
        script.path(),
        "let me\nme += @\"Alpha One\"\nme += @\"Alpha One\"\nme\n",
    )
    .unwrap();

    let mut session = Session::new(Engine::open(&dir).unwrap());
    session
        .handle_line(&format!(":load {}", script.path().display()), false)
        .unwrap();
    let first_card = card_signature(&eval_crystal(&mut session.engine, "me"));
    assert!(first_card.1 <= 1_000_000, "fit must be bounded: {:?}", first_card);
    assert_eq!(pole_tuples(&session.engine, "me"), persistent_poles_before);

    // Replaying the same script from the same baseline must not feed the
    // previous replay mutations back in.
    session
        .handle_line(&format!(":load {}", script.path().display()), false)
        .unwrap();
    let second_card = card_signature(&eval_crystal(&mut session.engine, "me"));
    assert_eq!(first_card, second_card);

    // Persistent DB is unchanged by replay.
    let persisted = Engine::open(&dir).unwrap();
    assert_eq!(pole_tuples(&persisted, "me"), persistent_poles_before);
    assert_eq!(
        persisted.cartridge.load_symbols().unwrap().len(),
        2,
        "only `me` and `frozen` should be persisted"
    );

    // Conflicting replay assignment stays in the overlay.
    let conflict = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(conflict.path(), "let me = @\"Alpha Two\"\nme\n").unwrap();
    session
        .handle_line(&format!(":load {}", conflict.path().display()), false)
        .unwrap();
    assert_eq!(
        session.engine.symbol("me").map(|s| s.kind_label()),
        Some("snapshot")
    );
    let persisted2 = Engine::open(&dir).unwrap();
    assert_eq!(pole_tuples(&persisted2, "me"), persistent_poles_before);
    assert!(persisted2
        .cartridge
        .load_symbols()
        .unwrap()
        .iter()
        .any(|s| s.name == "me" && s.expr_source.is_none()));

    // Interrupted replay stops cleanly and leaves persistent data untouched.
    let interrupt_script = tempfile::NamedTempFile::new().unwrap();
    std::fs::write(interrupt_script.path(), "let me\nme += @\"Alpha Two\"\n").unwrap();
    session
        .engine
        .interrupt_flag()
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let out = session
        .handle_line(
            &format!(":load {}", interrupt_script.path().display()),
            false,
        )
        .unwrap();
    assert!(out.join("\n").contains("interrupted"));
    assert_eq!(pole_tuples(&Engine::open(&dir).unwrap(), "me"), persistent_poles_before);
}

#[test]
fn integrity_idempotent_weights_explicit_scale_and_validation() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let alpha_ids = engine.data().doc_bead_ids("alpha_1");
    let alpha_count = alpha_ids.len();
    engine.execute("let a").unwrap();
    engine.execute("a += @\"Alpha One\"").unwrap();
    assert_eq!(engine.poles_for("a").len(), alpha_count);
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| p.polarity == 1 && (p.weight - 1.0).abs() < 1e-6));

    // Repeat unweighted attachment is a no-op.
    engine.execute("a += @\"Alpha One\"").unwrap();
    assert_eq!(engine.poles_for("a").len(), alpha_count);
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| (p.weight - 1.0).abs() < 1e-6));

    // Explicit weight assigns, unweighted repeat preserves it, *1 resets it.
    engine.execute("a += @\"Alpha One\" * 2.5").unwrap();
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| alpha_ids.contains(&p.bead_id) && (p.weight - 2.5).abs() < 1e-6));
    engine.execute("a += @\"Alpha One\"").unwrap();
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| (p.weight - 2.5).abs() < 1e-6));
    engine.execute("a += @\"Alpha One\" * 1").unwrap();
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| (p.weight - 1.0).abs() < 1e-6));

    // Polarity switch flips every chunk of the document; both scalar orders work.
    engine.execute("a -= @\"Alpha One\" * 1.5").unwrap();
    assert_eq!(engine.poles_for("a").len(), alpha_count);
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| p.polarity == -1 && (p.weight - 1.5).abs() < 1e-6));
    engine.execute("a += 0.5 * @\"Alpha One\"").unwrap();
    assert_eq!(engine.poles_for("a").len(), alpha_count);
    assert!(engine
        .poles_for("a")
        .iter()
        .all(|p| p.polarity == 1 && (p.weight - 0.5).abs() < 1e-6));

    // Invalid factors and overflow are rejected before mutation.
    let before = pole_tuples(&engine, "a");
    let huge = format!("1{}", "0".repeat(40));
    for bad in [
        "a += @\"Alpha One\" * 0".to_string(),
        "a += @\"Alpha One\" * -2".to_string(),
        format!("a += @\"Alpha One\" * {}", huge),
        format!("a += @\"Alpha One\" * {} * {}", huge, huge),
        "a += @\"Alpha One\" * @\"Beta One\"".to_string(),
    ] {
        assert!(engine.execute(&bad).is_err(), "expected error for {}", bad);
        assert_eq!(pole_tuples(&engine, "a"), before);
    }

    // Nested/function/parenthesized scaling.
    let c1 = eval_crystal(&mut engine, "@\"Alpha One\" * 2.5");
    let c2 = eval_crystal(&mut engine, "2.5 * @\"Alpha One\"");
    assert!((c1.core.outer_scale - 2.5).abs() < 1e-6);
    assert!((c2.core.outer_scale - 2.5).abs() < 1e-6);
    assert!(c1.fit() <= 1.0 && c2.fit() <= 1.0);
    engine.execute("let f(x) = x * 2").unwrap();
    let fcalled = eval_crystal(&mut engine, "f(@\"Alpha One\")");
    assert!((fcalled.core.outer_scale - 2.0).abs() < 1e-6);
    engine.execute("let g = 2 * (@\"Alpha One\" + @\"Beta One\")").unwrap();
    let g = eval_crystal(&mut engine, "g");
    assert!((g.core.outer_scale - 2.0).abs() < 1e-6);
    assert_eq!(g.core.sum_operands.len(), 2);

    engine.execute("let b").unwrap();
    engine
        .execute("b += (@\"Alpha One\" + @\"Beta One\") * 2.5")
        .unwrap();
    assert!(engine
        .poles_for("b")
        .iter()
        .any(|p| (p.weight - 2.5).abs() < 1e-6 && p.weight <= 2.5));
    assert_eq!(pole_tuples(&engine, "a"), before);
    let expected = before.clone();
    drop(engine);
    let reopened = Engine::open(&dir).unwrap();
    assert_eq!(pole_tuples(&reopened, "a"), expected);
}

#[test]
fn integrity_bounded_balanced_addition_source_balance_and_partie() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    let ab = eval_crystal(&mut engine, "@\"Alpha One\" + @\"Beta Two\"");
    let ba = eval_crystal(&mut engine, "@\"Beta Two\" + @\"Alpha One\"");
    assert!(ab.fit() <= 1.0 && ba.fit() <= 1.0);
    assert_eq!(card_signature(&ab), card_signature(&ba));

    let a2b = eval_crystal(&mut engine, "2 * @\"Alpha One\" + @\"Beta Two\"");
    let ab2 = eval_crystal(&mut engine, "@\"Alpha One\" + 2 * @\"Beta Two\"");
    assert!(a2b.fit() <= 1.0 && ab2.fit() <= 1.0);
    assert_ne!(
        a2b.witnesses.first().map(|w| w.doc_key.clone()),
        ab2.witnesses.first().map(|w| w.doc_key.clone()),
        "2*A + B should favor A while A + 2*B favors B (or explicit factors differ in score/core)"
    );

    let doubled = eval_crystal(&mut engine, "2 * @\"Alpha One\" + 2 * @\"Beta Two\"");
    let globally = eval_crystal(&mut engine, "2 * (@\"Alpha One\" + @\"Beta Two\")");
    assert_eq!(card_signature(&ab), card_signature(&doubled));
    assert_eq!(card_signature(&ab), card_signature(&globally));

    // Historical 10+10+4+1 weighted symbol remains bounded and sum-sensitive.
    engine.execute("let me").unwrap();
    engine.execute("me += @\"Alpha One\" * 2").unwrap();
    engine.execute("me += @\"Beta One\" * 2").unwrap();
    engine.execute("me += @\"Gamma One\" * 2").unwrap();
    engine.execute("me += @\"Delta Two\" * 2").unwrap();
    let me = eval_crystal(&mut engine, "me");
    assert!(me.fit() <= 1.0 && me.max_score <= 1.0);
    let faith = eval_crystal(&mut engine, "me + @\"Alpha Two\"");
    let chaos = eval_crystal(&mut engine, "me + @\"Beta Two\"");
    let hesse = eval_crystal(&mut engine, "me + @\"Delta One\"");
    for c in [&faith, &chaos, &hesse] {
        assert!(c.fit().is_finite() && c.fit() <= 1.0);
        assert!(c.max_score.is_finite() && c.max_score <= 1.0);
    }
    assert_ne!(card_signature(&faith), card_signature(&chaos));

    // Repeated identical chunks from one source must not multiply influence.
    let tmp2 = tempfile::tempdir().unwrap();
    let dir2 = tmp2.path().join("balance");
    let mut items = Vec::new();
    add_doc(
        &mut items,
        "multi10",
        "Multi Ten",
        Some(2000),
        vec![mixture(&[(0, 1.0)]); 10],
    );
    add_doc(
        &mut items,
        "multi1",
        "Multi One",
        Some(2001),
        vec![mixture(&[(0, 1.0)])],
    );
    add_doc(
        &mut items,
        "other",
        "Other",
        Some(2002),
        vec![mixture(&[(1, 1.0)]); 2],
    );
    for i in 2..8 {
        add_doc(
            &mut items,
            &format!("fill_{}", i),
            &format!("Fill {}", i),
            Some(2010 + i as i32),
            vec![unit(i)],
        );
    }
    Cartridge::create(&dir2, &items, &[]).unwrap();
    let mut e2 = Engine::open(&dir2).unwrap();
    let ten = eval_crystal(&mut e2, "@\"Multi Ten\" + @\"Other\"");
    let one = eval_crystal(&mut e2, "@\"Multi One\" + @\"Other\"");
    assert_eq!(card_signature(&ten).1, card_signature(&one).1);
    assert_eq!(card_signature(&ten).2, card_signature(&one).2);
    let s10 = algebra::core_summary_centered(e2.data(), &ten.core).unwrap();
    let s1 = algebra::core_summary_centered(e2.data(), &one.core).unwrap();
    assert!((dot(&s10, &s1) - 1.0).abs() < 1e-5);
}

#[test]
fn integrity_core_similarity_alias_dedup_and_solve_sensitivity() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    // Baseline scanned count for an equation whose constant document is excluded.
    let baseline_scanned = match engine.execute("solve x = @\"Beta Two\"").unwrap() {
        RunResult::Solved(r) => r.scanned,
        other => panic!("expected solve, got {:?}", other),
    };

    // Exact whole-document alias is preferred symbol-side and consumes one slot.
    engine.execute("let w = @\"Alpha One\"").unwrap();
    let solved = match engine.execute("solve x = @\"Alpha One\"").unwrap() {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(solved.solutions[0].label, "w");
    assert_eq!(solved.solutions[0].alias_doc.as_deref(), Some("alpha_1"));
    let alias_scanned = match engine.execute("solve x = @\"Beta Two\"").unwrap() {
        RunResult::Solved(r) => r.scanned,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(
        alias_scanned, baseline_scanned,
        "exact alias must replace rather than add a solve slot"
    );

    // Differently weighted non-alias symbol remains distinguishable.
    engine.execute("let w2 = @\"Alpha One\" * 2").unwrap();
    let weighted_scanned = match engine.execute("solve x = @\"Beta Two\"").unwrap() {
        RunResult::Solved(r) => r.scanned,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(weighted_scanned, baseline_scanned + 1);
    assert!(engine.symbol("w").is_some() && engine.symbol("w2").is_some());

    // Core-aware similarity: zeta (name sorts last) has a core weighted toward
    // Alpha One, while alpha balances Alpha One and Gamma One. Their visible
    // witness cards can coincide, yet core evidence must rank zeta above alpha.
    drop(engine);
    let mut e3 = Engine::open(&dir).unwrap();
    e3.execute("let alpha = @\"Alpha One\" + @\"Gamma One\"").unwrap();
    e3.execute("let zeta = @\"Alpha One\" * 2 + @\"Gamma One\"").unwrap();
    e3.execute("let target = @\"Alpha One\" * 2 + @\"Gamma One\"").unwrap();
    let ca = eval_crystal(&mut e3, "alpha");
    let cz = eval_crystal(&mut e3, "zeta");
    let ct = eval_crystal(&mut e3, "target");
    let sim_a = algebra::crystal_similarity(e3.data(), &ca, &ct);
    let sim_z = algebra::crystal_similarity(e3.data(), &cz, &ct);
    assert!(sim_z > sim_a, "core evidence should favor zeta: {} vs {}", sim_z, sim_a);
    let report = match e3.execute("solve x = target").unwrap() {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(report.solutions[0].label, "zeta");
    assert!(report.solutions[0].score > sim_a - 1e-6);

    // Symmetry and exact-tie determinism: two twin documents with the same
    // vector and different doc_key produce exactly equal solve scores.
    let tmp2 = tempfile::tempdir().unwrap();
    let dir2 = tmp2.path().join("twin");
    let mut items = Vec::new();
    add_doc(
        &mut items,
        "twin_a",
        "Twin A",
        Some(2000),
        vec![mixture(&[(0, 1.0), (1, 1.0)])],
    );
    add_doc(
        &mut items,
        "twin_z",
        "Twin Z",
        Some(2001),
        vec![mixture(&[(0, 1.0), (1, 1.0)])],
    );
    add_doc(
        &mut items,
        "query",
        "Query",
        Some(2002),
        vec![mixture(&[(0, 1.0), (1, 1.0)])],
    );
    for i in 2..8 {
        add_doc(
            &mut items,
            &format!("bg_{}", i),
            &format!("BG {}", i),
            Some(2010 + i as i32),
            vec![unit(i)],
        );
    }
    Cartridge::create(&dir2, &items, &[]).unwrap();
    let mut e4 = Engine::open(&dir2).unwrap();
    let rep = match e4.execute("solve x = @\"Query\"").unwrap() {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    let sa = rep.solutions.iter().find(|s| s.label == "twin_a");
    let sz = rep.solutions.iter().find(|s| s.label == "twin_z");
    if let (Some(a), Some(z)) = (sa, sz) {
        assert_eq!(a.score.to_bits(), z.score.to_bits(), "twin docs should tie exactly");
    }
    let q = eval_crystal(&mut e4, "@\"Query\"");
    let a = eval_crystal(&mut e4, "@\"Twin A\"");
    let z = eval_crystal(&mut e4, "@\"Twin Z\"");
    assert_eq!(
        algebra::crystal_similarity(e4.data(), &a, &q).to_bits(),
        algebra::crystal_similarity(e4.data(), &z, &q).to_bits()
    );
}

#[test]
fn patch01_empty_set_keyboard_and_existing_syntax() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    assert_eq!(parse_expr_str("()").unwrap(), glas::ast::Expr::EmptySet);
    assert_eq!(
        parse_expr_str("∅").unwrap(),
        glas::ast::Expr::EmptySet
    );
    let e_paren = match engine
        .eval_ast(&parse_expr_str("()").unwrap())
        .unwrap()
    {
        Value::Crystal(c) => c,
        _ => panic!("expected crystal"),
    };
    let e_unicode = match engine
        .eval_ast(&parse_expr_str("∅").unwrap())
        .unwrap()
    {
        Value::Crystal(c) => c,
        _ => panic!("expected crystal"),
    };
    assert!(e_paren.is_empty());
    assert!(e_unicode.is_empty());
    assert_eq!(e_paren.max_score.to_bits(), e_unicode.max_score.to_bits());

    // Zero-arg live function declaration and call remain intact; `()` inside a
    // body is the empty crystal.
    engine
        .execute("let live() = @\"Alpha One\"")
        .unwrap();
    engine.execute("let silent() = ()").unwrap();
    let live = eval_crystal(&mut engine, "live()");
    assert!(!live.is_empty());
    let silent = eval_crystal(&mut engine, "silent()");
    assert!(silent.is_empty());

    // `!= ()` and `!= ∅` produce identical existence solutions.
    let r_paren = match engine
        .execute("solve (@\"Alpha One\" >> x) != ()")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    let r_empty = match engine
        .execute("solve (@\"Alpha One\" >> x) != ∅")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(r_paren.solutions.len(), r_empty.solutions.len());
    for (a, b) in r_paren.solutions.iter().zip(r_empty.solutions.iter()) {
        assert_eq!(a.label, b.label);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
    }

    // `expr = ()` parses as a silence requirement (single-line and block).
    let silence = match engine
        .execute("solve @\"Alpha One\" - @\"Alpha One\" = ()")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(silence.kind, "system");
    assert!(!silence.solutions.is_empty());
    let silence_block = match engine
        .execute("solve x { x & () = () }")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(silence_block.kind, "system");

    // Custom unknown variable names and horizon expressions parse only when a
    // `{ ... }` block follows; otherwise `:` remains the binary rotor.
    match glas::parser::parse_statement(
        "solve r { @\"Alpha One\" >> r = @\"Alpha Two\" }",
    )
    .unwrap()
    {
        glas::ast::Stmt::Solve(glas::ast::SolveKind::System(sys)) => {
            assert_eq!(sys.var, "r");
            assert!(sys.horizon.is_none());
            assert_eq!(sys.constraints.len(), 1);
        }
        other => panic!("unexpected parse: {:?}", other),
    }
    match glas::parser::parse_statement(
        "solve x: (@\"Alpha One\" - @\"Gamma One\") { x != () }",
    )
    .unwrap()
    {
        glas::ast::Stmt::Solve(glas::ast::SolveKind::System(sys)) => {
            assert_eq!(sys.var, "x");
            assert!(sys.horizon.is_some());
        }
        other => panic!("unexpected parse: {:?}", other),
    }
    match glas::parser::parse_statement(
        "solve x : @\"Alpha One\" = @\"Beta Two\"",
    )
    .unwrap()
    {
        glas::ast::Stmt::Solve(glas::ast::SolveKind::Equation { .. }) => {}
        other => panic!("single-line rotor solve should parse as equation: {:?}", other),
    }
    assert!(glas::parser::parse_statement("solve { }").is_err());
    assert!(glas::parser::parse_statement("solve r { x != () }").is_err());
}

#[test]
fn patch01_horizon_domains_filtering_and_constituents() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("horizon");
    let mut items = Vec::new();
    let unit = |i: usize| {
        let mut v = vec![0.0f32; 8];
        v[i] = 1.0;
        v
    };
    let neg = |i: usize| {
        let mut v = vec![0.0f32; 8];
        v[i] = -1.0;
        v
    };
    let mix = |parts: &[(usize, f32)]| {
        let mut v = vec![0.0f32; 8];
        for (i, w) in parts {
            v[*i] += *w;
        }
        normalize(&v)
    };
    add_doc(&mut items, "religion", "Religion", Some(2000), vec![unit(0)]);
    add_doc(
        &mut items,
        "zzz_core",
        "ZZZ Core",
        Some(2001),
        vec![mix(&[(0, 0.98), (3, 0.2)])],
    );
    add_doc(
        &mut items,
        "peripheral",
        "Peripheral",
        Some(2002),
        vec![mix(&[(0, 0.5), (4, 0.866)])],
    );
    add_doc(&mut items, "deity", "Deity", Some(2003), vec![unit(5)]);
    add_doc(&mut items, "mem_a", "Memory A", Some(2004), vec![unit(1)]);
    add_doc(&mut items, "mem_b", "Memory B", Some(2005), vec![unit(2)]);
    // Symmetric +/- distractors keep the corpus mean near zero while pushing
    // the document count well beyond the global 400-candidate coarse budget.
    for i in 0..450 {
        add_doc(
            &mut items,
            &format!("noise_{:03}", i),
            &format!("Noise {}", i),
            Some(2100 + i as i32),
            vec![if i % 2 == 0 { unit(6) } else { neg(6) }],
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();

    // Unbounded coarse top-400 misses `zzz_core` (alphabetical tie on zero seed).
    let unbounded = match engine.execute("solve { x != () }").unwrap() {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert!(!unbounded.solutions.iter().any(|s| s.label == "zzz_core"));

    // Horizon scans all documents for horizon affinity and recovers zzz_core.
    let horizon = match engine
        .execute("solve x: @\"Religion\" { x != () }")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(horizon.kind, "system");
    assert_eq!(horizon.var, "x");
    assert!(
        horizon.solutions.iter().any(|s| s.label == "zzz_core"),
        "horizon should recover zzz_core: {:?}",
        horizon.solutions.iter().map(|s| &s.label).collect::<Vec<_>>()
    );
    assert!(horizon.scanned <= 400);

    // Pure-exclusion horizon query ranks prototypical Religion members without
    // Deity above peripheral members.
    let excl = match engine
        .execute("solve x: @\"Religion\" { x & @\"Deity\" = () }")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    let pos_core = excl
        .solutions
        .iter()
        .position(|s| s.label == "zzz_core")
        .expect("zzz_core should be in pure-exclusion horizon results");
    let pos_peripheral = excl
        .solutions
        .iter()
        .position(|s| s.label == "peripheral")
        .expect("peripheral should be in pure-exclusion horizon results");
    assert!(pos_core < pos_peripheral);
    assert!(!excl.solutions.iter().any(|s| s.label == "deity"));
    for s in &excl.solutions {
        assert!(s.score.is_finite() && (0.0..=1.0).contains(&s.score));
    }

    // `solve x: me` allows me's constituent documents as solutions.
    engine.execute("let me").unwrap();
    engine.execute("me += @\"Memory A\"").unwrap();
    engine.execute("me += @\"Memory B\"").unwrap();
    let me_rep = match engine
        .execute("solve x: me { x & @\"Deity\" = () }")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    let labels: Vec<&str> = me_rep.solutions.iter().map(|s| s.label.as_str()).collect();
    assert!(labels.contains(&"mem_a"));
    assert!(labels.contains(&"mem_b"));
    assert!(!labels.contains(&"deity"));
}

#[test]
fn patch01_multiline_system_save_load_play_and_accumulation() {
    let (_tmp, dir) = build_general();
    let block = "solve x: @\"Alpha One\" {\n    x != ()\n    x != @\"Beta Two\"\n}";
    // Interactive accumulation uses the same balance helper as run_repl.
    let lines = block.split('\n');
    let mut pending = String::new();
    let mut complete: Option<String> = None;
    for line in lines {
        if !pending.is_empty() {
            pending.push('\n');
        }
        pending.push_str(line);
        let bal = glas::repl::brace_balance_delta(&pending);
        assert!(bal >= 0);
        if bal == 0 {
            complete = Some(std::mem::take(&mut pending));
        }
    }
    assert_eq!(complete.as_deref(), Some(block));

    let mut session = Session::new(Engine::open(&dir).unwrap());
    let out = session.handle_line(&complete.unwrap(), false).unwrap();
    let text = out.join("\n");
    assert!(
        text.contains("solve · system"),
        "system header missing: {}",
        text
    );
    assert!(
        text.contains("x: @\"Alpha One\" { 2 constraints }"),
        "system summary missing: {}",
        text
    );

    // Save and reload the multi-line move losslessly into a fresh session.
    let saved = tempfile::NamedTempFile::new().unwrap();
    session
        .handle_line(&format!(":save {}", saved.path().display()), false)
        .unwrap();
    let saved_text = std::fs::read_to_string(saved.path()).unwrap();
    assert!(saved_text.contains("solve x: @\"Alpha One\" {\n"));
    assert!(saved_text.contains("\n    x != ()\n"));
    assert!(saved_text.trim_end().ends_with('}'));

    let parsed = glas::repl::collect_script_statements(&saved_text);
    let solve_stmt = parsed
        .iter()
        .find(|(_, s)| s.trim_start().starts_with("solve"))
        .expect("saved file should contain the solve block");
    assert_eq!(solve_stmt.0, 1);
    assert!(solve_stmt.1.contains("\n"));

    let mut loaded = Session::new(Engine::open(&dir).unwrap());
    let load_out = loaded
        .handle_line(&format!(":load {}", saved.path().display()), false)
        .unwrap();
    let load_text = load_out.join("\n");
    assert!(load_text.contains("01> solve x: @\"Alpha One\" {"));
    assert!(load_text.contains("solve · system"));
    assert!(
        loaded.nodes.iter().any(|n| n.is_move && n.line.contains('\n')),
        "loaded multi-line move should remain in the live tree"
    );

    // Deterministic batch replay handles the multi-line block too.
    run_play(saved.path(), Engine::open(&dir).unwrap(), false).unwrap();
}

#[test]
fn patch02_every_universal_hold_and_binding() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("every_hold");
    let mut items = Vec::new();
    let t1 = mixture(&[(0, 1.0), (5, 0.5)]);
    let t2 = mixture(&[(0, 1.0), (5, 0.4), (1, 0.05)]);
    let t3 = mixture(&[(0, 1.0), (5, 0.6), (2, 0.05)]);
    let p = unit(5);
    let add_pair = |items: &mut Vec<NewBead>, dk: &str, title: &str, v: &[f32]| {
        add_doc(items, dk, title, Some(2000), vec![v.to_vec()]);
        let neg: Vec<f32> = v.iter().map(|x| -x).collect();
        add_doc(
            items,
            &format!("neg_{}", dk),
            &format!("Neg {}", title),
            Some(2001),
            vec![neg],
        );
    };
    add_pair(&mut items, "team_one", "Team One", &t1);
    add_pair(&mut items, "team_two", "Team Two", &t2);
    add_pair(&mut items, "team_three", "Team Three", &t3);
    add_pair(&mut items, "p_prop", "P", &p);
    for i in [3usize, 4, 6, 7] {
        add_pair(
            &mut items,
            &format!("bg_{}", i),
            &format!("BG {}", i),
            &unit(i),
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let team").unwrap();
    engine.execute("team += @\"Team One\"").unwrap();
    engine.execute("team += @\"Team Two\"").unwrap();
    engine.execute("team += @\"Team Three\"").unwrap();

    let report = match engine
        .execute("every x: team { x & @\"P\" != () }")
        .unwrap()
    {
        RunResult::Every(r) => r,
        other => panic!("expected every report, got {:?}", other),
    };
    assert_eq!(report.held, 3, "expected 3 holding members: {:?}", report);
    assert_eq!(report.total, 3);
    assert!(report.counterexamples.is_empty());
    assert!(!report.winner_is_counterexample);
    assert_eq!(report.winner_label, report.holding[0].label);
    assert_eq!(report.witnesses.len(), 3);
    assert!(report.witnesses.iter().all(|w| w.doc_key.starts_with("team_")));
    let last = engine.last_value().expect("every binds _");
    assert!(matches!(last, Value::Crystal(_)));
    assert_eq!(engine.last_witnesses().len(), 3);
}

#[test]
fn patch02_every_socratic_refutation_and_open() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("every_refute");
    let mut items = Vec::new();
    let r = mixture(&[(0, 0.75), (1, 0.66)]);
    let b = unit(0);
    let bridge = mixture(&[(0, 0.03), (1, 0.90), (5, 0.43)]);
    let peripheral = mixture(&[(0, 0.16 * 0.75), (1, 0.16 * 0.66), (2, 0.987)]);
    let deity = unit(5);
    let add_pair = |items: &mut Vec<NewBead>, dk: &str, title: &str, v: &[f32]| {
        add_doc(items, dk, title, Some(2000), vec![v.to_vec()]);
        let neg: Vec<f32> = v.iter().map(|x| -x).collect();
        add_doc(
            items,
            &format!("neg_{}", dk),
            &format!("Neg {}", title),
            Some(2001),
            vec![neg],
        );
    };
    add_pair(&mut items, "religion", "Religion", &r);
    add_pair(&mut items, "buddhism", "Buddhism", &b);
    add_pair(&mut items, "bridge", "Bridge", &bridge);
    add_pair(&mut items, "peripheral", "Peripheral", &peripheral);
    add_pair(&mut items, "deity", "Deity", &deity);
    for i in [3usize, 4, 6, 7] {
        add_pair(
            &mut items,
            &format!("bg_{}", i),
            &format!("BG {}", i),
            &unit(i),
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();

    // Verify the planted horizon scores and orthogonality directly.
    let mut engine = Engine::open(&dir).unwrap();
    let b_doc = eval_crystal(&mut engine, "@\"Buddhism\"");
    let deity_doc = eval_crystal(&mut engine, "@\"Deity\"");
    let b_deity = eval_crystal(&mut engine, "@\"Buddhism\" & @\"Deity\"");
    assert!(b_deity.is_empty(), "buddhism must be orthogonal to Deity in fixture");

    let mut session = Session::new(engine);
    let lines = session
        .handle_line(
            "every x: @\"Religion\" { x & @\"Deity\" != () }",
            false,
        )
        .unwrap();
    let text = lines.join("\n");
    assert!(text.contains("✗ refuted"), "expected refuted card: {}", text);
    assert!(text.contains("buddhism"), "expected buddhism counterexample: {}", text);
    let report = match session.engine.execute("every x: @\"Religion\" { x & @\"Deity\" != () }").unwrap() {
        RunResult::Every(r) => r,
        other => panic!("expected every, got {:?}", other),
    };
    assert!(report.held < report.total);
    let labels: Vec<&str> = report.counterexamples.iter().map(|i| i.label.as_str()).collect();
    assert_eq!(labels.first().copied(), Some("buddhism"));
    assert!(!labels.contains(&"peripheral"));
    assert!(!report.holding.iter().any(|i| i.label == "peripheral"));
    assert!(report.winner_is_counterexample);
    assert_eq!(report.winner_label, "buddhism");
    assert_eq!(report.witnesses[0].doc_key, "buddhism");
    let open_lines = session.handle_line(":open 1", false).unwrap();
    let open_text = open_lines.join("\n");
    assert!(
        open_text.contains("Buddhism") || open_text.contains("buddhism"),
        ":open 1 should open buddhism lead bead: {}",
        open_text
    );
    assert!(!b_doc.is_empty() && !deity_doc.is_empty());
}

#[test]
fn patch02_every_leibniz_containment() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("every_leibniz");
    let mut items = Vec::new();
    let theme = unit(0);
    let outlier = mixture(&[(0, 0.3), (1, 0.9539)]);
    let add_pair = |items: &mut Vec<NewBead>, dk: &str, title: &str, v: &[f32]| {
        add_doc(items, dk, title, Some(2000), vec![v.to_vec()]);
        let neg: Vec<f32> = v.iter().map(|x| -x).collect();
        add_doc(
            items,
            &format!("neg_{}", dk),
            &format!("Neg {}", title),
            Some(2001),
            vec![neg],
        );
    };
    add_pair(&mut items, "super_theme", "SuperTheme", &theme);
    add_pair(&mut items, "sub_one", "Sub One", &theme);
    add_pair(&mut items, "sub_two", "Sub Two", &theme);
    add_pair(&mut items, "sub_outlier", "Sub Outlier", &outlier);
    for i in [1usize, 2, 3, 4, 5, 6, 7] {
        add_pair(
            &mut items,
            &format!("bg_{}", i),
            &format!("BG {}", i),
            &unit(i),
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let SubGroupClean").unwrap();
    engine.execute("SubGroupClean += @\"Sub One\"").unwrap();
    engine.execute("SubGroupClean += @\"Sub Two\"").unwrap();
    let clean = match engine
        .execute("every x: SubGroupClean { x - @\"SuperTheme\" = () }")
        .unwrap()
    {
        RunResult::Every(r) => r,
        other => panic!("expected every, got {:?}", other),
    };
    assert!(
        clean.counterexamples.is_empty() && clean.held == clean.total,
        "clean subgroup should hold: held {}/{} {:?}",
        clean.held,
        clean.total,
        clean.counterexamples.iter().map(|i| &i.label).collect::<Vec<_>>()
    );

    engine.execute("let SubGroup").unwrap();
    engine.execute("SubGroup += @\"Sub One\"").unwrap();
    engine.execute("SubGroup += @\"Sub Two\"").unwrap();
    engine.execute("SubGroup += @\"Sub Outlier\"").unwrap();

    let refuted = match engine
        .execute("every x: SubGroup { x - @\"SuperTheme\" = () }")
        .unwrap()
    {
        RunResult::Every(r) => r,
        other => panic!("expected every, got {:?}", other),
    };
    assert!(refuted.held < refuted.total);
    assert_eq!(refuted.counterexamples.len(), 1);
    assert_eq!(refuted.counterexamples[0].label, "sub_outlier");
    assert_eq!(refuted.winner_label, "sub_outlier");
    assert!(refuted.winner_is_counterexample);
    assert!(refuted.counterexamples[0]
        .failed
        .as_deref()
        .unwrap_or("")
        .contains("= ()"));
}

#[test]
fn patch02_every_parse_validation_and_save_load_roundtrip() {
    let err1 = glas::parser::parse_statement("every x { x != () }")
        .unwrap_err()
        .to_string();
    assert!(err1.contains("every requires a horizon domain"), "{}", err1);
    let err2 = glas::parser::parse_statement("every { x != () }")
        .unwrap_err()
        .to_string();
    assert!(err2.contains("every requires a horizon domain"), "{}", err2);
    assert!(glas::parser::parse_statement("every x: @\"Alpha One\" { x != () }").is_ok());
    assert!(matches!(
        glas::parser::parse_statement("every x: @\"Alpha One\" { x != () }").unwrap(),
        glas::ast::Stmt::Every(_)
    ));
    assert!(glas::parser::parse_statement("every x: @\"Alpha One\" { x != () } trailing").is_err());

    let (_tmp, dir) = build_general();
    let block = "every x: @\"Alpha One\" {\n    x != ()\n}";
    let mut session = Session::new(Engine::open(&dir).unwrap());
    let out = session.handle_line(block, false).unwrap();
    let text = out.join("\n");
    assert!(text.contains("every x: @\"Alpha One\""), "{}", text);
    assert!(text.contains("holds") || text.contains("refuted"), "{}", text);

    let saved = tempfile::NamedTempFile::new().unwrap();
    session
        .handle_line(&format!(":save {}", saved.path().display()), false)
        .unwrap();
    let saved_text = std::fs::read_to_string(saved.path()).unwrap();
    assert!(saved_text.contains("every x: @\"Alpha One\" {\n"));
    assert!(saved_text.trim_end().ends_with('}'));
    let parsed = glas::repl::collect_script_statements(&saved_text);
    assert!(parsed.iter().any(|(_, s)| s.trim_start().starts_with("every") && s.contains('\n')));

    let mut loaded = Session::new(Engine::open(&dir).unwrap());
    let load_out = loaded
        .handle_line(&format!(":load {}", saved.path().display()), false)
        .unwrap();
    let load_text = load_out.join("\n");
    assert!(load_text.contains("every x: @\"Alpha One\""), "{}", load_text);
    assert!(
        loaded.nodes.iter().any(|n| n.is_move && n.line.contains('\n')),
        "loaded multi-line every move should remain in live tree"
    );
    run_play(saved.path(), Engine::open(&dir).unwrap(), false).unwrap();
}

#[test]
fn patch03_membership_relations_referential_transparency_and_solve() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("membership");
    let mut items = Vec::new();
    let add_pair = |items: &mut Vec<NewBead>, dk: &str, title: &str, v: &[f32]| {
        add_doc(items, dk, title, Some(2000), vec![v.to_vec()]);
        let neg: Vec<f32> = v.iter().map(|x| -x).collect();
        add_doc(
            items,
            &format!("neg_{}", dk),
            &format!("Neg {}", title),
            Some(2001),
            vec![neg],
        );
    };
    let religion = unit(0);
    let creator = unit(5);
    let rdbms = unit(6);
    let christianity = mixture(&[(0, 0.72), (5, 0.69)]);
    let buddhism = mixture(&[(0, 0.98), (3, 0.20)]);
    let taoism = mixture(&[(0, 0.90), (2, 0.436)]);
    let comparative = mixture(&[(0, 0.30), (6, 0.22), (4, 0.928)]);
    let templeos = unit(7);
    add_pair(&mut items, "religion", "Religion", &religion);
    add_pair(&mut items, "christianity", "Christianity", &christianity);
    add_pair(&mut items, "buddhism", "Buddhism", &buddhism);
    add_pair(&mut items, "taoism", "Taoism", &taoism);
    add_pair(&mut items, "comparative_systems", "Comparative Systems", &comparative);
    let comparative_two = mixture(&[(0, 0.31), (6, 0.21), (4, 0.928)]);
    add_pair(&mut items, "comparative_two", "Comparative Overview", &comparative_two);
    add_pair(&mut items, "rdbms", "RDBMS", &rdbms);
    add_pair(&mut items, "creator_god", "Creator God", &creator);
    add_pair(&mut items, "templeos", "TempleOS", &templeos);
    add_pair(&mut items, "bg_one", "BG One", &unit(1));
    Cartridge::create(&dir, &items, &[]).unwrap();

    // A & B remains corpus-wide harmonic resonance (third-party bystander can
    // resonate with both), while `in` audits only the candidate's own evidence.
    let mut engine = Engine::open(&dir).unwrap();
    let buddy = eval_crystal(&mut engine, "@\"Buddhism\" & @\"RDBMS\"");
    assert!(
        !buddy.is_empty(),
        "A & B harmonic should still see Comparative Systems bystander"
    );
    let mut session = Session::new(engine);

    let refuted = match session
        .engine
        .execute("every x: @\"Religion\" { x in @\"RDBMS\" }")
        .unwrap()
    {
        RunResult::Every(r) => r,
        other => panic!("expected every, got {:?}", other),
    };
    assert_eq!(refuted.held, 0, "no Religion member is in RDBMS");
    assert_eq!(refuted.held + refuted.counterexamples.len(), refuted.total);
    assert!(refuted.total >= 3);
    assert!(!refuted.counterexamples.iter().any(|i| i.label == "religion"));
    assert!(!refuted
        .counterexamples
        .iter()
        .any(|i| i.label == "comparative_systems"));
    let lines = session
        .handle_line("every x: @\"Religion\" { x in @\"RDBMS\" }", false)
        .unwrap();
    assert!(lines.join("\n").contains("✗ refuted"));

    let creator_rep = match session
        .engine
        .execute("every x: @\"Religion\" { x in @\"Creator God\" }")
        .unwrap()
    {
        RunResult::Every(r) => r,
        other => panic!("expected every, got {:?}", other),
    };
    assert!(creator_rep.held >= 1);
    assert!(creator_rep
        .holding
        .iter()
        .any(|i| i.label == "christianity"));
    let counter_labels: Vec<&str> = creator_rep
        .counterexamples
        .iter()
        .map(|i| i.label.as_str())
        .collect();
    assert!(counter_labels.contains(&"buddhism"));
    assert!(counter_labels.contains(&"taoism"));
    assert!(!counter_labels.contains(&"comparative_systems"));

    let false_lines = session
        .handle_line("@\"Buddhism\" in @\"Creator God\"", false)
        .unwrap();
    let false_text = false_lines.join(" ");
    assert!(false_text.contains("✗ false"), "{}", false_text);
    assert!(false_text.contains("in"), "{}", false_text);

    session.handle_line("let me", false).unwrap();
    session.handle_line("me += @\"TempleOS\"", false).unwrap();
    let true_lines = session.handle_line("TempleOS in me", false).unwrap();
    let true_text = true_lines.join(" ");
    assert!(true_text.contains("✓ true"), "{}", true_text);
    assert!(true_text.contains("1.00"), "{}", true_text);
    let not_member_lines = session
        .handle_line("TempleOS !in me", false)
        .unwrap();
    let not_member_text = not_member_lines.join(" ");
    assert!(not_member_text.contains("✗ false"), "{}", not_member_text);

    session.handle_line("let team", false).unwrap();
    session.handle_line("team += @\"Buddhism\"", false).unwrap();
    session.handle_line("team += @\"Taoism\"", false).unwrap();
    session.handle_line("team += @\"Christianity\"", false).unwrap();
    let solved = match session
        .engine
        .execute("solve x { x in team; x !in @\"Creator God\" }")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    let labels: Vec<&str> = solved.solutions.iter().map(|s| s.label.as_str()).collect();
    assert!(labels.contains(&"buddhism"), "{:?}", labels);
    assert!(labels.contains(&"taoism"), "{:?}", labels);
    assert!(!labels.contains(&"christianity"), "{:?}", labels);

    // Single-line membership solve parses identically to the system form.
    assert!(matches!(
        glas::parser::parse_statement("solve x in @\"Christianity\"").unwrap(),
        glas::ast::Stmt::Solve(glas::ast::SolveKind::System(_))
    ));
    assert!(matches!(
        glas::parser::parse_statement("solve x !in @\"Christianity\"").unwrap(),
        glas::ast::Stmt::Solve(glas::ast::SolveKind::System(_))
    ));
    let single = match session
        .engine
        .execute("solve x in @\"Christianity\"")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert_eq!(single.solutions[0].label, "christianity");
    assert!(single.solutions.iter().all(|s| s.label != "rdbms"));
}

#[test]
fn patch03_twin_symbol_self_substitution_blocked() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let me").unwrap();
    engine.execute("me += @\"Beta One\"").unwrap();
    engine.execute("me += @\"Beta Two\"").unwrap();
    engine.execute("let fresh").unwrap();
    engine.execute("fresh += @\"Beta One\"").unwrap();
    engine.execute("fresh += @\"Beta Two\"").unwrap();
    let report = match engine
        .execute("solve x { (x >> me) = (me >> x) }")
        .unwrap()
    {
        RunResult::Solved(r) => r,
        other => panic!("expected solve, got {:?}", other),
    };
    assert!(!report.solutions.iter().any(|s| s.label == "me"));
    assert!(!report.solutions.iter().any(|s| s.label == "fresh"));
    assert!(engine.last_witnesses().iter().all(|w| w.doc_key != "note:"));
}

#[test]
fn patch03_peek_disabled_after_solve_every_and_check() {
    let (_tmp, dir) = build_general();
    let mut session = Session::new(Engine::open(&dir).unwrap());

    session
        .handle_line("ortho_a1 & ortho_b1", false)
        .unwrap();
    let peek = session.handle_line(":peek", false).unwrap().join("\n");
    assert!(peek.contains("sub-threshold") || peek.contains("above floor"));

    session
        .handle_line("solve x = @\"Beta Two\"", false)
        .unwrap();
    let after_solve = session.handle_line(":peek", false).unwrap().join("\n");
    assert!(
        after_solve.contains(":peek is only available after a crystal move (last move was solve/every)"),
        "{}",
        after_solve
    );

    session
        .handle_line("ortho_a1 & ortho_b1", false)
        .unwrap();
    let returned = session.handle_line(":peek", false).unwrap().join("\n");
    assert!(returned.contains("sub-threshold") || returned.contains("above floor"));

    let failed = session.handle_line(
        "solve x { x in @\"Alpha One\"; x !in @\"Alpha One\" }",
        false,
    );
    assert!(failed.is_err());
    let after_failed_solve = session.handle_line(":peek", false).unwrap().join("\n");
    assert!(
        after_failed_solve.contains(":peek is only available after a crystal move (last move was solve/every)"),
        "{}",
        after_failed_solve
    );

    session
        .handle_line("every x: @\"Alpha One\" { x != () }", false)
        .unwrap();
    let after_every = session.handle_line(":peek", false).unwrap().join("\n");
    assert!(
        after_every.contains(":peek is only available after a crystal move (last move was solve/every)"),
        "{}",
        after_every
    );

    let check = session
        .handle_line("@\"Alpha One\" in @\"Alpha One\"", false)
        .unwrap()
        .join(" ");
    assert!(check.contains("✓ true"), "{}", check);
    let after_check = session.handle_line(":peek", false).unwrap().join("\n");
    assert!(
        after_check.contains(":peek is only available after a crystal move (last move was solve/every)"),
        "{}",
        after_check
    );
}

fn build_lens_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("lens_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_doc(&mut items, "doc_a", "Doc A", Some(2000), vec![unit(0)]);
    add_doc(&mut items, "doc_b", "Doc B", Some(2001), vec![unit(1)]);
    add_doc(&mut items, "doc_c", "Doc C", Some(2002), vec![unit(2)]);
    add_doc(&mut items, "doc_d", "Doc D", Some(2003), vec![unit(3)]);
    add_doc(&mut items, "top_doc", "Top Doc", Some(2004), vec![unit(4)]);
    add_doc(
        &mut items,
        "near_top",
        "Near Top",
        Some(2005),
        vec![mixture(&[(4, 0.82), (5, 0.57)])],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

#[test]
fn patch04_explicit_zero_vs_unscored_and_overlay_coverage() {
    let (_tmp, dir) = build_lens_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let id_a = data.centroids["doc_a"].bead_ids[0];
    let id_b = data.centroids["doc_b"].bead_ids[0];
    let id_c = data.centroids["doc_c"].bead_ids[0];
    engine.cartridge.set_jev_score("lens", id_a, 0.0).unwrap();
    engine.cartridge.set_jev_score("lens", id_b, 0.9).unwrap();
    engine
        .cartridge
        .upsert_jev_lens("lens", "R", "jev-latest", 1)
        .unwrap();
    drop(engine);

    let mut session = Session::new(Engine::open(&dir).unwrap());
    let lens = session.engine.lens("lens").unwrap().clone();
    assert_eq!(lens.scored_count(), 2);
    assert_eq!(lens.total_count(), data.len());
    assert_eq!(lens.scores[id_a], 0.0);
    assert!(lens.scores[id_c].is_nan());

    let unfold = session.handle_line(":unfold lens", false).unwrap().join("\n");
    assert!(unfold.contains("lens"), "{}", unfold);
    assert!(!unfold.contains("coverage"), "{}", unfold);

    let res_c = session.engine.execute("@\"Doc C\" in lens").unwrap();
    match res_c {
        RunResult::CheckMember(r) => {
            assert!(r.unscored);
            assert!(!r.holds);
            assert_eq!(r.support, 0.0);
            assert_eq!(r.threshold, 0.50);
            assert_eq!(r.scored_count, 0);
            assert_eq!(r.total_count, 1);
        }
        _ => panic!("expected CheckMember"),
    }
    let res_c_not = session
        .engine
        .execute("@\"Doc C\" !in lens")
        .unwrap();
    match res_c_not {
        RunResult::CheckMember(r) => {
            assert!(r.unscored);
            assert!(!r.holds);
        }
        _ => panic!("expected CheckMember"),
    }
    let rendered = session
        .handle_line("@\"Doc C\" !in lens", false)
        .unwrap()
        .join("\n");
    assert!(rendered.contains("? unscored"), "{}", rendered);

    let res_a = session.engine.execute("@\"Doc A\" in lens").unwrap();
    match res_a {
        RunResult::CheckMember(r) => {
            assert!(!r.unscored);
            assert!(!r.holds);
            assert_eq!(r.support, 0.0);
            assert_eq!(r.threshold, 0.50);
        }
        _ => panic!("expected CheckMember"),
    }

    // Replay overlay reconstruction must preserve explicit 0.0 scores.
    session.engine.begin_replay_scope().unwrap();
    let report = session
        .engine
        .compile_lens("lens", "R", Some("@\"Doc A\""), 1, false)
        .unwrap();
    assert_eq!(report.cached, 1);
    assert_eq!(report.fetched, 0);
    assert_eq!(report.scored_count, 2);
    let lens = session.engine.lens("lens").unwrap();
    assert_eq!(lens.scored_count(), 2);
    assert_eq!(lens.scores[id_a], 0.0);
    assert!(lens.scores[id_c].is_nan());
}

#[test]
fn patch04_lens_check_member_uses_half_threshold() {
    let (_tmp, dir) = build_lens_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let id_d = data.centroids["doc_d"].bead_ids[0];
    engine.cartridge.set_jev_score("lens", id_d, 0.30).unwrap();
    engine
        .cartridge
        .upsert_jev_lens("lens", "R", "jev-latest", 1)
        .unwrap();
    drop(engine);
    let mut engine = Engine::open(&dir).unwrap();
    let res = engine.execute("@\"Doc D\" in lens").unwrap();
    match res {
        RunResult::CheckMember(r) => {
            assert!(!r.unscored);
            assert!(!r.holds);
            assert!((r.support - 0.30).abs() < 1e-6);
            assert_eq!(r.threshold, 0.50);
        }
        _ => panic!("expected CheckMember"),
    }
}

fn with_empty_jev_key<T>(f: impl FnOnce() -> T) -> T {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let old_j = std::env::var("JEV_API_KEY").ok();
    let old_t = std::env::var("TYPESAFE_API_KEY").ok();
    let old_c = std::env::var("GLAS_CONFIG_PATH").ok();
    std::env::remove_var("JEV_API_KEY");
    std::env::remove_var("TYPESAFE_API_KEY");
    std::env::set_var("GLAS_CONFIG_PATH", "/nonexistent/glas-test-config.toml");
    let out = f();
    match old_j {
        Some(v) => std::env::set_var("JEV_API_KEY", v),
        None => std::env::remove_var("JEV_API_KEY"),
    }
    match old_t {
        Some(v) => std::env::set_var("TYPESAFE_API_KEY", v),
        None => std::env::remove_var("TYPESAFE_API_KEY"),
    }
    match old_c {
        Some(v) => std::env::set_var("GLAS_CONFIG_PATH", v),
        None => std::env::remove_var("GLAS_CONFIG_PATH"),
    }
    out
}

#[test]
fn patch04_rubric_change_invalidates_cached_scores() {
    let (_tmp, dir) = build_lens_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let id_a = data.centroids["doc_a"].bead_ids[0];
    engine.cartridge.set_jev_score("x", id_a, 0.95).unwrap();
    engine
        .cartridge
        .upsert_jev_lens("x", "R1", "jev-latest", 1)
        .unwrap();
    drop(engine);

    let mut engine = Engine::open(&dir).unwrap();
    let err = with_empty_jev_key(|| {
        engine.compile_lens("x", "R2", Some("@\"Doc A\""), 1, false)
    });
    assert!(err.is_err(), "changed rubric must not reuse old cached scores offline");
    drop(engine);

    let reopened = Engine::open(&dir).unwrap();
    assert!(
        reopened.cartridge.load_jev_scores("x").unwrap().is_empty(),
        "old R1 scores must be cleared when rubric changes"
    );
    assert_eq!(reopened.lens("x").unwrap().scored_count(), 0);
}

#[test]
fn patch04_unscored_symbol_does_not_leak_into_lens_horizon() {
    let (_tmp, dir) = build_lens_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let id_top = data.centroids["top_doc"].bead_ids[0];
    engine.cartridge.set_jev_score("craft", id_top, 0.9).unwrap();
    engine
        .cartridge
        .upsert_jev_lens("craft", "craft", "jev-latest", 1)
        .unwrap();
    drop(engine);

    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let unscored_sym").unwrap();
    engine
        .execute("unscored_sym += @\"Near Top\"")
        .unwrap();
    let res = engine.execute("solve x: craft { x != () }").unwrap();
    match res {
        RunResult::Solved(report) => {
            assert!(
                report.solutions.iter().all(|s| s.label != "unscored_sym"),
                "unscored symbol leaked into lens horizon: {:?}",
                report
                    .solutions
                    .iter()
                    .map(|s| s.label.as_str())
                    .collect::<Vec<_>>()
            );
            assert!(report.solutions.iter().any(|s| s.label == "top_doc"));
            assert_eq!(report.lens_coverage, Some((1, data.len())));
        }
        _ => panic!("expected Solved"),
    }
}

#[test]
fn patch04_rank_by_crystal_prefers_distinct_documents() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("sampling_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_doc(&mut items, "seed", "Seed", Some(1900), vec![unit(0)]);
    add_doc(
        &mut items,
        "multi",
        "Multi Chunk",
        Some(1901),
        vec![unit(0); 10],
    );
    for i in 0..20 {
        let other = 1 + (i % 7);
        add_doc(
            &mut items,
            &format!("d_{:02}", i),
            &format!("Doc {:02}", i),
            Some(1910 + i as i32),
            vec![mixture(&[(0, 0.68), (other, 0.73)])],
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    let ids = engine
        .lens_candidates(Some("@\"Seed\""), 15, false)
        .unwrap();
    assert_eq!(ids.len(), 15);
    let docs: std::collections::BTreeSet<String> = ids
        .iter()
        .map(|id| engine.data().beads[*id].doc_key.clone())
        .collect();
    assert_eq!(
        docs.len(),
        15,
        "rank_by_crystal must pick distinct documents first, got {:?}",
        docs
    );
}

#[test]
fn patch05_lens_requires_quoted_rubric_literal() {
    let parsed = glas::repl::parse_lens_command(r#"indep = "radical independence""#).unwrap();
    assert_eq!(parsed.name, "indep");
    assert_eq!(parsed.seed_expr, None);
    assert_eq!(parsed.rubric, "radical independence");

    let parsed = glas::repl::parse_lens_command(
        "indep @ me = \"escaped \\\"quote\\\"\"",
    )
    .unwrap();
    assert_eq!(parsed.name, "indep");
    assert_eq!(parsed.seed_expr.as_deref(), Some("me"));
    assert_eq!(parsed.rubric, "escaped \"quote\"");

    let err = glas::repl::parse_lens_command("indep = radical independence").unwrap_err();
    assert_eq!(
        err.to_string(),
        "usage: :lens <name> [@ <seed expr>] = \"<rubric>\""
    );

    let (_tmp, dir) = build_lens_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let model = jev::model_from_env();
    for (lens, rubric) in [
        ("indep", "radical independence"),
        ("esc", "escaped \"quote\""),
    ] {
        for id in 0..data.len() {
            engine.cartridge.set_jev_score(lens, id, 0.5).unwrap();
        }
        engine
            .cartridge
            .upsert_jev_lens(lens, rubric, &model, 1)
            .unwrap();
    }
    drop(engine);

    let mut session = Session::new(Engine::open(&dir).unwrap());
    let out = session
        .handle_line(r#":lens indep = "radical independence""#, false)
        .unwrap()
        .join("\n");
    assert!(out.contains("lens indep compiled"), "{}", out);

    session.handle_line("let me", false).unwrap();
    session.handle_line("me += @\"Top Doc\"", false).unwrap();
    let out = session
        .handle_line(
            ":lens esc @ me = \"escaped \\\"quote\\\"\"",
            false,
        )
        .unwrap()
        .join("\n");
    assert!(out.contains("lens esc compiled"), "{}", out);

    let err = session
        .handle_line(":lens indep = radical independence", false)
        .unwrap_err();
    assert_eq!(
        err.to_string(),
        "usage: :lens <name> [@ <seed expr>] = \"<rubric>\""
    );
}

struct PrepareFakeLlm {
    responses: Mutex<VecDeque<String>>,
    prompts: Mutex<Vec<String>>,
}

impl PrepareFakeLlm {
    fn new(responses: Vec<String>) -> Self {
        Self {
            responses: Mutex::new(responses.into_iter().collect()),
            prompts: Mutex::new(Vec::new()),
        }
    }
}

impl ChatCompleter for PrepareFakeLlm {
    fn complete(&self, _system: &str, user: &str) -> glas::Result<String> {
        self.prompts.lock().unwrap().push(user.to_string());
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| glas::GlasError::msg("fake LLM ran out of responses"))
    }
}

struct PrepareFakeJev {
    model: String,
    scores: HashMap<String, f32>,
    calls: AtomicUsize,
    seen: Mutex<Vec<(String, String, String)>>,
}

impl PrepareFakeJev {
    fn new(scores: HashMap<String, f32>) -> Self {
        Self {
            model: "jev-latest".to_string(),
            scores,
            calls: AtomicUsize::new(0),
            seen: Mutex::new(Vec::new()),
        }
    }
}

impl JevScorer for PrepareFakeJev {
    fn score(&self, title: &str, text: &str, rubric: &str) -> glas::Result<f32> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.seen
            .lock()
            .unwrap()
            .push((title.to_string(), text.to_string(), rubric.to_string()));
        self.scores
            .get(title)
            .copied()
            .ok_or_else(|| glas::GlasError::msg(format!("fake Jev has no score for '{}'", title)))
    }

    fn model(&self) -> String {
        self.model.clone()
    }
}

static ENV_LOCK: Mutex<()> = Mutex::new(());

fn with_empty_embedding_keys<T>(f: impl FnOnce() -> T) -> T {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let keys = [
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "JEV_API_KEY",
        "TYPESAFE_API_KEY",
        "GLAS_PREPARE_MODEL",
        "JEV_MODEL",
        "OPENROUTER_EMBEDDING_MODEL",
        "GLAS_CONFIG_PATH",
    ];
    let mut old = Vec::new();
    for k in keys {
        old.push((k, std::env::var(k).ok()));
        std::env::remove_var(k);
    }
    std::env::set_var("GLAS_CONFIG_PATH", "/nonexistent/glas-test-config.toml");
    let out = f();
    for (k, v) in old {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
    out
}

fn prepare_opts(out: PathBuf) -> PrepareOptions {
    PrepareOptions {
        out,
        rejected_out: None,
        cartridge: None,
        skip_existing: true,
        jev_gate: false,
        rubric: prepare::DEFAULT_JEV_RUBRIC.to_string(),
        min_score: 0.35,
        cache_dir: None,
    }
}

fn prepare_block(label: &str, repeats: usize) -> String {
    format!(
        "{} starts here. {}",
        label,
        "alpha beta gamma delta ".repeat(repeats)
    )
    .trim_end()
    .to_string()
}

#[test]
fn prepare_preserves_verbatim_text_and_rejects_junk_blocks() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("raw.txt");
    let block1 = prepare_block("First kept passage", 12);
    let block2 = "BUY NOW FREE SHIPPING NAVIGATION JUNK".to_string();
    let block3 = prepare_block("Second kept passage", 12);
    std::fs::write(
        &input,
        format!("{}\n\n\n{}\n\n\n{}", block1, block2, block3),
    )
    .unwrap();
    let response = r#"{"documents":[{"start_block":1,"end_block":3,"title":"Verbatim Essay","year":2020,"section":"Intro","junk_blocks":[2],"mentions":[]}]}"#.to_string();
    let llm = PrepareFakeLlm::new(vec![response]);
    let out = tmp.path().join("clean.jsonl");
    let opts = prepare_opts(out.clone());
    let summary = prepare::prepare_path_with_clients(&input, &opts, &llm, None).unwrap();
    assert_eq!(summary.kept_docs, 1);
    assert_eq!(summary.kept_chunks, 1);

    let clean = std::fs::read_to_string(&out).unwrap();
    let row: serde_json::Value = serde_json::from_str(clean.lines().next().unwrap()).unwrap();
    assert_eq!(row["doc_key"], "verbatim_essay");
    assert_eq!(row["title"], "Verbatim Essay");
    assert_eq!(row["section"], "Intro");
    assert_eq!(row["year"], 2020);
    let full = row["full_text"].as_str().unwrap();
    assert_eq!(full, format!("{}\n\n{}", block1, block3), "kept prose must be verbatim");
    assert!(!full.contains(&block2), "junk block must be removed");

    let rejected_path = PathBuf::from(format!("{}.rejected.jsonl", out.display()));
    let rejected = std::fs::read_to_string(&rejected_path).unwrap();
    let rej_row: serde_json::Value =
        serde_json::from_str(rejected.lines().next().unwrap()).unwrap();
    assert_eq!(rej_row["reason"], "junk_boilerplate");
    assert_eq!(rej_row["full_text"], block2);

    let prompts = llm.prompts.lock().unwrap();
    assert_eq!(prompts.len(), 1);
    assert!(prompts[0].contains("[1]"));
    assert!(prompts[0].contains("[2]"));
    assert!(prompts[0].contains("[3]"));
}

#[test]
fn prepare_resolves_mentions_into_batch_and_existing_cartridge_links() {
    let tmp = tempfile::tempdir().unwrap();
    let cart_dir = tmp.path().join("cart");
    let mut existing_items = Vec::new();
    add_doc(
        &mut existing_items,
        "existing_target",
        "Existing Target",
        Some(1990),
        vec![vec![1.0; ingest::LOCAL_DIM]],
    );
    Cartridge::create(&cart_dir, &existing_items, &[]).unwrap();

    let input = tmp.path().join("raw.txt");
    let block_a = prepare_block("Doc A body", 16);
    let block_b = prepare_block("Doc B body", 16);
    std::fs::write(&input, format!("{}\n\n\n{}", block_a, block_b)).unwrap();
    let response = r#"{"documents":[{"start_block":1,"end_block":1,"title":"Doc A","year":null,"section":"","junk_blocks":[],"mentions":["Doc B","Existing Target"]},{"start_block":2,"end_block":2,"title":"Doc B","year":null,"section":"","junk_blocks":[],"mentions":["Existing Target"]}]}"#.to_string();
    let llm = PrepareFakeLlm::new(vec![response]);
    let out = tmp.path().join("clean.jsonl");
    let mut opts = prepare_opts(out.clone());
    opts.cartridge = Some(cart_dir.clone());
    let summary = prepare::prepare_path_with_clients(&input, &opts, &llm, None).unwrap();
    assert_eq!(summary.kept_docs, 2);
    assert_eq!(summary.links_resolved, 3);

    let rows: Vec<serde_json::Value> = std::fs::read_to_string(&out)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    let row_a = rows.iter().find(|r| r["doc_key"] == "doc_a").unwrap();
    let links_a: Vec<&str> = row_a["links"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(links_a.contains(&"doc_b"), "{:?}", links_a);
    assert!(links_a.contains(&"existing_target"), "{:?}", links_a);
    let row_b = rows.iter().find(|r| r["doc_key"] == "doc_b").unwrap();
    let links_b: Vec<&str> = row_b["links"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(links_b, vec!["existing_target"]);

    let inserted = with_empty_embedding_keys(|| ingest::ingest_path(&out, &cart_dir, None)).unwrap();
    assert_eq!(inserted, rows.len());
    let reopened = Cartridge::open(&cart_dir).unwrap();
    let data = &reopened.data;
    let lead_a = data.centroids["doc_a"].bead_ids[0];
    let lead_b = data.centroids["doc_b"].bead_ids[0];
    let lead_existing = data.centroids["existing_target"].bead_ids[0];
    let out_a = data.out_links(lead_a);
    let out_b = data.out_links(lead_b);
    assert!(out_a.iter().any(|l| l.to_id == lead_b));
    assert!(out_a.iter().any(|l| l.to_id == lead_existing));
    assert!(out_b.iter().any(|l| l.to_id == lead_existing));
}

#[test]
fn prepare_jev_gate_scores_once_per_document_caches_and_rejects() {
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("raw.txt");
    let good = format!(
        "Gated Doc body. {}",
        "gamma delta epsilon zeta ".repeat(85)
    );
    let bad = prepare_block("Rejected Doc body", 12);
    std::fs::write(&input, format!("{}\n\n\n{}", good, bad)).unwrap();
    let response = r#"{"documents":[{"start_block":1,"end_block":1,"title":"Gated Doc","year":null,"section":"","junk_blocks":[],"mentions":[]},{"start_block":2,"end_block":2,"title":"Rejected Doc","year":null,"section":"","junk_blocks":[],"mentions":[]}]}"#.to_string();
    let mut scores = HashMap::new();
    scores.insert("Gated Doc".to_string(), 0.9f32);
    scores.insert("Rejected Doc".to_string(), 0.1f32);

    let llm = PrepareFakeLlm::new(vec![response.clone()]);
    let jev = PrepareFakeJev::new(scores.clone());
    let out = tmp.path().join("clean.jsonl");
    let mut opts = prepare_opts(out.clone());
    opts.jev_gate = true;
    opts.rubric = "quality essay".to_string();
    opts.min_score = 0.35;
    let summary =
        prepare::prepare_path_with_clients(&input, &opts, &llm, Some(&jev)).unwrap();
    assert_eq!(summary.kept_docs, 1);
    assert!(summary.kept_chunks >= 2, "350-word doc should chunk into multiple beads");
    assert_eq!(summary.jev_fetched, 2);
    assert_eq!(summary.jev_cache_hits, 0);
    assert_eq!(jev.calls.load(Ordering::SeqCst), 2, "one Jev call per document, not per chunk");

    let seen = jev.seen.lock().unwrap();
    let good_call = seen.iter().find(|(t, _, _)| t == "Gated Doc").unwrap();
    assert!(good_call.1.starts_with("Gated Doc\n\n"));
    assert!(good_call.1.contains("Gated Doc body."));
    assert!(good_call.1.split_whitespace().count() <= 285);

    let clean = std::fs::read_to_string(&out).unwrap();
    let clean_rows: Vec<serde_json::Value> =
        clean.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert!(clean_rows.iter().all(|r| r["title"] == "Gated Doc"));
    assert!(clean_rows.len() >= 2);

    let rej_path = PathBuf::from(format!("{}.rejected.jsonl", out.display()));
    let rejected = std::fs::read_to_string(&rej_path).unwrap();
    let rej_rows: Vec<serde_json::Value> =
        rejected.lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let r = rej_rows
        .iter()
        .find(|r| r["title"] == "Rejected Doc")
        .expect("Jev-rejected doc must be present");
    assert_eq!(r["reason"], "jev_below_threshold");
    assert!((r["jev_score"].as_f64().unwrap() - 0.1).abs() < 1e-5);

    // Second run in the same directory must reuse prepare_cache.sqlite.
    let llm2 = PrepareFakeLlm::new(vec![response]);
    let jev2 = PrepareFakeJev::new(scores);
    let out2 = tmp.path().join("clean2.jsonl");
    let mut opts2 = opts.clone();
    opts2.out = out2;
    let summary2 =
        prepare::prepare_path_with_clients(&input, &opts2, &llm2, Some(&jev2)).unwrap();
    assert_eq!(jev2.calls.load(Ordering::SeqCst), 0, "cached Jev scores must not re-bill");
    assert_eq!(summary2.jev_cache_hits, 2);
    assert_eq!(summary2.jev_fetched, 0);
    assert_eq!(summary2.kept_docs, 1);
}

#[test]
fn ingest_skips_existing_doc_keys_and_keeps_new_links() {
    let tmp = tempfile::tempdir().unwrap();
    let cart_dir = tmp.path().join("cart");
    let mut existing = Vec::new();
    add_doc(
        &mut existing,
        "doc_a",
        "Doc A",
        Some(2000),
        vec![vec![1.0; ingest::LOCAL_DIM]],
    );
    Cartridge::create(&cart_dir, &existing, &[]).unwrap();

    let clean = tmp.path().join("clean.jsonl");
    let rows = vec![
        serde_json::json!({
            "doc_key": "doc_a", "title": "Doc A", "section": "Lead", "year": 2000,
            "source_url": "file://a", "snippet": "old a", "full_text": "old existing doc a text",
            "links": []
        }),
        serde_json::json!({
            "doc_key": "doc_b", "title": "Doc B", "section": "Lead", "year": 2001,
            "source_url": "file://b", "snippet": "b1", "full_text": "new doc b first chunk text",
            "links": ["Doc A"]
        }),
        serde_json::json!({
            "doc_key": "doc_b", "title": "Doc B", "section": "Second", "year": 2001,
            "source_url": "file://b", "snippet": "b2", "full_text": "new doc b second chunk text",
            "links": ["Doc A"]
        }),
    ];
    std::fs::write(
        &clean,
        rows.iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();

    let inserted = with_empty_embedding_keys(|| ingest::ingest_path(&clean, &cart_dir, None)).unwrap();
    assert_eq!(inserted, 2, "only doc_b's two chunks should be ingested");
    let reopened = Cartridge::open(&cart_dir).unwrap();
    assert_eq!(reopened.data.doc_bead_ids("doc_a").len(), 1);
    assert_eq!(reopened.data.doc_bead_ids("doc_b").len(), 2);
    let lead_b = reopened.data.centroids["doc_b"].bead_ids[0];
    let lead_a = reopened.data.centroids["doc_a"].bead_ids[0];
    assert!(reopened
        .data
        .out_links(lead_b)
        .iter()
        .any(|l| l.to_id == lead_a));

    let inserted_again =
        with_empty_embedding_keys(|| ingest::ingest_path(&clean, &cart_dir, None)).unwrap();
    assert_eq!(inserted_again, 0, "all existing doc_keys must be skipped");
    let reopened2 = Cartridge::open(&cart_dir).unwrap();
    assert_eq!(reopened2.data.len(), reopened.data.len());
}

// ----------------------------------------------------------------------
// Crawl patch tests (deterministic offline mocks)
// ----------------------------------------------------------------------

struct CrawlFakeFetcher {
    pages: HashMap<String, crawl::FetchedPage>,
    calls: Mutex<Vec<String>>,
}

impl CrawlFakeFetcher {
    fn new(pages: Vec<(&str, u16, &str, &str, String)>) -> Self {
        let mut map = HashMap::new();
        for (url, status, ct, final_url, body) in pages {
            map.insert(
                url.to_string(),
                crawl::FetchedPage {
                    status,
                    content_type: ct.to_string(),
                    final_url: final_url.to_string(),
                    body,
                    body_bytes: None,
                    extra_anchors: Vec::new(),
                    page_title: None,
                },
            );
        }
        Self {
            pages: map,
            calls: Mutex::new(Vec::new()),
        }
    }
}

impl crawl::PageFetcher for CrawlFakeFetcher {
    fn fetch(&self, url: &str) -> glas::Result<crawl::FetchedPage> {
        self.calls.lock().unwrap().push(url.to_string());
        self.pages
            .get(url)
            .cloned()
            .ok_or_else(|| glas::GlasError::msg(format!("mock fetch miss for {}", url)))
    }
}

fn crawl_long_para(prefix: &str, n_words: usize) -> String {
    let mut s = format!("{} ", prefix);
    for i in 0..n_words {
        s.push_str(&format!("passage{} ", i));
    }
    s.trim().to_string()
}

fn crawl_html_doc(
    title: &str,
    paragraphs: &[String],
    links: &[(&str, &str)],
) -> String {
    let mut body_ps = String::new();
    for p in paragraphs {
        body_ps.push_str(&format!("<p>{}</p>\n", p));
    }
    if !links.is_empty() {
        body_ps.push_str("<p>Context for links: ");
        for (href, text) in links {
            body_ps.push_str(&format!("<a href=\"{}\">{}</a> ", href, text));
        }
        body_ps.push_str("</p>\n");
    }
    format!(
        "<!doctype html><html><head><title>{}</title><meta property=\"og:title\" content=\"{}\"></head><body>\
         <nav><a href=\"https://nav.example/nav\">NAV NOISE</a></nav>\
         <article><h1>{}</h1>{}<div class=\"comments\"><p>COMMENT NOISE</p></div></article>\
         <footer><a href=\"https://footer.example/foot\">FOOTER NOISE</a></footer>\
         </body></html>",
        title, title, title, body_ps
    )
}

fn crawl_opts(out: PathBuf) -> crawl::CrawlOptions {
    crawl::CrawlOptions {
        out,
        rejected_out: None,
        cartridge: None,
        depth: 1,
        max_pages: 10,
        same_domain: false,
        skip_existing: false,
        jev_gate: false,
        rubric: prepare::DEFAULT_JEV_RUBRIC.to_string(),
        min_score: 0.35,
        focus: None,
        steer: None,
        cache_dir: None,
    }
}

#[test]
fn crawl_extracts_article_text_and_ignores_nav_footer_links() {
    let long = crawl_long_para("Verbatim opening sentence about the open web.", 180);
    let html = crawl_html_doc(
        "Clean Article",
        &[long],
        &[("https://other.example/essay", "Other Essay")],
    );
    let extracted = crawl::extract_html_article(&html, "https://example.com/clean");
    assert_eq!(extracted.title, "Clean Article");
    assert!(extracted.full_text.contains("Verbatim opening sentence about the open web."));
    assert!(extracted.full_text.contains("passage179"));
    assert!(!extracted.full_text.contains("NAV NOISE"));
    assert!(!extracted.full_text.contains("FOOTER NOISE"));
    assert!(!extracted.full_text.contains("COMMENT NOISE"));
    assert_eq!(extracted.anchors.len(), 1);
    assert_eq!(extracted.anchors[0].target_url, "https://other.example/essay");
    assert_eq!(extracted.anchors[0].anchor_text, "Other Essay");
}

#[test]
fn crawl_strips_inline_markup_from_og_title_and_title() {
    let long = crawl_long_para("Verbatim opening sentence about the open web.", 180);
    let og_html = format!(
        "<!doctype html><html><head><title>Fallback</title>\
         <meta property=\"og:title\" content=\"Our Interview With &lt;em&gt;Jeopardy!&lt;/em&gt; Champion Arthur Chu\">\
         </head><body><article><h1>Heading</h1><p>{}</p></article></body></html>",
        long
    );
    let extracted = crawl::extract_html_article(&og_html, "https://example.com/chu");
    assert_eq!(
        extracted.title,
        "Our Interview With Jeopardy! Champion Arthur Chu"
    );

    let title_only = format!(
        "<!doctype html><html><head><title>Our Interview With &lt;em&gt;Jeopardy!&lt;/em&gt; Champion Arthur Chu</title></head>\
         <body><article><p>{}</p></article></body></html>",
        crawl_long_para("Title fallback body.", 180)
    );
    let extracted2 = crawl::extract_html_article(&title_only, "https://example.com/chu2");
    assert_eq!(
        extracted2.title,
        "Our Interview With Jeopardy! Champion Arthur Chu"
    );
}

#[test]
fn crawl_accepts_plain_text_with_missing_content_type() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("crawl.jsonl");
    let opts = crawl_opts(out.clone());
    let para = crawl_long_para("Privacy is necessary for an open society.", 190);
    let body = format!("A Cypherpunk's Manifesto\n\n by Eric Hughes\n\n{}", para);
    let fetcher = CrawlFakeFetcher::new(vec![(
        "https://cdn.example.org/docs/cypherpunk-manifesto.txt",
        200,
        "",
        "https://cdn.example.org/docs/cypherpunk-manifesto.txt",
        body,
    )]);
    let summary = crawl::crawl_url_with_fetcher(
        "https://cdn.example.org/docs/cypherpunk-manifesto.txt",
        &opts,
        &fetcher,
        None,
    )
    .unwrap();
    assert_eq!(summary.kept_docs, 1, "missing content-type .txt should be read as plain text");
    let clean = std::fs::read_to_string(&out).unwrap();
    let rows: Vec<serde_json::Value> = clean
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["title"], "A Cypherpunk's Manifesto");
    assert_eq!(rows[0]["doc_key"], "a_cypherpunk_s_manifesto");
    assert!(rows[0]["full_text"].as_str().unwrap().contains("by Eric Hughes"));
}

#[test]
fn crawl_depth_one_cross_domain_filters_and_rejects_stubs() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("crawl.jsonl");
    let opts = crawl_opts(out.clone());
    let seed_para = crawl_long_para("Seed essay body.", 170);
    let child_para = crawl_long_para("Child essay body.", 170);
    let stub_html = crawl_html_doc("JS Stub", &["Short stub only.".to_string()], &[]);
    let seed_html = crawl_html_doc(
        "Seed Essay",
        &[seed_para],
        &[
            ("https://palladiummag.com/child", "Child Essay"),
            ("https://example.com/doc.pdf", "PDF Link"),
            ("https://youtube.com/watch?v=1", "Video Link"),
            ("https://player.fm/episode", "Podcast Link"),
            ("https://stub.example/page", "Stub Link"),
            ("mailto:a@example.com", "Mail Link"),
        ],
    );
    let child_html = crawl_html_doc(
        "Child Essay",
        &[child_para],
        &[("https://deep.example/grandchild", "Grandchild")],
    );
    let fetcher = CrawlFakeFetcher::new(vec![
        (
            "https://yesterweb.org/seed",
            200,
            "text/html; charset=utf-8",
            "https://yesterweb.org/seed",
            seed_html,
        ),
        (
            "https://palladiummag.com/child",
            200,
            "text/html",
            "https://palladiummag.com/child",
            child_html,
        ),
        (
            "https://stub.example/page",
            200,
            "text/html",
            "https://stub.example/page",
            stub_html,
        ),
    ]);
    let summary = crawl::crawl_url_with_fetcher(
        "https://yesterweb.org/seed",
        &opts,
        &fetcher,
        None,
    )
    .unwrap();
    assert_eq!(summary.kept_docs, 2, "seed + child should pass; stub rejected");
    assert_eq!(summary.pages_fetched, 3, "filtered URLs must never be fetched");
    let calls = fetcher.calls.lock().unwrap().clone();
    assert!(calls.iter().any(|u| u == "https://palladiummag.com/child"));
    assert!(calls.iter().any(|u| u == "https://stub.example/page"));
    for blocked in [
        "https://example.com/doc.pdf",
        "https://youtube.com/watch?v=1",
        "https://player.fm/episode",
        "https://deep.example/grandchild",
    ] {
        assert!(!calls.iter().any(|u| u == blocked), "blocked/too-deep URL fetched: {}", blocked);
    }
    let clean = std::fs::read_to_string(&out).unwrap();
    let rows: Vec<serde_json::Value> = clean.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    assert!(rows.iter().any(|r| r["title"] == "Seed Essay"));
    assert!(rows.iter().any(|r| r["title"] == "Child Essay"));
    let seed_row = rows.iter().find(|r| r["title"] == "Seed Essay").unwrap();
    assert!(seed_row["links"]
        .as_array()
        .unwrap()
        .iter()
        .any(|v| v == "child_essay"));
    let rej_path = opts.rejected_path();
    let rej_text = std::fs::read_to_string(&rej_path).unwrap();
    let rej: Vec<serde_json::Value> = rej_text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let stub = rej.iter().find(|r| r["title"] == "JS Stub").expect("stub rejected");
    assert_eq!(stub["reason"], "too_short_or_js_stub");
}

#[test]
fn crawl_jev_gate_caches_and_focus_prioritizes_links() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("crawl.jsonl");
    let mut opts = crawl_opts(out.clone());
    opts.max_pages = 2; // seed + one child
    opts.jev_gate = true;
    opts.rubric = "substantive open-web essay".to_string();
    opts.focus = Some("critique of web3".to_string());
    opts.min_score = 0.35;

    let seed_html = crawl_html_doc(
        "Gate Seed",
        &[crawl_long_para("Seed gat essay.", 170)],
        &[
            ("https://good.example/good", "Good Focus"),
            ("https://bad.example/bad", "Bad Focus"),
        ],
    );
    let good_html = crawl_html_doc(
        "Good Page",
        &[crawl_long_para("Good page.", 170)],
        &[],
    );
    let bad_html = crawl_html_doc(
        "Bad Page",
        &[crawl_long_para("Bad page.", 170)],
        &[],
    );
    let fetcher = CrawlFakeFetcher::new(vec![
        (
            "https://seed.example/post",
            200,
            "text/html",
            "https://seed.example/post",
            seed_html,
        ),
        (
            "https://good.example/good",
            200,
            "text/html",
            "https://good.example/good",
            good_html,
        ),
        (
            "https://bad.example/bad",
            200,
            "text/html",
            "https://bad.example/bad",
            bad_html,
        ),
    ]);
    let mut scores = HashMap::new();
    scores.insert("Gate Seed".to_string(), 0.90f32);
    scores.insert("Good Focus".to_string(), 0.80f32);
    scores.insert("Bad Focus".to_string(), 0.10f32);
    scores.insert("Good Page".to_string(), 0.20f32); // page gate rejects it
    let jev = PrepareFakeJev::new(scores.clone());
    let summary = crawl::crawl_url_with_fetcher(
        "https://seed.example/post",
        &opts,
        &fetcher,
        Some(&jev),
    )
    .unwrap();
    assert_eq!(summary.kept_docs, 1, "only seed passes page Jev gate");
    let calls = fetcher.calls.lock().unwrap().clone();
    assert!(calls.iter().any(|u| u == "https://good.example/good"));
    assert!(!calls.iter().any(|u| u == "https://bad.example/bad"));
    let rej_text = std::fs::read_to_string(opts.rejected_path()).unwrap();
    let rej: Vec<serde_json::Value> = rej_text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let good_page = rej.iter().find(|r| r["title"] == "Good Page").expect("Good Page rejected");
    assert_eq!(good_page["reason"], "jev_below_threshold");
    assert!((good_page["jev_score"].as_f64().unwrap() - 0.20).abs() < 1e-4);
    assert!(jev.calls.load(Ordering::SeqCst) >= 4);

    // Re-run with the same output dir: HTTP + Jev caches must prevent re-billing.
    let jev2 = PrepareFakeJev::new(scores);
    let summary2 = crawl::crawl_url_with_fetcher(
        "https://seed.example/post",
        &opts,
        &fetcher,
        Some(&jev2),
    )
    .unwrap();
    assert_eq!(jev2.calls.load(Ordering::SeqCst), 0, "cached Jev verdicts must not re-bill");
    assert!(summary2.jev_cache_hits >= 4);
    assert_eq!(summary2.jev_fetched, 0);
}

#[test]
fn crawl_jev_rejected_hub_still_traverses_gold_child_links() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("crawl.jsonl");
    let mut opts = crawl_opts(out.clone());
    opts.depth = 2;
    opts.max_pages = 3;
    opts.jev_gate = true;
    opts.min_score = 0.35;

    let hub_html = crawl_html_doc(
        "Hub Index",
        &[crawl_long_para("Hub index navigation.", 170)],
        &[("https://gold.example/essay", "Gold Essay")],
    );
    let child_html = crawl_html_doc(
        "Gold Essay",
        &[crawl_long_para("Gold essay.", 170)],
        &[],
    );
    let fetcher = CrawlFakeFetcher::new(vec![
        (
            "https://hub.example/index",
            200,
            "text/html",
            "https://hub.example/index",
            hub_html,
        ),
        (
            "https://gold.example/essay",
            200,
            "text/html",
            "https://gold.example/essay",
            child_html,
        ),
    ]);
    let mut scores = HashMap::new();
    scores.insert("Hub Index".to_string(), 0.0f32);
    scores.insert("Gold Essay".to_string(), 0.90f32);
    let jev = PrepareFakeJev::new(scores);

    let summary = crawl::crawl_url_with_fetcher(
        "https://hub.example/index",
        &opts,
        &fetcher,
        Some(&jev),
    )
    .unwrap();

    assert_eq!(summary.kept_docs, 1, "only the gold child should be ingested");
    assert!(
        fetcher.calls.lock().unwrap().iter().any(|u| u == "https://gold.example/essay"),
        "Jev-rejected hub must still enqueue its outgoing links"
    );
    let clean = std::fs::read_to_string(&out).unwrap();
    let rows: Vec<serde_json::Value> = clean
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["title"], "Gold Essay");
    let rejected_text = std::fs::read_to_string(opts.rejected_path()).unwrap();
    let rejected: Vec<serde_json::Value> = rejected_text
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert!(rejected
        .iter()
        .any(|r| r["title"] == "Hub Index" && r["reason"] == "jev_below_threshold"));
}

#[test]
fn crawl_redirect_duplicates_in_batch_are_rejected_not_suffixed() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("crawl.jsonl");
    let rejected_path = tmp.path().join("crawl.rejected.jsonl");
    let mut opts = crawl_opts(out.clone());
    opts.rejected_out = Some(rejected_path.clone());
    opts.depth = 0;
    let body = crawl_html_doc(
        "Carl Wolmar Jakob von Uexkull",
        &[crawl_long_para("Redirected biography body.", 170)],
        &[],
    );
    let fetcher = CrawlFakeFetcher::new(vec![
        (
            "https://en.wikipedia.org/wiki/Uexkuell_redirect",
            200,
            "text/html",
            "https://en.wikipedia.org/wiki/Carl_Wolmar_Jakob_von_Uexkuell",
            body.clone(),
        ),
        (
            "https://en.wikipedia.org/wiki/Uexkuell_alt",
            200,
            "text/html",
            "https://en.wikipedia.org/wiki/Carl_Wolmar_Jakob_von_Uexkuell",
            body,
        ),
    ]);
    let seeds = vec![
        "https://en.wikipedia.org/wiki/Uexkuell_redirect".to_string(),
        "https://en.wikipedia.org/wiki/Uexkuell_alt".to_string(),
    ];
    let summary = crawl::crawl_urls_with_fetcher(&seeds, &opts, &fetcher, None).unwrap();
    assert_eq!(summary.kept_docs, 1, "redirect duplicates must not double-ingest");
    let clean = std::fs::read_to_string(&out).unwrap();
    let rows: Vec<serde_json::Value> = clean
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["doc_key"], "carl_wolmar_jakob_von_uexkull");
    let rejected = std::fs::read_to_string(&rejected_path).unwrap();
    assert!(
        rejected.contains("\"reason\":\"duplicate_in_batch\""),
        "duplicate redirect should be recorded as duplicate_in_batch: {}",
        rejected
    );
}

#[test]
fn crawl_output_roundtrips_through_ingest_link_graph() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("crawl.jsonl");
    let opts = crawl_opts(out.clone());
    let seed_html = crawl_html_doc(
        "Seed Essay",
        &[crawl_long_para("Seed essay text.", 170)],
        &[("https://palladiummag.com/child", "Child Essay")],
    );
    let child_html = crawl_html_doc(
        "Child Essay",
        &[crawl_long_para("Child essay text.", 170)],
        &[("https://yesterweb.org/seed", "Seed Essay")],
    );
    let fetcher = CrawlFakeFetcher::new(vec![
        (
            "https://yesterweb.org/seed",
            200,
            "text/html",
            "https://yesterweb.org/seed",
            seed_html,
        ),
        (
            "https://palladiummag.com/child",
            200,
            "text/html",
            "https://palladiummag.com/child",
            child_html,
        ),
    ]);
    let summary = crawl::crawl_url_with_fetcher(
        "https://yesterweb.org/seed",
        &opts,
        &fetcher,
        None,
    )
    .unwrap();
    assert_eq!(summary.kept_docs, 2);
    assert_eq!(summary.links_resolved, 2, "seed<->child links resolved");

    let cart = tmp.path().join("cart");
    // Add an unrelated distractor so corpus-centered resonance has a mean direction.
    let distractor = tmp.path().join("distractor.jsonl");
    let distractor_row = serde_json::json!({
        "doc_key": "distractor",
        "title": "Distractor",
        "section": "Lead",
        "year": 2000,
        "source_url": "python://distractor",
        "snippet": "distractor",
        "full_text": "zebra quasar nebula volcano glacier mangrove tundra fjord orchid obsidian cobalt amber ember cipher lattice vortex crescent meadow harbor lantern compass tapestry",
        "links": []
    });
    std::fs::write(&distractor, serde_json::to_string(&distractor_row).unwrap() + "\n").unwrap();
    with_empty_embedding_keys(|| ingest::ingest_path(&distractor, &cart, None)).unwrap();
    let n = with_empty_embedding_keys(|| ingest::ingest_path(&out, &cart, None)).unwrap();
    assert!(n >= 2);
    let reopened = Cartridge::open(&cart).unwrap();
    let seed_lead = reopened.data.centroids["seed_essay"].bead_ids[0];
    let child_lead = reopened.data.centroids["child_essay"].bead_ids[0];
    assert!(reopened
        .data
        .out_links(seed_lead)
        .iter()
        .any(|l| l.to_id == child_lead));
    assert!(reopened
        .data
        .out_links(child_lead)
        .iter()
        .any(|l| l.to_id == seed_lead));

    let mut engine = Engine::open(&cart).unwrap();
    let linked = eval_crystal(&mut engine, "seed_essay >> links");
    assert!(linked.witnesses.iter().any(|w| w.doc_key == "child_essay"));
}

// ----------------------------------------------------------------------
// Unified UX patch tests (config, steer crawl, hot reload, REPL :add/:crawl)
// ----------------------------------------------------------------------

#[test]
fn config_roundtrip_permissions_and_env_precedence() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("glas").join("config.toml");
    let cfg = config::GlasConfig {
        openrouter_api_key: Some("config-or-key".to_string()),
        openai_api_key: Some("config-oa-key".to_string()),
        jev_api_key: Some("config-jev-key".to_string()),
        openrouter_embedding_model: Some("openai/text-embedding-3-large".to_string()),
        prepare_model: Some("deepseek/deepseek-v4.1-flash-1214".to_string()),
        jev_model: Some("jev-latest".to_string()),
        openrouter_explain_model: None,
        explain_language: None,
        default_cartridge: Some(PathBuf::from("/tmp/canon")),
    };
    cfg.save_to(&path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "config.toml must be saved with mode 0600");
    }
    let loaded = config::GlasConfig::load_from(&path).unwrap();
    assert_eq!(loaded.openrouter_api_key.as_deref(), Some("config-or-key"));
    assert_eq!(loaded.default_cartridge, Some(PathBuf::from("/tmp/canon")));
    assert!(config::mask_key("config-or-key").contains('…'));
    assert!(!config::mask_key("config-or-key").contains("config-or-key"));

    let old_path = std::env::var("GLAS_CONFIG_PATH").ok();
    let old_or = std::env::var("OPENROUTER_API_KEY").ok();
    let old_jev = std::env::var("JEV_API_KEY").ok();
    std::env::set_var("GLAS_CONFIG_PATH", &path);
    std::env::remove_var("OPENROUTER_API_KEY");
    std::env::remove_var("JEV_API_KEY");
    assert_eq!(config::openrouter_api_key().as_deref(), Some("config-or-key"));
    assert_eq!(config::jev_api_key().as_deref(), Some("config-jev-key"));
    std::env::set_var("OPENROUTER_API_KEY", "env-or-key");
    std::env::set_var("JEV_API_KEY", "env-jev-key");
    assert_eq!(config::openrouter_api_key().as_deref(), Some("env-or-key"));
    assert_eq!(config::jev_api_key().as_deref(), Some("env-jev-key"));
    match old_path {
        Some(v) => std::env::set_var("GLAS_CONFIG_PATH", v),
        None => std::env::remove_var("GLAS_CONFIG_PATH"),
    }
    match old_or {
        Some(v) => std::env::set_var("OPENROUTER_API_KEY", v),
        None => std::env::remove_var("OPENROUTER_API_KEY"),
    }
    match old_jev {
        Some(v) => std::env::set_var("JEV_API_KEY", v),
        None => std::env::remove_var("JEV_API_KEY"),
    }
}

#[test]
fn score_external_vector_and_algebra_steered_crawl_prioritize_links() {
    let tmp = tempfile::tempdir().unwrap();
    let cart_dir = tmp.path().join("steer-cart");
    let dim = 64usize;
    let alpha_link_text = "Alpha Signal — Alpha Signal";
    let beta_link_text = "Beta Signal — Beta Signal";
    let alpha_vec = ingest::hash_embed_dim(alpha_link_text, dim);
    let beta_vec = ingest::hash_embed_dim(beta_link_text, dim);
    let mut items = Vec::new();
    items.push(NewBead {
        doc_key: "alpha_doc".to_string(),
        title: "Alpha Doc".to_string(),
        section: "Lead".to_string(),
        year: None,
        source_url: "test://alpha".to_string(),
        snippet: "alpha".to_string(),
        full_text: "alpha doc".to_string(),
        model: "local-hash-64".to_string(),
        vector: alpha_vec.clone(),
    });
    items.push(NewBead {
        doc_key: "alpha_doc_2".to_string(),
        title: "Alpha Doc Two".to_string(),
        section: "Lead".to_string(),
        year: None,
        source_url: "test://alpha2".to_string(),
        snippet: "alpha2".to_string(),
        full_text: "alpha doc two".to_string(),
        model: "local-hash-64".to_string(),
        vector: alpha_vec.clone(),
    });
    items.push(NewBead {
        doc_key: "beta_doc".to_string(),
        title: "Beta Doc".to_string(),
        section: "Lead".to_string(),
        year: None,
        source_url: "test://beta".to_string(),
        snippet: "beta".to_string(),
        full_text: "beta doc".to_string(),
        model: "local-hash-64".to_string(),
        vector: beta_vec.clone(),
    });
    for i in 10..16usize {
        let mut v = vec![0.0f32; dim];
        v[i] = 1.0;
        items.push(NewBead {
            doc_key: format!("distractor_{}", i),
            title: format!("Distractor {}", i),
            section: "Lead".to_string(),
            year: None,
            source_url: format!("test://d/{}", i),
            snippet: "distractor".to_string(),
            full_text: format!("distractor {}", i),
            model: "local-hash-64".to_string(),
            vector: v,
        });
    }
    Cartridge::create(&cart_dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&cart_dir).unwrap();
    engine
        .execute("let me = @\"Alpha Doc\" + @\"Alpha Doc Two\"")
        .unwrap();
    engine.execute("let B = @\"Beta Doc\"").unwrap();
    let crystal = engine.eval_steer_crystal("me - B").unwrap();
    let alpha_score =
        algebra::score_external_vector(&crystal, engine.data(), &alpha_vec, engine.law);
    let beta_score =
        algebra::score_external_vector(&crystal, engine.data(), &beta_vec, engine.law);
    assert!(
        alpha_score > beta_score,
        "me - B must prefer the alpha link ({} vs {})",
        alpha_score,
        beta_score
    );

    let steer = crawl::SteerTarget {
        crystal,
        data: engine.cartridge.data.clone(),
        mode: engine.law,
        cartridge_dir: cart_dir.clone(),
    };
    let seed_html = format!(
        "<!doctype html><html><head><title>Steer Seed</title></head><body><article><h1>Steer Seed</h1>\
         <p>{}</p><p><a href=\"https://alpha.example/a\">Alpha Signal</a></p>\
         <p><a href=\"https://beta.example/b\">Beta Signal</a></p></article></body></html>",
        crawl_long_para("Steer seed prose.", 170)
    );
    let alpha_html = crawl_html_doc(
        "Alpha Child",
        &[crawl_long_para("Alpha child prose.", 170)],
        &[],
    );
    let beta_html = crawl_html_doc(
        "Beta Child",
        &[crawl_long_para("Beta child prose.", 170)],
        &[],
    );
    let fetcher = CrawlFakeFetcher::new(vec![
        (
            "https://seed.example/steer",
            200,
            "text/html",
            "https://seed.example/steer",
            seed_html,
        ),
        (
            "https://alpha.example/a",
            200,
            "text/html",
            "https://alpha.example/a",
            alpha_html,
        ),
        (
            "https://beta.example/b",
            200,
            "text/html",
            "https://beta.example/b",
            beta_html,
        ),
    ]);
    let out = tmp.path().join("steer.jsonl");
    let mut opts = crawl_opts(out.clone());
    opts.cartridge = Some(cart_dir.clone());
    opts.max_pages = 2; // seed + one child only
    opts.steer = Some(steer);
    let summary = crawl::crawl_url_with_fetcher(
        "https://seed.example/steer",
        &opts,
        &fetcher,
        None,
    )
    .unwrap();
    assert_eq!(summary.kept_docs, 2);
    let calls = fetcher.calls.lock().unwrap().clone();
    assert!(calls.iter().any(|u| u == "https://alpha.example/a"));
    assert!(
        !calls.iter().any(|u| u == "https://beta.example/b"),
        "steered crawl must skip the non-matching link when budget is tight"
    );
    let clean = std::fs::read_to_string(&out).unwrap();
    let rows: Vec<serde_json::Value> =
        clean.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    assert!(rows.iter().any(|r| r["title"] == "Alpha Child"));
    assert!(!rows.iter().any(|r| r["title"] == "Beta Child"));
}

#[test]
fn reload_cartridge_extends_lens_coverage_and_makes_new_docs_playable() {
    let tmp = tempfile::tempdir().unwrap();
    let cart_dir = tmp.path().join("reload-cart");
    let mut items = Vec::new();
    add_doc(&mut items, "alpha_doc", "Alpha Doc", None, vec![unit(0)]);
    add_doc(&mut items, "beta_doc", "Beta Doc", None, vec![unit(1)]);
    Cartridge::create(&cart_dir, &items, &[]).unwrap();
    {
        let c = Cartridge::open(&cart_dir).unwrap();
        c.replace_jev_scores("l1", "rubric", "model", 0, &[(0, 0.9)])
            .unwrap();
    }
    let mut engine = Engine::open(&cart_dir).unwrap();
    assert_eq!(engine.data().len(), 2);
    assert_eq!(engine.lens("l1").unwrap().total_count(), 2);
    assert_eq!(engine.lens("l1").unwrap().scored_count(), 1);
    engine.execute("let keep = @\"Alpha Doc\"").unwrap();

    let new_jsonl = tmp.path().join("new.jsonl");
    let row = serde_json::json!({
        "doc_key": "new_doc",
        "title": "New Doc",
        "section": "Lead",
        "year": 2024,
        "source_url": "test://new",
        "snippet": "new",
        "full_text": "Newly ingested document immediately playable.",
        "vector": unit(0),
        "links": []
    });
    std::fs::write(&new_jsonl, serde_json::to_string(&row).unwrap() + "\n").unwrap();
    with_empty_embedding_keys(|| ingest::ingest_path(&new_jsonl, &cart_dir, None)).unwrap();
    let total = engine.reload_cartridge().unwrap();
    assert_eq!(total, 3);
    assert_eq!(engine.data().len(), 3);
    assert!(engine.symbol("keep").is_some(), "symbols survive hot reload");
    let lens = engine.lens("l1").unwrap();
    assert_eq!(lens.total_count(), 3);
    assert_eq!(lens.scored_count(), 1);
    assert!(lens.scores[2].is_nan(), "new bead slot must be explicitly unscored NaN");
    let res = engine.execute("@\"New Doc\"").unwrap();
    match res {
        RunResult::Value(Value::Crystal(c)) => {
            assert!(c.witnesses.iter().any(|w| w.doc_key == "new_doc"));
        }
        other => panic!("unexpected execute result: {:?}", other),
    }
}

fn spawn_local_http_server(
    routes: HashMap<String, String>,
) -> (String, std::sync::Arc<std::sync::atomic::AtomicBool>, std::thread::JoinHandle<()>, std::sync::Arc<Mutex<Vec<String>>>) {
    use std::io::{Read, Write};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_t = stop.clone();
    let log = Arc::new(Mutex::new(Vec::new()));
    let log_t = log.clone();
    let handle = std::thread::spawn(move || {
        while !stop_t.load(Ordering::SeqCst) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_millis(500)));
                    let mut buf = [0u8; 8192];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req
                        .lines()
                        .next()
                        .unwrap_or("")
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .to_string();
                    log_t.lock().unwrap().push(path.clone());
                    let (status, body) = match routes.get(&path) {
                        Some(b) => ("200 OK", b.clone()),
                        None => ("404 Not Found", "not found".to_string()),
                    };
                    let resp = format!(
                        "HTTP/1.1 {}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        status,
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });
    (format!("http://{}/seed", addr), stop, handle, log)
}

#[test]
fn repl_add_local_and_crawl_by_expr_hot_reload() {
    with_empty_embedding_keys(|| {
        let tmp = tempfile::tempdir().unwrap();
        let cart_dir = tmp.path().join("repl-cart");
        let local_dim = ingest::LOCAL_DIM;
        let alpha_link_text = "Alpha Signal — Alpha Signal";
        let beta_link_text = "Beta Signal — Beta Signal";
        let mut items = Vec::new();
        items.push(NewBead {
            doc_key: "alpha_doc".to_string(),
            title: "Alpha Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha".to_string(),
            snippet: "alpha".to_string(),
            full_text: "alpha doc".to_string(),
            model: format!("local-hash-{}", local_dim),
            vector: ingest::hash_embed_dim(alpha_link_text, local_dim),
        });
        items.push(NewBead {
            doc_key: "alpha_doc_2".to_string(),
            title: "Alpha Doc Two".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha2".to_string(),
            snippet: "alpha2".to_string(),
            full_text: "alpha doc two".to_string(),
            model: format!("local-hash-{}", local_dim),
            vector: ingest::hash_embed_dim(alpha_link_text, local_dim),
        });
        items.push(NewBead {
            doc_key: "beta_doc".to_string(),
            title: "Beta Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://beta".to_string(),
            snippet: "beta".to_string(),
            full_text: "beta doc".to_string(),
            model: format!("local-hash-{}", local_dim),
            vector: ingest::hash_embed_dim(beta_link_text, local_dim),
        });
        for i in 10..16usize {
            let mut v = vec![0.0f32; local_dim];
            v[i] = 1.0;
            items.push(NewBead {
                doc_key: format!("distractor_{}", i),
                title: format!("Distractor {}", i),
                section: "Lead".to_string(),
                year: None,
                source_url: format!("test://d/{}", i),
                snippet: "distractor".to_string(),
                full_text: format!("distractor {}", i),
                model: format!("local-hash-{}", local_dim),
                vector: v,
            });
        }
        Cartridge::create(&cart_dir, &items, &[]).unwrap();
        let engine = Engine::open(&cart_dir).unwrap();
        let mut session = Session::new(engine);
        assert_eq!(session.engine.data().len(), 9);

        // Local :add -y (deterministic prepare fallback, no API keys).
        let note_md = tmp.path().join("note.md");
        let words = "local note prose about voluntary isolation and craft ".repeat(12);
        std::fs::write(&note_md, format!("# Local Note\n\n{}\n", words)).unwrap();
        let add_lines = session
            .handle_line(&format!(":add {} -y", note_md.display()), false)
            .unwrap();
        let joined = add_lines.join("\n");
        assert!(joined.contains("hot-reloaded"), "output: {}", joined);
        assert_eq!(session.engine.data().len(), 10);
        assert_eq!(session.nodes.len(), 1, "meta-command must not add a move node");
        assert!(session.engine.data().centroids.contains_key("local_note"));

        // :crawl ... by <expr> -y against a local deterministic HTTP server.
        session
            .handle_line("let me = @\"Alpha Doc\" + @\"Alpha Doc Two\"", false)
            .unwrap();
        session.handle_line("let B = @\"Beta Doc\"", false).unwrap();
        let seed_html = format!(
            "<!doctype html><html><head><title>Steer Seed</title></head><body><article><h1>Steer Seed</h1>\
             <p>{}</p><p><a href=\"/alpha\">Alpha Signal</a></p>\
             <p><a href=\"/beta\">Beta Signal</a></p></article></body></html>",
            crawl_long_para("Steer seed prose.", 170)
        );
        let alpha_html = crawl_html_doc(
            "Alpha Child",
            &[crawl_long_para("Alpha child prose.", 170)],
            &[],
        );
        let beta_html = crawl_html_doc(
            "Beta Child",
            &[crawl_long_para("Beta child prose.", 170)],
            &[],
        );
        let mut routes = HashMap::new();
        routes.insert("/seed".to_string(), seed_html);
        routes.insert("/alpha".to_string(), alpha_html);
        routes.insert("/beta".to_string(), beta_html);
        let (seed_url, stop, handle, log) = spawn_local_http_server(routes);
        let crawl_lines = session
            .handle_line(
                &format!(":crawl {} --depth 1 --max-pages 2 -y by me - B", seed_url),
                false,
            )
            .unwrap();
        stop.store(true, Ordering::SeqCst);
        let _ = handle.join();
        let joined = crawl_lines.join("\n");
        assert!(joined.contains("hot-reloaded"), "output: {}", joined);
        let paths = log.lock().unwrap().clone();
        assert!(paths.iter().any(|p| p == "/alpha"), "alpha child fetched: {:?}", paths);
        assert!(
            !paths.iter().any(|p| p == "/beta"),
            "beta child must not be fetched when max-pages=2 and by expr favors alpha: {:?}",
            paths
        );
        assert!(session.engine.data().centroids.contains_key("alpha_child"));
        assert!(!session.engine.data().centroids.contains_key("beta_child"));
    });
}

#[test]
fn repl_multi_url_and_from_file_crawl_defaults_depth_zero() {
    with_empty_embedding_keys(|| {
        let tmp = tempfile::tempdir().unwrap();
        let cart_dir = tmp.path().join("multi-url-cart");
        let dim = ingest::LOCAL_DIM;
        let model = format!("local-hash-{}", dim);
        let items = vec![NewBead {
            doc_key: "base_doc".to_string(),
            title: "Base Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://base".to_string(),
            snippet: "base".to_string(),
            full_text: "base doc".to_string(),
            model: model.clone(),
            vector: ingest::hash_embed_dim("Base Doc", dim),
        }];
        Cartridge::create(&cart_dir, &items, &[]).unwrap();
        let mut session = Session::new(Engine::open(&cart_dir).unwrap());

        let seed_html = crawl_html_doc(
            "Seed Page",
            &[crawl_long_para("Seed prose.", 170)],
            &[("/child", "Child One")],
        );
        let second_html = crawl_html_doc(
            "Second Page",
            &[crawl_long_para("Second prose.", 170)],
            &[("/child2", "Child Two")],
        );
        let seed_two_html = crawl_html_doc(
            "Seed Two",
            &[crawl_long_para("Seed two prose.", 170)],
            &[("/child3", "Child Three")],
        );
        let second_two_html = crawl_html_doc(
            "Second Two",
            &[crawl_long_para("Second two prose.", 170)],
            &[],
        );
        let mut routes = HashMap::new();
        routes.insert("/seed".to_string(), seed_html);
        routes.insert("/b".to_string(), second_html);
        routes.insert("/seed2".to_string(), seed_two_html);
        routes.insert("/b2".to_string(), second_two_html);
        routes.insert(
            "/child".to_string(),
            crawl_html_doc("Child One", &[crawl_long_para("Child one prose.", 170)], &[]),
        );
        routes.insert(
            "/child2".to_string(),
            crawl_html_doc("Child Two", &[crawl_long_para("Child two prose.", 170)], &[]),
        );
        routes.insert(
            "/child3".to_string(),
            crawl_html_doc("Child Three", &[crawl_long_para("Child three prose.", 170)], &[]),
        );
        let (seed_url, stop, handle, log) = spawn_local_http_server(routes);
        let base = seed_url.trim_end_matches("/seed");
        let b_url = format!("{}/b", base);
        let seed_two_url = format!("{}/seed2", base);
        let b_two_url = format!("{}/b2", base);

        let urls_file = tmp.path().join("urls.txt");
        std::fs::write(
            &urls_file,
            format!("# seeds\n{}\n\n{}  # second\n", seed_url, b_url),
        )
        .unwrap();
        let out = session
            .handle_line(
                &format!(":crawl --from-file {} --no-jev -y", urls_file.display()),
                false,
            )
            .unwrap()
            .join("\n");
        assert!(out.contains("hot-reloaded"), "output: {}", out);
        {
            let paths = log.lock().unwrap().clone();
            assert!(paths.iter().any(|p| p == "/seed"), "missing /seed: {:?}", paths);
            assert!(paths.iter().any(|p| p == "/b"), "missing /b: {:?}", paths);
            assert!(
                !paths.iter().any(|p| p == "/child" || p == "/child2"),
                "depth default must be 0: {:?}",
                paths
            );
        }
        assert!(session.engine.data().centroids.contains_key("seed_page"));
        assert!(session.engine.data().centroids.contains_key("second_page"));
        assert!(!session.engine.data().centroids.contains_key("child_one"));
        assert!(!session.engine.data().centroids.contains_key("child_two"));

        log.lock().unwrap().clear();
        let out2 = session
            .handle_line(
                &format!(":crawl {} {} --no-jev -y", seed_two_url, b_two_url),
                false,
            )
            .unwrap()
            .join("\n");
        assert!(out2.contains("hot-reloaded"), "output: {}", out2);
        {
            let paths = log.lock().unwrap().clone();
            assert!(paths.iter().any(|p| p == "/seed2"), "missing /seed2: {:?}", paths);
            assert!(paths.iter().any(|p| p == "/b2"), "missing /b2: {:?}", paths);
            assert!(
                !paths.iter().any(|p| p == "/child3"),
                "inline multi URL default depth must be 0: {:?}",
                paths
            );
        }
        assert!(session.engine.data().centroids.contains_key("seed_two"));
        assert!(session.engine.data().centroids.contains_key("second_two"));
        assert!(!session.engine.data().centroids.contains_key("child_three"));

        stop.store(true, Ordering::SeqCst);
        let _ = handle.join();
    });
}

// ----------------------------------------------------------------------
// Patch 07: shuffle_links doc expansion, inspect grouping, wikipedia URLs,
// and readable steer trace labels
// ----------------------------------------------------------------------

#[test]
fn shuffle_links_finds_lead_bead_links_when_nonlead_chunk_is_witness() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("canon");
    let mut items: Vec<NewBead> = Vec::new();
    let e0 = unit(0);
    let e5 = unit(5);
    let linked = mixture(&[(0, 0.7), (6, 0.7)]);
    add_doc(
        &mut items,
        "hub_doc",
        "Hub Doc",
        Some(2000),
        vec![e5, e0.clone(), e0.clone()],
    );
    add_doc(
        &mut items,
        "target_doc",
        "Target Doc",
        Some(2001),
        vec![linked.clone()],
    );
    add_doc(
        &mut items,
        "target_doc_2",
        "Target Doc Two",
        Some(2001),
        vec![linked.clone()],
    );
    add_doc(
        &mut items,
        "origin_doc",
        "Origin Doc",
        Some(2002),
        vec![linked.clone()],
    );
    add_doc(
        &mut items,
        "origin_doc_2",
        "Origin Doc Two",
        Some(2002),
        vec![linked.clone()],
    );
    add_doc(
        &mut items,
        "backlink_doc",
        "Backlink Doc",
        Some(2003),
        vec![linked],
    );
    let target_lead = items
        .iter()
        .position(|b| b.doc_key == "target_doc")
        .unwrap();
    let target2_lead = items
        .iter()
        .position(|b| b.doc_key == "target_doc_2")
        .unwrap();
    let origin_lead = items
        .iter()
        .position(|b| b.doc_key == "origin_doc")
        .unwrap();
    let origin2_lead = items
        .iter()
        .position(|b| b.doc_key == "origin_doc_2")
        .unwrap();
    let backlink_lead = items
        .iter()
        .position(|b| b.doc_key == "backlink_doc")
        .unwrap();
    let links = vec![
        NewLink {
            from_id: 0,
            to_id: target_lead,
            kind: "wikilink".to_string(),
        },
        NewLink {
            from_id: 0,
            to_id: target2_lead,
            kind: "wikilink".to_string(),
        },
        NewLink {
            from_id: origin_lead,
            to_id: 0,
            kind: "wikilink".to_string(),
        },
        NewLink {
            from_id: origin2_lead,
            to_id: 0,
            kind: "wikilink".to_string(),
        },
        NewLink {
            from_id: backlink_lead,
            to_id: 0,
            kind: "wikilink".to_string(),
        },
        NewLink {
            from_id: 0,
            to_id: 0,
            kind: "wikilink".to_string(),
        },
    ];
    Cartridge::create(&dir, &items, &links).unwrap();

    let mut engine = Engine::open(&dir).unwrap();
    // A two-document crystal is needed so Glas materialization does not treat
    // the query as a single-source silence; hub_doc's witness must be a
    // non-lead chunk while its wikilinks live on bead 0.
    let q = eval_crystal(&mut engine, "hub_doc + origin_doc");
    let hub_w = q
        .witnesses
        .iter()
        .find(|w| w.doc_key == "hub_doc")
        .expect("hub witness present in query crystal");
    assert_ne!(
        hub_w.bead_id, 0,
        "precondition: non-lead chunk must be hub's witness"
    );

    let out = eval_crystal(&mut engine, "(hub_doc + origin_doc) >> links");
    assert!(
        out.witnesses.iter().any(|w| w.doc_key == "target_doc"),
        "outgoing links must be found via doc expansion; got {:?}",
        out.witnesses
            .iter()
            .map(|w| w.doc_key.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        out.witnesses.iter().all(|w| w.doc_key != "hub_doc" && w.doc_key != "origin_doc"),
        ">> links must exclude source doc_keys; got {:?}",
        out.witnesses
            .iter()
            .map(|w| w.doc_key.clone())
            .collect::<Vec<_>>()
    );
    let back = eval_crystal(&mut engine, "(hub_doc + origin_doc) >> ~links");
    assert!(
        back.witnesses.iter().any(|w| w.doc_key == "backlink_doc"),
        "incoming links must be found via doc expansion; got {:?}",
        back.witnesses
            .iter()
            .map(|w| w.doc_key.clone())
            .collect::<Vec<_>>()
    );
    assert!(
        back.witnesses.iter().all(|w| w.doc_key != "hub_doc" && w.doc_key != "origin_doc"),
        ">> ~links must exclude source doc_keys; got {:?}",
        back.witnesses
            .iter()
            .map(|w| w.doc_key.clone())
            .collect::<Vec<_>>()
    );
}

#[test]
fn inspect_groups_multiple_chunks_into_one_document_line() {
    let rows = vec![
        serde_json::json!({"doc_key":"gwern","title":"Gwern Essay","section":"Lead","full_text":"a"}),
        serde_json::json!({"doc_key":"gwern","title":"Gwern Essay","section":"S2","full_text":"b"}),
        serde_json::json!({"doc_key":"other","title":"Other Doc","section":"Lead","full_text":"c"}),
        serde_json::json!({"doc_key":"gwern","title":"Gwern Essay","section":"S3","full_text":"d"}),
    ];
    let lines = glas::repl::format_kept_inspect_lines(&rows);
    assert_eq!(lines.len(), 2, "one line per doc_key: {:?}", lines);
    assert_eq!(lines[0], "  keep  Gwern Essay");
    assert_eq!(lines[1], "  keep  Other Doc");

    let tmp = tempfile::tempdir().unwrap();
    let staged = tmp.path().join("staged.jsonl");
    std::fs::write(
        &staged,
        rows.iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n",
    )
    .unwrap();
    let parsed = crawl::parse_rejected_rows(&staged).unwrap();
    assert_eq!(
        crawl::group_kept_rows(&parsed),
        vec![
            ("gwern".to_string(), "Gwern Essay".to_string(), 3),
            ("other".to_string(), "Other Doc".to_string(), 1),
        ]
    );
}

#[test]
fn wikipedia_article_detection_and_existing_skip_before_fetch() {
    assert_eq!(
        crawl::wikipedia_article_url("https://en.wikipedia.org/wiki/Project_Xanadu"),
        Some(("en".to_string(), "Project Xanadu".to_string()))
    );
    assert_eq!(
        crawl::wikipedia_article_url("https://en.wikipedia.org/wiki/Solaris_(novel)"),
        Some(("en".to_string(), "Solaris (novel)".to_string()))
    );
    for u in [
        "https://en.wikipedia.org/wiki/Special:Search",
        "https://en.wikipedia.org/wiki/File:Example.png",
        "https://en.wikipedia.org/wiki/Help:Contents",
        "https://en.wikipedia.org/wiki/Category:Philosophers",
        "https://en.wikipedia.org/wiki/Talk:Project_Xanadu",
        "https://en.wikipedia.org/wiki/Wikipedia:About",
        "https://example.com/wiki/Project_Xanadu",
    ] {
        assert_eq!(crawl::wikipedia_article_url(u), None, "{}", u);
    }

    let tmp = tempfile::tempdir().unwrap();
    let cart_dir = tmp.path().join("cart");
    let mut items = Vec::new();
    add_doc(
        &mut items,
        "project_xanadu",
        "Project Xanadu",
        Some(1960),
        vec![vec![1.0; ingest::LOCAL_DIM]],
    );
    Cartridge::create(&cart_dir, &items, &[]).unwrap();

    struct PanicFetcher;
    impl crawl::PageFetcher for PanicFetcher {
        fn fetch(&self, _url: &str) -> glas::Result<crawl::FetchedPage> {
            panic!("existing wikipedia article must be skipped before fetching");
        }
    }

    let out = tmp.path().join("out.jsonl");
    let mut opts = crawl_opts(out);
    opts.cartridge = Some(cart_dir);
    opts.skip_existing = true;
    opts.max_pages = 3;
    opts.depth = 0;
    let summary = crawl::crawl_url_with_fetcher(
        "https://en.wikipedia.org/wiki/Project_Xanadu",
        &opts,
        &PanicFetcher,
        None,
    )
    .unwrap();
    assert_eq!(summary.pages_fetched, 0);
    assert_eq!(summary.kept_docs, 0);
    let rejected = crawl::parse_rejected_rows(&opts.rejected_path()).unwrap();
    assert!(
        rejected.iter().any(|r| r["reason"] == "existing_doc_key"),
        "{:?}",
        rejected
    );
}

#[test]
fn existing_hub_still_traverses_child_links_when_depth_is_positive() {
    let tmp = tempfile::tempdir().unwrap();
    let cart_dir = tmp.path().join("cart");
    let mut items = Vec::new();
    add_doc(
        &mut items,
        "existing_hub",
        "Existing Hub",
        Some(2001),
        vec![vec![1.0; ingest::LOCAL_DIM]],
    );
    Cartridge::create(&cart_dir, &items, &[]).unwrap();

    let seed = "https://example.com/hub";
    let child = "https://example.com/child";
    let hub_html = crawl_html_doc(
        "Existing Hub",
        &[crawl_long_para("Existing hub navigation text.", 170)],
        &[(child, "Child Essay")],
    );
    let child_html = crawl_html_doc(
        "Child Essay",
        &[crawl_long_para("New child essay body.", 170)],
        &[],
    );
    let fetcher = CrawlFakeFetcher::new(vec![
        (seed, 200, "text/html", seed, hub_html),
        (child, 200, "text/html", child, child_html),
    ]);

    let out = tmp.path().join("out.jsonl");
    let mut opts = crawl_opts(out);
    opts.cartridge = Some(cart_dir);
    opts.skip_existing = true;
    opts.depth = 1;
    opts.max_pages = 5;
    let summary = crawl::crawl_url_with_fetcher(seed, &opts, &fetcher, None).unwrap();
    assert_eq!(summary.pages_fetched, 2);
    assert_eq!(summary.kept_docs, 1);
    let kept = crawl::parse_rejected_rows(&opts.out).unwrap();
    assert!(
        kept.iter().any(|r| r["doc_key"] == "child_essay"),
        "child essay should be kept: {:?}",
        opts.out
    );
    let rejected = crawl::parse_rejected_rows(&opts.rejected_path()).unwrap();
    assert!(
        rejected.iter().any(|r| r["reason"] == "existing_doc_key"),
        "{:?}",
        rejected
    );
}

#[test]
fn crawl_traverses_extra_anchors_from_plain_text_wikipedia_fetcher() {
    struct ExtraAnchorFetcher {
        child: String,
        child_html: String,
    }
    impl crawl::PageFetcher for ExtraAnchorFetcher {
        fn fetch(&self, url: &str) -> glas::Result<crawl::FetchedPage> {
            if url.ends_with("/wiki/Seed") {
                Ok(crawl::FetchedPage {
                    status: 200,
                    content_type: "text/plain; charset=utf-8".to_string(),
                    final_url: url.to_string(),
                    body: format!(
                        "Seed Title\n\n{}",
                        crawl_long_para("Wikipedia seed article body.", 170)
                    ),
                    body_bytes: None,
                    extra_anchors: vec![crawl::AnchorCandidate {
                        target_url: self.child.clone(),
                        anchor_text: "Child".to_string(),
                        surrounding_context: String::new(),
                    }],
                    page_title: None,
                })
            } else {
                Ok(crawl::FetchedPage {
                    status: 200,
                    content_type: "text/html".to_string(),
                    final_url: url.to_string(),
                    body: self.child_html.clone(),
                    body_bytes: None,
                    extra_anchors: Vec::new(),
                    page_title: None,
                })
            }
        }
    }

    let tmp = tempfile::tempdir().unwrap();
    let seed = "https://en.wikipedia.org/wiki/Seed";
    let child = "https://en.wikipedia.org/wiki/Child";
    let fetcher = ExtraAnchorFetcher {
        child: child.to_string(),
        child_html: crawl_html_doc(
            "Child",
            &[crawl_long_para("Child article body.", 170)],
            &[],
        ),
    };
    let out = tmp.path().join("out.jsonl");
    let mut opts = crawl_opts(out);
    opts.depth = 1;
    opts.max_pages = 5;
    opts.skip_existing = false;
    let summary = crawl::crawl_url_with_fetcher(seed, &opts, &fetcher, None).unwrap();
    assert_eq!(summary.pages_fetched, 2);
    assert_eq!(summary.kept_docs, 2);
    let kept = crawl::parse_rejected_rows(&opts.out).unwrap();
    assert!(kept.iter().any(|r| r["doc_key"] == "seed_title"), "{:?}", kept);
    assert!(kept.iter().any(|r| r["doc_key"] == "child"), "{:?}", kept);
}

#[test]
fn tab_completion_only_offers_explicit_symbols() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let plan9_bell_labs = alpha_1").unwrap();
    engine.execute("let plan9_extra(x) = x").unwrap();
    let names = engine.completion_names();
    assert!(names.contains(&"plan9_bell_labs".to_string()));
    assert!(names.contains(&"plan9_extra".to_string()));
    assert!(
        !names.iter().any(|n| n == "alpha_1"),
        "corpus titles must not be offered: {:?}",
        names
    );

    let line = "plan9";
    let (start, matches) = glas::repl::complete_symbol_prefix(line, line.len(), &names);
    assert_eq!(start, 0);
    assert_eq!(
        matches,
        vec!["plan9_bell_labs".to_string(), "plan9_extra".to_string()]
    );

    // Middle of an expression: replace only the partial identifier.
    let line = "let z = plan9_bell_labs + plan9";
    let (start, matches) = glas::repl::complete_symbol_prefix(line, line.len(), &names);
    assert_eq!(&line[start..], "plan9");
    assert_eq!(matches.len(), 2);

    // Witness references are code and may be followed by a completed symbol.
    let line = "#1 plan9";
    let (_, matches) = glas::repl::complete_symbol_prefix(line, line.len(), &names);
    assert_eq!(matches.len(), 2);

    // No completion inside strings, doc refs, comments, or meta-commands.
    for line in [
        "\"plan9",
        "@\"plan9",
        "# plan9",
        "me + plan9 // plan9",
        ":lens plan9 = \"x\"",
        "~plan9",
        "@plan9",
    ] {
        let (_, matches) = glas::repl::complete_symbol_prefix(line, line.len(), &names);
        assert!(
            matches.is_empty(),
            "expected no completion for {:?}, got {:?}",
            line,
            matches
        );
    }

    // Symbols defined after the initial snapshot appear once refreshed.
    engine.execute("let plan9_late = alpha_1").unwrap();
    let refreshed = engine.completion_names();
    let (_, matches) = glas::repl::complete_symbol_prefix("plan9_", 6, &refreshed);
    assert!(matches.contains(&"plan9_late".to_string()));
    assert!(matches.contains(&"plan9_bell_labs".to_string()));
}

#[test]
fn contextual_meta_completion_and_command_names() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let plan9_bell_labs = alpha_1").unwrap();
    engine.execute("let plan9_extra(x) = x").unwrap();
    engine.execute("let my_symbol = alpha_1").unwrap();
    let names = engine.completion_names();

    // Command names at the start of a line.
    let (start, matches) = glas::repl::complete_input(":de", 3, &names);
    assert_eq!(start, 0);
    assert!(matches.contains(&":delete".to_string()), "{:?}", matches);
    assert!(matches.contains(&":del".to_string()), "{:?}", matches);
    let (_, matches) = glas::repl::complete_input(":", 1, &names);
    assert!(matches.contains(&":crawl".to_string()), "{:?}", matches);
    assert!(matches.contains(&":solve".to_string()), "{:?}", matches);
    // A command prefix becomes argument completion after whitespace.
    let (start, matches) = glas::repl::complete_input(":delete plan9", 13, &names);
    assert_eq!(start, 8);
    assert_eq!(
        matches,
        vec!["plan9_bell_labs".to_string(), "plan9_extra".to_string()]
    );

    // Symbol/lens argument contexts across meta commands.
    for line in [
        ":delete plan9",
        ":del plan9",
        ":forget plan9",
        ":rm plan9",
        ":unfold plan9",
        ":map plan9",
        ":links plan9",
        ":crawl plan9",
        ":lens indep @ plan9",
        ":solve crawl x { plan9",
        ":crawl https://example.com/x by plan9",
        ":crawl example.com/x --max-pages 5 by my_",
    ] {
        let (start, matches) = glas::repl::complete_input(line, line.len(), &names);
        assert!(
            !matches.is_empty(),
            "expected completions for {:?}, got start={} matches={:?}",
            line,
            start,
            matches
        );
        assert!(
            matches.iter().all(|m| names.contains(m)),
            "unknown completion for {:?}: {:?}",
            line,
            matches
        );
    }

    // Contexts that must stay quiet.
    for line in [
        ":delete \"plan9",
        ":unfold \"plan9",
        ":lens plan9 = \"x\"",
        ":lens indep = \"rubric\"",
        ":lens indep @ plan9 = \"rubric\"",
        ":crawl https://example.com/plan9",
        ":crawl plan9 --max-pages 5",
        ":solve full plan9",
        ":solve crawl --max",
        ":goto 2",
        ":open 1",
        ":color off",
        ":save plan9.glas",
    ] {
        let (_, matches) = glas::repl::complete_input(line, line.len(), &names);
        assert!(
            matches.is_empty(),
            "expected no completion for {:?}, got {:?}",
            line,
            matches
        );
    }

    // Empty argument after a symbol-taking command lists explicit names.
    let (start, matches) = glas::repl::complete_input(":delete ", 8, &names);
    assert_eq!(start, 8);
    assert_eq!(matches.len(), names.len());

    // :delete immediately drops the name from completion suggestions.
    engine.execute("let doomed = alpha_1").unwrap();
    assert!(engine
        .completion_names()
        .contains(&"doomed".to_string()));
    let mut session = Session::new(engine);
    session.handle_line(":delete doomed", false).unwrap();
    let refreshed = session.engine.completion_names();
    assert!(!refreshed.contains(&"doomed".to_string()), "{:?}", refreshed);
    let (_, matches) = glas::repl::complete_input(":delete doo", 11, &refreshed);
    assert!(matches.is_empty(), "{:?}", matches);
}

#[test]
fn leading_witness_ref_is_not_treated_as_comment() {
    let (_tmp, dir) = build_general();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    let first = session
        .handle_line("@\"Alpha One\" + @\"Beta One\"", false)
        .unwrap();
    assert!(!first.is_empty(), "first move must produce output");

    let witness = session.handle_line("#2", false).unwrap();
    assert!(
        !witness.is_empty(),
        "#2 at line start must evaluate as a witness reference, got {:?}",
        witness
    );
    assert!(session.handle_line("# comment", false).unwrap().is_empty());
    assert!(session.handle_line("#comment", false).unwrap().is_empty());

    let script = glas::repl::collect_script_statements("#2\n# comment\n#3\n# note\n#4");
    let statements: Vec<&str> = script.iter().map(|(_, s)| s.as_str()).collect();
    assert_eq!(statements, vec!["#2", "#3", "#4"]);
}

#[test]
fn repl_clear_command_emits_terminal_clear_sequence() {
    let (_tmp, dir) = build_general();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    let out = session.handle_line(":clear", false).unwrap();
    assert_eq!(out, vec![glas::repl::CLEAR_SCREEN.to_string()]);
    let cls = session.handle_line(":cls", false).unwrap();
    assert_eq!(cls, vec![glas::repl::CLEAR_SCREEN.to_string()]);
    let help = session.handle_line(":help", false).unwrap().join("\n");
    assert!(help.contains(":clear"));
}

// ----------------------------------------------------------------------
// Move history refs (%N, %N#K)
// ----------------------------------------------------------------------

#[test]
fn move_history_refs_follow_active_branch_and_tree_numbers() {
    let (_tmp, dir) = build_general();
    let mut session = Session::new(Engine::open(&dir).unwrap());

    let m1 = session.handle_line("@\"Alpha One\"", false).unwrap().join("\n");
    assert!(m1.contains("Alpha One"));

    let m2 = session.handle_line("@\"Alpha Two\"", false).unwrap().join("\n");
    assert!(m2.contains("Alpha Two"));

    // `%N` puts a top-level snapshot in the active move history.
    let snap = session.handle_line("let snap = %2", false).unwrap().join("\n");
    assert!(snap.contains("let snap"));
    let snap_card = session.handle_line("snap", false).unwrap().join("\n");
    assert!(snap_card.contains("Alpha Two"));

    // `%N#K` selects witness K from move N.
    let witness_card = session.handle_line("%2#1", false).unwrap().join("\n");
    assert!(witness_card.contains("Alpha Two"), "got: {}", witness_card);

    // Branch from move 1, then replace move 2 with a new variation.
    session.handle_line(":goto 1", false).unwrap();
    session.handle_line("@\"Beta One\"", false).unwrap();
    let branch_card = session.handle_line("%2", false).unwrap().join("\n");
    assert!(branch_card.contains("Beta One"), "active branch must drive %2: {}", branch_card);

    // Tree should expose move numbers so %N references are visible.
    let tree = session.handle_line(":tree", false).unwrap().join("\n");
    assert!(tree.contains("01>"), "tree missing move number: {}", tree);
    assert!(tree.contains("02>"), "tree missing variation move number: {}", tree);

    // Going back twice returns to move 1; move 2 leaves the active history.
    session.handle_line(":back", false).unwrap();
    session.handle_line(":back", false).unwrap();
    let err = session.handle_line("%2", false).unwrap_err().to_string();
    assert!(err.contains("move %2 is not on the active branch"), "got: {}", err);
    let err_w = session.handle_line("%2#1", false).unwrap_err().to_string();
    assert!(err_w.contains("move %2 is not on the active branch"), "got: {}", err_w);

    // Lexer validation.
    assert!(glas::parser::lex("%").is_err());
    assert!(glas::parser::lex("%0").is_err());
    assert!(glas::parser::lex("%2#").is_err());
    assert!(glas::parser::lex("%2#0").is_err());
    assert_eq!(
        glas::parser::lex("%2#3").unwrap(),
        vec![glas::parser::Token::MoveWitnessRef(2, 3), glas::parser::Token::Eof]
    );
}

#[test]
fn move_refs_rejected_inside_function_bodies() {
    let (_tmp, dir) = build_general();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    session.handle_line("@\"Alpha One\"", false).unwrap();
    let err = session
        .handle_line("let f(x) = x - %1", false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("cannot reference move history"), "got: {}", err);
}

#[test]
fn bare_and_quoted_titles_never_match_passage_body() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("canon_body_only");
    let mut body_only: Vec<NewBead> = Vec::new();
    add_doc(
        &mut body_only,
        "vegetarianism",
        "What Is Vegetarianism?",
        Some(1886),
        vec![unit(0)],
    );
    // The old fuzzy resolver fell through to snippet/full_text and silently
    // bound the missing bare/quoted title "Socrates" to this document.
    body_only[0].snippet = "Socrates is discussed in this vegetarianism overview.".to_string();
    body_only[0].full_text =
        "What Is Vegetarianism? passage mentioning Socrates, Plato, and tofu.".to_string();
    Cartridge::create(&dir, &body_only, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();

    assert!(engine.data().resolve_title("Socrates").is_none());
    assert!(engine.data().resolve_doc_title("Socrates").is_none());
    let bare_err = engine.execute("Socrates").unwrap_err().to_string();
    assert!(
        bare_err.contains("unknown symbol or title 'Socrates'"),
        "bare missing title must error honestly; got: {}",
        bare_err
    );
    let doc_err = engine.execute("@\"Socrates\"").unwrap_err().to_string();
    assert!(
        doc_err.contains("no bead/document matches title 'Socrates'"),
        "quoted missing doc must error honestly; got: {}",
        doc_err
    );
    // Exact and title-prefix quoted references still resolve cleanly.
    assert_eq!(
        engine.data().resolve_doc_title("What Is Vegetarianism?").as_deref(),
        Some("vegetarianism")
    );
    assert_eq!(
        engine.data().resolve_doc_title("What Is Veget").as_deref(),
        Some("vegetarianism")
    );
}

#[test]
fn rotor_shifted_cosine_prevents_orthogonal_saturation() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("rotor_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_doc(&mut items, "rot_a", "Rot A", Some(2000), vec![unit(0)]);
    add_doc(&mut items, "rot_b", "Rot B", Some(2001), vec![unit(1)]);
    add_doc(&mut items, "rot_c", "Rot C", Some(2002), vec![unit(2)]);
    let mut distractor = vec![0.0f32; dim()];
    distractor[1] = 0.15;
    distractor[2] = 0.15;
    distractor[3] = 0.95;
    let distractor = normalize(&distractor);
    add_doc(
        &mut items,
        "rot_noise_1",
        "Rot Noise 1",
        Some(2003),
        vec![distractor.clone()],
    );
    add_doc(
        &mut items,
        "rot_noise_2",
        "Rot Noise 2",
        Some(2004),
        vec![distractor],
    );
    for k in 0..16 {
        let v = mixture(&[(4 + (k % 4), 1.0)]);
        add_doc(
            &mut items,
            &format!("rot_bg_{k}"),
            &format!("Rot BG {k}"),
            Some(1800),
            vec![v],
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    let res = eval_crystal(&mut engine, "rot_c >> (rot_a : rot_b)");
    assert!(
        res.max_score < 0.95,
        "orthogonal distractor saturating 3CosMul: max_score={}",
        res.max_score
    );
    assert!(
        res.witnesses.iter().all(|w| w.score < 0.95),
        "saturated witness: {:?}",
        res.witnesses.iter().map(|w| (w.doc_key.clone(), w.score)).collect::<Vec<_>>()
    );
}

#[test]
fn time_filter_reanchors_core_for_distinct_eras() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("time_canon");
    let mut items: Vec<NewBead> = Vec::new();
    let old_vec = {
        let mut v = vec![0.0f32; dim()];
        v[0] = 1.0;
        v[1] = 0.8;
        normalize(&v)
    };
    let new_vec = {
        let mut v = vec![0.0f32; dim()];
        v[0] = 1.0;
        v[2] = 0.8;
        normalize(&v)
    };
    add_doc(&mut items, "old_one", "Old One", Some(1960), vec![old_vec.clone()]);
    add_doc(&mut items, "old_two", "Old Two", Some(1961), vec![old_vec]);
    add_doc(&mut items, "new_one", "New One", Some(2010), vec![new_vec.clone()]);
    add_doc(&mut items, "new_two", "New Two", Some(2011), vec![new_vec]);
    for k in 0..16 {
        let v = mixture(&[(3 + (k % 5), 1.0)]);
        add_doc(
            &mut items,
            &format!("time_bg_{k}"),
            &format!("Time BG {k}"),
            Some(1800),
            vec![v],
        );
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    let expr = r#"((@"Old One" + @"Old Two" + @"New One" + @"New Two") @ 1960..1978) - ((@"Old One" + @"Old Two" + @"New One" + @"New Two") @ 2005..2025)"#;
    let res = eval_crystal(&mut engine, expr);
    assert!(
        !res.is_empty() && res.max_score > 0.0,
        "time-slice subtraction collapsed: outcome={:?} max={}",
        res.outcome,
        res.max_score
    );
    assert!(
        res.witnesses.iter().any(|w| w.doc_key.starts_with("old_")),
        "old-era witness missing: {:?}",
        res.witnesses.iter().map(|w| w.doc_key.clone()).collect::<Vec<_>>()
    );
}

#[test]
fn repl_add_accepts_rubric_and_min_score() {
    let parsed = glas::repl::parse_add_command(
        r#"https://example.com/essay --rubric "Only substantive essays" --min-score 0.42 --depth 2"#,
    )
    .unwrap();
    assert_eq!(parsed.rubric.as_deref(), Some("Only substantive essays"));
    assert_eq!(parsed.min_score, Some(0.42));
    assert_eq!(parsed.depth, Some(2));

    let local = glas::repl::parse_add_command(
        r#"essays.txt --rubric "Personal notes" --min-score 0.2 -y"#,
    )
    .unwrap();
    assert_eq!(local.rubric.as_deref(), Some("Personal notes"));
    assert_eq!(local.min_score, Some(0.2));
    assert!(local.yes);

    let multi = glas::repl::parse_add_command(
        "https://example.com/a https://example.com/b --depth 0",
    )
    .unwrap();
    assert_eq!(multi.target, "https://example.com/a");
    assert_eq!(multi.extra_targets, vec!["https://example.com/b"]);
    assert_eq!(multi.depth, Some(0));

    let from_file = glas::repl::parse_add_command(
        "--from-file urls.txt --depth 1 --no-jev",
    )
    .unwrap();
    assert_eq!(from_file.target, "");
    assert!(from_file.extra_targets.is_empty());
    assert_eq!(from_file.from_file.as_deref(), Some("urls.txt"));
    assert_eq!(from_file.depth, Some(1));
    assert!(from_file.no_jev);

    assert!(glas::repl::parse_add_command("https://example.com -q").is_err());
    assert!(glas::repl::parse_add_command("https://example.com -v").is_err());

    assert!(glas::repl::parse_add_command("https://example.com --min-score 1.5").is_err());
    assert!(glas::repl::parse_add_command("https://example.com --min-score nope").is_err());
    assert!(glas::repl::parse_add_command(r#"https://example.com --rubric """#).is_err());
    assert!(glas::repl::parse_add_command(r#"https://example.com --rubric "" "#).is_err());
}

#[test]
fn pick_selection_parses_ranges_and_filters_kept_rows() {
    use serde_json::json;
    let kept = vec![
        json!({"doc_key":"alpha","title":"Alpha","snippet":"a1"}),
        json!({"doc_key":"alpha","title":"Alpha","snippet":"a2"}),
        json!({"doc_key":"beta","title":"Beta","snippet":"b1"}),
    ];
    let rejected = vec![json!({
        "doc_key":"reject",
        "title":"Reject",
        "reason":"jev_below_threshold",
        "source_url":"https://example.com/reject"
    })];
    let items = glas::repl::build_inspect_items(&kept, &rejected);
    assert_eq!(items.len(), 3);
    assert_eq!(items[0].id, "K1");
    assert_eq!(items[1].id, "K2");
    assert_eq!(items[2].id, "R1");

    let one = glas::repl::parse_pick_selection("K2", &items).unwrap();
    assert_eq!(one.iter().cloned().collect::<Vec<_>>(), vec!["K2"]);
    let rows = glas::repl::selected_keep_rows(&kept, &items, &one);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["doc_key"], "beta");

    let range = glas::repl::parse_pick_selection("K1-K2", &items).unwrap();
    assert_eq!(range.len(), 2);
    let rows = glas::repl::selected_keep_rows(&kept, &items, &range);
    assert_eq!(rows.len(), 3);

    let all = glas::repl::parse_pick_selection("all", &items).unwrap();
    assert_eq!(all.len(), 2);
    let none = glas::repl::parse_pick_selection("none", &items).unwrap();
    assert!(none.is_empty());

    let excluded = glas::repl::parse_exclude_selection("K1", &items).unwrap();
    assert_eq!(excluded.iter().cloned().collect::<Vec<_>>(), vec!["K1"]);
    let remaining = glas::repl::subtract_selection(&all, &excluded);
    assert_eq!(
        remaining.iter().cloned().collect::<Vec<_>>(),
        vec!["K2"]
    );
    let exclude_range = glas::repl::parse_exclude_selection("K1-K2", &items).unwrap();
    assert!(exclude_range.len() == 2);
    assert!(glas::repl::subtract_selection(&all, &exclude_range).is_empty());
    let exclude_err = glas::repl::parse_exclude_selection("R1", &items)
        .unwrap_err()
        .to_string();
    assert!(
        exclude_err.contains("rejected items cannot be ingested"),
        "{}",
        exclude_err
    );
    let bad_exclude = glas::repl::parse_exclude_selection("K2-K1", &items)
        .unwrap_err()
        .to_string();
    assert!(
        bad_exclude.contains("invalid exclude range"),
        "{}",
        bad_exclude
    );

    let err = glas::repl::parse_pick_selection("R1", &items)
        .unwrap_err()
        .to_string();
    assert!(err.contains("rejected items cannot be ingested"), "{}", err);
    assert!(glas::repl::parse_pick_selection("K9", &items).is_err());
    assert!(glas::repl::parse_pick_selection("K2-K1", &items).is_err());

    assert_eq!(
        glas::repl::parse_show_selection("K1..K2", &items).unwrap(),
        vec!["K1", "K2"]
    );
    assert_eq!(
        glas::repl::parse_show_selection("K2, R1", &items).unwrap(),
        vec!["K2", "R1"]
    );
    assert_eq!(
        glas::repl::parse_show_selection("kept", &items).unwrap(),
        vec!["K1", "K2"]
    );
    assert_eq!(
        glas::repl::parse_show_selection("rejected", &items).unwrap(),
        vec!["R1"]
    );
    assert_eq!(
        glas::repl::parse_show_selection("all", &items).unwrap(),
        vec!["K1", "K2", "R1"]
    );
    assert!(glas::repl::parse_show_selection("K1..K9", &items).is_err());
}

#[test]
fn inspect_items_are_numbered_and_show_openable_urls() {
    use serde_json::json;
    let kept = vec![
        json!({
            "doc_key": "alpha",
            "title": "Alpha Essay",
            "source_url": "https://example.com/alpha",
            "snippet": "Alpha lead",
            "full_text": "Alpha lead text"
        }),
        json!({
            "doc_key": "alpha",
            "title": "Alpha Essay",
            "source_url": "https://example.com/alpha",
            "snippet": "Alpha second chunk",
            "full_text": "Alpha second chunk"
        }),
        json!({
            "doc_key": "beta",
            "title": "Beta Essay",
            "source_url": "https://example.com/beta",
            "snippet": "Beta lead",
            "full_text": "Beta lead text"
        }),
    ];
    let rejected = vec![json!({
        "doc_key": "gamma",
        "title": "Gamma Junk",
        "reason": "jev_below_threshold",
        "jev_score": 0.123,
        "source_url": "https://example.com/gamma",
        "full_text": "Gamma text"
    })];
    let items = glas::repl::build_inspect_items(&kept, &rejected);
    assert_eq!(items.len(), 3);
    assert_eq!(items[0].id, "K1");
    assert_eq!(items[0].doc_key, "alpha");
    assert_eq!(items[0].chunks, 2);
    assert_eq!(items[1].id, "K2");
    assert_eq!(items[1].doc_key, "beta");
    assert_eq!(items[2].id, "R1");
    assert!(!items[2].kept);
    assert_eq!(items[2].reason.as_deref(), Some("jev_below_threshold"));

    let lines = glas::repl::format_inspect_lines(&items).join("\n");
    assert!(lines.contains("K1  keep  Alpha Essay"), "{}", lines);
    assert!(!lines.contains("https://example.com/alpha"), "{}", lines);
    assert!(!lines.contains("chunk(s)"), "{}", lines);
    assert!(lines.contains("K2  keep  Beta Essay"), "{}", lines);
    assert!(lines.contains("R1  reject  Gamma Junk"), "{}", lines);
    assert!(lines.contains("jev=0.123"), "{}", lines);
    assert!(!lines.contains("https://example.com/gamma"), "{}", lines);

    let kept_view = glas::repl::format_inspect_view(&items, "kept").join("\n");
    assert!(
        kept_view.contains("2 kept doc(s) · 1 rejected hidden"),
        "{}",
        kept_view
    );
    assert!(kept_view.contains("K1  keep  Alpha Essay"), "{}", kept_view);
    assert!(!kept_view.contains("R1"), "{}", kept_view);

    let rejected_view = glas::repl::format_inspect_view(&items, "rejected").join("\n");
    assert!(rejected_view.contains("inspect rejected: 1 item(s)"), "{}", rejected_view);
    assert!(rejected_view.contains("R1  reject  Gamma Junk"), "{}", rejected_view);
    assert!(!rejected_view.contains("K1"), "{}", rejected_view);

    let all_view = glas::repl::format_inspect_view(&items, "all").join("\n");
    assert!(all_view.contains("inspect all: 2 kept doc(s) · 1 rejected item(s)"), "{}", all_view);
    assert!(all_view.contains("K1  keep  Alpha Essay"), "{}", all_view);
    assert!(all_view.contains("R1  reject  Gamma Junk"), "{}", all_view);

    let detail = glas::repl::inspect_item_detail_lines(&items[2]).join("\n");
    assert!(detail.contains("[R1] reject  Gamma Junk"), "{}", detail);
    assert!(detail.contains("source_url: https://example.com/gamma"), "{}", detail);
    assert!(detail.contains("reason: jev_below_threshold"), "{}", detail);
    assert!(detail.contains("jev_score: 0.123"), "{}", detail);
    assert!(detail.contains("excerpt: Gamma text"), "{}", detail);
}

#[test]
fn crawl_title_decodes_percent_encoded_url_segments() {
    let html = "<html><body><p>Amdahl's law is a formula used to find the maximum improvement possible.</p></body></html>";
    let article = crawl::extract_html_article(
        html,
        "https://en.wikipedia.org/wiki/Amdahl%27s_law",
    );
    assert_eq!(article.title, "Amdahl's law");
    assert_eq!(ingest::slug(&article.title), "amdahl_s_law");
}

#[test]
fn prepared_crystal_scorer_matches_score_crystal_mode() {
    let (_tmp, dir) = build_general();
    let cart = Cartridge::open(&dir).unwrap();
    let data = &cart.data;
    let doc_vecs = |doc_key: &str, weight: f32| -> Vec<WeightedVec> {
        data.centroids[doc_key]
            .bead_ids
            .iter()
            .map(|&id| WeightedVec {
                vec: data.raw_vector(id).into_owned(),
                weight,
                doc_key: Some(doc_key.to_string()),
            })
            .collect()
    };
    let mut pos = doc_vecs("alpha_1", 2.0);
    pos.extend(doc_vecs("beta_1", 1.0));
    pos.extend(doc_vecs("alpha_2", 0.5));
    let neg = doc_vecs("gamma_1", 1.5);
    let core = CrystalCore {
        pos,
        neg,
        guard: Vec::new(),
        excluded_docs: Default::default(),
        year: None,
        outer_scale: 1.0,
        sum_operands: Vec::new(),
    };
    let crystal = Crystal {
        core,
        witnesses: Vec::new(),
        outcome: Outcome::Empty { max_score: 0.0 },
        max_score: 0.0,
        override_scores: None,
        peek: Vec::new(),
        is_probe: false,
        from_lens: false,
    };
    for mode in [LawMode::Glas] {
        let scorer = algebra::PreparedCrystalScorer::new(&crystal, data, mode);
        for i in 0..data.len() {
            let expected = algebra::score_crystal_mode(&crystal, data, i, mode);
            let actual = scorer.score(data, i);
            assert!(
                (actual - expected).abs() <= 1e-6,
                "mode {:?} bead {}: actual {} expected {}",
                mode,
                i,
                actual,
                expected
            );
        }
    }

    let mut lens = crystal.clone();
    lens.from_lens = true;
    lens.core.outer_scale = 1.5;
    let mut scores = vec![f32::NAN; data.len()];
    scores[0] = 0.0;
    scores[1] = 0.9;
    scores[2] = 0.25;
    lens.override_scores = Some(scores);
    for mode in [LawMode::Glas] {
        let scorer = algebra::PreparedCrystalScorer::new(&lens, data, mode);
        for i in 0..data.len() {
            let expected = algebra::score_crystal_mode(&lens, data, i, mode);
            let actual = scorer.score(data, i);
            assert_eq!(actual, expected, "lens mode {:?} bead {}", mode, i);
        }
    }
}

fn build_map_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("map_canon");
    let mut items: Vec<NewBead> = Vec::new();
    let vec8 = |xs: [f32; 8]| normalize(&xs.to_vec());
    add_doc(
        &mut items,
        "topic_a1",
        "Topic A1",
        Some(1901),
        vec![vec8([1.0, 1.0, 0.4, 0.4, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "topic_a2",
        "Topic A2",
        Some(1902),
        vec![vec8([1.0, 0.9, 0.45, 0.35, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "topic_a3",
        "Topic A3",
        Some(1903),
        vec![vec8([0.9, 1.0, 0.35, 0.45, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "topic_b1",
        "Topic B1",
        Some(1911),
        vec![vec8([0.4, 0.4, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "topic_b2",
        "Topic B2",
        Some(1912),
        vec![vec8([0.45, 0.35, 1.0, 0.9, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "topic_b3",
        "Topic B3",
        Some(1913),
        vec![vec8([0.35, 0.45, 0.9, 1.0, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "ortho_c",
        "Ortho C",
        Some(1920),
        vec![vec8([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "external_a",
        "External A",
        Some(1930),
        vec![vec8([1.0, 1.0, 0.4, 0.4, 0.0, 0.0, 0.0, 0.3])],
    );
    add_doc(
        &mut items,
        "external_b",
        "External B",
        Some(1931),
        vec![vec8([0.4, 0.4, 1.0, 1.0, 0.0, 0.0, 0.3, 0.0])],
    );
    add_doc(
        &mut items,
        "bridge_ab",
        "Bridge AB",
        Some(1932),
        vec![vec8([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "bridge_ab2",
        "Bridge AB Two",
        Some(1933),
        vec![vec8([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "filler_1",
        "Filler One",
        Some(1940),
        vec![vec8([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "filler_2",
        "Filler Two",
        Some(1941),
        vec![vec8([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])],
    );
    add_doc(
        &mut items,
        "filler_3",
        "Filler Three",
        Some(1942),
        vec![vec8([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

#[test]
fn cluster_ref_lex_parse_and_function_body_guard() {
    assert!(glas::parser::lex("^").is_err());
    assert!(glas::parser::lex("^0").is_err());
    let tokens = glas::parser::lex("^2").unwrap();
    assert_eq!(
        tokens,
        vec![glas::parser::Token::ClusterRef(2), glas::parser::Token::Eof]
    );
    assert_eq!(parse_expr_str("^2").unwrap(), glas::ast::Expr::ClusterRef(2));
    assert_eq!(parse_expr_str("^2").unwrap().to_string(), "^2");

    let (_tmp, dir) = build_map_fixture();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    let err = session
        .handle_line("let f(x) = x >> ^1", false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("session history") || err.contains("^N"), "got: {}", err);
    let err = session
        .handle_line("let live() = ^1", false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("session history") || err.contains("^N"), "got: {}", err);
    let err = session.handle_line("^1", false).unwrap_err().to_string();
    assert!(err.contains("cluster ^1 out of range"), "got: {}", err);
}

#[test]
fn map_clusters_agglomerate_cross_pollinate_and_freeze() {
    let (_tmp, dir) = build_map_fixture();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    for line in [
        "let wing",
        "wing += @\"Topic A1\"",
        "wing += @\"Topic A2\"",
        "wing += @\"Topic A3\"",
        "wing += @\"Topic B1\"",
        "wing += @\"Topic B2\"",
        "wing += @\"Topic B3\"",
        "wing += @\"Ortho C\"",
    ] {
        session.handle_line(line, false).unwrap();
    }

    let wing_crystal = match session
        .engine
        .eval_ast(&parse_expr_str("wing").unwrap())
        .unwrap()
    {
        Value::Crystal(c) => c,
        _ => panic!("wing must be a crystal"),
    };
    let report = {
        let data = session.engine.data();
        algebra::cluster_crystal(data, &wing_crystal, session.engine.law, 0.26)
    };
    assert_eq!(report.total_sources, 7);
    assert_eq!(report.cluster_count, 3, "expected A/B clusters + ortho singleton: {:?}", report.clusters.iter().map(|c| (&c.sources, c.source_count)).collect::<Vec<_>>());
    assert!(report.clusters.iter().any(|c| c.singleton && c.sources.iter().any(|s| s.contains("Ortho"))));
    assert!(report.clusters.iter().any(|c| c.source_count == 3 && c.sources.iter().any(|s| s.contains("Topic A"))));
    assert!(report.clusters.iter().any(|c| c.source_count == 3 && c.sources.iter().any(|s| s.contains("Topic B"))));
    assert!(report.clusters.iter().any(|c| c.coherence > 0.10));
    assert!(report.clusters.iter().any(|c| !c.external_pulls.is_empty()), "expected at least one outward pull");

    let strict = {
        let data = session.engine.data();
        algebra::cluster_crystal(data, &wing_crystal, session.engine.law, 0.9999)
    };
    assert!(strict.cluster_count > report.cluster_count, "higher threshold must split clusters");

    let move_card = session.handle_line("wing", false).unwrap().join("\n");
    let prompt_before = session.prompt();
    let map_lines = session.handle_line(":map wing", false).unwrap().join("\n");
    assert!(map_lines.contains("map · wing"), "got: {}", map_lines);
    assert!(map_lines.contains("source(s)"), "got: {}", map_lines);
    assert!(map_lines.contains("cluster(s)"), "got: {}", map_lines);
    assert!(map_lines.contains("^1"), "got: {}", map_lines);
    assert_eq!(session.prompt(), prompt_before, ":map must not consume a move");
    let after_card = session.handle_line("_", false).unwrap().join("\n");
    assert_eq!(after_card, move_card, ":map must not change _");
    assert_eq!(session.engine.map_clusters().len(), report.cluster_count);

    // Custom threshold via REPL syntax (trailing numeric token).
    let strict_lines = session.handle_line(":map wing 0.9999", false).unwrap().join("\n");
    assert!(strict_lines.contains(&format!("{} cluster(s)", strict.cluster_count)), "got: {}", strict_lines);
    // Restore default map for cross-pollination tests.
    session.handle_line(":map wing", false).unwrap();

    let cross = session.handle_line("^1 >> ^2", false).unwrap().join("\n");
    assert!(cross.contains("[fit") || cross.contains("∅"), "cross card: {}", cross);
    let bridge = session.handle_line("bridge(^1, ^2)", false).unwrap().join("\n");
    assert!(bridge.contains("[fit") || bridge.contains("∅"), "bridge card: {}", bridge);

    session.handle_line("let saved = ^1", false).unwrap();
    let syms = session.handle_line(":symbols", false).unwrap().join("\n");
    assert!(syms.contains("saved"));
    assert!(!syms.contains("^1"), "^N must be ephemeral, not listed as a symbol");
    assert!(!session.engine.map_clusters().is_empty());

    // A fresh engine starts with no ephemeral clusters, while `saved` survives.
    let fresh = Engine::open(&dir).unwrap();
    assert!(fresh.map_clusters().is_empty());
    let mut fresh_session = Session::new(fresh);
    let err = fresh_session.handle_line("^1", false).unwrap_err().to_string();
    assert!(err.contains("cluster ^1 out of range"), "got: {}", err);
    let saved_card = fresh_session.handle_line("saved", false).unwrap().join("\n");
    assert!(saved_card.contains("[fit") || saved_card.contains("●") || saved_card.contains("◇") || saved_card.contains("∅"), "saved card: {}", saved_card);
}

#[test]
fn map_command_parser_handles_thresholds_and_infix_expressions() {
    use glas::repl::parse_map_command;
    let p = parse_map_command("").unwrap();
    assert_eq!(p.expr_source, "_");
    assert_eq!(p.threshold, None);

    let p = parse_map_command("me + ars 0.35").unwrap();
    assert_eq!(p.expr_source, "me + ars");
    assert_eq!(p.threshold, Some(0.35));

    let p = parse_map_command("me @ 1960..1980").unwrap();
    assert!(p.expr_source.contains("me"));
    assert!(p.expr_source.contains("1960"));
    assert_eq!(p.threshold, None);

    let p = parse_map_command("0.35").unwrap();
    assert_eq!(p.expr_source, "_");
    assert_eq!(p.threshold, Some(0.35));

    let p = parse_map_command("^1 0.4").unwrap();
    assert_eq!(p.expr_source, "^1");
    assert_eq!(p.threshold, Some(0.4));

    assert!(parse_map_command("me 0").is_err());
    assert!(parse_map_command("me 1").is_err());
    assert!(parse_map_command("me 2").is_err());
}

fn build_dense_pull_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("dense_canon");
    let mut items: Vec<NewBead> = Vec::new();
    let vec8 = |xs: [f32; 8]| normalize(&xs.to_vec());
    let dense_chunks = [
        [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.98, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.98, 1.0, 0.03, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 0.04, 0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.96, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.96, 1.0, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0],
    ];
    for (i, v) in dense_chunks.into_iter().enumerate() {
        let dk = format!("dense_{}", i + 1);
        let title = format!("Dense {}", i + 1);
        add_doc(&mut items, &dk, &title, Some(1900 + i as i32), vec![vec8(v)]);
    }
    add_doc(
        &mut items,
        "external_1",
        "External Pull One",
        Some(1950),
        vec![vec8([0.8, 0.8, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0])],
    );
    add_doc(
        &mut items,
        "external_2",
        "External Pull Two",
        Some(1951),
        vec![vec8([0.8, 0.8, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0])],
    );
    for dim_i in 2..8 {
        let dk = format!("filler_{}", dim_i);
        let title = format!("Filler {}", dim_i);
        let mut v = [0.0f32; 8];
        v[dim_i] = 1.0;
        add_doc(&mut items, &dk, &title, Some(1960 + dim_i as i32), vec![vec8(v)]);
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

#[test]
fn expression_crawl_target_parsing_preserves_quotes_and_parens() {
    let quoted = glas::repl::parse_add_command(r#"@"The WELL" by me"#).unwrap();
    assert_eq!(quoted.target, r#"@"The WELL""#);
    assert_eq!(quoted.by_expr.as_deref(), Some("me"));

    let paren = glas::repl::parse_add_command(r#"(#1 + #2) --max-pages 15 by ^1"#).unwrap();
    assert_eq!(paren.target, "(#1 + #2)");
    assert_eq!(paren.max_pages, Some(15));
    assert_eq!(paren.by_expr.as_deref(), Some("^1"));

    let direct = glas::repl::parse_add_command(r#"_ --depth 2 -y"#).unwrap();
    assert_eq!(direct.target, "_");
    assert_eq!(direct.depth, Some(2));
    assert!(direct.yes);
}

#[test]
fn multi_seed_crawl_traverses_existing_seed_and_ranks_by_steer() {
    with_empty_embedding_keys(|| {
        let tmp = tempfile::tempdir().unwrap();
        let cart_dir = tmp.path().join("multi-cart");
        let dim = 64usize;
        let alpha_text = "Alpha Signal — Alpha Signal";
        let beta_text = "Beta Signal — Beta Signal";
        let alpha_vec = ingest::hash_embed_dim(alpha_text, dim);
        let beta_vec = ingest::hash_embed_dim(beta_text, dim);
        let mut items = Vec::new();
        items.push(NewBead {
            doc_key: "alpha_doc".to_string(),
            title: "Alpha Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha".to_string(),
            snippet: "alpha".to_string(),
            full_text: "alpha doc".to_string(),
            model: "local-hash-64".to_string(),
            vector: alpha_vec.clone(),
        });
        items.push(NewBead {
            doc_key: "alpha_doc_2".to_string(),
            title: "Alpha Doc Two".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha2".to_string(),
            snippet: "alpha2".to_string(),
            full_text: "alpha doc two".to_string(),
            model: "local-hash-64".to_string(),
            vector: alpha_vec.clone(),
        });
        items.push(NewBead {
            doc_key: "beta_doc".to_string(),
            title: "Beta Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://beta".to_string(),
            snippet: "beta".to_string(),
            full_text: "beta doc".to_string(),
            model: "local-hash-64".to_string(),
            vector: beta_vec.clone(),
        });
        for i in 10..16usize {
            let mut v = vec![0.0f32; dim];
            v[i] = 1.0;
            items.push(NewBead {
                doc_key: format!("distractor_{}", i),
                title: format!("Distractor {}", i),
                section: "Lead".to_string(),
                year: None,
                source_url: format!("test://d/{}", i),
                snippet: "distractor".to_string(),
                full_text: format!("distractor {}", i),
                model: "local-hash-64".to_string(),
                vector: v,
            });
        }
        let seed1 = "https://seed1.example/hub";
        let seed2 = "https://seed2.example/page";
        items.push(NewBead {
            doc_key: "existing_seed".to_string(),
            title: "Existing Seed".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: seed1.to_string(),
            snippet: "existing".to_string(),
            full_text: "existing seed".to_string(),
            model: "local-hash-64".to_string(),
            vector: ingest::hash_embed_dim("Existing Seed", dim),
        });
        Cartridge::create(&cart_dir, &items, &[]).unwrap();
        let mut engine = Engine::open(&cart_dir).unwrap();
        engine
            .execute("let me = @\"Alpha Doc\" + @\"Alpha Doc Two\"")
            .unwrap();
        engine.execute("let B = @\"Beta Doc\"").unwrap();
        let crystal = engine.eval_steer_crystal("me - B").unwrap();
        let steer = crawl::SteerTarget {
            crystal,
            data: engine.cartridge.data.clone(),
            mode: engine.law,
            cartridge_dir: cart_dir.clone(),
        };

        let seed1_html = format!(
            "<!doctype html><html><head><title>Existing Seed</title></head><body><article><h1>Existing Seed</h1>\
             <p>{}</p><p><a href=\"https://alpha.example/a\">Alpha Signal</a></p>\
             <p><a href=\"https://beta.example/b\">Beta Signal</a></p></article></body></html>",
            crawl_long_para("Existing hub prose.", 170)
        );
        let seed2_html = crawl_html_doc(
            "Second Seed",
            &[crawl_long_para("Second seed prose.", 170)],
            &[],
        );
        let alpha_html = crawl_html_doc(
            "Alpha Child",
            &[crawl_long_para("Alpha child prose.", 170)],
            &[],
        );
        let beta_html = crawl_html_doc(
            "Beta Child",
            &[crawl_long_para("Beta child prose.", 170)],
            &[],
        );
        let fetcher = CrawlFakeFetcher::new(vec![
            (seed1, 200, "text/html", seed1, seed1_html),
            (seed2, 200, "text/html", seed2, seed2_html),
            (
                "https://alpha.example/a",
                200,
                "text/html",
                "https://alpha.example/a",
                alpha_html,
            ),
            (
                "https://beta.example/b",
                200,
                "text/html",
                "https://beta.example/b",
                beta_html,
            ),
        ]);
        let out = tmp.path().join("multi.jsonl");
        let mut opts = crawl_opts(out.clone());
        opts.cartridge = Some(cart_dir.clone());
        opts.depth = 1;
        opts.max_pages = 3;
        opts.skip_existing = true;
        opts.steer = Some(steer);
        let seeded = vec![seed1.to_string(), seed2.to_string()];
        let summary =
            crawl::crawl_urls_with_fetcher(&seeded, &opts, &fetcher, None).unwrap();
        assert_eq!(summary.pages_fetched, 3);
        assert_eq!(summary.kept_docs, 2);
        let calls = fetcher.calls.lock().unwrap().clone();
        assert!(calls.iter().any(|u| u == seed1), "existing seed must be traversed: {:?}", calls);
        assert!(calls.iter().any(|u| u == seed2), "second seed must be fetched: {:?}", calls);
        assert!(calls.iter().any(|u| u == "https://alpha.example/a"));
        assert!(
            !calls.iter().any(|u| u == "https://beta.example/b"),
            "steer must pick alpha over beta: {:?}",
            calls
        );
        let rows: Vec<serde_json::Value> =
            crawl::parse_rejected_rows(&out).unwrap();
        assert!(rows.iter().any(|r| r["doc_key"] == "alpha_child"));
        assert!(rows.iter().any(|r| r["doc_key"] == "second_seed"));
        assert!(!rows.iter().any(|r| r["doc_key"] == "existing_seed"));
    });
}

#[test]
fn repl_links_preview_and_crawl_from_witness_expression() {
    with_empty_embedding_keys(|| {
        let seed_html = format!(
             "<!doctype html><html><head><title>Seed Page</title></head><body><article><h1>Seed Page</h1>\
             <p>{}</p><p>Alpha Signal context line <a href=\"/alpha\">Alpha Signal</a></p>\
             <p>Beta Signal context line <a href=\"/beta\">Beta Signal</a></p></article></body></html>",
            crawl_long_para("Seed page prose.", 170)
        );
        let alpha_html = crawl_html_doc(
            "Alpha Child",
            &[crawl_long_para("Alpha child prose.", 170)],
            &[],
        );
        let beta_html = crawl_html_doc(
            "Beta Child",
            &[crawl_long_para("Beta child prose.", 170)],
            &[],
        );
        let mut routes = HashMap::new();
        routes.insert("/seed".to_string(), seed_html);
        routes.insert("/alpha".to_string(), alpha_html);
        routes.insert("/beta".to_string(), beta_html);
        let (seed_url, stop, handle, log) = spawn_local_http_server(routes);

        let tmp = tempfile::tempdir().unwrap();
        let cart_dir = tmp.path().join("expr-crawl-cart");
        let dim = ingest::LOCAL_DIM;
        let model = format!("local-hash-{}", dim);
        let alpha_vec = ingest::hash_embed_dim(
            "Alpha Signal — Alpha Signal context line Alpha Signal",
            dim,
        );
        let beta_vec = ingest::hash_embed_dim(
            "Beta Signal — Beta Signal context line Beta Signal",
            dim,
        );
        let mut items = Vec::new();
        items.push(NewBead {
            doc_key: "seed_doc".to_string(),
            title: "Seed Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: seed_url.clone(),
            snippet: "seed".to_string(),
            full_text: "seed doc".to_string(),
            model: model.clone(),
            vector: alpha_vec.clone(),
        });
        items.push(NewBead {
            doc_key: "alpha_doc".to_string(),
            title: "Alpha Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha".to_string(),
            snippet: "alpha".to_string(),
            full_text: "alpha doc".to_string(),
            model: model.clone(),
            vector: alpha_vec.clone(),
        });
        items.push(NewBead {
            doc_key: "alpha_doc_2".to_string(),
            title: "Alpha Doc Two".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha2".to_string(),
            snippet: "alpha2".to_string(),
            full_text: "alpha doc two".to_string(),
            model: model.clone(),
            vector: alpha_vec.clone(),
        });
        items.push(NewBead {
            doc_key: "beta_doc".to_string(),
            title: "Beta Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://beta".to_string(),
            snippet: "beta".to_string(),
            full_text: "beta doc".to_string(),
            model: model.clone(),
            vector: beta_vec.clone(),
        });
        for i in 10..16usize {
            let mut v = vec![0.0f32; dim];
            v[i] = 1.0;
            items.push(NewBead {
                doc_key: format!("distractor_{}", i),
                title: format!("Distractor {}", i),
                section: "Lead".to_string(),
                year: None,
                source_url: format!("test://d/{}", i),
                snippet: "distractor".to_string(),
                full_text: format!("distractor {}", i),
                model: model.clone(),
                vector: v,
            });
        }
        Cartridge::create(&cart_dir, &items, &[]).unwrap();
        let mut session = Session::new(Engine::open(&cart_dir).unwrap());
        session
            .handle_line("let me = @\"Alpha Doc\" + @\"Alpha Doc Two\"", false)
            .unwrap();
        let seed_out = session
            .handle_line("@\"Seed Doc\" + @\"Alpha Doc\"", false)
            .unwrap();
        assert!(
            seed_out.join("\n").contains("Seed Doc"),
            "seed move must surface Seed Doc: {:?}",
            seed_out
        );
        let nodes_before = session.nodes.len();
        let current_before = session.current;
        let data_before = session.engine.data().len();

        let links_lines = session
            .handle_line(":links #1 by me", false)
            .unwrap()
            .join("\n");
        assert!(
            !links_lines.contains("[crawl seeds]"),
            ":links should not print seed trace: {}",
            links_lines
        );
        assert!(links_lines.contains("/alpha"), "got: {}", links_lines);
        assert!(links_lines.contains("/beta"), "got: {}", links_lines);
        assert!(
            links_lines.contains("Alpha Signal context line"),
            "surrounding context must be shown under link: {}",
            links_lines
        );
        let alpha_pos = links_lines.find("/alpha").unwrap();
        let beta_pos = links_lines.find("/beta").unwrap();
        assert!(
            alpha_pos < beta_pos,
            "steer should rank alpha first: {}",
            links_lines
        );
        assert_eq!(session.nodes.len(), nodes_before, ":links must not add moves");
        assert_eq!(session.current, current_before);
        assert_eq!(session.engine.data().len(), data_before, ":links must not mutate cartridge");
        let colored_links = session
            .handle_line(":links #1 by me", true)
            .unwrap()
            .join("\n");
        assert!(
            colored_links.contains("\x1b["),
            ":links must honor color mode: {}",
            colored_links
        );

        let crawl_lines = session
            .handle_line(":crawl #1 --depth 1 --max-pages 2 -y by me", false)
            .unwrap()
            .join("\n");
        assert!(crawl_lines.contains("Alpha Child"), "got: {}", crawl_lines);
        assert!(crawl_lines.contains("hot-reloaded"), "got: {}", crawl_lines);
        assert!(
            session.engine.data().centroids.contains_key("alpha_child")
                || session.engine.data().centroids.contains_key("alpha_child_2")
                || session
                    .engine
                    .data()
                    .centroids
                    .keys()
                    .any(|k| k.contains("alpha")),
            "alpha child must be ingested: {:?}",
            session.engine.data().centroids.keys().collect::<Vec<_>>()
        );
        assert!(
            !session
                .engine
                .data()
                .centroids
                .keys()
                .any(|k| k.contains("beta_child")),
            "beta child must not be fetched with max-pages=2: {:?}",
            session.engine.data().centroids.keys().collect::<Vec<_>>()
        );
        stop.store(true, Ordering::SeqCst);
        let _ = handle.join();
        let paths = log.lock().unwrap().clone();
        assert!(paths.iter().any(|p| p == "/alpha"), "{:?}", paths);
        assert!(!paths.iter().any(|p| p == "/beta"), "{:?}", paths);
    });
}

#[test]
fn wave_crawl_globally_ranks_links_across_multiple_seeds() {
    with_empty_embedding_keys(|| {
        let tmp = tempfile::tempdir().unwrap();
        let cart_dir = tmp.path().join("wave-cart");
        let dim = 64usize;
        let alpha_text = "Alpha Signal — Alpha Signal";
        let beta_text = "Beta Signal — Beta Signal";
        let alpha_vec = ingest::hash_embed_dim(alpha_text, dim);
        let beta_vec = ingest::hash_embed_dim(beta_text, dim);
        let mut items = Vec::new();
        items.push(NewBead {
            doc_key: "alpha_doc".to_string(),
            title: "Alpha Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha".to_string(),
            snippet: "alpha".to_string(),
            full_text: "alpha doc".to_string(),
            model: "local-hash-64".to_string(),
            vector: alpha_vec.clone(),
        });
        items.push(NewBead {
            doc_key: "alpha_doc_2".to_string(),
            title: "Alpha Doc Two".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://alpha2".to_string(),
            snippet: "alpha2".to_string(),
            full_text: "alpha doc two".to_string(),
            model: "local-hash-64".to_string(),
            vector: alpha_vec.clone(),
        });
        items.push(NewBead {
            doc_key: "beta_doc".to_string(),
            title: "Beta Doc".to_string(),
            section: "Lead".to_string(),
            year: None,
            source_url: "test://beta".to_string(),
            snippet: "beta".to_string(),
            full_text: "beta doc".to_string(),
            model: "local-hash-64".to_string(),
            vector: beta_vec.clone(),
        });
        for i in 10..16usize {
            let mut v = vec![0.0f32; dim];
            v[i] = 1.0;
            items.push(NewBead {
                doc_key: format!("distractor_{}", i),
                title: format!("Distractor {}", i),
                section: "Lead".to_string(),
                year: None,
                source_url: format!("test://d/{}", i),
                snippet: "distractor".to_string(),
                full_text: format!("distractor {}", i),
                model: "local-hash-64".to_string(),
                vector: v,
            });
        }
        Cartridge::create(&cart_dir, &items, &[]).unwrap();
        let mut engine = Engine::open(&cart_dir).unwrap();
        engine
            .execute("let me = @\"Alpha Doc\" + @\"Alpha Doc Two\"")
            .unwrap();
        engine.execute("let B = @\"Beta Doc\"").unwrap();
        let crystal = engine.eval_steer_crystal("me - B").unwrap();
        let steer = crawl::SteerTarget {
            crystal,
            data: engine.cartridge.data.clone(),
            mode: engine.law,
            cartridge_dir: cart_dir.clone(),
        };

        let seed1 = "https://seed-one.example/page";
        let seed2 = "https://seed-two.example/page";
        let high1 = "https://good.example/one";
        let high2 = "https://good.example/two";
        let low1 = "https://bad.example/one";
        let low2 = "https://bad.example/two";
        let seed1_html = format!(
            "<!doctype html><html><head><title>Seed One</title></head><body><article><h1>Seed One</h1>\
             <p>{}</p><p><a href=\"{}\">Beta Signal</a></p>\
             <p><a href=\"{}\">Beta Signal</a></p></article></body></html>",
            crawl_long_para("Seed one prose.", 170),
            low1,
            low2
        );
        let seed2_html = format!(
            "<!doctype html><html><head><title>Seed Two</title></head><body><article><h1>Seed Two</h1>\
             <p>{}</p><p><a href=\"{}\">Alpha Signal</a></p>\
             <p><a href=\"{}\">Alpha Signal</a></p></article></body></html>",
            crawl_long_para("Seed two prose.", 170),
            high1,
            high2
        );
        let child = |title: &str, body: &str| {
            crawl_html_doc(title, &[crawl_long_para(body, 170)], &[])
        };
        let fetcher = CrawlFakeFetcher::new(vec![
            (seed1, 200, "text/html", seed1, seed1_html),
            (seed2, 200, "text/html", seed2, seed2_html),
            (high1, 200, "text/html", high1, child("High One", "High one prose.")),
            (high2, 200, "text/html", high2, child("High Two", "High two prose.")),
            (low1, 200, "text/html", low1, child("Low One", "Low one prose.")),
            (low2, 200, "text/html", low2, child("Low Two", "Low two prose.")),
        ]);
        let out = tmp.path().join("wave.jsonl");
        let mut opts = crawl_opts(out);
        opts.cartridge = Some(cart_dir.clone());
        opts.depth = 1;
        opts.max_pages = 4;
        opts.skip_existing = true;
        opts.steer = Some(steer);
        let seeded = vec![seed1.to_string(), seed2.to_string()];
        crawl::crawl_urls_with_fetcher(&seeded, &opts, &fetcher, None).unwrap();
        let calls = fetcher.calls.lock().unwrap().clone();
        assert!(
            calls.iter().any(|u| u == high1) && calls.iter().any(|u| u == high2),
            "global steer must select seed #2 high-scoring links: {:?}",
            calls
        );
        assert!(
            !calls.iter().any(|u| u == low1) && !calls.iter().any(|u| u == low2),
            "seed #1 low-scoring links must not fill the wave budget: {:?}",
            calls
        );
    });
}

#[test]
fn map_dense_cluster_guarantees_external_pulls() {
    let (_tmp, dir) = build_dense_pull_fixture();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    session.handle_line("let dense", false).unwrap();
    for i in 1..=6 {
        session
            .handle_line(&format!("dense += @\"Dense {}\"", i), false)
            .unwrap();
    }
    let crystal = match session
        .engine
        .eval_ast(&parse_expr_str("dense").unwrap())
        .unwrap()
    {
        Value::Crystal(c) => c,
        _ => panic!("dense must be a crystal"),
    };
    let report = {
        let data = session.engine.data();
        algebra::cluster_crystal(data, &crystal, session.engine.law, 0.26)
    };
    assert_eq!(report.cluster_count, 1);
    let cluster = &report.clusters[0];
    assert_eq!(cluster.source_count, 6);
    assert!(!cluster.singleton);
    assert!(
        !cluster.external_pulls.is_empty(),
        "dense cluster must still surface outward pulls"
    );
    assert!(
        cluster.external_pulls.iter().all(|p| !p.starts_with("Dense ")),
        "pulls must exclude parent sources: {:?}",
        cluster.external_pulls
    );
    let map_lines = session.handle_line(":map dense", false).unwrap().join("\n");
    assert!(map_lines.contains("→ pulls:"), "got: {}", map_lines);
    assert!(map_lines.contains("External Pull"), "got: {}", map_lines);
}

fn strip_ansi_codes(s: &str) -> String {
    let mut out = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                while let Some(ch) = chars.next() {
                    if ch.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[test]
fn colored_outputs_preserve_plain_text_and_apply_ansi() {
    let (_tmp, dir) = build_general();
    let mut plain = Session::new(Engine::open(&dir).unwrap());
    let mut colored = Session::new(Engine::open(&dir).unwrap());
    let commands = [
        "let me = @\"Alpha One\" + @\"Beta One\"",
        "@\"Alpha One\"",
        ":open 1",
        "bridge(@\"Alpha One\", @\"Beta One\")",
        "solve x { x = @\"Alpha One\" }",
        "every x: me { x != () }",
        "me in @\"Beta Two\"",
        ":symbols",
        ":unfold me",
        ":tree",
        ":map me",
        ":peek",
        "?me",
    ];
    for cmd in commands {
        let p = plain.handle_line(cmd, false).unwrap();
        let c = colored.handle_line(cmd, true).unwrap();
        assert_eq!(
            strip_ansi_codes(&c.join("\n")),
            p.join("\n"),
            "colored plain mismatch for `{}`",
            cmd
        );
        if !p.is_empty() {
            assert!(
                c.join("\n").contains("\x1b["),
                "expected ANSI color for `{}`: {}",
                cmd,
                c.join("\n")
            );
        }
    }
}

// ----------------------------------------------------------------------
// Chaordic solver tests (:solve crawl with ephemeral web candidates)
// ----------------------------------------------------------------------

fn distinct_word_para(prefix: &str, n: usize) -> String {
    let mut out = String::new();
    for i in 0..n {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{}{}", prefix, i));
    }
    out
}

fn orthonormal_pair(h: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let dim = h.len();
    let mut u = vec![0.0f32; dim];
    u[0] = 1.0;
    let p = dot(&u, h);
    for i in 0..dim {
        u[i] -= p * h[i];
    }
    let n = glas::algebra::norm(&u);
    if n > 1e-6 {
        for x in u.iter_mut() {
            *x /= n;
        }
    } else {
        u = vec![0.0; dim];
        u[1] = 1.0;
        let p = dot(&u, h);
        for i in 0..dim {
            u[i] -= p * h[i];
        }
        let n = glas::algebra::norm(&u);
        for x in u.iter_mut() {
            *x /= n;
        }
    }
    let mut v = vec![0.0f32; dim];
    v[0] = 1.0;
    for basis in [h, u.as_slice()] {
        let p = dot(&v, basis);
        for i in 0..dim {
            v[i] -= p * basis[i];
        }
    }
    let n = glas::algebra::norm(&v);
    if n > 1e-6 {
        for x in v.iter_mut() {
            *x /= n;
        }
    }
    (u, v)
}

fn crawl_test_article_html(title: &str, para: &str) -> String {
    format!(
        "<!doctype html><html><head><title>{}</title></head><body><article><p>{}</p></article></body></html>",
        title, para
    )
}

fn bead_with_vector(
    doc_key: &str,
    title: &str,
    source_url: &str,
    dim: usize,
    vector: Vec<f32>,
) -> NewBead {
    NewBead {
        doc_key: doc_key.to_string(),
        title: title.to_string(),
        section: "Lead".to_string(),
        year: None,
        source_url: source_url.to_string(),
        snippet: format!("{} excerpt", title),
        full_text: format!("{} full text", title),
        model: format!("local-hash-{}", dim),
        vector,
    }
}

#[test]
fn solve_crawl_planted_web_solution_ranks_web_and_respects_no_ingest() {
    with_empty_embedding_keys(|| {
        let tmp = tempfile::tempdir().unwrap();
        let cart_dir = tmp.path().join("canon");
        let local_dim = ingest::LOCAL_DIM;

        let b_para = distinct_word_para("bach", 180);
        let d1_para = distinct_word_para("zeta", 180);
        let d2_para = distinct_word_para("quux", 180);
        let h_b = ingest::hash_embed_dim(&b_para, local_dim);

        let seed_html = crawl_html_doc(
            "Seed Hub",
            &[distinct_word_para("seedword", 170)],
            &[
                ("/b", "Planted Solution"),
                ("/d1", "Distractor One"),
                ("/d2", "Distractor Two"),
            ],
        );
        let mut routes = HashMap::new();
        routes.insert("/seed".to_string(), seed_html);
        routes.insert(
            "/b".to_string(),
            crawl_test_article_html("Planted Solution", &b_para),
        );
        routes.insert(
            "/d1".to_string(),
            crawl_test_article_html("Distractor One", &d1_para),
        );
        routes.insert(
            "/d2".to_string(),
            crawl_test_article_html("Distractor Two", &d2_para),
        );
        let (seed_url, stop, handle, _log) = spawn_local_http_server(routes);

        let (u, _v) = orthonormal_pair(&h_b);
        // Zero-mean corpus: pairs of opposite vectors keep the centered geometry
        // aligned with raw geometry. A moderate neighbor keeps Target's own
        // materialized crystal non-empty without outranking the web solution.
        let mut mirror_vec = vec![0.0f32; local_dim];
        for i in 0..local_dim {
            mirror_vec[i] = 0.3 * h_b[i] + 0.9539 * u[i];
        }
        let mn = glas::algebra::norm(&mirror_vec);
        for x in mirror_vec.iter_mut() {
            *x /= mn;
        }
        let anti_h: Vec<f32> = h_b.iter().map(|x| -*x).collect();
        let anti_m: Vec<f32> = mirror_vec.iter().map(|x| -*x).collect();
        let items = vec![
            bead_with_vector("target", "Target", &seed_url, local_dim, h_b.clone()),
            bead_with_vector("mirror", "Mirror", "test://mirror", local_dim, mirror_vec),
            bead_with_vector("anti_target", "Anti Target", "test://anti_target", local_dim, anti_h),
            bead_with_vector("anti_mirror", "Anti Mirror", "test://anti_mirror", local_dim, anti_m),
        ];
        Cartridge::create(&cart_dir, &items, &[]).unwrap();
        let meta_path = cart_dir.join("meta.sqlite");
        let before_bytes = std::fs::read(&meta_path).unwrap();

        let engine = Engine::open(&cart_dir).unwrap();
        let mut session = Session::new(engine);
        let base_len = session.engine.data().len();

        let lines = session
            .handle_line(
                ":solve crawl --no-jev --max-pages 10 --no-ingest x { x = @\"Target\" }",
                false,
            )
            .unwrap();
        let no_ingest_flat = lines.join("\n");
        assert!(
            !no_ingest_flat.contains("inspect rejected to list"),
            "--no-ingest must not advertise an interactive inspect prompt: {}",
            no_ingest_flat
        );
        let solve_block: Vec<String> = lines
            .iter()
            .take_while(|l| !l.contains("[solve seeds]") && !l.contains("staged"))
            .cloned()
            .collect();
        let joined = solve_block.join("\n");
        assert!(
            solve_block
                .first()
                .map(|l| l.starts_with("solve"))
                .unwrap_or(false),
            "solve block header missing: {}",
            joined
        );
        assert!(joined.contains("[web]"), "expected [web] winner: {}", joined);
        assert!(
            joined.contains("planted_solution"),
            "expected planted web doc label: {}",
            joined
        );
        let first_sol = solve_block
            .iter()
            .find(|l| l.contains("#1 "))
            .cloned()
            .expect("solution line #1");
        assert!(
            first_sol.contains("planted_solution") && first_sol.contains("[web]"),
            "planted web doc must rank #1: {}",
            first_sol
        );
        assert!(
            !joined.contains("distractor_one") && !joined.contains("distractor_two"),
            "web distractors must not solve the equation: {}",
            joined
        );
        assert!(
            !joined.contains("anti_target") && !joined.contains("anti_mirror"),
            "local distractors must not solve the equation: {}",
            joined
        );

        // Cancelled / no-ingest run must leave meta.sqlite untouched.
        let after_bytes = std::fs::read(&meta_path).unwrap();
        assert_eq!(
            before_bytes, after_bytes,
            "meta.sqlite must remain untouched when ingest is skipped/cancelled"
        );
        assert_eq!(session.engine.data().len(), base_len);

        // -y ingests the winning web doc and hot-reloads the live cartridge.
        let ingest_lines = session
            .handle_line(
                ":solve crawl --no-jev --max-pages 10 -y x { x = @\"Target\" }",
                false,
            )
            .unwrap();
        let ingested = ingest_lines.join("\n");
        assert!(
            ingested.contains("hot-reloaded"),
            "expected hot reload output: {}",
            ingested
        );
        assert!(
            !ingested.contains("inspect rejected to list"),
            "-y must not advertise an interactive inspect prompt: {}",
            ingested
        );
        assert_eq!(session.engine.data().len(), base_len + 1);
        assert!(session.engine.data().centroids.contains_key("planted_solution"));

        stop.store(true, Ordering::SeqCst);
        let _ = handle.join();
    });
}

#[test]
fn solve_crawl_multiline_horizon_filters_web_candidates() {
    with_empty_embedding_keys(|| {
        let tmp = tempfile::tempdir().unwrap();
        let cart_dir = tmp.path().join("canon");
        let local_dim = ingest::LOCAL_DIM;

        let b_para = distinct_word_para("omega", 180);
        let d1_para = distinct_word_para("sigma", 180);
        let d2_para = distinct_word_para("gamma", 180);
        let h_b = ingest::hash_embed_dim(&b_para, local_dim);
        let (u, _v) = orthonormal_pair(&h_b);
        // Hdoc lies near h_b (cosine ~0.9) so B passes the horizon and D1/D2 do not.
        let mut h_doc_vec = vec![0.0f32; local_dim];
        for i in 0..local_dim {
            h_doc_vec[i] = 0.9 * h_b[i] + 0.4 * u[i];
        }
        let n = glas::algebra::norm(&h_doc_vec);
        for x in h_doc_vec.iter_mut() {
            *x /= n;
        }

        let seed_html = crawl_html_doc(
            "Seed Hub",
            &[distinct_word_para("hubword", 170)],
            &[
                ("/b", "Planted Solution"),
                ("/d1", "Distractor One"),
                ("/d2", "Distractor Two"),
            ],
        );
        let mut routes = HashMap::new();
        routes.insert("/seed".to_string(), seed_html);
        routes.insert(
            "/b".to_string(),
            crawl_test_article_html("Planted Solution", &b_para),
        );
        routes.insert(
            "/d1".to_string(),
            crawl_test_article_html("Distractor One", &d1_para),
        );
        routes.insert(
            "/d2".to_string(),
            crawl_test_article_html("Distractor Two", &d2_para),
        );
        let (seed_url, stop, handle, _log) = spawn_local_http_server(routes);

        let mut mirror_vec = vec![0.0f32; local_dim];
        for i in 0..local_dim {
            mirror_vec[i] = 0.3 * h_b[i] + 0.9539 * u[i];
        }
        let mn = glas::algebra::norm(&mirror_vec);
        for x in mirror_vec.iter_mut() {
            *x /= mn;
        }
        let anti_h: Vec<f32> = h_b.iter().map(|x| -*x).collect();
        let anti_m: Vec<f32> = mirror_vec.iter().map(|x| -*x).collect();
        let anti_hdoc: Vec<f32> = h_doc_vec.iter().map(|x| -*x).collect();
        let items = vec![
            bead_with_vector("target", "Target", &seed_url, local_dim, h_b.clone()),
            bead_with_vector("mirror", "Mirror", "test://mirror", local_dim, mirror_vec),
            bead_with_vector("hdoc", "Hdoc", &seed_url, local_dim, h_doc_vec),
            bead_with_vector("anti_target", "Anti Target", "test://anti_target", local_dim, anti_h),
            bead_with_vector("anti_mirror", "Anti Mirror", "test://anti_mirror", local_dim, anti_m),
            bead_with_vector("anti_hdoc", "Anti Hdoc", "test://anti_hdoc", local_dim, anti_hdoc),
        ];
        Cartridge::create(&cart_dir, &items, &[]).unwrap();
        let engine = Engine::open(&cart_dir).unwrap();
        let mut session = Session::new(engine);

        let cmd = ":solve crawl --no-jev --max-pages 10 --no-ingest x: @\"Hdoc\" {\n  x = @\"Target\"\n}";
        let lines = session.handle_line(cmd, false).unwrap();
        let solve_block: Vec<String> = lines
            .iter()
            .take_while(|l| !l.contains("[solve seeds]") && !l.contains("staged"))
            .cloned()
            .collect();
        let joined = solve_block.join("\n");
        assert!(
            solve_block
                .first()
                .map(|l| l.starts_with("solve"))
                .unwrap_or(false),
            "solve block header missing: {}",
            joined
        );
        assert!(
            joined.contains("planted_solution") && joined.contains("[web]"),
            "horizon member web doc should surface: {}",
            joined
        );
        assert!(
            !joined.contains("distractor_one") && !joined.contains("distractor_two"),
            "out-of-horizon web candidates must be filtered: {}",
            joined
        );

        stop.store(true, Ordering::SeqCst);
        let _ = handle.join();
    });
}

#[test]
fn parse_solve_crawl_args_handles_flags_and_body() {
    let parsed = glas::repl::parse_solve_crawl_args(
        "--max-pages 7 --depth 2 --no-jev --rubric \"essay quality\" --min-score 0.4 x { x != () }",
    )
    .unwrap();
    assert_eq!(parsed.max_pages, Some(7));
    assert_eq!(parsed.depth, Some(2));
    assert!(parsed.no_jev);
    assert_eq!(parsed.rubric.as_deref(), Some("essay quality"));
    assert_eq!(parsed.min_score, Some(0.4));
    assert_eq!(parsed.body, "x { x != () }");

    let err = glas::repl::parse_solve_crawl_args("--bogus x { x != () }").unwrap_err();
    assert!(err.to_string().contains("unknown :solve crawl option"));
    let err = glas::repl::parse_solve_crawl_args("--depth 0 x { x != () }").unwrap_err();
    assert!(err.to_string().contains("--depth"));
    let err = glas::repl::parse_solve_crawl_args("").unwrap_err();
    assert!(err.to_string().contains("usage: :solve crawl"));
}

#[test]
fn bridge_is_a_composable_expression() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let c_call = eval_crystal(&mut engine, "bridge(alpha_1, beta_1)");
    assert!(
        !c_call.core.pos.is_empty(),
        "bridge should surface midpoint core evidence"
    );
    let c_again = eval_crystal(&mut engine, "bridge(alpha_1, beta_1)");
    assert_eq!(c_call.core.pos.len(), c_again.core.pos.len());
    for (a, b) in c_call.core.pos.iter().zip(c_again.core.pos.iter()) {
        assert_eq!(a.doc_key, b.doc_key);
        assert!(a
            .vec
            .iter()
            .zip(b.vec.iter())
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }
    assert_eq!(c_call.max_score.to_bits(), c_again.max_score.to_bits());

    engine
        .execute("bridge(alpha_1, beta_1)")
        .expect("bridge call as top-level expression move");
    engine
        .execute("let m = bridge(alpha_1, beta_1)")
        .expect("bridge call inside let");
    let c_let = eval_crystal(&mut engine, "m");
    assert_eq!(c_let.core.pos.len(), c_call.core.pos.len());

    let c_time = eval_crystal(&mut engine, "bridge(alpha_1, beta_1) @ 1900..1910");
    assert!(
        !c_time.witnesses.is_empty() || !c_time.core.pos.is_empty(),
        "temporal filter on bridge(...) should keep matching evidence"
    );
    assert!(
        c_time
            .witnesses
            .iter()
            .all(|w| w.year.map(|y| (1900..=1910).contains(&y)).unwrap_or(false)),
        "temporal filter on bridge(...) must restrict witnesses"
    );

    let err = engine.execute("bridge(alpha_1)").unwrap_err();
    assert!(
        err.to_string().contains("bridge(A, B) expects 2"),
        "unexpected error: {}",
        err
    );
    let err = engine.execute("bridge alpha_1, beta_1").unwrap_err();
    assert!(
        err.to_string().contains("unexpected trailing token"),
        "old bridge statement alias should be gone: {}",
        err
    );
}

#[test]
fn add_is_local_only_and_crawl_is_web_only() {
    with_empty_embedding_keys(|| {
        let (tmp, dir) = build_general();
        let mut session = Session::new(Engine::open(&dir).unwrap());

        let err = session
            .handle_line(":add https://example.com/essay", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("use :crawl"), "url via :add should hint :crawl: {}", err);

        let note = tmp.path().join("note.md");
        std::fs::write(&note, "# Note\n\nsome local words\n").unwrap();

        let err = session
            .handle_line(&format!(":crawl {}", note.display()), false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("use :add"), "local path via :crawl should hint :add: {}", err);

        let err = session
            .handle_line(&format!(":add {} --max-pages 5", note.display()), false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("only valid with :crawl"), "crawl flags on :add: {}", err);

        let err = session
            .handle_line(":add definitely_missing_notes.md", false)
            .unwrap_err()
            .to_string();
        assert!(err.contains("no such file"), "missing local path: {}", err);

        // `:crawl <expr>` still routes to expression seed resolution.
        let err = session
            .handle_line(":crawl alpha_1", false)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("no http(s) source_urls") || err.contains("crawl seed"),
            "non-URL :crawl should treat target as a glas expression: {}",
            err
        );
    });
}

#[test]
fn horizon_cache_matches_uncached_shuffle_and_reuses_entries() {
    let (_tmp, dir) = build_general();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data();
    for mode in [LawMode::Glas] {
        let cache = algebra::HorizonCache::new();
        assert!(cache.is_empty());
        let b = algebra::doc_crystal(data, "bridge_abcd_1", mode);
        let mut lens_b = b.clone();
        lens_b.from_lens = true;
        lens_b.override_scores =
            Some((0..data.len()).map(|i| ((i * 37) % 101) as f32 / 100.0).collect());

        for b_crystal in [&b, &lens_b] {
            for a_doc in ["alpha_1", "beta_1", "bridge_ab"] {
                let a = algebra::doc_crystal(data, a_doc, mode);
                let expected = algebra::shuffle_crystal(data, &a, b_crystal, mode);
                let got = algebra::shuffle_crystal_with_cache(
                    data,
                    &a,
                    b_crystal,
                    mode,
                    Some(&cache),
                );
                assert_eq!(
                    expected.outcome, got.outcome,
                    "outcome mismatch mode={:?} a={}",
                    mode, a_doc
                );
                assert_eq!(
                    expected.max_score.to_bits(),
                    got.max_score.to_bits(),
                    "max_score mismatch mode={:?} a={}",
                    mode,
                    a_doc
                );
                let ew: Vec<(usize, &str, u32)> = expected
                    .witnesses
                    .iter()
                    .map(|w| (w.bead_id, w.doc_key.as_str(), w.score.to_bits()))
                    .collect();
                let gw: Vec<(usize, &str, u32)> = got
                    .witnesses
                    .iter()
                    .map(|w| (w.bead_id, w.doc_key.as_str(), w.score.to_bits()))
                    .collect();
                assert_eq!(ew, gw, "witness mismatch mode={:?} a={}", mode, a_doc);
                assert_eq!(expected.core.pos.len(), got.core.pos.len());
                for (x, y) in expected.core.pos.iter().zip(got.core.pos.iter()) {
                    assert_eq!(x.doc_key, y.doc_key);
                    assert_eq!(x.weight.to_bits(), y.weight.to_bits());
                    assert_eq!(x.vec.len(), y.vec.len());
                }
            }
        }
        let entries_before = cache.len();
        assert!(
            (1..=2).contains(&entries_before),
            "expected one cached horizon per distinct B, got {}",
            entries_before
        );
        let a2 = algebra::doc_crystal(data, "alpha_1", mode);
        let _ = algebra::shuffle_crystal_with_cache(data, &a2, &b, mode, Some(&cache));
        assert_eq!(
            cache.len(),
            entries_before,
            "repeated candidate with same B must reuse the cached horizon"
        );
    }
}

#[test]
fn solve_web_seeds_round_robins_solutions_and_ignores_negated_symbols() {
    use glas::algebra::{CrystalCore, Outcome, ScoredBead};
    use glas::engine::{SolveReport, SolveSolution};

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("canon");
    let mut items: Vec<NewBead> = Vec::new();
    let docs = [
        ("me_doc", "Me Doc"),
        ("s1a", "S1A"),
        ("s1b", "S1B"),
        ("s1c", "S1C"),
        ("s1d", "S1D"),
        ("s2", "S2"),
        ("s3", "S3"),
        ("s4", "S4"),
        ("target", "Target"),
    ];
    for (i, (dk, title)) in docs.iter().enumerate() {
        add_doc(&mut items, dk, title, None, vec![unit(i % dim())]);
        for item in items.iter_mut().rev().take(1) {
            item.source_url = format!("https://example.com/{}", dk);
        }
    }
    Cartridge::create(&dir, &items, &[]).unwrap();
    let engine = Engine::open(&dir).unwrap();
    let mut session = Session::new(engine);
    session.handle_line("let me", false).unwrap();
    session.handle_line("me += @\"Me Doc\"", false).unwrap();

    let mk = |keys: &[&str]| {
        let witnesses = keys
            .iter()
            .map(|k| ScoredBead {
                bead_id: 0,
                doc_key: (*k).to_string(),
                title: (*k).to_string(),
                year: None,
                section: "Lead".to_string(),
                score: 0.9,
                snippet: String::new(),
                provenance: Vec::new(),
            })
            .collect();
        Value::Crystal(Crystal {
            core: CrystalCore::default(),
            witnesses,
            outcome: Outcome::Unnamed {
                fit: 0.9,
                coherence: 0.5,
            },
            max_score: 0.9,
            override_scores: None,
            peek: Vec::new(),
            is_probe: false,
            from_lens: false,
        })
    };
    let sol = |label: &str, keys: &[&str]| SolveSolution {
        label: label.to_string(),
        score: 0.9,
        value: mk(keys),
        alias_doc: None,
        web_url: None,
    };
    let report = SolveReport {
        kind: "system".to_string(),
        equation: String::new(),
        var: "x".to_string(),
        solutions: vec![
            sol("s1", &["s1a", "s1b", "s1c", "s1d"]),
            sol("s2", &["s2"]),
            sol("s3", &["s3"]),
            sol("s4", &["s4"]),
        ],
        winner: mk(&["s1a"]),
        scanned: 4,
        lens_coverage: None,
    };
    let stmt = glas::parser::parse_statement(
        "solve x { x = @\"Target\"; x !in me }",
    )
    .unwrap();
    let seeds = session
        .engine
        .solve_web_seeds(&stmt, Some(&report), 6)
        .unwrap();
    assert!(seeds.iter().any(|s| s.contains("/s2")), "missing s2: {:?}", seeds);
    assert!(seeds.iter().any(|s| s.contains("/s3")), "missing s3: {:?}", seeds);
    assert!(seeds.iter().any(|s| s.contains("/s4")), "missing s4: {:?}", seeds);
    assert!(seeds.iter().any(|s| s.contains("/s1a")), "missing s1a: {:?}", seeds);
    assert!(
        seeds.iter().any(|s| s.contains("/target")),
        "explicit positive constant target missing: {:?}",
        seeds
    );
    assert!(
        !seeds.iter().any(|s| s.contains("/me_doc")),
        "negated symbol me must not leak into seeds: {:?}",
        seeds
    );
}

#[test]
fn repl_delete_removes_symbols_and_lenses_persistently() {
    let (_tmp, dir) = build_lens_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let id_a = data.centroids["doc_a"].bead_ids[0];
    engine.cartridge.set_jev_score("lens", id_a, 0.9).unwrap();
    engine
        .cartridge
        .upsert_jev_lens("lens", "R", "jev-latest", 1)
        .unwrap();
    drop(engine);

    let mut session = Session::new(Engine::open(&dir).unwrap());
    session.handle_line("let trash", false).unwrap();
    session.handle_line("trash += @\"Doc A\"", false).unwrap();
    let symbols = session.handle_line(":symbols", false).unwrap().join("\n");
    assert!(symbols.contains("trash"), "{}", symbols);
    assert!(symbols.contains("lens"), "{}", symbols);

    let out = session
        .handle_line(":delete trash lens", false)
        .unwrap()
        .join("\n");
    assert!(out.contains("deleted"), "{}", out);
    assert!(out.contains("trash"), "{}", out);
    assert!(out.contains("lens"), "{}", out);
    assert!(session.engine.symbol("trash").is_none());
    assert!(session.engine.lens("lens").is_none());

    let symbols2 = session.handle_line(":symbols", false).unwrap().join("\n");
    assert!(!symbols2.contains("trash"), "{}", symbols2);
    assert!(!symbols2.contains("lens"), "{}", symbols2);

    let err = session
        .handle_line(":delete trash", false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("no symbol or lens named 'trash'"), "{}", err);

    // Deletion persists across restart and removes all related SQLite rows.
    let engine2 = Engine::open(&dir).unwrap();
    assert!(engine2.symbol("trash").is_none());
    assert!(engine2.lens("lens").is_none());
    let conn = rusqlite::Connection::open(dir.join("meta.sqlite")).unwrap();
    let sym_count: i64 = conn
        .query_row("SELECT COUNT(*) FROM symbols WHERE name='trash'", [], |r| r.get(0))
        .unwrap();
    let pole_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM symbol_poles WHERE symbol='trash'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let lens_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM jev_lenses WHERE name='lens'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    let score_count: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM jev_scores WHERE lens='lens'",
            [],
            |r| r.get(0),
        )
        .unwrap();
    assert_eq!(
        (sym_count, pole_count, lens_count, score_count),
        (0, 0, 0, 0)
    );

    // Overlay replay scope refuses destructive deletion.
    let mut session = Session::new(Engine::open(&dir).unwrap());
    session.handle_line("let keep", false).unwrap();
    session.engine.begin_replay_scope().unwrap();
    let err = session
        .handle_line(":delete keep", false)
        .unwrap_err()
        .to_string();
    assert!(err.contains(":load replay scope"), "{}", err);
    assert!(session.engine.symbol("keep").is_some());
}

#[test]
fn bracket_list_syntax_and_membership_semantics() {
    let (_tmp, dir) = build_general();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    assert!(glas::parser::parse_expr_str("[]").is_err());
    assert!(glas::parser::parse_expr_str("[[alpha_1]]").is_err());
    let list = glas::parser::parse_expr_str("[alpha_1, beta_1]").unwrap();
    assert_eq!(list.to_string(), "[alpha_1, beta_1]");

    session.handle_line("let team", false).unwrap();
    session
        .handle_line("team += @\"Alpha One\"", false)
        .unwrap();
    let out = session
        .handle_line("@\"Alpha One\" in [team, @\"Beta One\"]", false)
        .unwrap()
        .join("\n");
    assert!(out.contains("✓ true"), "{}", out);
    let out = session
        .handle_line("@\"Gamma One\" in [team, @\"Beta One\"]", false)
        .unwrap()
        .join("\n");
    assert!(out.contains("✗ false"), "{}", out);
    let out = session
        .handle_line("@\"Gamma One\" !in [team, @\"Beta One\"]", false)
        .unwrap()
        .join("\n");
    assert!(out.contains("✓ true"), "{}", out);
    let out = session
        .handle_line("@\"Alpha One\" !in [team, @\"Beta One\"]", false)
        .unwrap()
        .join("\n");
    assert!(out.contains("✗ false"), "{}", out);

    let err = session
        .handle_line("[alpha_1, beta_1]", false)
        .unwrap_err()
        .to_string();
    assert!(err.contains("list literal"), "{}", err);
}

#[test]
fn bracket_list_unscored_lens_membership_is_honest() {
    let (_tmp, dir) = build_lens_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data().clone();
    let id_a = data.centroids["doc_a"].bead_ids[0];
    engine.cartridge.set_jev_score("lens", id_a, 0.9).unwrap();
    engine
        .cartridge
        .upsert_jev_lens("lens", "R", "jev-latest", 1)
        .unwrap();
    drop(engine);

    let mut session = Session::new(Engine::open(&dir).unwrap());
    let out = session
        .handle_line("@\"Doc C\" !in [lens]", false)
        .unwrap()
        .join("\n");
    assert!(out.contains("? unscored"), "{}", out);
    let out = session
        .handle_line("@\"Doc A\" in [lens]", false)
        .unwrap()
        .join("\n");
    assert!(out.contains("✓ true"), "{}", out);
}

#[test]
fn bracket_list_horizons_union_solve_and_every() {
    let (_tmp, dir) = build_general();
    let mut session = Session::new(Engine::open(&dir).unwrap());
    session
        .handle_line("let h1 = @\"Alpha One\"", false)
        .unwrap();
    session
        .handle_line("let h2 = @\"Gamma One\"", false)
        .unwrap();

    let result = session
        .engine
        .execute("solve x: [h1, h2] { x != () }")
        .unwrap();
    match result {
        RunResult::Solved(report) => {
            let has_alpha = report
                .solutions
                .iter()
                .any(|s| s.label == "alpha_1" || s.label == "h1");
            let has_gamma = report
                .solutions
                .iter()
                .any(|s| s.label == "gamma_1" || s.label == "h2");
            assert!(has_alpha, "missing alpha horizon member: {:?}", report.solutions);
            assert!(has_gamma, "missing gamma horizon member: {:?}", report.solutions);
            assert!(
                !report
                    .solutions
                    .iter()
                    .any(|s| s.label == "beta_1" || s.label == "beta_2"),
                "out-of-horizon beta leaked: {:?}",
                report.solutions
            );
        }
        _ => panic!("expected solve system report"),
    }

    let every_out = session
        .handle_line("every x: [h1, h2] { x != () }", false)
        .unwrap()
        .join("\n");
    assert!(every_out.contains("✓ holds"), "{}", every_out);
}

#[test]
fn bracket_list_multi_seed_crawl_resolution_and_parse() {
    let tmp = tempfile::tempdir().unwrap();
    let cart = tmp.path().join("canon");
    let mut items = Vec::new();
    let ids_a = add_doc(
        &mut items,
        "web_a",
        "Web A",
        None,
        vec![vec![1.0, 0.0, 0.0, 0.0]],
    );
    let ids_b = add_doc(
        &mut items,
        "web_b",
        "Web B",
        None,
        vec![vec![0.0, 1.0, 0.0, 0.0]],
    );
    items[ids_a[0]].source_url = "https://example.org/a".to_string();
    items[ids_b[0]].source_url = "https://example.org/b".to_string();
    Cartridge::create(&cart, &items, &[]).unwrap();
    let mut engine = Engine::open(&cart).unwrap();
    let (label, seeds) = engine
        .resolve_crawl_seeds("[@\"Web A\", @\"Web B\"]", 4)
        .unwrap();
    assert_eq!(label, "[@\"Web A\", @\"Web B\"]");
    assert_eq!(
        seeds,
        vec![
            "https://example.org/a".to_string(),
            "https://example.org/b".to_string()
        ]
    );

    let parsed = glas::repl::parse_add_command("[^1, ^3] --max-pages 15 by me").unwrap();
    assert_eq!(parsed.target, "[^1, ^3]");
    assert_eq!(parsed.max_pages, Some(15));
    assert_eq!(parsed.by_expr.as_deref(), Some("me"));
}

#[test]
fn solve_does_not_admit_notes_from_negative_constraints_or_negative_poles() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("note_neg_canon");
    let mut items: Vec<NewBead> = Vec::new();
    let anchor_id = add_doc(
        &mut items,
        "anchor",
        "Anchor",
        Some(1900),
        vec![unit(0)],
    )[0];
    let other_id = add_doc(
        &mut items,
        "other",
        "Other",
        Some(1901),
        vec![unit(2)],
    )[0];
    let note_id = add_doc(
        &mut items,
        "note:needle",
        "Needle Note",
        Some(1902),
        vec![unit(1)],
    )[0];
    let _ = (anchor_id, other_id);
    Cartridge::create(&dir, &items, &[]).unwrap();

    let mut session = Session::new(Engine::open(&dir).unwrap());
    session.handle_line("let me", false).unwrap();
    session.handle_line("me += @\"Anchor\"", false).unwrap();
    session
        .handle_line(&format!("me -= ${}", note_id), false)
        .unwrap();

    // `me` is referenced only in a negative constraint, and its note is a
    // negative pole. Neither should make that note a solve candidate.
    let res = session.engine.execute("solve x { x !in me }").unwrap();
    match res {
        RunResult::Solved(report) => {
            let labels: Vec<&str> = report.solutions.iter().map(|s| s.label.as_str()).collect();
            assert!(
                labels.iter().all(|l| !l.starts_with("note:")),
                "negative-pole note leaked into solve candidates: {:?}",
                labels
            );
            assert!(labels.contains(&"other"), "expected non-excluded doc: {:?}", labels);
        }
        _ => panic!("expected Solved"),
    }
}

fn golden_mix_bytes(h: &mut u64, bytes: &[u8]) {
    for b in bytes {
        *h ^= *b as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

fn golden_mix_usize(h: &mut u64, x: usize) {
    golden_mix_bytes(h, &(x as u64).to_le_bytes());
}

fn golden_mix_f32(h: &mut u64, x: f32) {
    golden_mix_bytes(h, &x.to_bits().to_le_bytes());
}

fn golden_mix_crystal(h: &mut u64, c: &Crystal) {
    match &c.outcome {
        Outcome::Named { title, fit, coherence } => {
            golden_mix_bytes(h, b"named");
            golden_mix_bytes(h, title.as_bytes());
            golden_mix_f32(h, *fit);
            golden_mix_f32(h, *coherence);
        }
        Outcome::Unnamed { fit, coherence } => {
            golden_mix_bytes(h, b"unnamed");
            golden_mix_f32(h, *fit);
            golden_mix_f32(h, *coherence);
        }
        Outcome::Empty { max_score } => {
            golden_mix_bytes(h, b"empty");
            golden_mix_f32(h, *max_score);
        }
    }
    golden_mix_f32(h, c.max_score);
    for w in &c.witnesses {
        golden_mix_usize(h, w.bead_id);
        golden_mix_bytes(h, w.doc_key.as_bytes());
        golden_mix_bytes(h, w.title.as_bytes());
        golden_mix_usize(h, w.year.unwrap_or(i32::MIN) as usize);
        golden_mix_bytes(h, w.section.as_bytes());
        golden_mix_f32(h, w.score);
        golden_mix_bytes(h, w.snippet.as_bytes());
    }
    if let Some(ov) = &c.override_scores {
        golden_mix_usize(h, ov.len());
        for x in ov {
            golden_mix_f32(h, *x);
        }
    }
    for w in &c.peek {
        golden_mix_usize(h, w.bead_id);
        golden_mix_f32(h, w.score);
    }
    golden_mix_bytes(h, &[c.is_probe as u8, c.from_lens as u8]);
}

fn golden_engine_digest(engine: &mut Engine) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    {
        let data = engine.data();
        for x in &data.corpus_mean {
            golden_mix_f32(&mut h, *x);
        }
        for dk in &data.centroid_order {
            golden_mix_bytes(&mut h, dk.as_bytes());
            if let Some(c) = data.centroids.get(dk) {
                golden_mix_usize(&mut h, c.bead_ids.len());
                for id in &c.bead_ids {
                    golden_mix_usize(&mut h, *id);
                }
                for x in &c.vector {
                    golden_mix_f32(&mut h, *x);
                }
            }
        }
        for x in &data.centered_vectors {
            golden_mix_f32(&mut h, *x);
        }
        golden_mix_usize(&mut h, data.len());
        for i in 0..data.len() {
            let v = data.raw_vector(i);
            for x in v.iter() {
                golden_mix_f32(&mut h, *x);
            }
        }
    }
    for expr in [
        "@\"Alpha One\"",
        "@\"Alpha One\" + @\"Beta One\"",
        "@\"Alpha One\" - @\"Beta One\"",
        "@\"Alpha One\" & @\"Beta One\"",
        "@\"Alpha One\" >> @\"Beta One\"",
        "@\"Alpha One\" >> ?",
        "?@\"Alpha One\"",
    ] {
        let c = eval_crystal(engine, expr);
        golden_mix_crystal(&mut h, &c);
    }
    match engine.execute("solve x = @\"Beta Two\"").unwrap() {
        RunResult::Solved(r) => {
            golden_mix_bytes(&mut h, b"solve");
            golden_mix_bytes(&mut h, r.kind.as_bytes());
            golden_mix_usize(&mut h, r.scanned);
            for s in &r.solutions {
                golden_mix_bytes(&mut h, s.label.as_bytes());
                golden_mix_f32(&mut h, s.score);
                golden_mix_bytes(&mut h, s.alias_doc.as_deref().unwrap_or("").as_bytes());
            }
        }
        _ => panic!("expected solve"),
    }
    match engine.execute("every x: @\"Alpha One\" { x != () }").unwrap() {
        RunResult::Every(r) => {
            golden_mix_bytes(&mut h, b"every");
            golden_mix_usize(&mut h, r.held);
            golden_mix_usize(&mut h, r.total);
            golden_mix_usize(&mut h, r.scanned);
            for it in &r.counterexamples {
                golden_mix_bytes(&mut h, it.label.as_bytes());
                golden_mix_f32(&mut h, it.score);
                golden_mix_f32(&mut h, it.h_score);
                golden_mix_f32(&mut h, it.condition_score);
            }
            for it in &r.holding {
                golden_mix_bytes(&mut h, it.label.as_bytes());
                golden_mix_f32(&mut h, it.score);
                golden_mix_f32(&mut h, it.h_score);
                golden_mix_f32(&mut h, it.condition_score);
            }
        }
        _ => panic!("expected every"),
    }
    h
}

#[test]
fn golden_digest_matches_pre_refactor_baseline() {
    let (_tmp, dir) = build_general();
    let engine = Engine::open(&dir).unwrap();
    let n = engine.data().len();
    for id in 0..n {
        let prob = if id % 3 == 0 { 0.91 } else { 0.08 };
        engine.cartridge.set_jev_score("golden", id, prob).unwrap();
    }
    engine
        .cartridge
        .upsert_jev_lens("golden", "golden rubric", "jev-latest", 1)
        .unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    let mut h = golden_engine_digest(&mut engine);
    if let Some(c) = engine.lens_crystal("golden") {
        golden_mix_crystal(&mut h, &c);
    }
    assert_eq!(
        h, 0x6df955c40e3c852d,
        "streaming cartridge refactor changed algebra/lens bits"
    );
}

#[test]
fn cartridge_full_text_and_raw_vectors_match_f16_and_survive_append_reload() {
    let (_tmp, dir) = build_general();
    let cart = Cartridge::open(&dir).unwrap();
    let n = cart.data.len();
    let dim = cart.data.dim;
    let raw = std::fs::read(dir.join("vectors.f16")).unwrap();
    assert_eq!(raw.len(), n * dim * 2);
    let rhs: Vec<f32> = (0..dim).map(|d| (d as f32 + 1.0) * 0.125).collect();
    let mut expected_vectors = Vec::with_capacity(n);

    for id in 0..n {
        let text = cart.bead_full_text(id).unwrap();
        assert!(!text.is_empty(), "bead {} has empty full_text", id);
        let mut decoded = Vec::with_capacity(dim);
        for d in 0..dim {
            let off = (id * dim + d) * 2;
            decoded.push(half::f16::from_le_bytes([raw[off], raw[off + 1]]).to_f32());
        }
        let expected = normalize(&decoded);
        let got = cart.data.raw_vector(id);
        assert_eq!(got.len(), dim);
        for d in 0..dim {
            assert_eq!(
                got[d].to_bits(),
                expected[d].to_bits(),
                "raw vector mismatch at bead {} dim {}",
                id,
                d
            );
        }
        assert_eq!(
            cart.data.dot_raw(id, &rhs).to_bits(),
            dot(&expected, &rhs).to_bits(),
            "dot_raw mismatch at bead {}",
            id
        );
        expected_vectors.push(expected);
    }
    for a in 0..n.min(4) {
        for b in 0..n.min(4) {
            assert_eq!(
                cart.data.dot_raw_pair(a, b).to_bits(),
                dot(&expected_vectors[a], &expected_vectors[b]).to_bits(),
                "dot_raw_pair mismatch for {} {}",
                a,
                b
            );
        }
    }

    // Append while the old mmap is alive: old mapping must stay valid and
    // return identical bits; reload must see the new row/file length.
    let old_first_bits: Vec<u32> = cart
        .data
        .raw_vector(0)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    let mut new_vec = vec![0.0f32; dim];
    new_vec[1] = 1.0;
    new_vec[3] = 0.5;
    let appended = NewBead {
        doc_key: "appended".to_string(),
        title: "Appended".to_string(),
        section: "Lead".to_string(),
        year: Some(2026),
        source_url: "test://appended".to_string(),
        snippet: "appended snippet".to_string(),
        full_text: "appended full text".to_string(),
        model: "test".to_string(),
        vector: new_vec.clone(),
    };
    cart.append_beads(&[appended], &[]).unwrap();
    let old_after_bits: Vec<u32> = cart
        .data
        .raw_vector(0)
        .iter()
        .map(|x| x.to_bits())
        .collect();
    assert_eq!(old_first_bits, old_after_bits, "old mapping changed on append");

    let reloaded = cart.reload().unwrap();
    assert_eq!(reloaded.data.len(), n + 1);
    assert_eq!(
        reloaded.bead_full_text(n).unwrap(),
        "appended full text"
    );
    let raw_after = std::fs::read(dir.join("vectors.f16")).unwrap();
    assert_eq!(raw_after.len(), (n + 1) * dim * 2);
    let mut decoded = Vec::with_capacity(dim);
    for d in 0..dim {
        let off = (n * dim + d) * 2;
        decoded.push(half::f16::from_le_bytes([raw_after[off], raw_after[off + 1]]).to_f32());
    }
    let expected = normalize(&decoded);
    let got = reloaded.data.raw_vector(n);
    for d in 0..dim {
        assert_eq!(
            got[d].to_bits(),
            expected[d].to_bits(),
            "reloaded appended vector mismatch at dim {}",
            d
        );
    }
}

fn pdf_escape(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('(', "\\(")
        .replace(')', "\\)")
}

fn synthetic_text_pdf(title: Option<&str>, pages: &[&str]) -> Vec<u8> {
    let n = pages.len();
    let mut objects: Vec<(usize, Vec<u8>)> = Vec::new();
    objects.push((
        1,
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
    ));
    let kids = (0..n)
        .map(|i| format!("{} 0 R", 4 + i * 2))
        .collect::<Vec<_>>()
        .join(" ");
    objects.push((
        2,
        format!("<< /Type /Pages /Kids [{}] /Count {} >>", kids, n).into_bytes(),
    ));
    objects.push((
        3,
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec(),
    ));
    for (i, text) in pages.iter().enumerate() {
        let page_id = 4 + i * 2;
        let content_id = page_id + 1;
        let mut stream = String::new();
        if text.trim().is_empty() {
            stream.push_str("BT\nET\n");
        } else {
            stream.push_str("BT\n/F1 12 Tf\n72 720 Td\n");
            for (li, line) in text.lines().enumerate() {
                if li > 0 {
                    stream.push_str("0 -14 Td\n");
                }
                stream.push_str(&format!("({}) Tj\n", pdf_escape(line)));
            }
            stream.push_str("ET\n");
        }
        let content = format!(
            "<< /Length {} >>\nstream\n{}endstream",
            stream.as_bytes().len(),
            stream
        );
        objects.push((
            page_id,
            format!(
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {} 0 R >>",
                content_id
            )
            .into_bytes(),
        ));
        objects.push((content_id, content.into_bytes()));
    }
    let mut max_id = 3 + 2 * n;
    let info_id = if let Some(t) = title {
        max_id += 1;
        objects.push((
            max_id,
            format!(
                "<< /Title ({}) /CreationDate (D:20240101120000Z) >>",
                pdf_escape(t)
            )
            .into_bytes(),
        ));
        Some(max_id)
    } else {
        None
    };
    objects.sort_by_key(|(id, _)| *id);
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = vec![0usize; max_id + 1];
    for (id, body) in &objects {
        offsets[*id] = pdf.len();
        pdf.extend_from_slice(format!("{} 0 obj\n", id).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", max_id + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for id in 1..=max_id {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", offsets[id]).as_bytes());
    }
    let mut trailer = format!("<< /Size {} /Root 1 0 R", max_id + 1);
    if let Some(i) = info_id {
        trailer.push_str(&format!(" /Info {} 0 R", i));
    }
    trailer.push_str(" >>");
    pdf.extend_from_slice(
        format!("trailer\n{}\nstartxref\n{}\n%%EOF\n", trailer, xref).as_bytes(),
    );
    pdf
}

fn synthetic_bad_cmap_pdf(page_text: &str) -> Vec<u8> {
    let cmap = "/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n/CMapName /Adobe-Identity-UCS def\n/CMapType 2 def\n1 begincodespacerange\n<00> <FF>\nendcodespacerange\n1 beginbfrange\n<00> <01> <000000>\nendbfrange\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n";
    let escaped = pdf_escape(page_text);
    let content_stream = format!(
        "BT\n/F1 10 Tf\n40 760 Td\n({}) Tj\nET\n",
        escaped
    );
    let cmap_obj = format!(
        "<< /Length {} >>\nstream\n{}endstream",
        cmap.as_bytes().len(),
        cmap
    );
    let content_obj = format!(
        "<< /Length {} >>\nstream\n{}endstream",
        content_stream.as_bytes().len(),
        content_stream
    );
    let objects: Vec<(usize, Vec<u8>)> = vec![
        (1, b"<< /Type /Catalog /Pages 2 0 R >>".to_vec()),
        (2, b"<< /Type /Pages /Kids [4 0 R] /Count 1 >>".to_vec()),
        (
            3,
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding /ToUnicode 5 0 R >>".to_vec(),
        ),
        (
            4,
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 6 0 R >>".to_vec(),
        ),
        (5, cmap_obj.into_bytes()),
        (6, content_obj.into_bytes()),
        (
            7,
            b"<< /Title (Fallback PDF Title) /CreationDate (D:20240202000000Z) >>".to_vec(),
        ),
    ];
    let max_id = 7usize;
    let mut pdf = Vec::new();
    pdf.extend_from_slice(b"%PDF-1.4\n");
    let mut offsets = vec![0usize; max_id + 1];
    for (id, body) in &objects {
        offsets[*id] = pdf.len();
        pdf.extend_from_slice(format!("{} 0 obj\n", id).as_bytes());
        pdf.extend_from_slice(body);
        pdf.extend_from_slice(b"\nendobj\n");
    }
    let xref = pdf.len();
    pdf.extend_from_slice(format!("xref\n0 {}\n", max_id + 1).as_bytes());
    pdf.extend_from_slice(b"0000000000 65535 f \n");
    for id in 1..=max_id {
        pdf.extend_from_slice(format!("{:010} 00000 n \n", offsets[id]).as_bytes());
    }
    pdf.extend_from_slice(
        format!(
            "trailer\n<< /Size {} /Root 1 0 R /Info 7 0 R >>\nstartxref\n{}\n%%EOF\n",
            max_id + 1,
            xref
        )
        .as_bytes(),
    );
    pdf
}

const PDF_PAGE_ONE: &str = "Glass bead games encode constellations of ideas as playable moves across a shared library of texts and memories, where each move asks what resonates and what must be subtracted from the horizon.";
const PDF_PAGE_TWO: &str = "Sacred cybernetics turns feedback loops into rituals of attention where players weave counterpoint and alignment together, stepping forward and back through passages that illuminate one another across generations.";

#[test]
fn pdf_extracts_pages_and_rejects_empty_or_scanned_pdf() {
    let bytes = synthetic_text_pdf(Some("Synthetic PDF Title"), &[PDF_PAGE_ONE, PDF_PAGE_TWO]);
    let doc = glas::pdf::extract_pdf(&bytes).unwrap();
    assert_eq!(doc.title.as_deref(), Some("Synthetic PDF Title"));
    assert_eq!(doc.year, Some(2024));
    assert_eq!(doc.pages.len(), 2);
    assert_eq!(doc.pages[0].number, 1);
    assert_eq!(doc.pages[1].number, 2);
    assert!(doc.pages[0].text.contains("Glass bead games"));
    assert!(doc.pages[1].text.contains("Sacred cybernetics"));
    assert!(doc.word_count >= 60);

    let empty = synthetic_text_pdf(None, &["", ""]);
    let err = glas::pdf::extract_pdf(&empty).unwrap_err();
    assert_eq!(err.reason, "scanned_or_unreadable_pdf");
    let short = synthetic_text_pdf(None, &["only a few words here"]);
    let err = glas::pdf::extract_pdf(&short).unwrap_err();
    assert_eq!(err.reason, "scanned_or_unreadable_pdf");
}

#[test]
fn pdf_bad_bfrange_hexstring_falls_back_to_lopdf_and_extracts() {
    let page = format!("{} {}", PDF_PAGE_ONE, PDF_PAGE_TWO);
    let bytes = synthetic_bad_cmap_pdf(&page);
    let doc = glas::pdf::extract_pdf(&bytes).unwrap();
    assert_eq!(doc.pages.len(), 1);
    assert!(
        doc.pages[0].text.contains("Glass bead games"),
        "lopdf fallback text missing: {:?}",
        doc.pages[0].text
    );
    assert_eq!(doc.title.as_deref(), Some("Fallback PDF Title"));
    assert_eq!(doc.year, Some(2024));
    assert!(doc.word_count >= 60);
}

#[test]
fn prepare_pdf_preserves_pages_shared_doc_key_and_rejects_scanned() {
    let tmp = tempfile::tempdir().unwrap();
    let pdf_path = tmp.path().join("manual.pdf");
    let bytes = synthetic_text_pdf(Some("Synthetic PDF Title"), &[PDF_PAGE_ONE, PDF_PAGE_TWO]);
    std::fs::write(&pdf_path, &bytes).unwrap();
    let out = tmp.path().join("prepared.jsonl");
    let opts = PrepareOptions {
        out: out.clone(),
        rejected_out: None,
        cartridge: None,
        skip_existing: true,
        jev_gate: false,
        rubric: prepare::DEFAULT_JEV_RUBRIC.to_string(),
        min_score: 0.35,
        cache_dir: None,
    };
    let summary = prepare::prepare_path_optional_llm(&pdf_path, &opts, None, None).unwrap();
    assert_eq!(summary.kept_docs, 1);
    assert!(summary.kept_chunks >= 2);
    assert_eq!(summary.rejected, 0);
    let rows = glas::crawl::parse_rejected_rows(&out).unwrap();
    assert_eq!(rows.len(), summary.kept_chunks);
    let mut doc_keys = std::collections::BTreeSet::new();
    let mut page1 = false;
    let mut page2 = false;
    let base = format!("file://{}", pdf_path.display());
    for row in &rows {
        doc_keys.insert(row["doc_key"].as_str().unwrap().to_string());
        assert_eq!(row["title"], "Synthetic PDF Title");
        assert_eq!(row["year"], 2024);
        match row["section"].as_str().unwrap() {
            "p. 1" => {
                page1 = true;
                assert_eq!(row["source_url"], format!("{}#page=1", base));
            }
            "p. 2" => {
                page2 = true;
                assert_eq!(row["source_url"], format!("{}#page=2", base));
            }
            other => panic!("unexpected section: {}", other),
        }
    }
    assert_eq!(doc_keys.len(), 1, "pages must share one doc_key");
    assert!(page1 && page2);

    let bad_pdf = tmp.path().join("scanned.pdf");
    std::fs::write(&bad_pdf, synthetic_text_pdf(None, &["", ""])).unwrap();
    let bad_out = tmp.path().join("bad.jsonl");
    let bad_opts = PrepareOptions {
        out: bad_out.clone(),
        rejected_out: None,
        cartridge: None,
        skip_existing: true,
        jev_gate: false,
        rubric: prepare::DEFAULT_JEV_RUBRIC.to_string(),
        min_score: 0.35,
        cache_dir: None,
    };
    let summary = prepare::prepare_path_optional_llm(&bad_pdf, &bad_opts, None, None).unwrap();
    assert_eq!(summary.kept_docs, 0);
    assert_eq!(summary.rejected, 1);
    let rejected = std::fs::read_to_string(bad_opts.rejected_path()).unwrap();
    assert!(
        rejected.contains("scanned_or_unreadable_pdf"),
        "rejected reason missing: {}",
        rejected
    );
}

#[test]
fn ingest_local_pdf_creates_page_sections_and_source_urls() {
    let tmp = tempfile::tempdir().unwrap();
    let pdf_path = tmp.path().join("manual.pdf");
    std::fs::write(
        &pdf_path,
        synthetic_text_pdf(Some("Synthetic PDF Title"), &[PDF_PAGE_ONE, PDF_PAGE_TWO]),
    )
    .unwrap();
    let cart_dir = tmp.path().join("cart");
    let inserted = with_empty_embedding_keys(|| ingest::ingest_path(&pdf_path, &cart_dir, None))
        .unwrap();
    assert!(inserted >= 2);
    let cart = Cartridge::open(&cart_dir).unwrap();
    let base = format!("file://{}", pdf_path.display());
    let rows: Vec<_> = cart.data.beads.iter().collect();
    assert!(rows.iter().all(|b| b.doc_key == rows[0].doc_key));
    assert!(rows.iter().any(|b| b.section == "p. 1" && b.source_url == format!("{}#page=1", base)));
    assert!(rows.iter().any(|b| b.section == "p. 2" && b.source_url == format!("{}#page=2", base)));
}

struct PdfFetcher {
    bytes: Vec<u8>,
    calls: Mutex<Vec<String>>,
}

impl crawl::PageFetcher for PdfFetcher {
    fn fetch(&self, url: &str) -> glas::Result<crawl::FetchedPage> {
        self.calls.lock().unwrap().push(url.to_string());
        Ok(crawl::FetchedPage {
            status: 200,
            content_type: "application/pdf".to_string(),
            final_url: url.to_string(),
            body: String::from_utf8_lossy(&self.bytes).into_owned(),
            body_bytes: Some(self.bytes.clone()),
            extra_anchors: Vec::new(),
            page_title: None,
        })
    }
}

#[test]
fn crawl_explicit_pdf_seed_splits_pages_and_reskips_existing() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path().join("crawl.jsonl");
    let opts = crawl_opts(out.clone());
    let pdf_bytes = synthetic_text_pdf(
        Some("Synthetic PDF Title"),
        &[PDF_PAGE_ONE, PDF_PAGE_TWO],
    );
    let fetcher = PdfFetcher {
        bytes: pdf_bytes,
        calls: Mutex::new(Vec::new()),
    };
    let seed = "https://example.com/books/manual.pdf?utm_source=feed&utm_medium=test";
    let summary = crawl::crawl_url_with_fetcher(seed, &opts, &fetcher, None).unwrap();
    assert_eq!(summary.kept_docs, 1);
    assert!(summary.kept_chunks >= 2);
    let rows = crawl::parse_rejected_rows(&out).unwrap();
    assert!(rows.iter().all(|r| r["doc_key"] == rows[0]["doc_key"]));
    assert!(rows.iter().all(|r| r["title"] == "Synthetic PDF Title"));
    assert!(rows.iter().all(|r| r["year"] == 2024));
    assert!(rows.iter().all(|r| {
        r["source_url"]
            .as_str()
            .unwrap()
            .starts_with("https://example.com/books/manual.pdf#page=")
    }));
    assert!(rows.iter().any(|r| {
        r["section"] == "p. 1"
            && r["source_url"] == "https://example.com/books/manual.pdf#page=1"
    }));
    assert!(rows.iter().any(|r| {
        r["section"] == "p. 2"
            && r["source_url"] == "https://example.com/books/manual.pdf#page=2"
    }));
    assert_eq!(fetcher.calls.lock().unwrap()[0], "https://example.com/books/manual.pdf");

    // HTML child links still skip .pdf by default; explicit seeds still work.
    assert!(crawl::is_filtered_url("https://example.com/books/manual.pdf"));

    // Ingest the staged pages, then re-crawl the same PDF URL: the page
    // fragment must normalize away and the existing source URL must skip it.
    let cart_dir = tmp.path().join("cart");
    let inserted = with_empty_embedding_keys(|| ingest::ingest_path(&out, &cart_dir, None)).unwrap();
    assert!(inserted > 0, "pdf rows should ingest into cartridge");
    let out2 = tmp.path().join("crawl2.jsonl");
    let mut opts2 = crawl_opts(out2.clone());
    opts2.cartridge = Some(cart_dir);
    opts2.skip_existing = true;
    opts2.cache_dir = Some(tmp.path().to_path_buf());
    let summary2 = crawl::crawl_url_with_fetcher(seed, &opts2, &fetcher, None).unwrap();
    assert_eq!(summary2.kept_docs, 0);
    let rejected = std::fs::read_to_string(opts2.rejected_path()).unwrap();
    assert!(
        rejected.contains("existing_source_url"),
        "expected existing_source_url skip, got: {}",
        rejected
    );
}

fn add_signed_pair(
    items: &mut Vec<NewBead>,
    doc_key: &str,
    title: &str,
    year: i32,
    vector: Vec<f32>,
) {
    let mut neg = vector.clone();
    for x in &mut neg {
        *x = -*x;
    }
    add_doc(items, doc_key, title, Some(year), vec![vector]);
    add_doc(
        items,
        &format!("neg_{}", doc_key),
        &format!("Neg {}", title),
        Some(year),
        vec![neg],
    );
}

fn build_frontier_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("frontier_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_signed_pair(&mut items, "pole_a", "Pole A", 2000, unit(0));
    add_signed_pair(&mut items, "pole_b", "Pole B", 2001, unit(1));
    add_signed_pair(&mut items, "pole_c", "Pole C", 2002, unit(2));
    add_signed_pair(
        &mut items,
        "multi3",
        "Multi Three",
        2003,
        vec![0.32, 0.30, 0.26, 0.0, 0.0, 0.0, 0.0, 0.85],
    );
    add_signed_pair(
        &mut items,
        "multi2",
        "Multi Two",
        2004,
        vec![0.30, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.91],
    );
    add_signed_pair(&mut items, "clone_a", "Clone A", 2005, unit(0));
    add_signed_pair(
        &mut items,
        "same_cluster",
        "Same Cluster",
        2006,
        mixture(&[(0, 0.5), (3, 0.5)]),
    );
    add_signed_pair(&mut items, "wall_doc", "Wall Doc", 2007, unit(7));
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

#[test]
fn sharp_frontier_surfaces_multi_pole_intersections_with_provenance() {
    let (_tmp, dir) = build_frontier_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data();
    let lens = frontier::crystal_from_docs(
        data,
        &[("pole_a", 1.0), ("pole_b", 1.0), ("pole_c", 1.0)],
    )
    .unwrap();
    let report = frontier::sharp_frontier(data, &lens, 20);
    assert!(!report.fallback, "distant pole lens must not fall back");
    assert!(report.multi_pole);
    let m3 = report
        .hits
        .iter()
        .find(|h| h.doc_key == "multi3")
        .expect("three-pole intersection missing");
    assert_eq!(m3.independent_poles, 3);
    assert_eq!(m3.poles.len(), 3);
    let labels: BTreeSet<&str> = m3.poles.iter().map(|p| p.label.as_str()).collect();
    assert_eq!(labels, BTreeSet::from(["Pole A", "Pole B", "Pole C"]));
    for p in &m3.poles {
        assert!(p.bead_id.is_some(), "provenance must carry constituent bead");
        assert!(p.score > 0.20 && p.score < 0.45);
    }
    let m2 = report
        .hits
        .iter()
        .find(|h| h.doc_key == "multi2")
        .expect("two-pole intersection missing");
    assert_eq!(m2.independent_poles, 2);
    assert_eq!(m2.poles.len(), 2);
    assert!(m2.poles.iter().all(|p| p.label != "Pole C"));
    for rejected in ["clone_a", "same_cluster", "wall_doc", "pole_a", "neg_multi3"] {
        assert!(
            !report.hits.iter().any(|h| h.doc_key == rejected),
            "{} must not surface on sharp frontier",
            rejected
        );
    }

    let mut engine = Engine::open(&dir).unwrap();
    let res = engine
        .execute("?(@\"Pole A\" + @\"Pole B\" + @\"Pole C\")")
        .unwrap();
    let crystal = match res {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected probe crystal, got {:?}", other),
    };
    assert!(crystal.is_probe);
    assert!(
        crystal.witnesses.iter().any(|w| w.doc_key == "multi3"
            && w.provenance.iter().any(|p| p.contains("Pole A"))),
        "frontier crystal must carry provenance witnesses: {:?}",
        crystal.witnesses
    );
    let card = glas::repl::render_value_lines(
        &Value::Crystal(crystal),
        engine.data(),
        engine.law,
        false,
    )
    .join("\n");
    assert!(card.contains("sharp frontier"), "{}", card);
    assert!(card.contains("Pole A"), "{}", card);
}

#[test]
fn sharp_frontier_falls_back_for_single_or_same_cluster_poles() {
    let (_tmp, dir) = build_frontier_fixture();
    let mut engine = Engine::open(&dir).unwrap();
    let data = engine.data();
    let single = frontier::crystal_from_docs(data, &[("pole_a", 1.0)]).unwrap();
    let report = frontier::sharp_frontier(data, &single, 10);
    assert!(report.fallback);
    assert!(!report.multi_pole);
    assert!(report.hits.is_empty());

    let same_cluster =
        frontier::crystal_from_docs(data, &[("pole_a", 1.0), ("same_cluster", 1.0)])
            .unwrap();
    let report2 = frontier::sharp_frontier(data, &same_cluster, 10);
    assert!(report2.fallback, "same-cluster poles must fall back");
    assert!(report2.hits.is_empty());

    let res = engine.execute("?@\"Pole A\"").unwrap();
    let c = match res {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected fallback probe, got {:?}", other),
    };
    assert!(c.is_probe);
    assert!(
        c.witnesses.iter().all(|w| w.provenance.is_empty()),
        "single-pole fallback should keep ordinary boundary probe"
    );
}

#[test]
fn frontier_amputates_negated_and_subtracted_poles() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("frontier_neg");
    let mut items: Vec<NewBead> = Vec::new();
    add_signed_pair(&mut items, "pole_a", "Pole A", 2000, unit(0));
    add_signed_pair(&mut items, "pole_b", "Pole B", 2001, unit(1));
    add_signed_pair(&mut items, "pole_c", "Pole C", 2002, unit(2));
    add_signed_pair(
        &mut items,
        "ab_top",
        "AB Top",
        2003,
        vec![0.40, 0.40, 0.0, 0.0, 0.0, 0.0, 0.0, 0.82],
    );
    add_signed_pair(
        &mut items,
        "multi3",
        "Multi Three",
        2004,
        vec![0.32, 0.30, 0.26, 0.0, 0.0, 0.0, 0.0, 0.85],
    );
    add_signed_pair(
        &mut items,
        "multi2",
        "Multi Two",
        2005,
        vec![0.30, 0.28, 0.0, 0.0, 0.0, 0.0, 0.0, 0.91],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    let data = engine.data();

    let baseline = frontier::crystal_from_docs(
        data,
        &[("pole_a", 1.0), ("pole_b", 1.0), ("pole_c", 1.0)],
    )
    .unwrap();
    let base_report = frontier::sharp_frontier(data, &baseline, 10);
    assert_eq!(base_report.hits[0].doc_key, "ab_top");
    assert!(base_report.hits.iter().any(|h| h.doc_key == "multi3"));

    // Explicit core.neg pole must be removed from analyzed groups and its
    // territory suppressed by sharp_frontier.
    let mut neg_lens = baseline.clone();
    neg_lens.core.neg.push(WeightedVec {
        vec: data.centroids.get("pole_a").unwrap().vector.clone(),
        weight: 1.0,
        doc_key: Some("pole_a".to_string()),
    });
    let neg_poles = frontier::analyze_lens(data, &neg_lens);
    assert_eq!(neg_poles.groups.len(), 2);
    assert!(neg_poles
        .groups
        .iter()
        .all(|g| g.doc_key.as_deref() != Some("pole_a")));
    assert!(!neg_poles.neg_vectors.is_empty());
    let neg_report = frontier::sharp_frontier(data, &neg_lens, 10);
    assert!(neg_report.hits.iter().all(|h| h.doc_key != "ab_top"));
    assert_eq!(neg_report.hits[0].doc_key, "multi3");

    // Algebra subtraction (`me - pole_A`) populates guard/excluded territory;
    // `?me` and `?(me - pole_A)` must no longer produce the same top hit.
    let lens = match engine
        .execute("@\"Pole A\" + @\"Pole B\" + @\"Pole C\" - @\"Pole A\"")
        .unwrap()
    {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected lens crystal, got {:?}", other),
    };
    let data = engine.data();
    let sub_poles = frontier::analyze_lens(data, &lens);
    assert!(sub_poles
        .groups
        .iter()
        .all(|g| g.doc_key.as_deref() != Some("pole_a")));
    assert_eq!(sub_poles.groups.len(), 2);
    assert!(!sub_poles.neg_vectors.is_empty());
    let sub_report = frontier::sharp_frontier(data, &lens, 10);
    assert_eq!(sub_report.hits[0].doc_key, "multi3");
    assert!(sub_report.hits.iter().all(|h| h.doc_key != "ab_top"));

    let base_probe = match engine
        .execute("?(@\"Pole A\" + @\"Pole B\" + @\"Pole C\")")
        .unwrap()
    {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected probe crystal, got {:?}", other),
    };
    assert_eq!(base_probe.witnesses[0].doc_key, "ab_top");
    let sub_probe = match engine
        .execute("?(@\"Pole A\" + @\"Pole B\" + @\"Pole C\" - @\"Pole A\")")
        .unwrap()
    {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected probe crystal, got {:?}", other),
    };
    assert_eq!(sub_probe.witnesses[0].doc_key, "multi3");
}

#[test]
fn chained_subtraction_preserves_guards_and_suppresses_both_territories() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("chained_guard");
    let mut items: Vec<NewBead> = Vec::new();
    add_signed_pair(&mut items, "pole_a", "Pole A", 2000, unit(0));
    add_signed_pair(&mut items, "pole_b", "Pole B", 2001, unit(1));
    add_signed_pair(&mut items, "pole_c", "Pole C", 2002, unit(2));
    add_signed_pair(&mut items, "pole_d", "Pole D", 2003, unit(3));
    // Strongly aligned with the territory of Pole B while still resonating
    // with the surviving poles A and D.
    add_signed_pair(
        &mut items,
        "b_territory",
        "B Territory",
        2004,
        vec![0.34, 0.40, 0.0, 0.34, 0.0, 0.0, 0.0, 0.76],
    );
    // Same for Pole C.
    add_signed_pair(
        &mut items,
        "c_territory",
        "C Territory",
        2005,
        vec![0.34, 0.0, 0.40, 0.34, 0.0, 0.0, 0.0, 0.76],
    );
    // Survives removal of B and C; should become the frontier winner.
    add_signed_pair(
        &mut items,
        "ad_top",
        "AD Top",
        2006,
        vec![0.34, 0.0, 0.0, 0.33, 0.0, 0.0, 0.0, 0.88],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();

    let baseline = {
        let data = engine.data();
        frontier::crystal_from_docs(
            data,
            &[
                ("pole_a", 1.0),
                ("pole_b", 1.0),
                ("pole_c", 1.0),
                ("pole_d", 1.0),
            ],
        )
        .unwrap()
    };
    let base_report = frontier::sharp_frontier(engine.data(), &baseline, 10);
    assert!(base_report
        .hits
        .iter()
        .any(|h| h.doc_key == "b_territory"));
    assert!(base_report
        .hits
        .iter()
        .any(|h| h.doc_key == "c_territory"));
    assert_ne!(base_report.hits[0].doc_key, "ad_top");

    let expr = r#"(((@"Pole A" + @"Pole B" + @"Pole C" + @"Pole D") - @"Pole B") - @"Pole C")"#;
    let lens = match engine.execute(expr).unwrap() {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected crystal, got {:?}", other),
    };
    let guard_docs: Vec<String> = lens
        .core
        .guard
        .iter()
        .filter_map(|w| w.doc_key.clone())
        .collect();
    assert!(
        guard_docs.iter().any(|d| d == "pole_b"),
        "chained subtraction must retain Pole B guard: {:?}",
        guard_docs
    );
    assert!(
        guard_docs.iter().any(|d| d == "pole_c"),
        "chained subtraction must add Pole C guard: {:?}",
        guard_docs
    );

    let data = engine.data();
    let poles = frontier::analyze_lens(data, &lens);
    let group_docs: Vec<String> = poles
        .groups
        .iter()
        .filter_map(|g| g.doc_key.clone())
        .collect();
    assert_eq!(group_docs.len(), 2, "groups: {:?}", group_docs);
    assert!(group_docs.iter().any(|d| d == "pole_a"));
    assert!(group_docs.iter().any(|d| d == "pole_d"));
    assert!(!poles.neg_vectors.is_empty());

    let report = frontier::sharp_frontier(data, &lens, 10);
    assert_eq!(
        report.hits[0].doc_key, "ad_top",
        "B/C territory must be suppressed by retained guards: {:?}",
        report.hits
    );
    let top_score = report.hits[0].score;
    for hit in &report.hits {
        if hit.doc_key == "b_territory" || hit.doc_key == "c_territory" {
            assert!(
                hit.score < top_score,
                "{} should be penalized below ad_top: {} vs {}",
                hit.doc_key,
                hit.score,
                top_score
            );
        }
    }

    let probe_expr = format!("?{}", expr);
    let probe = match engine.execute(&probe_expr).unwrap() {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected probe crystal, got {:?}", other),
    };
    assert_eq!(
        probe.witnesses[0].doc_key, "ad_top",
        "Sharp Frontier probe must suppress B and C territory: {:?}",
        probe.witnesses
    );
}

fn build_reader_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("reader_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_doc(
        &mut items,
        "reading_doc",
        "Reading Doc",
        Some(2000),
        vec![unit(0)],
    );
    add_signed_pair(&mut items, "interleaved", "Interleaved", 2001, unit(7));
    items.push(NewBead {
        doc_key: "reading_doc".to_string(),
        title: "Reading Doc".to_string(),
        section: "Section 2".to_string(),
        year: Some(2000),
        source_url: "test://reading_doc/1".to_string(),
        snippet: "Reading Doc excerpt 2".to_string(),
        full_text: "Reading Doc passage 2 with enough words to look like a real bead."
            .to_string(),
        model: "test".to_string(),
        vector: unit(1),
    });
    add_doc(
        &mut items,
        "neg_e0",
        "Neg E0",
        Some(2002),
        vec![unit(0).iter().map(|x| -*x).collect()],
    );
    add_doc(
        &mut items,
        "neg_e1",
        "Neg E1",
        Some(2003),
        vec![unit(1).iter().map(|x| -*x).collect()],
    );
    add_signed_pair(&mut items, "p1", "Pole One", 2004, unit(2));
    add_signed_pair(&mut items, "p2", "Pole Two", 2005, unit(3));
    add_signed_pair(
        &mut items,
        "cand_zero",
        "Candidate Zero",
        2006,
        vec![0.935, 0.0, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0],
    );
    add_signed_pair(
        &mut items,
        "cand_one",
        "Candidate One",
        2007,
        vec![0.0, 0.935, 0.25, 0.25, 0.0, 0.0, 0.0, 0.0],
    );
    add_signed_pair(
        &mut items,
        "bridge_doc",
        "Bridge Doc",
        2008,
        vec![0.44, 0.0, 0.44, 0.0, 0.0, 0.0, 0.0, 0.78],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

fn open_reader_engine(dir: &Path) -> Engine {
    let mut engine = Engine::open(dir).unwrap();
    engine.execute("let me").unwrap();
    engine.execute("me += @\"Pole One\"").unwrap();
    engine.execute("me += @\"Pole Two\"").unwrap();
    engine
}

#[test]
fn living_periphery_tracks_nonconsecutive_beads_modes_and_diffs() {
    let (_tmp, dir) = build_reader_fixture();
    let engine = open_reader_engine(&dir);
    let data = engine.data();
    let active_ids = data.doc_bead_ids("reading_doc");
    assert_eq!(active_ids.len(), 2);
    assert_ne!(
        active_ids[0] + 1,
        active_ids[1],
        "fixture must have non-consecutive bead ids: {:?}",
        active_ids
    );
    let lens = frontier::crystal_from_docs(data, &[("p1", 1.0), ("p2", 1.0)]).unwrap();
    let h0 = frontier::living_periphery(data, &lens, active_ids[0], PeripheryMode::Horizon, 5);
    assert_eq!(
        h0.hits.first().map(|h| h.doc_key.as_str()),
        Some("cand_zero"),
        "horizon at bead 0: {:?}",
        h0.hits
    );
    let h1 = frontier::living_periphery(data, &lens, active_ids[1], PeripheryMode::Horizon, 5);
    assert_eq!(
        h1.hits.first().map(|h| h.doc_key.as_str()),
        Some("cand_one"),
        "horizon at bead 1: {:?}",
        h1.hits
    );
    assert_ne!(
        h0.hits[0].best_bead_id, h1.hits[0].best_bead_id,
        "periphery target bead must follow active bead"
    );
    let bridge =
        frontier::living_periphery(data, &lens, active_ids[0], PeripheryMode::Bridge, 5);
    assert_eq!(
        bridge.hits.first().map(|h| h.doc_key.as_str()),
        Some("bridge_doc"),
        "bridge mode should prefer cross-pole jump: {:?}",
        bridge.hits
    );
    assert_ne!(
        h0.hits[0].doc_key, bridge.hits[0].doc_key,
        "horizon and bridge modes must differ meaningfully"
    );
    assert!(bridge.hits[0]
        .poles
        .iter()
        .any(|p| p.label == "Pole One" || p.label == "Pole Two"));

    let mut next = h0.hits.clone();
    next.clear();
    let mut new_hit = bridge.hits[0].clone();
    new_hit.doc_key = "brand_new".to_string();
    next.push(new_hit);
    let dropped = frontier::diff_periphery(&h0.hits, &mut next);
    assert!(next[0].diff_added, "new link must carry + marker");
    assert!(
        dropped.iter().any(|h| h.doc_key == "cand_zero"),
        "dropped link must be reported: {:?}",
        dropped
    );
}

fn build_delta_fixture() -> (tempfile::TempDir, PathBuf) {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("delta_canon");
    let mut items: Vec<NewBead> = Vec::new();
    add_signed_pair(&mut items, "pa", "Pole A", 2000, unit(0));
    add_signed_pair(&mut items, "pb", "Pole B", 2001, unit(1));
    add_signed_pair(&mut items, "beacon", "Beacon Wall", 2002, unit(2));
    add_signed_pair(
        &mut items,
        "unlocked",
        "Unlocked Frontier",
        2003,
        vec![0.30, 0.0, 0.28, 0.90, 0.0, 0.0, 0.0, 0.0],
    );
    Cartridge::create(&dir, &items, &[]).unwrap();
    (tmp, dir)
}

#[test]
fn what_if_delta_previews_new_frontier_and_unlocked_wall_docs() {
    let (_tmp, dir) = build_delta_fixture();
    let engine = Engine::open(&dir).unwrap();
    let data = engine.data();
    let lens = frontier::crystal_from_docs(data, &[("pa", 1.0), ("pb", 1.0)]).unwrap();
    let base = frontier::sharp_frontier(data, &lens, 20);
    assert!(
        !base.hits.iter().any(|h| h.doc_key == "unlocked"),
        "unlocked doc should not be frontier before adding beacon"
    );
    let beacon_id = data.doc_bead_ids("beacon")[0];
    let delta = frontier::what_if_delta(data, &lens, &[beacon_id]);
    assert!(
        delta.new_frontier_count >= 1,
        "what-if should surface a new frontier intersection: {:?}",
        delta
    );
    assert!(
        delta
            .new_frontier
            .iter()
            .any(|h| h.doc_key == "unlocked"),
        "unlocked doc missing from preview: {:?}",
        delta.new_frontier
    );
    assert!(
        delta.wall_unlocked_count >= 1,
        "wall unlock preview missing: {:?}",
        delta
    );
    assert_eq!(engine.export_symbol_state(), engine.persistent_symbol_state().unwrap());
}

#[test]
fn grid_read_buffer_wraps_to_78_columns_and_tracks_bead_jumps() {
    let (_tmp, dir) = build_reader_fixture();
    let engine = open_reader_engine(&dir);
    let ids = engine.data().doc_bead_ids("reading_doc");
    let first = ids[0];
    let second = ids[1];
    let mut read = grid::ReadBuffer::build(&engine, "reading_doc", first, 160).unwrap();
    assert_eq!(read.target_bead, first);
    assert_eq!(read.scroll_line, *read.bead_starts.get(&first).unwrap());
    assert!(
        read.lines
            .iter()
            .all(|line| line.text.chars().count() <= 78),
        "read view must wrap text to <= 78 columns"
    );
    assert_eq!(grid::read_wrap_width(160), 78);
    assert_eq!(grid::read_wrap_width(40), 34);
    read.jump_bead(1, 1);
    assert_eq!(read.target_bead, second);
    assert_eq!(read.scroll_line, *read.bead_starts.get(&second).unwrap());
    let long = "word ".repeat(60);
    assert!(grid::wrap_read_paragraph(&long, 78)
        .iter()
        .all(|l| l.chars().count() <= 78));
}

#[test]
fn grid_spatial_compiles_noncommutatively_and_matches_textual_engine() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let mut board = Board::new("spatial");
    board.put(Pos::new(0, 1), Cell::source(r#"@"Alpha One""#));
    board.put(Pos::new(1, 1), Cell::Wire);
    board.put(Pos::new(2, 1), Cell::Wire);
    board.put(Pos::new(3, 1), Cell::operator(GridOp::Add));
    board.put(Pos::new(3, -1), Cell::source(r#"@"Alpha Two""#));
    board.put(Pos::new(3, 0), Cell::Wire);
    board.put(Pos::new(4, 1), Cell::Wire);
    board.put(Pos::new(5, 1), Cell::Wire);
    board.put(Pos::new(6, 1), Cell::operator(GridOp::Horizon));
    board.put(Pos::new(6, 0), Cell::source(r#"@"Beta One""#));
    board.put(Pos::new(7, 1), Cell::Sink);

    let ev = grid::evaluate_board(&mut engine, &board);
    assert!(ev.cycle_cells.is_empty());
    let add = ev.cell(Pos::new(3, 1)).unwrap();
    assert_eq!(
        add.compiled,
        r#"@"Alpha One" + @"Alpha Two""#,
        "binary + must take L from West and R from North"
    );
    let sink = ev.cell(Pos::new(7, 1)).unwrap();
    assert_eq!(
        sink.compiled,
        r#"(@"Alpha One" + @"Alpha Two") >> @"Beta One""#
    );
    assert!(sink.error.is_none(), "sink error: {:?}", sink.error);

    let textual = match engine
        .execute(r#"(@"Alpha One" + @"Alpha Two") >> @"Beta One""#)
        .unwrap()
    {
        RunResult::Value(Value::Crystal(c)) => c,
        other => panic!("expected textual crystal, got {:?}", other),
    };
    let spatial = match sink.value.as_ref().unwrap() {
        Value::Crystal(c) => c,
        other => panic!("expected spatial crystal, got {:?}", other),
    };
    assert_eq!(spatial.outcome, textual.outcome);
    let sw: Vec<usize> = spatial.witnesses.iter().map(|w| w.bead_id).collect();
    let tw: Vec<usize> = textual.witnesses.iter().map(|w| w.bead_id).collect();
    assert_eq!(sw, tw, "spatial and textual witnesses differ");
    let ss: Vec<u32> = spatial.witnesses.iter().map(|w| w.score.to_bits()).collect();
    let ts: Vec<u32> = textual.witnesses.iter().map(|w| w.score.to_bits()).collect();
    assert_eq!(ss, ts, "spatial and textual scores differ");

    // Reversing operands must reverse the non-commutative `>>` order.
    let mut swapped = Board::new("swapped");
    swapped.put(Pos::new(0, 0), Cell::source(r#"@"Beta One""#));
    swapped.put(Pos::new(1, 0), Cell::operator(GridOp::Horizon));
    swapped.put(Pos::new(1, -1), Cell::source(r#"@"Alpha One""#));
    swapped.put(Pos::new(2, 0), Cell::Sink);
    let ev2 = grid::evaluate_board(&mut engine, &swapped);
    let sink2 = ev2.cell(Pos::new(2, 0)).unwrap();
    assert_eq!(
        sink2.compiled,
        r#"@"Beta One" >> @"Alpha One""#
    );
    assert_ne!(sink.compiled, sink2.compiled);
}

#[test]
fn grid_cycle_detection_marks_cycle_without_hanging() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let mut board = Board::new("cycle");
    board.put(Pos::new(1, 1), Cell::operator(GridOp::Add));
    board.put(Pos::new(1, 0), Cell::source(r#"@"Alpha One""#));
    for pos in [
        Pos::new(2, 1),
        Pos::new(2, 2),
        Pos::new(1, 2),
        Pos::new(0, 2),
        Pos::new(0, 1),
    ] {
        board.put(pos, Cell::Wire);
    }
    let ev = grid::evaluate_board(&mut engine, &board);
    assert!(ev.cycle_cells.contains(&Pos::new(1, 1)));
    let op = ev.cell(Pos::new(1, 1)).unwrap();
    assert!(
        op.error.as_deref().unwrap_or("").contains("cycle"),
        "cycle error missing: {:?}",
        op.error
    );
}

#[test]
fn grid_stepper_modes_and_pointer_step() {
    let (_tmp, dir) = build_reader_fixture();
    let mut engine = Engine::open(&dir).unwrap();
    let ids = engine.data().doc_bead_ids("reading_doc");
    assert!(ids.len() >= 2);

    // beads mode
    let mut board = Board::new("beads");
    board.put(Pos::new(0, 0), Cell::source(r#"@"Reading Doc""#));
    board.put(Pos::new(1, 0), Cell::stepper(StepperMode::Beads));
    board.put(Pos::new(2, 0), Cell::Sink);
    let ev0 = grid::evaluate_board(&mut engine, &board);
    let sink0 = ev0.cell(Pos::new(2, 0)).unwrap().clone();
    assert_eq!(sink0.top_bead, Some(ids[0]));
    assert_eq!(sink0.compiled, format!("${}", ids[0]));
    assert!(sink0.info.as_deref().unwrap_or("").starts_with("beads 1/"));
    assert!(board.step_stepper_at(Pos::new(1, 0), 1));
    let ev1 = grid::evaluate_board(&mut engine, &board);
    let sink1 = ev1.cell(Pos::new(2, 0)).unwrap().clone();
    assert_eq!(sink1.top_bead, Some(ids[1]));
    assert_eq!(sink1.compiled, format!("${}", ids[1]));
    assert!(board.step_stepper_at(Pos::new(1, 0), -1));
    let ev_back = grid::evaluate_board(&mut engine, &board);
    assert_eq!(ev_back.cell(Pos::new(2, 0)).unwrap().top_bead, Some(ids[0]));

    // poles mode and neighbors mode with a symbol
    let mut engine = open_reader_engine(&dir);
    let mut board = Board::new("poles");
    board.put(Pos::new(0, 0), Cell::source("me"));
    board.put(Pos::new(1, 0), Cell::stepper(StepperMode::Poles));
    board.put(Pos::new(2, 0), Cell::Sink);
    let ev = grid::evaluate_board(&mut engine, &board);
    let pole0 = ev.cell(Pos::new(2, 0)).unwrap().clone();
    assert!(pole0.info.as_deref().unwrap_or("").starts_with("poles 1/"));
    assert!(pole0.top_bead.is_some());
    board.step_stepper_at(Pos::new(1, 0), 1);
    let ev_next = grid::evaluate_board(&mut engine, &board);
    let pole1 = ev_next.cell(Pos::new(2, 0)).unwrap().clone();
    assert_ne!(pole0.compiled, pole1.compiled, "poles stepper must advance");

    let mut board = Board::new("neighbors");
    board.put(Pos::new(0, 0), Cell::source(r#"@"Reading Doc""#));
    board.put(Pos::new(1, 0), Cell::stepper(StepperMode::Neighbors));
    board.put(Pos::new(2, 0), Cell::Sink);
    let ev = grid::evaluate_board(&mut engine, &board);
    let n0 = ev.cell(Pos::new(2, 0)).unwrap().clone();
    assert!(n0.info.as_deref().unwrap_or("").starts_with("neighbors 1/"));
    assert!(n0.top_bead.is_some());
    board.step_stepper_at(Pos::new(1, 0), 1);
    let ev_next = grid::evaluate_board(&mut engine, &board);
    let n1 = ev_next.cell(Pos::new(2, 0)).unwrap().clone();
    assert_ne!(n0.compiled, n1.compiled, "neighbors stepper must advance");
}

#[test]
fn grid_frontier_dispenser_and_two_independent_pointers() {
    let (_tmp, dir) = build_reader_fixture();
    let mut engine = open_reader_engine(&dir);
    // Frontier dispenser: [me] - [?] - [»] - [◉]
    let mut board = Board::new("frontier");
    board.put(Pos::new(0, 0), Cell::source("me"));
    board.put(Pos::new(1, 0), Cell::operator(GridOp::Probe));
    board.put(Pos::new(2, 0), Cell::stepper(StepperMode::Witnesses));
    board.put(Pos::new(3, 0), Cell::Sink);
    let ev = grid::evaluate_board(&mut engine, &board);
    let sink = ev.cell(Pos::new(3, 0)).unwrap().clone();
    assert!(sink.error.is_none(), "{:?}", sink.error);
    assert!(
        sink.info.as_deref().unwrap_or("").starts_with("witnesses 1/"),
        "frontier stepper info missing: {:?}",
        sink.info
    );
    assert!(sink.compiled.starts_with('$'), "stepper emits bead operand");
    let first = sink.top_bead.expect("frontier hit");
    board.step_stepper_at(Pos::new(2, 0), 1);
    let ev2 = grid::evaluate_board(&mut engine, &board);
    let second = ev2.cell(Pos::new(3, 0)).unwrap().top_bead.expect("second hit");
    assert_ne!(first, second, "witness stepper must advance frontier hits");

    // Two independent pointers feeding >>: doc beads (left) and symbol poles (top).
    let mut two = Board::new("two");
    two.put(Pos::new(0, 0), Cell::source(r#"@"Reading Doc""#));
    two.put(Pos::new(1, 0), Cell::stepper(StepperMode::Beads));
    two.put(Pos::new(2, 0), Cell::operator(GridOp::Horizon));
    two.put(Pos::new(1, -1), Cell::source("me"));
    two.put(Pos::new(2, -1), Cell::stepper(StepperMode::Poles));
    two.put(Pos::new(3, 0), Cell::Sink);
    let ev = grid::evaluate_board(&mut engine, &two);
    let before = ev.cell(Pos::new(3, 0)).unwrap().clone();
    assert!(before.error.is_none(), "{:?}", before.error);
    // Step left pointer only.
    two.step_stepper_at(Pos::new(1, 0), 1);
    let ev_left = grid::evaluate_board(&mut engine, &two);
    let after_left = ev_left.cell(Pos::new(3, 0)).unwrap().clone();
    assert_ne!(before.compiled, after_left.compiled);
    // Step top pointer only.
    two.step_stepper_at(Pos::new(2, -1), 1);
    let ev_both = grid::evaluate_board(&mut engine, &two);
    let after_both = ev_both.cell(Pos::new(3, 0)).unwrap().clone();
    assert_ne!(after_left.compiled, after_both.compiled);
    // Tick both simultaneously.
    assert_eq!(two.tick_all_steppers(), 2);
    let ev_tick = grid::evaluate_board(&mut engine, &two);
    assert!(ev_tick.cell(Pos::new(3, 0)).unwrap().error.is_none());
}

#[test]
fn grid_board_save_load_live_edit_and_cycle_prevention() {
    let tmp = tempfile::tempdir().unwrap();
    let (_tmp2, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let mut board = Board::new("demo");
    board.put(Pos::new(0, 0), Cell::source(r#"@"Alpha One""#));
    board.put(Pos::new(1, 0), Cell::operator(GridOp::Add));
    board.put(Pos::new(1, -1), Cell::source(r#"@"Alpha Two""#));
    board.put(Pos::new(2, 0), Cell::Sink);
    let path = grid::save_board(tmp.path(), &board).unwrap();
    assert!(path.ends_with("boards/demo.json"));
    let loaded = grid::load_board(tmp.path(), "demo").unwrap();
    assert_eq!(loaded, board);
    assert!(grid::list_boards(tmp.path()).unwrap().contains(&"demo".to_string()));

    let ev = grid::evaluate_board(&mut engine, &board);
    let plus = ev.cell(Pos::new(2, 0)).unwrap().clone();
    board.put(Pos::new(1, 0), Cell::operator(GridOp::Sub));
    let ev2 = grid::evaluate_board(&mut engine, &board);
    let minus = ev2.cell(Pos::new(2, 0)).unwrap().clone();
    assert_ne!(plus.compiled, minus.compiled);
    assert!(plus.compiled.contains('+'));
    assert!(minus.compiled.contains('-'));
    board.rotate_at(Pos::new(1, 0));
    let ev_rot = grid::evaluate_board(&mut engine, &board);
    // Rotation changes input ports: with default no direct drivers at rotated ports,
    // the cell becomes incomplete rather than silently using the old orientation.
    assert!(ev_rot
        .cell(Pos::new(1, 0))
        .map(|e| e.compiled.is_empty() || e.error.is_some())
        .unwrap_or(true));
}

#[test]
fn cli_repl_plain_and_non_tty_fallback_use_line_repl() {
    let (_tmp, dir) = build_general();
    let exe = env!("CARGO_BIN_EXE_glas");
    for args in [
        vec![
            "--cartridge".to_string(),
            dir.to_string_lossy().to_string(),
            "repl".to_string(),
            "--plain".to_string(),
        ],
        vec![
            "--cartridge".to_string(),
            dir.to_string_lossy().to_string(),
            "repl".to_string(),
        ],
        vec![
            "--cartridge".to_string(),
            dir.to_string_lossy().to_string(),
        ],
    ] {
        let mut child = std::process::Command::new(exe)
            .args(&args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn glas");
        {
            use std::io::Write;
            child
                .stdin
                .as_mut()
                .unwrap()
                .write_all(b":quit\n")
                .unwrap();
        }
        let out = child.wait_with_output().unwrap();
        assert!(
            out.status.success(),
            "cli failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(stdout.contains("Glasperlenspiel"), "{}", stdout);
        assert!(
            !stdout.contains("\x1b[?1049h"),
            "piped/non-tty or --plain must not enter alternate screen"
        );
    }
}

fn witness_score_for_doc(c: &Crystal, doc_key: &str) -> Option<f32> {
    c.witnesses
        .iter()
        .find(|w| w.doc_key == doc_key)
        .map(|w| w.score)
}

#[test]
fn append_beads_is_crash_safe_and_open_recovers_uncommitted_vector_tail() {
    let (_tmp, dir) = build_general();
    let cart = Cartridge::open(&dir).unwrap();
    let n = cart.data.len();
    let dim = cart.data.dim;
    let vec_path = dir.join("vectors.f16");
    let orig_bytes = std::fs::metadata(&vec_path).unwrap().len();
    let appended = NewBead {
        doc_key: "append_fail".to_string(),
        title: "Append Fail".to_string(),
        section: "Lead".to_string(),
        year: Some(2026),
        source_url: "test://append_fail".to_string(),
        snippet: "append fail".to_string(),
        full_text: "append fail full text".to_string(),
        model: "test".to_string(),
        vector: unit(4),
    };

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&vec_path).unwrap().permissions();
        perms.set_mode(0o444);
        std::fs::set_permissions(&vec_path, perms).unwrap();
    }
    let err = cart.append_beads(&[appended.clone()], &[]);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = std::fs::metadata(&vec_path).unwrap().permissions();
        perms.set_mode(0o644);
        std::fs::set_permissions(&vec_path, perms).unwrap();
        assert!(err.is_err(), "read-only vectors.f16 must reject append");
    }
    drop(err);
    assert_eq!(std::fs::metadata(&vec_path).unwrap().len(), orig_bytes);
    let fresh = Cartridge::open(&dir).unwrap();
    assert_eq!(fresh.data.len(), n, "failed append must not add SQLite rows");

    // Simulate a crash after vectors were flushed but before SQLite commit:
    // extra trailing f16 data must be truncated on open, keeping cartridge valid.
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .append(true)
            .open(&vec_path)
            .unwrap();
        f.write_all(&vec![0u8; dim * 2 * 2]).unwrap();
        f.sync_data().unwrap();
    }
    let recovered = Cartridge::open(&dir).unwrap();
    assert_eq!(recovered.data.len(), n);
    assert_eq!(
        std::fs::metadata(&vec_path).unwrap().len(),
        orig_bytes,
        "open must trim uncommitted vector tail"
    );
    recovered.append_beads(&[appended], &[]).unwrap();
    let reloaded = recovered.reload().unwrap();
    assert_eq!(reloaded.data.len(), n + 1);
    assert_eq!(
        reloaded.bead_full_text(n).unwrap(),
        "append fail full text"
    );
}

#[test]
fn snapshot_accumulation_updates_scoring_while_unmodified_sum_is_unchanged() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    let direct = eval_crystal(&mut engine, "@\"Alpha One\" + @\"Beta One\"");
    assert!(!direct.witnesses.is_empty());
    engine
        .execute("let X = @\"Alpha One\" + @\"Beta One\"")
        .unwrap();
    let unmodified = eval_crystal(&mut engine, "X");
    let direct_ids: Vec<(usize, u32)> = direct
        .witnesses
        .iter()
        .map(|w| (w.bead_id, w.score.to_bits()))
        .collect();
    let unmodified_ids: Vec<(usize, u32)> = unmodified
        .witnesses
        .iter()
        .map(|w| (w.bead_id, w.score.to_bits()))
        .collect();
    assert_eq!(
        unmodified_ids, direct_ids,
        "unmodified snapshot A+B must keep identical scoring"
    );

    engine.execute("X += @\"Gamma One\"").unwrap();
    let with_c = eval_crystal(&mut engine, "X");
    let old_c = witness_score_for_doc(&unmodified, "gamma_1").unwrap_or(0.0);
    let new_c = witness_score_for_doc(&with_c, "gamma_1").unwrap_or(0.0);
    assert!(
        new_c > old_c + 1e-4,
        "X += Doc C must visibly increase Doc C score: {} -> {}",
        old_c,
        new_c
    );
    assert!(
        with_c.core.sum_operands.len() == 2
            && with_c.core.sum_operands[0].sum_operands.len() == 2,
        "snapshot accumulation must preserve the original balanced tree"
    );

    engine.execute("X -= @\"Alpha One\"").unwrap();
    let with_minus = eval_crystal(&mut engine, "X");
    let old_a = witness_score_for_doc(&with_c, "alpha_1").unwrap_or(0.0);
    let new_a = witness_score_for_doc(&with_minus, "alpha_1").unwrap_or(0.0);
    assert!(
        new_a < old_a - 1e-4,
        "X -= Doc A must visibly reduce Doc A score: {} -> {}",
        old_a,
        new_a
    );
}

#[test]
fn copying_snapshot_symbol_includes_post_snapshot_poles() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();

    engine
        .execute("let part = @\"Alpha One\" + @\"Beta One\"")
        .unwrap();
    engine.execute("part += @\"Gamma One\"").unwrap();
    engine.execute("let copyx").unwrap();
    engine.execute("copyx += part").unwrap();
    let c_bead = engine.data().doc_bead_ids("gamma_1")[0];
    let copy_poles = engine.poles_for("copyx");
    assert!(
        copy_poles.iter().any(|p| p.bead_id == c_bead),
        "copyx must inherit poles accumulated after snapshot creation: {:?}",
        copy_poles
    );
    let evaluated = eval_crystal(&mut engine, "copyx");
    assert!(
        witness_score_for_doc(&evaluated, "gamma_1").unwrap_or(0.0) > 0.0,
        "accumulated Gamma One must contribute to copied snapshot evaluation"
    );
}

#[test]
fn let_snapshot_from_sharp_frontier_keeps_frontier_ranking_and_provenance() {
    let (_tmp, dir) = build_frontier_fixture();
    let mut engine = Engine::open(&dir).unwrap();
    let expr = "?(@\"Pole A\" + @\"Pole B\" + @\"Pole C\")";
    let direct = eval_crystal(&mut engine, expr);
    assert!(!direct.witnesses.is_empty());
    let direct_ranking: Vec<(String, usize, u32)> = direct
        .witnesses
        .iter()
        .map(|w| (w.doc_key.clone(), w.bead_id, w.score.to_bits()))
        .collect();
    assert!(
        direct.witnesses.iter().any(|w| !w.provenance.is_empty()),
        "direct Sharp Frontier witnesses must keep provenance"
    );
    let lens = frontier::crystal_from_docs(
        engine.data(),
        &[("pole_a", 1.0), ("pole_b", 1.0), ("pole_c", 1.0)],
    )
    .unwrap();
    let report = frontier::sharp_frontier(engine.data(), &lens, 4);
    assert_eq!(direct.witnesses[0].doc_key, report.hits[0].doc_key);
    assert!(!direct.core.pos.is_empty(), "Sharp Frontier crystal must populate core.pos");

    engine.execute(&format!("let X = {}", expr)).unwrap();
    let snap = eval_crystal(&mut engine, "X");
    assert!(!snap.witnesses.is_empty(), "let X = ?A must not be empty");
    assert_eq!(snap.witnesses[0].doc_key, direct.witnesses[0].doc_key);
    assert_eq!(
        snap.core
            .pos
            .iter()
            .filter_map(|w| w.doc_key.clone())
            .collect::<Vec<_>>(),
        direct
            .core
            .pos
            .iter()
            .filter_map(|w| w.doc_key.clone())
            .collect::<Vec<_>>()
    );
    let _ = direct_ranking;
}

#[test]
fn disjoint_year_intersections_return_empty_not_all_years() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let sum = eval_crystal(
        &mut engine,
        "(alpha_1 @ 1900) + (beta_1 @ 1910)",
    );
    assert_eq!(sum.core.year, Some((1910, 1900)));
    assert!(sum.witnesses.is_empty(), "disjoint + must match zero documents: {:?}", sum.witnesses);

    let harm = eval_crystal(
        &mut engine,
        "(alpha_1 @ 1900) & (beta_1 @ 1910)",
    );
    assert!(harm.witnesses.is_empty(), "disjoint & must match zero documents: {:?}", harm.witnesses);

    let br = eval_crystal(
        &mut engine,
        "bridge(alpha_1 @ 1900, beta_1 @ 1910)",
    );
    assert!(br.witnesses.is_empty(), "disjoint bridge must match zero documents: {:?}", br.witnesses);
}

#[test]
fn bridge_year_filter_is_symmetric() {
    let (_tmp, dir) = build_general();
    let mut engine = Engine::open(&dir).unwrap();
    let ab = eval_crystal(
        &mut engine,
        "bridge(alpha_1 @ 1900..1950, beta_1 @ 1910..1911)",
    );
    let ba = eval_crystal(
        &mut engine,
        "bridge(beta_1 @ 1910..1911, alpha_1 @ 1900..1950)",
    );
    assert_eq!(ab.core.year, Some((1910, 1911)));
    assert_eq!(ab.core.year, ba.core.year);
    let ab_rows: Vec<(String, usize, u32)> = ab
        .witnesses
        .iter()
        .map(|w| (w.doc_key.clone(), w.bead_id, w.score.to_bits()))
        .collect();
    let ba_rows: Vec<(String, usize, u32)> = ba
        .witnesses
        .iter()
        .map(|w| (w.doc_key.clone(), w.bead_id, w.score.to_bits()))
        .collect();
    assert_eq!(ab_rows, ba_rows, "bridge year filtering must be symmetric");
    assert!(
        ab.witnesses.iter().all(|w| w.year == Some(1910) || w.year == Some(1911) || w.year.is_none()),
        "bridge witnesses must respect intersected year range: {:?}",
        ab.witnesses
    );
}
