use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use glas::cartridge::{Cartridge, NewBead};
use glas::engine::{Engine, RunResult};

struct CountingAlloc;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn dim() -> usize {
    8
}

fn add_doc(items: &mut Vec<NewBead>, dk: &str, title: &str, vec: Vec<f32>, chunks: usize) {
    for i in 0..chunks {
        items.push(NewBead {
            doc_key: dk.to_string(),
            title: title.to_string(),
            section: if i == 0 { "Lead".into() } else { format!("S{}", i + 1) },
            year: Some(1900 + i as i32),
            source_url: format!("test://{}", dk),
            snippet: format!("snippet {}", title),
            full_text: format!("{} chunk {}", title, i),
            model: "test".into(),
            vector: vec.clone(),
        });
    }
}

#[test]
fn solve_fixed_point_on_9000_beads_is_fast_without_per_bead_allocations() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("large_fp");
    let mut items = Vec::new();
    for i in 1..=5 {
        add_doc(
            &mut items,
            &format!("gamma_{}", i),
            &format!("Gamma {}", i),
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            23,
        );
    }
    for i in 0..395 {
        let mut v = vec![0.0f32; dim()];
        v[i % 2] = 1.0;
        let denom = (v[0] * v[0] + v[1] * v[1]).sqrt();
        for x in &mut v {
            *x /= denom;
        }
        add_doc(
            &mut items,
            &format!("d_{:03}", i),
            &format!("Doc {:03}", i),
            v,
            23,
        );
    }
    assert!(items.len() >= 9000);
    Cartridge::create(&dir, &items, &[]).unwrap();
    let mut engine = Engine::open(&dir).unwrap();
    engine.execute("let fp(x) = x & gamma_1").unwrap();

    ALLOCS.store(0, Ordering::SeqCst);
    let t0 = Instant::now();
    let res = engine.execute("solve fp(x) = x").unwrap();
    let elapsed = t0.elapsed();
    let allocs = ALLOCS.load(Ordering::SeqCst);
    eprintln!(
        "solve fixed-point: beads={} candidates~400 elapsed={:?} allocations={}",
        engine.data().len(),
        elapsed,
        allocs
    );
    match res {
        RunResult::Solved(report) => {
            assert!(
                report.solutions[0].label.starts_with("gamma_"),
                "expected gamma fixed point, got {:?}",
                report.solutions.iter().take(5).map(|s| &s.label).collect::<Vec<_>>()
            );
            assert!(report.solutions[0].score > 0.9);
        }
        other => panic!("expected solve report, got {:?}", other),
    }
    assert!(
        elapsed.as_secs_f64() < 5.0,
        "solve too slow in debug test: {:?}",
        elapsed
    );
    assert!(
        allocs < 500_000,
        "solve allocated per-bead ({} allocations for {} beads)",
        allocs,
        engine.data().len()
    );
}
