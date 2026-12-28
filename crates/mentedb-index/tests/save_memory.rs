//! What saving and opening the indexes needs in memory on top of the indexes
//! themselves. One test, alone in its process, so nothing else is counted.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use mentedb_index::manager::IndexManager;

struct Counting;
static HELD: AtomicUsize = AtomicUsize::new(0);
static MOST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        MOST.fetch_max(held, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Ordering::Relaxed);
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The most held while `work` runs, above what was held before.
fn extra<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let before = HELD.load(Ordering::Relaxed);
    MOST.store(before, Ordering::Relaxed);
    let out = work();
    (out, MOST.load(Ordering::Relaxed) - before)
}

#[test]
fn saving_holds_one_index_at_a_time() {
    const DIM: usize = 1024;
    let vector = |seed: usize| -> Vec<f32> {
        (0..DIM)
            .map(|i| (((seed * 31 + i * 17) % 97) as f32) / 97.0 - 0.5)
            .collect()
    };
    let index = IndexManager::default();
    for i in 0..600 {
        let node = mentedb_core::MemoryNode::new(
            mentedb_core::types::AgentId::nil(),
            mentedb_core::memory::MemoryType::Semantic,
            format!("note {i}"),
            vector(i),
        );
        index.index_memory(&node);
        index.passages.set(node.id, &[vector(i + 1000)]);
    }
    let dir = tempfile::tempdir().unwrap();
    let (saved, extra_saving) = extra(|| index.save(dir.path()));
    saved.unwrap();
    let size = |name: &str| std::fs::metadata(dir.path().join(name)).unwrap().len() as usize;
    let larger = size("hnsw.bin").max(size("passages.bin"));
    assert!(
        extra_saving < larger / 2 + (3 << 20),
        "saving needed {extra_saving} bytes more, the larger file has {larger}"
    );

    let held = HELD.load(Ordering::Relaxed);
    let (opened, most) = extra(|| IndexManager::load(dir.path()).unwrap());
    let kept = HELD.load(Ordering::Relaxed) - held;
    assert!(
        most < kept + larger / 4 + (3 << 20),
        "opening needed {most} bytes for an index of {kept}, the larger file has {larger}"
    );
    assert!(!opened.passages_outdated());
}
