use std::{
    alloc::{GlobalAlloc, Layout, System},
    fs,
    hint::black_box,
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

use tcg_core::{SeatId, WorldState, random::Xoshiro256PlusPlus};
use tcg_pack::{
    DeckSpec, PackView,
    game_pack::{PackBytes, read_pack},
};

use tcg_riftbound::{
    duel::{Duel, DuelObservation, PriorityPrompt},
    movement::RouteRule,
    setup::{Opening, OpeningProgress},
};

type Match<'p> = Duel<'p, Xoshiro256PlusPlus>;

struct Counting;
static ENABLED: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static REQUESTED: AtomicUsize = AtomicUsize::new(0);

fn count(size: usize) {
    if ENABLED.load(Relaxed) {
        CALLS.fetch_add(1, Relaxed);
        REQUESTED.fetch_add(size, Relaxed);
    }
}

// SAFETY: The counters do not allocate. Every request is delegated to System
// with precisely the layout and pointer supplied by the caller.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        count(size);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn count_clone<T: Clone>(value: &T) -> (usize, usize) {
    CALLS.store(0, Relaxed);
    REQUESTED.store(0, Relaxed);
    ENABLED.store(true, Relaxed);
    let copy = black_box(value).clone();
    ENABLED.store(false, Relaxed);
    black_box(copy);
    (CALLS.load(Relaxed), REQUESTED.load(Relaxed))
}

fn timed_clone<T: Clone>(name: &str, value: &T) {
    const SAMPLES: usize = 9;
    const CLONES: usize = 8192;
    for _ in 0..64 {
        black_box(black_box(value).clone());
    }
    let mut samples = [0.0; SAMPLES];
    for sample in &mut samples {
        let mut copies = Vec::with_capacity(64);
        let mut elapsed = std::time::Duration::ZERO;
        for _ in 0..CLONES / copies.capacity() {
            let started = Instant::now();
            for _ in 0..copies.capacity() {
                copies.push(black_box(black_box(value).clone()));
            }
            elapsed += started.elapsed();
            copies.clear();
        }
        *sample = elapsed.as_secs_f64() * 1e6 / CLONES as f64;
    }
    samples.sort_by(f64::total_cmp);
    let (allocations, bytes) = count_clone(value);
    println!(
        "{name} clones_per_sample={CLONES} samples={SAMPLES} median_us={:.3} max_us={:.3} allocation_calls={allocations} requested_bytes={bytes} inline_bytes={}",
        samples[SAMPLES / 2],
        samples[SAMPLES - 1],
        size_of::<T>(),
    );
}

fn start<'p>(pack: &PackView<'p>, deck: &DeckSpec) -> Match<'p> {
    let a = SeatId::new(0).unwrap();
    let mut opening = Opening::new(
        pack,
        [deck, deck],
        Some(a),
        Xoshiro256PlusPlus::from_seed(1),
    )
    .unwrap();
    for _ in 0..2 {
        let OpeningProgress::Mulligan {
            actor, request_id, ..
        } = opening.advance()
        else {
            panic!("the opening must offer both mulligans");
        };
        opening.submit_mulligan(actor, request_id, &[]).unwrap();
    }
    Duel::from_opening(pack, opening.into_beginning().unwrap()).unwrap()
}

#[test]
#[ignore = "release baseline for real archived match clone and requested heap allocation"]
fn v136_release_duel_clone_baseline() {
    if let Some(path) = std::env::var_os("TCG_PERF_START_BARRIER") {
        let cutoff = Instant::now() + std::time::Duration::from_secs(20);
        while !std::path::Path::new(&path).exists() {
            assert!(
                Instant::now() < cutoff,
                "CPU-affinity launcher did not release the test"
            );
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
    let bytes = fs::read(std::env::var_os("TCG_RIFTBOUND_SETUP_PACK").unwrap()).unwrap();
    let mut aligned = PackBytes::with_capacity(bytes.len());
    aligned.extend_from_slice(&bytes);
    let pack = read_pack(&aligned).unwrap();
    let json: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../tcg_database/games/riftbound/decks/tournament/budapest-ornn.json"
    ))
    .unwrap();
    let deck: DeckSpec = serde_json::from_value(json["deck"].clone()).unwrap();
    let mut duel = start(&pack, &deck);
    timed_clone("world", duel.world());
    timed_clone("duel_beginning", &duel);
    assert_eq!(duel.capture_beginning().unwrap(), 0);
    duel.finish_beginning().unwrap();
    duel.channel(duel.turn().base_channel_limit(), 0).unwrap();
    duel.draw_for_turn().unwrap();
    duel.finish_draw().unwrap();
    assert!(matches!(
        duel.open_priority(|_, _| RouteRule::default(), &[])
            .unwrap(),
        PriorityPrompt::Choice { .. }
    ));
    timed_clone("duel_projected_main", &duel);
    println!(
        "duel_observation_inline_bytes={} world_inline_bytes={}",
        size_of::<DuelObservation<'static>>(),
        size_of::<WorldState>(),
    );
}
