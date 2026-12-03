use super::*;
use std::sync::atomic::AtomicU8;
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};

const TICK: Duration = Duration::from_millis(200);
const COLD: u8 = 150;
const NEVER: u64 = 600;
/// Ticks (wall time, 60 s) after which a page on the card the card never
/// heated is cold whatever the busy ticks say: they only count ticks with
/// [`BUSY`] pages heated, and while few were, never-heated pages on the card
/// (1.4 GB of pool 1w on the B580) were never cold and hot pages in RAM
/// waited for room for good.
const NEVER_WALL: u64 = 300;
const BUSY: usize = 512;
const WHOLE: usize = 64 << 20;
const READ: usize = 4096;
const PROBATION: u8 = 10;
const WARM: u8 = 2;
/// Wall ticks (120 s) a moved page stays where it went before a cold page
/// on the card is sent down, or a page sent down comes up again on less
/// than [`WARM_AGAIN`] hits: without them the pages read in bursts went up
/// and down for good (run 139: 57 pages a second each way after 4 minutes).
const STAY: u32 = 600;
const WARM_AGAIN: u8 = 4 * WARM;
const NEVER_MOVED: u32 = u32::MAX;
const RESERVE: u64 = 768 << 20;
const LOW: u64 = 384 << 20;
const RUN: usize = 16;
const WAVE: u64 = 5;
const MOST: usize = 128;
const ROOM_MOST: usize = 1024;
const RETIRES: usize = 48;
const VIEWS: usize = 4;
const MOST_POOLS: usize = 255;

const ON_CARD: u8 = 1;
const RETIRED: u8 = 2;
const CROWDED: u8 = 4;
const TOUCHED: u8 = 8;
const STRIKES: u8 = 0xf0;

const UP: usize = 0;
const DOWN_COLD: usize = 1;
const DOWN_ROOM: usize = 2;
const DOWN_TOUCHED: usize = 3;
const RETIRINGS: usize = 4;
const STRUCK: usize = 5;
const MOVE_MICROS: usize = 6;
const WAITING: usize = 7;
const HEATED: usize = 8;
const NOT_PLACED: usize = 9;
const HELD_BACK: usize = 10;
const FREE_MB: usize = 11;
const UP_SEEN: usize = 12;
const UNGUARDED: usize = 13;
const FROZE: usize = 14;
const BOUNCED: usize = 15;

struct Paged {
    window: usize,
    bytes: u64,
    opened: u64,
    /// [`WALL`] when it opened.
    opened_wall: u64,
    combined: AtomicBool,
    age: Box<[AtomicU8]>,
    hits: Box<[AtomicU8]>,
    flags: Box<[AtomicU8]>,
    quiet: Box<[AtomicU8]>,
    /// [`WALL`] when the page last moved ([`NEVER_MOVED`]: never).
    moved: Box<[AtomicU32]>,
    views: Box<[AtomicU32]>,
}

impl Paged {
    fn pages(&self) -> usize {
        self.flags.len()
    }

    fn page_bytes(&self, index: usize) -> u64 {
        (self.bytes - (index * K64) as u64).min(K64 as u64)
    }

    fn views_of(&self, index: usize) -> impl Iterator<Item = usize> + '_ {
        self.views[index * VIEWS..(index + 1) * VIEWS]
            .iter()
            .map(|v| v.load(Ordering::Acquire) as usize)
            .filter(|&v| v != 0)
            .map(|v| v << 16)
    }
}

static POOLS: RwLock<Vec<Option<Arc<Paged>>>> = RwLock::new(Vec::new());
/// Bytes on the card of pools that are not write-combined (pages moved up
/// by heat): write-combined pools start on the card over them
/// (`uncombined_card`), and the pressure sends them down again.
static UNCOMBINED_CARD: AtomicU64 = AtomicU64::new(0);

pub(super) fn uncombined_card() -> u64 {
    UNCOMBINED_CARD.load(Ordering::Relaxed)
}
static HEAT: [AtomicU64; PAGES / 64] = [const { AtomicU64::new(0) }; PAGES / 64];
static FORWARD: [AtomicU32; PAGES] = [const { AtomicU32::new(0) }; PAGES];
static COUNTS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
static ACTIVE: AtomicBool = AtomicBool::new(false);
static SAMPLING: AtomicBool = AtomicBool::new(false);
static SEEN: [AtomicU64; 1 << 13] = [const { AtomicU64::new(0) }; 1 << 13];
static ROUND: AtomicU64 = AtomicU64::new(0);
static BUSY_TICKS: AtomicU64 = AtomicU64::new(0);
/// Ticks since the start.
static WALL: AtomicU64 = AtomicU64::new(0);
static CARD_READ: [AtomicU64; MOST_POOLS] = [const { AtomicU64::new(0) }; MOST_POOLS];

fn count(what: usize, n: u64) {
    COUNTS[what].fetch_add(n, Ordering::Relaxed);
}

fn pool(id: usize) -> Option<Arc<Paged>> {
    POOLS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(id)
        .cloned()
        .flatten()
}

fn forward(page: usize) -> Option<(usize, usize)> {
    match FORWARD.get(page)?.load(Ordering::Acquire) {
        0 => None,
        word => Some(((word >> 24) as usize - 1, (word & 0xff_ffff) as usize)),
    }
}

pub(super) fn takes(id: usize, bytes: u64) -> bool {
    id < MOST_POOLS && bytes.div_ceil(K64 as u64) <= 0xff_ffff
}

pub(super) fn opened(id: usize, window: usize, bytes: u64, card: bool, combined: bool) {
    let pages = bytes.div_ceil(K64 as u64) as usize;
    let bytes_of = |n: usize| (0..n).map(|_| AtomicU8::new(0)).collect::<Box<[AtomicU8]>>();
    let paged = Arc::new(Paged {
        window,
        bytes,
        opened: BUSY_TICKS.load(Ordering::Relaxed),
        opened_wall: WALL.load(Ordering::Relaxed),
        combined: AtomicBool::new(combined),
        age: (0..pages).map(|_| AtomicU8::new(u8::MAX)).collect(),
        hits: bytes_of(pages),
        flags: (0..pages)
            .map(|_| AtomicU8::new(if card { ON_CARD } else { 0 }))
            .collect(),
        quiet: bytes_of(pages),
        moved: (0..pages).map(|_| AtomicU32::new(NEVER_MOVED)).collect(),
        views: (0..pages * VIEWS).map(|_| AtomicU32::new(0)).collect(),
    });
    let mut pools = POOLS.write().unwrap_or_else(|e| e.into_inner());
    if pools.len() <= id {
        pools.resize(id + 1, None);
    }
    pools[id] = Some(paged);
    drop(pools);
    if !ACTIVE.swap(true, Ordering::AcqRel) {
        let spawned = std::thread::Builder::new()
            .name("page residency".into())
            .spawn(govern);
        if spawned.is_err() {
            ACTIVE.store(false, Ordering::Release);
        }
    }
}

pub(super) fn closed(id: usize) -> Option<u64> {
    let paged = POOLS
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .get_mut(id)
        .and_then(Option::take)?;
    let card: u64 = (0..paged.pages())
        .filter(|&index| paged.flags[index].load(Ordering::Acquire) & ON_CARD != 0)
        .map(|index| paged.page_bytes(index))
        .sum();
    if !paged.combined.load(Ordering::Relaxed) {
        UNCOMBINED_CARD.fetch_sub(card.min(UNCOMBINED_CARD.load(Ordering::Relaxed)), Ordering::Relaxed);
    }
    Some(card)
}

pub(super) fn combined(id: usize) {
    if let Some(paged) = pool(id)
        && !paged.combined.swap(true, Ordering::AcqRel)
    {
        let card: u64 = (0..paged.pages())
            .filter(|&index| paged.flags[index].load(Ordering::Acquire) & ON_CARD != 0)
            .map(|index| paged.page_bytes(index))
            .sum();
        UNCOMBINED_CARD.fetch_sub(card.min(UNCOMBINED_CARD.load(Ordering::Relaxed)), Ordering::Relaxed);
    }
}

pub(super) fn shown(id: usize, offset: u64, len: usize, at: usize) {
    let Some(paged) = pool(id) else {
        return;
    };
    let first = (offset / K64 as u64) as usize;
    for k in 0..len.div_ceil(K64) {
        let (index, page) = (first + k, (at >> 16) + k);
        if index >= paged.pages() || page >= PAGES {
            break;
        }
        FORWARD[page].store(((id as u32 + 1) << 24) | index as u32, Ordering::Release);
        let slots = &paged.views[index * VIEWS..(index + 1) * VIEWS];
        let placed = slots.iter().any(|slot| {
            let held = slot.load(Ordering::Acquire);
            held == page as u32
                || (held == 0
                    && slot
                        .compare_exchange(0, page as u32, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok())
        });
        if !placed {
            paged.flags[index].fetch_or(CROWDED, Ordering::AcqRel);
        }
        if paged.flags[index].load(Ordering::Acquire) & ON_CARD != 0 {
            mark_vram(page << 16, K64, true);
        }
    }
}

pub(super) fn hidden(id: usize, offset: u64, len: usize, at: usize) {
    let paged = pool(id);
    let first = (offset / K64 as u64) as usize;
    for k in 0..len.div_ceil(K64) {
        let (index, page) = (first + k, (at >> 16) + k);
        if page >= PAGES {
            break;
        }
        let word = ((id as u32 + 1) << 24) | index as u32;
        let _ = FORWARD[page].compare_exchange(word, 0, Ordering::AcqRel, Ordering::Acquire);
        let Some(paged) = paged.as_ref().filter(|p| index < p.pages()) else {
            continue;
        };
        for slot in &paged.views[index * VIEWS..(index + 1) * VIEWS] {
            let _ = slot.compare_exchange(page as u32, 0, Ordering::AcqRel, Ordering::Acquire);
        }
    }
    mark_vram(at, len, false);
}

pub(crate) fn heat(at: usize, len: usize) {
    super::grain::heat(at, len);
    if len == 0 || len >= WHOLE || at >= SPACE.1 || !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let (first, last) = (at >> 16, (at.saturating_add(len).min(SPACE.1) - 1) >> 16);
    for word in first / 64..=last / 64 {
        let low = if word == first / 64 { first % 64 } else { 0 };
        let high = if word == last / 64 { last % 64 } else { 63 };
        let mask = (u64::MAX << low) & (u64::MAX >> (63 - high));
        if HEAT[word].load(Ordering::Relaxed) & mask != mask {
            HEAT[word].fetch_or(mask, Ordering::Relaxed);
        }
    }
}

pub fn window_on_card(at: usize, len: usize) -> bool {
    let pools = POOLS.read().unwrap_or_else(|e| e.into_inner());
    pools
        .iter()
        .flatten()
        .find(|p| at >= p.window && at - p.window < p.bytes as usize)
        .is_some_and(|p| {
            let first = (at - p.window) / K64;
            let last = ((at - p.window + len.max(1) - 1) / K64).min(p.pages() - 1);
            (first..=last).any(|index| p.flags[index].load(Ordering::Relaxed) & ON_CARD != 0)
        })
}

pub(crate) fn sampling() -> bool {
    SAMPLING.load(Ordering::Relaxed)
}

pub(crate) fn fresh(key: u64) -> bool {
    let hash = (key ^ ROUND.load(Ordering::Relaxed)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let (word, bit) = ((hash >> 40) as usize & (SEEN.len() - 1), 1u64 << (hash >> 58));
    SEEN[word].load(Ordering::Relaxed) & bit == 0
        && SEEN[word].fetch_or(bit, Ordering::Relaxed) & bit == 0
}

/// Whether the page moved less than [`STAY`] wall ticks ago.
fn young(paged: &Paged, index: usize) -> bool {
    let moved = paged.moved[index].load(Ordering::Relaxed);
    moved != NEVER_MOVED && (WALL.load(Ordering::Relaxed) as u32).wrapping_sub(moved) < STAY
}

fn placed(paged: &Paged, index: usize, card: bool) {
    let was = if card {
        paged.flags[index].fetch_or(ON_CARD, Ordering::AcqRel)
    } else {
        paged.flags[index].fetch_and(!ON_CARD, Ordering::AcqRel)
    };
    if (was & ON_CARD != 0) == card {
        return;
    }
    if young(paged, index) {
        count(BOUNCED, 1);
    }
    paged.moved[index].store(WALL.load(Ordering::Relaxed) as u32, Ordering::Relaxed);
    let bytes = paged.page_bytes(index);
    if !paged.combined.load(Ordering::Relaxed) {
        if card {
            UNCOMBINED_CARD.fetch_add(bytes, Ordering::Relaxed);
        } else {
            UNCOMBINED_CARD.fetch_sub(bytes.min(UNCOMBINED_CARD.load(Ordering::Relaxed)), Ordering::Relaxed);
        }
    }
    if card {
        LIVE_VRAM.fetch_add(bytes, Ordering::Relaxed);
        STATS[1].fetch_add(bytes, Ordering::Relaxed);
        STATS[0].fetch_sub(bytes, Ordering::Relaxed);
    } else {
        LIVE_VRAM.fetch_sub(bytes, Ordering::Relaxed);
        STATS[0].fetch_add(bytes, Ordering::Relaxed);
        STATS[1].fetch_sub(bytes, Ordering::Relaxed);
    }
    for view in paged.views_of(index) {
        mark_vram(view, K64, card);
    }
}

fn kick() {
    if let Some(um) = get() {
        let started = Instant::now();
        um.place(0, 0, 0, false, false);
        count(MOVE_MICROS, started.elapsed().as_micros() as u64);
    }
}

fn place(paged: &Paged, first: usize, n: usize, card: bool, later: bool) -> bool {
    let Some(um) = get() else {
        return false;
    };
    let len = (n * K64).min((paged.bytes - (first * K64) as u64) as usize);
    let started = Instant::now();
    let moved = um.place(paged.window, (first * K64) as u64, len, card, later);
    count(MOVE_MICROS, started.elapsed().as_micros() as u64);
    if !moved {
        count(NOT_PLACED, n as u64);
        return false;
    }
    for index in first..first + n {
        placed(paged, index, card);
    }
    true
}

pub(super) fn touched(at: usize) {
    let Some((id, index)) = forward(at >> 16) else {
        return;
    };
    let Some(paged) = pool(id).filter(|p| index < p.pages()) else {
        return;
    };
    if paged.combined.load(Ordering::Relaxed) {
        return;
    }
    let flags = paged.flags[index].load(Ordering::Acquire);
    if flags & (ON_CARD | RETIRED) == 0 {
        return;
    }
    if flags & ON_CARD != 0 {
        paged.flags[index].fetch_or(TOUCHED, Ordering::AcqRel);
        return;
    }
    strike(&paged, index);
}

pub(crate) fn read_through(at: usize, len: usize) {
    if len < READ || !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    let Some((id, index)) = forward(at >> 16) else {
        return;
    };
    let Some(paged) = pool(id).filter(|p| index < p.pages()) else {
        return;
    };
    if !paged.combined.load(Ordering::Relaxed)
        && paged.flags[index].load(Ordering::Relaxed) & (ON_CARD | TOUCHED) == ON_CARD
    {
        paged.flags[index].fetch_or(TOUCHED, Ordering::AcqRel);
    }
}

/// Our own reads of title memory on the card (each line a round trip over
/// the bus): the pages they cover go down as the processor's do.
pub(crate) fn read_card(at: usize, len: usize) {
    if len == 0 || !ACTIVE.load(Ordering::Relaxed) {
        return;
    }
    for page in at >> 16..=(at + len - 1) >> 16 {
        let Some((id, index)) = forward(page) else {
            continue;
        };
        let Some(paged) = pool(id).filter(|p| index < p.pages()) else {
            continue;
        };
        let from = at.max(page << 16);
        let to = (at + len).min((page + 1) << 16);
        CARD_READ[id].fetch_add((to - from) as u64, Ordering::Relaxed);
        if paged.flags[index].load(Ordering::Relaxed) & (ON_CARD | TOUCHED) == ON_CARD {
            paged.flags[index].fetch_or(TOUCHED, Ordering::AcqRel);
        }
    }
}

pub(crate) fn watched(at: usize) -> bool {
    forward(at >> 16).is_some_and(|(id, index)| {
        pool(id).is_some_and(|paged| {
            index < paged.pages()
                && !paged.combined.load(Ordering::Relaxed)
                && paged.flags[index].load(Ordering::Relaxed) & (ON_CARD | RETIRED) != 0
        })
    })
}

fn strike(paged: &Paged, index: usize) {
    let flags = paged.flags[index].load(Ordering::Acquire);
    let strikes = ((flags & STRIKES) >> 4).saturating_add(1).min(15);
    paged.flags[index].store(
        (flags & !(RETIRED | TOUCHED | STRIKES)) | strikes << 4,
        Ordering::Release,
    );
    paged.quiet[index].store(
        (u32::from(PROBATION) << strikes.min(5)).min(255) as u8,
        Ordering::Release,
    );
    count(STRUCK, 1);
}

struct Move {
    id: usize,
    index: usize,
    weight: u8,
}

fn runs(mut moves: Vec<Move>, most: usize) -> Vec<(usize, usize, usize)> {
    moves.sort_unstable_by(|a, b| b.weight.cmp(&a.weight));
    moves.truncate(most);
    moves.sort_unstable_by_key(|m| (m.id, m.index));
    let mut runs: Vec<(usize, usize, usize)> = Vec::new();
    for m in moves {
        match runs.last_mut() {
            Some((id, first, n)) if *id == m.id && *first + *n == m.index && *n < RUN => *n += 1,
            _ => runs.push((m.id, m.index, 1)),
        }
    }
    runs
}

fn govern() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) };
    let mut ticks = 0u64;
    loop {
        std::thread::sleep(TICK);
        ticks += 1;
        tick(ticks);
    }
}

fn tick(ticks: u64) {
    WALL.store(ticks, Ordering::Relaxed);
    let pools: Vec<(usize, Arc<Paged>)> = POOLS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .iter()
        .enumerate()
        .filter_map(|(id, p)| Some((id, p.clone()?)))
        .collect();
    SAMPLING.store(ticks.is_multiple_of(2), Ordering::Relaxed);
    if ticks.is_multiple_of(2) {
        ROUND.fetch_add(0x632b_e59b_d9b4_e019, Ordering::Relaxed);
        for word in &SEEN {
            word.store(0, Ordering::Relaxed);
        }
    }
    let by_id = |id: usize| pools.iter().find(|(i, _)| *i == id).map(|(_, p)| p);
    let mut warm: Vec<(&Arc<Paged>, usize)> = Vec::new();
    for (w, word) in HEAT.iter().enumerate() {
        if word.load(Ordering::Relaxed) == 0 {
            continue;
        }
        let mut bits = word.swap(0, Ordering::Relaxed);
        while bits != 0 {
            let page = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let Some((id, index)) = forward(page) else {
                continue;
            };
            if let Some(paged) = by_id(id).filter(|p| index < p.pages()) {
                warm.push((paged, index));
            }
        }
    }
    let heated = warm.len() as u64;
    let busy = warm.len() >= BUSY;
    if busy {
        let busy_ticks = BUSY_TICKS.fetch_add(1, Ordering::Relaxed) + 1;
        for (_, paged) in &pools {
            for age in paged.age.iter() {
                let a = age.load(Ordering::Relaxed);
                if a < u8::MAX - 1 {
                    age.store(a + 1, Ordering::Relaxed);
                }
            }
            if busy_ticks.is_multiple_of(32) {
                for hits in paged.hits.iter() {
                    let h = hits.load(Ordering::Relaxed);
                    if h != 0 {
                        hits.store(h / 2, Ordering::Relaxed);
                    }
                }
            }
        }
    }
    for (paged, index) in warm {
        paged.age[index].store(0, Ordering::Relaxed);
        let h = paged.hits[index].load(Ordering::Relaxed);
        paged.hits[index].store(h.saturating_add(1), Ordering::Relaxed);
    }
    count(HEATED, heated);
    let Some(um) = get() else {
        return;
    };
    let Some((_, room)) = um.vram else {
        return;
    };
    let Some((total, used)) = um.usage() else {
        return;
    };
    let free = total.saturating_sub(used);
    COUNTS[FREE_MB].store(free >> 20, Ordering::Relaxed);
    let live = LIVE_VRAM.load(Ordering::Relaxed);
    let (mut up, mut cold, mut on_card): (Vec<Move>, Vec<Move>, Vec<Move>) = Default::default();
    let mut reached: Vec<Move> = Vec::new();
    // Below the heat: pages the card has asked for by address (`lazy::want`,
    // descriptors, records, mirrors, ranges of 64 MiB and more that `heat`
    // leaves out) and the CPU never touched; they go up after the warm ones.
    let mut seen: Vec<Move> = Vec::new();
    let pressed = free < LOW || live > room;
    let want_seen = ticks.is_multiple_of(WAVE) && !pressed && moves();
    let mut retires = RETIRES;
    for (id, paged) in &pools {
        let combined = paged.combined.load(Ordering::Relaxed);
        let settled = BUSY_TICKS.load(Ordering::Relaxed).saturating_sub(paged.opened) >= NEVER
            || ticks.saturating_sub(paged.opened_wall) >= NEVER_WALL;
        for index in 0..paged.pages() {
            let flags = paged.flags[index].load(Ordering::Relaxed);
            let age = paged.age[index].load(Ordering::Relaxed);
            if flags & ON_CARD != 0 {
                let m = Move {
                    id: *id,
                    index,
                    weight: age,
                };
                // TOUCHED on a combined pool is our own reads (`read_card`), not
                // the title's writes, which a combined pool leaves where they are.
                if flags & TOUCHED != 0 || (!combined && touched_by_processor(paged, index)) {
                    reached.push(m);
                } else if (age >= COLD && age != u8::MAX || age == u8::MAX && settled) && !young(paged, index) {
                    cold.push(m);
                } else if pressed {
                    on_card.push(m);
                }
                continue;
            }
            let hits = paged.hits[index].load(Ordering::Relaxed);
            if age > 1 || hits < WARM {
                if flags & RETIRED != 0 && age >= COLD {
                    paged.flags[index].fetch_and(!RETIRED, Ordering::AcqRel);
                }
                if want_seen
                    && !combined
                    && seen.len() < wave_most()
                    && flags & (CROWDED | RETIRED | STRIKES) == 0
                    && paged.quiet[index].load(Ordering::Relaxed) == 0
                    && seen_untouched(paged, index)
                {
                    seen.push(Move {
                        id: *id,
                        index,
                        weight: 0,
                    });
                }
                continue;
            }
            if combined {
                let quiet = paged.quiet[index].load(Ordering::Relaxed);
                if quiet != 0 {
                    paged.quiet[index].store(quiet - 1, Ordering::Relaxed);
                    continue;
                }
            } else {
                if flags & CROWDED != 0 || paged.views_of(index).next().is_none() {
                    continue;
                }
                let quiet = paged.quiet[index].load(Ordering::Relaxed);
                let real = touched_by_processor(paged, index);
                if flags & RETIRED != 0 && real {
                    strike(paged, index);
                    continue;
                }
                if quiet != 0 {
                    paged.quiet[index].store(quiet - 1, Ordering::Relaxed);
                    continue;
                }
                if real {
                    if retires != 0 && flags & STRIKES != STRIKES && moves() {
                        retires -= 1;
                        let views: Vec<usize> = paged.views_of(index).collect();
                        if views.iter().all(|&view| {
                            lazy::state(view) != lazy::Kind::Real || crate::watch::retire(view)
                        }) {
                            paged.flags[index].fetch_or(RETIRED, Ordering::AcqRel);
                            paged.quiet[index].store(PROBATION, Ordering::Relaxed);
                            count(RETIRINGS, 1);
                        }
                    }
                    continue;
                }
            }
            // A page sent down as the CPU touched it (struck) stays down for
            // the whole stay: read by both, it bounced (run 143: 6,075 of
            // 21,800 moves back within 120 s, most after a CPU touch).
            if young(paged, index) && (hits < WARM_AGAIN || flags & STRIKES != 0) {
                continue;
            }
            up.push(Move {
                id: *id,
                index,
                weight: hits,
            });
        }
    }
    if !ticks.is_multiple_of(WAVE) || still() {
        return;
    }
    let mut budget = wave_most();
    let mut plan: Vec<(Vec<(usize, usize, usize)>, bool, usize)> = Vec::new();
    let mut planned = |moves: Vec<Move>, most: usize, card: bool, what: usize, budget: &mut usize| {
        let runs = runs(moves, most.min(*budget));
        let pages: usize = runs.iter().map(|run| run.2).sum();
        *budget = budget.saturating_sub(pages);
        plan.push((runs, card, what));
        pages as u64
    };
    let mut freed = 0;
    let struck: Vec<(usize, usize)> = reached.iter().map(|m| (m.id, m.index)).collect();
    if !reached.is_empty() {
        let most = reached.len();
        let mut all = usize::MAX;
        freed += planned(reached, most, false, DOWN_TOUCHED, &mut all) * K64 as u64;
    }
    if pressed && moves() {
        let need = LOW.saturating_sub(free).max(live.saturating_sub(room));
        let most = (need.div_ceil(K64 as u64) as usize).max(RUN);
        cold.append(&mut on_card);
        // A card short of memory fails the next submission that needs more
        // of it (nothing of ours can be pushed out while it validates): room
        // is made at the pace the card lost it, not the pace of new pages.
        let mut room_budget = most.min(ROOM_MOST);
        freed += planned(std::mem::take(&mut cold), most, false, DOWN_ROOM, &mut room_budget) * K64 as u64;
    }
    count(WAITING, up.len() as u64);
    // Pages that come up into free room, without one going down for each.
    let mut room_ups = usize::MAX;
    if !pressed && moves() {
        let live = LIVE_VRAM.load(Ordering::Relaxed);
        let space = room
            .saturating_sub(live)
            .min((free + freed).saturating_sub(RESERVE));
        let mut most = (space / K64 as u64) as usize;
        room_ups = most;
        // Swaps: as many cold pages go down as hot ones come up, half the
        // budget each way. (The pages down took the whole budget before, so
        // a wave sent 128 down and none up, again and again: run play-40 had
        // 17,536 down cold, 5,556 up, and 2 GB of the 3 GB room in use.)
        let lacking = up.len().min(budget / 2).saturating_sub(most);
        if lacking != 0 {
            let mut down_budget = lacking;
            most += planned(std::mem::take(&mut cold), lacking, false, DOWN_COLD, &mut down_budget) as usize;
        }
        COUNTS[HELD_BACK].store(up.len().saturating_sub(most) as u64, Ordering::Relaxed);
        let warm = planned(up, most, true, UP, &mut budget) as usize;
        let left = most.saturating_sub(warm);
        if !seen.is_empty() && left != 0 && budget != 0 {
            planned(seen, left, true, UP_SEEN, &mut budget);
        }
    }
    // Pages are taken from the processor first (`watch::retire` takes the
    // watch's guards, which a thread waiting for the moving guard may hold),
    // then, under the moving guard until the driver has moved them all
    // (`kick`), zapped: a page the CPU touches from then on waits for it
    // (`lazy::materialize`). A page is moved only if every view of it is
    // guarded so then; one the CPU can write while the card copies it would
    // lose those writes (runs 83, 88: the title's allocator found a pointer
    // of garbage).
    let mut retired_all: Vec<Vec<bool>> = Vec::new();
    for (runs, card, _) in &plan {
        for &(id, first, n) in runs {
            let mut ok = vec![false; n];
            if let Some(paged) = by_id(id) {
                for (k, index) in (first..first + n).enumerate() {
                    let views: Vec<usize> = paged
                        .views_of(index)
                        .filter(|&view| lazy::state(view) == lazy::Kind::Real)
                        .collect();
                    ok[k] = views.iter().all(|&view| crate::watch::retire(view))
                        && paged
                            .views_of(index)
                            .filter(|&view| lazy::state(view) == lazy::Kind::Plain)
                            .all(crate::watch::freezable);
                    for view in paged.views_of(index) {
                        lazy::rekeep(view, false);
                    }
                    if !views.is_empty() && ok[k] && !card {
                        paged.flags[index].fetch_or(RETIRED, Ordering::AcqRel);
                        paged.quiet[index].store(PROBATION, Ordering::Relaxed);
                    }
                }
            }
            retired_all.push(ok);
        }
    }
    let windows = lazy::windows_quiet();
    let moving = lazy::moving();
    let zapped: Vec<(usize, usize)> = plan
        .iter()
        .flat_map(|(runs, _, _)| runs.iter())
        .flat_map(|&(id, first, n)| (first..first + n).map(move |index| (id, index)))
        .collect();
    let mut retired_all = retired_all.into_iter();
    let mut frozen: Vec<(usize, u32)> = Vec::new();
    let mut safe: Vec<Vec<bool>> = Vec::new();
    for (runs, _, _) in &plan {
        for &(id, first, n) in runs {
            let retired = retired_all.next().unwrap_or_default();
            let mut ok = vec![false; n];
            let Some(paged) = by_id(id) else {
                safe.push(ok);
                continue;
            };
            for (k, index) in (first..first + n).enumerate() {
                let flags = paged.flags[index].load(Ordering::Relaxed);
                let retired = retired.get(k).copied().unwrap_or(false);
                for view in paged.views_of(index) {
                    lazy::moves(view);
                }
                // Views mapped whole (write-combined memory): frozen.
                if retired && flags & CROWDED == 0 {
                    for view in paged.views_of(index) {
                        if lazy::state(view) == lazy::Kind::Plain
                            && let Some(old) = lazy::freeze(view)
                        {
                            frozen.push((view, old));
                        }
                    }
                }
                ok[k] = retired
                    && flags & CROWDED == 0
                    && paged.views_of(index).all(lazy::guarded);
                if !ok[k] {
                    count(UNGUARDED, 1);
                }
            }
            safe.push(ok);
        }
    }
    // A swap's page goes down only for one that can come up: pages the CPU
    // could write are not moved (above), and a cold page sent down for each
    // of those drained the card (run 132: 23,213 down, 15,465 up, 1.1 GB of
    // the 3 GB room in use, pool 5w all in RAM).
    let mut ups_ok = 0usize;
    let mut run_at = 0usize;
    for (runs, card, _) in &plan {
        for _ in runs {
            if *card {
                ups_ok += safe[run_at].iter().filter(|&&ok| ok).count();
            }
            run_at += 1;
        }
    }
    let mut swap_downs = ups_ok.saturating_sub(room_ups);
    let mut moved = 0u64;
    let mut placed_pages: Vec<(usize, usize)> = Vec::new();
    let mut safe = safe.into_iter();
    for (runs, card, what) in plan {
        for (id, first, n) in runs {
            let ok = safe.next().unwrap_or_default();
            let Some(paged) = by_id(id) else {
                continue;
            };
            let mut k = 0;
            while k < n {
                if !ok[k] {
                    k += 1;
                    continue;
                }
                let from = k;
                while k < n && ok[k] {
                    k += 1;
                }
                let (first, mut n) = (first + from, k - from);
                if what == DOWN_COLD && room_ups != usize::MAX {
                    n = n.min(swap_downs);
                    swap_downs -= n;
                    if n == 0 {
                        continue;
                    }
                }
                if !place(paged, first, n, card, true) {
                    continue;
                }
                placed_pages.extend((first..first + n).map(|index| (id, index)));
                moved += n as u64;
                count(what, n as u64);
                if card && !paged.combined.load(Ordering::Relaxed) {
                    for index in first..first + n {
                        paged.flags[index].fetch_and(!RETIRED, Ordering::AcqRel);
                        if touched_by_processor(paged, index) && place(paged, index, 1, false, true) {
                            count(DOWN_TOUCHED, 1);
                            strike(paged, index);
                        }
                    }
                }
            }
        }
    }
    for (id, index) in struck {
        if let Some(paged) = by_id(id) {
            strike(paged, index);
        }
    }
    if moved != 0 {
        kick();
    }
    // Every page zapped above, moved or not: a moved one was mapped anew with
    // read and write; one left where it was must not wait for the guard again.
    drop(placed_pages);
    count(FROZE, frozen.len() as u64);
    for (view, old) in frozen {
        lazy::thaw(view, old);
    }
    for (id, index) in zapped {
        if let Some(paged) = by_id(id) {
            for view in paged.views_of(index) {
                lazy::rekeep(view, true);
            }
        }
    }
    drop(moving);
    drop(windows);
}

fn touched_by_processor(paged: &Paged, index: usize) -> bool {
    paged
        .views_of(index)
        .any(|view| lazy::state(view) != lazy::Kind::Pending)
}

fn seen_untouched(paged: &Paged, index: usize) -> bool {
    let mut any_seen = false;
    for view in paged.views_of(index) {
        match lazy::untouched_seen(view) {
            Some(seen) => any_seen |= seen,
            None => return false,
        }
    }
    any_seen
}

/// Pages one wave moves at most ([`MOST`]; `VICTORY_PAGE_WAVE` by hand).
fn wave_most() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_PAGE_WAVE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(MOST)
    })
}

fn moves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGES").is_none_or(|v| v != "0" && v != "still"))
}

/// `VICTORY_PAGES=still`: pools are paged, but no page leaves where it
/// started (what paging itself costs the card, without moves).
fn still() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGES").is_some_and(|v| v == "still"))
}

pub(super) fn line() -> Option<String> {
    if !ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    let n: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
    let pools = POOLS.read().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let (mut pages, mut card) = (0usize, 0usize);
    for (id, paged) in pools.iter().enumerate() {
        let Some(paged) = paged else {
            continue;
        };
        let on = paged
            .flags
            .iter()
            .filter(|f| f.load(Ordering::Relaxed) & ON_CARD != 0)
            .count();
        let warm = paged
            .age
            .iter()
            .filter(|a| a.load(Ordering::Relaxed) < COLD)
            .count();
        let struck = paged
            .flags
            .iter()
            .filter(|f| f.load(Ordering::Relaxed) & STRIKES != 0)
            .count();
        pages += paged.pages();
        card += on;
        if paged.pages() >= 64 {
            use std::fmt::Write;
            let _ = write!(
                text,
                " {id}{}:{}/{}/{}/{} cpu-read-from-card {}",
                if paged.combined.load(Ordering::Relaxed) {
                    "w"
                } else {
                    ""
                },
                on * K64 >> 20,
                warm * K64 >> 20,
                struck * K64 >> 20,
                paged.bytes >> 20,
                CARD_READ[id].load(Ordering::Relaxed) >> 20
            );
        }
    }
    Some(format!(
        "page residency: {} MB of {} MB of paged title memory on the card, card room for the title {} MB, {} MB of the card free; since the start {} pages moved up ({} of them seen by the card, never touched by the CPU), {} down cold, {} down for room, {} down when the processor touched them, {} taken from the processor to watch, {} touched while watched or up, {} not moved by the driver, {} not moved as the CPU could write them, {} views frozen for moves, {} moved back within 120 s, {:.1} s moving; {} pages wait for room; pools (MB on the card/read by the card lately/touched by the processor/all):{text}",
        card * K64 >> 20,
        pages * K64 >> 20,
        get().and_then(|um| um.vram).map_or(0, |v| v.1 >> 20),
        n[FREE_MB],
        n[UP] + n[UP_SEEN],
        n[UP_SEEN],
        n[DOWN_COLD],
        n[DOWN_ROOM],
        n[DOWN_TOUCHED],
        n[RETIRINGS],
        n[STRUCK],
        n[NOT_PLACED],
        n[UNGUARDED],
        n[FROZE],
        n[BOUNCED],
        n[MOVE_MICROS] as f64 / 1e6,
        n[HELD_BACK],
    ))
}
