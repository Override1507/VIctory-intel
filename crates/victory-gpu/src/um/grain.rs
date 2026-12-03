//! `VICTORY_HEAT_GRAIN=1`: how much of the card each pool of title memory
//! would need to hold the pages shaders read lately, if it were placed in
//! pieces of 64 KiB, 1, 4, 16 or 64 MiB instead of whole.
//!
//! The heat is the host's own (`residency::heat`: the ranges bound for the
//! card), taken whether or not pools are paged; a page is hot if it was in
//! the last [`KEEP`] lines (ten seconds each).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{K64, PAGES, State};

const KEEP: u64 = 3;
const GRAINS: [usize; 5] = [K64, 1 << 20, 4 << 20, 16 << 20, 64 << 20];

static BITS: [AtomicU64; PAGES / 64] = [const { AtomicU64::new(0) }; PAGES / 64];
static LINES: AtomicU64 = AtomicU64::new(0);
static HOT: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HEAT_GRAIN").is_some_and(|v| v == "1"))
}

pub(super) fn heat(at: usize, len: usize) {
    // (As `residency::heat`: ranges of 64 MiB and more say little of what is read.)
    if len == 0 || len >= 64 << 20 || !on() {
        return;
    }
    let first = at >> 16;
    let last = (at.saturating_add(len - 1) >> 16).min(PAGES - 1);
    if first >= PAGES {
        return;
    }
    for word in first / 64..=last / 64 {
        let low = if word == first / 64 { first % 64 } else { 0 };
        let high = if word == last / 64 { last % 64 } else { 63 };
        let mask = (u64::MAX << low) & (u64::MAX >> (63 - high));
        if BITS[word].load(Ordering::Relaxed) & mask != mask {
            BITS[word].fetch_or(mask, Ordering::Relaxed);
        }
    }
}

pub(super) fn line(state: &State) -> Option<String> {
    if !on() {
        return None;
    }
    let tick = LINES.fetch_add(1, Ordering::Relaxed) + 1;
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    let hot = hot.get_or_insert_with(HashMap::new);
    for (w, word) in BITS.iter().enumerate() {
        if word.load(Ordering::Relaxed) == 0 {
            continue;
        }
        let mut bits = word.swap(0, Ordering::Relaxed);
        while bits != 0 {
            let page = w * 64 + bits.trailing_zeros() as usize;
            bits &= bits - 1;
            let at = page << 16;
            let Some((&base, &(len, pool, offset))) = state.views.range(..=at).next_back() else {
                continue;
            };
            if at >= base + len {
                continue;
            }
            let into = offset as usize + (at - base);
            hot.insert((pool, (into / K64) as u32), tick);
        }
    }
    hot.retain(|_, &mut seen| seen + KEEP > tick);
    let mut by_pool: HashMap<u32, Vec<u32>> = HashMap::new();
    for &(pool, page) in hot.keys() {
        by_pool.entry(pool).or_default().push(page);
    }
    let mut ids: Vec<u32> = by_pool.keys().copied().collect();
    ids.sort_unstable();
    let mut text = String::new();
    let mut total = [0usize; GRAINS.len()];
    for id in ids {
        let Some(pool) = state.pools.get(id as usize).and_then(Option::as_ref) else {
            continue;
        };
        let pages = &by_pool[&id];
        let mut need = [0usize; GRAINS.len()];
        for (g, &grain) in GRAINS.iter().enumerate() {
            let mut pieces: Vec<usize> = pages.iter().map(|&p| p as usize * K64 / grain).collect();
            pieces.sort_unstable();
            pieces.dedup();
            need[g] = (pieces.len() * grain).min(pool.bytes as usize);
            total[g] += need[g];
        }
        if pool.bytes < 16 << 20 {
            continue;
        }
        use std::fmt::Write;
        let _ = write!(
            text,
            " {id}{}{}:{}",
            if pool.vram { "c" } else { "" },
            pool.bytes >> 20,
            need.iter().map(|n| (n >> 20).to_string()).collect::<Vec<_>>().join("/")
        );
    }
    Some(format!(
        "heat grain: MB of the card to hold the pages read lately at 64K/1M/4M/16M/64M: all {}; pools (id, c on the card, MB, needs):{text}",
        total.iter().map(|n| (n >> 20).to_string()).collect::<Vec<_>>().join("/")
    ))
}
