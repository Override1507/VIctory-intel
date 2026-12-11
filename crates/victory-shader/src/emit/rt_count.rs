//! Counters of the native ray queries of rewritten trace programs
//! (`VICTORY_RT_NATIVE_COUNT=1`, diagnostics builds): words after the
//! probes' in the faults buffer ([`super::SLOT_FAULTS`]), added to by one
//! lane a wave, which the host reads back now and then.

use std::sync::OnceLock;

/// Lanes that traced: the directory had the structure.
pub const FOUND: u32 = 0;
/// Lanes whose structure the directory did not have (nothing hit).
pub const MISSING: u32 = 1;
/// Non-opaque candidates the title's candidate code saw.
pub const CANDIDATES: u32 = 2;
/// Lanes with a committed triangle hit after the query.
pub const HITS: u32 = 3;
/// Four words: where the directory had no structure, the view's first two
/// words and the directory's last row's address.
pub const SAMPLE: u32 = 4;
pub const WORDS: u32 = 8;
pub const REVISION: &str = "rt-native-count-5";

pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    cfg!(feature = "diagnostics")
        && *ON.get_or_init(|| crate::envs::var("VICTORY_RT_NATIVE_COUNT").as_deref() == Ok("1"))
}

/// Words of the faults buffer the probes take after the faults.
pub fn probe_words() -> u32 {
    use super::{loop_probe, ray_probe};
    if loop_probe::tags() {
        ray_probe::WORDS + loop_probe::WORDS + loop_probe::TAG_WORDS
    } else if loop_probe::enabled() {
        ray_probe::WORDS + loop_probe::WORDS
    } else if ray_probe::enabled() {
        ray_probe::WORDS
    } else {
        0
    }
}

/// The first counter's dword in the faults buffer.
pub fn base() -> u32 {
    super::shader::MEMORY_FAULTS + probe_words()
}

/// Parity's counters ([`crate::raytrace::parity`]): [`PARITY_WORDS`] per
/// program slot after the counters above, a slot a program by its id.
pub const PARITY_SLOTS: u32 = 64;
pub const PARITY_WORDS: u32 = 12;
/// Both miss.
pub const SAME_MISS: u32 = 0;
/// Both hit, distances within 0.1% (or 1e-3).
pub const SAME_HIT: u32 = 1;
/// Both hit, distances further apart.
pub const FAR_HIT: u32 = 2;
/// The console hit, the native query not.
pub const ONLY_CONSOLE: u32 = 3;
/// The native query hit, the console not.
pub const ONLY_NATIVE: u32 = 4;
/// Two words: the address of the structure the loop's query found.
pub const FOUND_AT: u32 = 5;
/// Both hit far apart, the native hit the nearer.
pub const FAR_NATIVE_NEARER: u32 = 7;
/// The native query hit, the console not, at a distance under [`TINY`].
pub const ONLY_NATIVE_TINY: u32 = 8;
/// Both hit far apart, the native hit nearer and under [`TINY`].
pub const FAR_NATIVE_TINY: u32 = 9;
/// A distance a hit at the ray's own surface takes.
pub const TINY: f32 = 0.02;

/// After the slots: lanes where the native query hit and the console's did
/// not, or hit farther, by the native hit's instance index (its low 12
/// bits), to name the instances the native structures have too many of.
pub const HIST_WORDS: u32 = 4096;

/// After the histogram: one sampled lane whose native hit is nearer and
/// under [`TINY`] (or where the console found none): a flag the first such
/// lane sets, then its parity slot, world ray origin and direction, the
/// console's distance, the native distance, instance index, instance ID,
/// geometry and primitive, object ray origin and direction, barycentrics,
/// front face, and the console's hit word. The host clears the flag.
pub const SAMPLE_WORDS: u32 = 32;

/// Words the counters and parity's take, when on.
pub fn words() -> u32 {
    WORDS + PARITY_SLOTS * PARITY_WORDS + HIST_WORDS + SAMPLE_WORDS
}

/// The first dword of the sampled lane ([`SAMPLE_WORDS`]).
pub fn sample_base() -> u32 {
    hist_base() + HIST_WORDS
}

/// The first dword of the instance histogram ([`HIST_WORDS`]).
pub fn hist_base() -> u32 {
    base() + WORDS + PARITY_SLOTS * PARITY_WORDS
}

/// The parity slot of the loop at `header` of a program (the
/// rewrite's line names it).
pub fn parity_slot(container: u64, header: usize) -> u16 {
    let x = (container ^ (header as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    (x >> 58) as u16 % PARITY_SLOTS as u16
}

/// The first dword of parity counter `what` of slot `slot`.
pub fn parity_word(slot: u16, what: u32) -> u32 {
    base() + WORDS + u32::from(slot) * PARITY_WORDS + what
}
