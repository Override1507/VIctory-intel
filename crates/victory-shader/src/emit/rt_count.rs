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
pub const REVISION: &str = "rt-native-count-4";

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
