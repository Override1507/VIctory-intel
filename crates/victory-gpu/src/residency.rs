//! What the texture work does when the card refuses memory: for 500 ms after
//! an E_OUTOFMEMORY the texture pass stops ([`upload_refused`]), and a
//! staging buffer put off is noted for the pass ([`note_staging_deferred`]).
//! (The admission by the system's free RAM and commit that codec-d/cool_fox
//! has, 641835a4 to e94d277a, is not done here.)
use std::sync::atomic::{AtomicU64, Ordering};

const GIB: u64 = 1 << 30;

// The texture sweep may run for seconds inside a single submitted frame.
static RETRY_UPLOAD_AT: AtomicU64 = AtomicU64::new(0);

/// Allocations refused for want of memory that came through
/// [`allocation_error`], and host textures among them; the native
/// structures' memory line (`nativeas`) reads and clears them.
pub(crate) static OUT_OF_MEMORY: AtomicU64 = AtomicU64::new(0);
pub(crate) static NO_TEXTURE: AtomicU64 = AtomicU64::new(0);

pub(crate) fn allocation_error(error: &windows::core::Error) {
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        OUT_OF_MEMORY.fetch_add(1, Ordering::Relaxed);
        RETRY_UPLOAD_AT.fetch_max(
            crate::host::coarse_ms().saturating_add(500),
            Ordering::Relaxed,
        );
    }
}

thread_local! {
    static STAGING_DEFERRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) fn note_staging_deferred() {
    STAGING_DEFERRED.set(true);
}

pub(crate) fn take_staging_deferred() -> bool {
    STAGING_DEFERRED.replace(false)
}

pub(crate) fn upload_refused() -> bool {
    crate::host::coarse_ms() < RETRY_UPLOAD_AT.load(Ordering::Relaxed)
}

/// Leave commit for game allocations and submissions already in flight while
/// still letting bindless textures and one-shot material bakes upload.
pub(crate) fn admit_texture_pass() -> bool {
    !upload_refused()
}

/// A soft per-frame admission limit. A single texture can cross it. The
/// queue retains unserved slots so they can be retried on later frames.
pub(crate) fn prefetch_limit(bytes: u64, limited: bool, staging: u64) -> u64 {
    if limited && staging >= GIB {
        bytes.min(64 << 20)
    } else {
        bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_respects_existing_budgets_and_resumes_after_recovery() {
        assert_eq!(prefetch_limit(512 << 20, true, GIB), 64 << 20);
        assert_eq!(prefetch_limit(512 << 20, true, GIB - 1), 512 << 20);
        assert_eq!(prefetch_limit(512 << 20, false, 2 * GIB), 512 << 20);
        assert_eq!(prefetch_limit(192 << 20, false, 0), 192 << 20);
    }
}
