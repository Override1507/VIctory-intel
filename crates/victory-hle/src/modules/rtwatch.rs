//! What the title asks of the console's ray-tracing structure builder
//! (`XboxBvhBuilder.dll`), seen at its imports: `VICTORY_RT_WATCH=1`.
//!
//! The title builds its acceleration structures through two of the DLL's
//! exports: `BuildRaytracingAccelerationStructureBatched2X` (a batch of
//! builds, in an Xbox-only description, `D3D12XBOX_BUILD_RAYTRACING_
//! ACCELERATION_STRUCTURE_BATCHED_DESC2`) and `RehydrateRaytracingAcceleration
//! StructureBatched2X` (structures built offline and streamed from disk,
//! given back their addresses; standard `D3D12_BUILD_RAYTRACING_ACCELERATION_
//! STRUCTURE_DESC`s). The DLL turns both into compute dispatches of its own
//! (the "structure builder" of `VICTORY_RT_STAMPS`), and the title's trace
//! programs walk what they write.
//!
//! A native acceleration structure for the card's own ray-tracing units
//! (DXR through vkd3d) has to be built from these same inputs, so this
//! wraps the two imports, counts the calls and what they carry, logs the
//! first calls' descriptions raw (the batched layout is not public), and
//! calls the DLL. Nothing is changed: off, the imports are bound as before.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

const BUILD: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";

/// Calls whose descriptions are logged raw, of each export.
const RAW_CALLS: u64 = 6;
/// Descriptions logged raw of such a call; dwords a raw line holds, twice.
const RAW_DESCS: usize = 4;
const RAW_DWORDS: usize = 32;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`: destination, the
/// inputs (type, flags, count, layout, descriptions), source, scratch.
const BUILD_DESC_BYTES: usize = 48;

static BUILD_AT: AtomicUsize = AtomicUsize::new(0);
static REHYDRATE_AT: AtomicUsize = AtomicUsize::new(0);

#[derive(Default)]
struct Sums {
    builds: u64,
    build_descs: u64,
    rehydrates: u64,
    rehydrate_descs: u64,
    bottom: u64,
    top: u64,
    geometries: u64,
    instances: u64,
}

static SUMS: Mutex<Option<(Instant, Sums)>> = Mutex::new(None);
static BUILD_CALLS: AtomicU64 = AtomicU64::new(0);
static REHYDRATE_CALLS: AtomicU64 = AtomicU64::new(0);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_RT_WATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!("rt watch: the structure builder's imports are watched (VICTORY_RT_WATCH)");
        }
        on
    })
}

/// Adds to the sums; every 5 s, a line of them per second.
fn add(f: impl FnOnce(&mut Sums)) {
    let mut guard = SUMS.lock().unwrap_or_else(|e| e.into_inner());
    let (since, sums) = guard.get_or_insert_with(|| (Instant::now(), Sums::default()));
    f(sums);
    let secs = since.elapsed().as_secs_f64();
    if secs >= 5.0 {
        let per = |n: u64| n as f64 / secs;
        tracing::info!(
            "rt watch per second: {:.1} batched builds ({:.1} structures), {:.1} rehydrations ({:.1} structures: {:.1} bottom, {:.1} top; {:.1} geometries, {:.1} instances)",
            per(sums.builds),
            per(sums.build_descs),
            per(sums.rehydrates),
            per(sums.rehydrate_descs),
            per(sums.bottom),
            per(sums.top),
            per(sums.geometries),
            per(sums.instances),
        );
        *guard = None;
    }
}

/// `n` dwords at `at`, as hex.
///
/// # Safety
/// `at` is readable for `4 * n` bytes.
unsafe fn dwords(at: usize, n: usize) -> String {
    (0..n)
        .map(|i| {
            // SAFETY: the caller's.
            let d = unsafe { std::ptr::read_unaligned((at as *const u32).add(i)) };
            format!("{d:08x}")
        })
        .collect::<Vec<_>>()
        .join(" ")
}

extern "system" fn build(this: usize, list: usize, count: u32, descs: usize) {
    let call = BUILD_CALLS.fetch_add(1, Ordering::Relaxed);
    add(|s| {
        s.builds += 1;
        s.build_descs += u64::from(count);
    });
    if call < RAW_CALLS && descs != 0 && count != 0 {
        // The layout is not public: the array's first bytes, raw (the
        // stride shows in the repeats). Each element is at least as large
        // as a standard build description, so `count` of those are inside.
        let bytes = (count as usize).min(RAW_DESCS) * BUILD_DESC_BYTES;
        for (i, at) in (0..bytes).step_by(4 * RAW_DWORDS / 2).enumerate() {
            let n = ((bytes - at) / 4).min(RAW_DWORDS / 2);
            // SAFETY: inside the first `bytes` bytes of the title's array.
            let raw = unsafe { dwords(descs + at, n) };
            tracing::info!(call, count, line = i, offset = at, raw, "rt watch: batched build, raw");
        }
    }
    let address = BUILD_AT.load(Ordering::Acquire);
    // SAFETY: bound only once the DLL's export is stored; its shape is the
    // mangled name's (`this`, a command list, a count, the descriptions).
    let original: extern "system" fn(usize, usize, u32, usize) = unsafe { std::mem::transmute(address) };
    original(this, list, count, descs);
}

extern "system" fn rehydrate(this: usize, list: usize, count: u32, descs: usize, sizes: usize) -> i32 {
    let call = REHYDRATE_CALLS.fetch_add(1, Ordering::Relaxed);
    let (mut bottom, mut top, mut geometries, mut instances) = (0u64, 0u64, 0u64, 0u64);
    if descs != 0 {
        for i in 0..count as usize {
            let at = descs + i * BUILD_DESC_BYTES;
            // SAFETY: the title's array of `count` standard build
            // descriptions; inputs at byte 8: type, flags, count, layout.
            let (kind, flags, n) = unsafe {
                (
                    std::ptr::read_unaligned((at + 8) as *const u32),
                    std::ptr::read_unaligned((at + 12) as *const u32),
                    std::ptr::read_unaligned((at + 16) as *const u32),
                )
            };
            if kind == 0 {
                top += 1;
                instances += u64::from(n);
            } else {
                bottom += 1;
                geometries += u64::from(n);
            }
            if call < RAW_CALLS && i < RAW_DESCS {
                // SAFETY: as above, one whole description.
                let raw = unsafe { dwords(at, BUILD_DESC_BYTES / 4) };
                tracing::info!(call, count, desc = i, kind, flags, n, raw, "rt watch: rehydration");
            }
        }
    }
    add(|s| {
        s.rehydrates += 1;
        s.rehydrate_descs += u64::from(count);
        s.bottom += bottom;
        s.top += top;
        s.geometries += geometries;
        s.instances += instances;
    });
    let address = REHYDRATE_AT.load(Ordering::Acquire);
    // SAFETY: as in `build`; five arguments, an `HRESULT` back.
    let original: extern "system" fn(usize, usize, u32, usize, usize) -> i32 =
        unsafe { std::mem::transmute(address) };
    original(this, list, count, descs, sizes)
}

/// The wrapper of export `name` of `dll`, or `address` itself.
fn wrap(dll: &str, name: &str, address: usize) -> usize {
    if address == 0 || !dll.eq_ignore_ascii_case("XboxBvhBuilder.dll") || !on() {
        return address;
    }
    let (slot, wrapper) = match name {
        BUILD => (&BUILD_AT, build as *const () as usize),
        REHYDRATE => (&REHYDRATE_AT, rehydrate as *const () as usize),
        _ => return address,
    };
    match slot.compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => wrapper,
        Err(bound) if bound == address => wrapper,
        Err(_) => address,
    }
}

/// Resolves through `inner`, binding the structure builder's two exports
/// to the watchers above when `VICTORY_RT_WATCH=1`.
pub struct WatchBuilds<'a> {
    pub inner: &'a dyn ImportResolver,
}

impl ImportResolver for WatchBuilds<'_> {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        match (self.inner.resolve(dll, symbol), symbol) {
            (
                Resolution::Found {
                    address,
                    provenance: Provenance::Title,
                },
                ImportSymbol::Name { name, .. },
            ) => Resolution::Found {
                address: wrap(dll, name, address),
                provenance: Provenance::Title,
            },
            (found, _) => found,
        }
    }
}
