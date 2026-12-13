//! What the title asks of the console's ray-tracing structure builder
//! (`XboxBvhBuilder.dll`), seen at its imports: `VICTORY_RT_WATCH=1`, and
//! what is done with it: `VICTORY_RT_NATIVE_AS=1`.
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
//! wraps the two imports and calls the DLL in the end, whatever else it does:
//! off, the imports are bound as before.
//!
//! - `VICTORY_RT_WATCH=1` counts the calls and what they carry (the batch's
//!   layout is [`victory_formats::rtdesc`]'s), and logs descriptions of each
//!   shape seen: raw, decoded, and the memory they point at.
//! - `VICTORY_RT_NATIVE_AS=1` has the host build bottom level structures of
//!   the batches' triangles next to the console's ([`victory_gpu::nativeas`]).
//! - Copies (`CopyRaytracingAccelerationStructure`: compaction and clones)
//!   are counted, and the native structure follows them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use victory_formats::rtdesc::{self, Batched, Geometry, Shape};
use victory_loader::{ImportResolver, Provenance, Resolution};
use victory_pe::ImportSymbol;

const BUILD: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const REHYDRATE: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
const COPY: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";

/// Calls whose first elements are logged, of each export.
const RAW_CALLS: u64 = 6;
/// Elements logged of such a call.
const RAW_DESCS: usize = 4;
/// Elements a batch may have, geometries a structure may have.
const MOST: usize = 4096;
/// Times a shape is logged.
const SAMPLES: u32 = 2;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`: destination, the
/// inputs (type, flags, count, layout, descriptions), source, scratch.
const BUILD_DESC_BYTES: usize = 48;

static BUILD_AT: AtomicUsize = AtomicUsize::new(0);
static REHYDRATE_AT: AtomicUsize = AtomicUsize::new(0);
static COPY_AT: AtomicUsize = AtomicUsize::new(0);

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
    /// Copies by mode (clone, compact, visualize, serialize, deserialize).
    copies: [u64; 5],
    batched: Batches,
}

/// What the batches carried.
#[derive(Default)]
struct Batches {
    bottom: u64,
    top: u64,
    updates: u64,
    geometries: u64,
    triangles: u64,
    boxes: u64,
    instances: u64,
    /// Destinations seen for the first time, and again.
    fresh: u64,
    again: u64,
    /// Geometries that did not read as a description.
    unread: u64,
    flags: BTreeMap<u32, u64>,
    /// By vertex and index format.
    formats: BTreeMap<(u32, u32), u64>,
}

static SUMS: Mutex<Option<(Instant, Sums)>> = Mutex::new(None);
static BUILD_CALLS: AtomicU64 = AtomicU64::new(0);
static REHYDRATE_CALLS: AtomicU64 = AtomicU64::new(0);
/// Destinations of batched builds so far.
static DESTINATIONS: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
/// Shapes logged, and how often.
static SHAPES: Mutex<Option<HashMap<String, u32>>> = Mutex::new(None);

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_RT_WATCH").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                "rt watch: the structure builder's imports are watched (VICTORY_RT_WATCH)"
            );
        }
        on
    })
}

/// `VICTORY_RT_NATIVE_AS=1`: batches are built natively too.
fn native() -> bool {
    #[cfg(windows)]
    {
        victory_gpu::nativeas::on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// `VICTORY_HEAT_WALKED_BLAS=1`: what bottom level structures a top level
/// build's instances name is told to page residency.
fn heat_bottoms() -> bool {
    #[cfg(windows)]
    {
        victory_gpu::nativeas::heat_bottoms_on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// Of one top level build in [`BOTTOMS_EVERY`] (per call, the memory is
/// write-combined): the distinct bottom level structures its instances name
/// (the last 8 bytes of 64), told to page residency.
#[cfg(windows)]
fn tell_bottoms(elements: &[Batched]) {
    static TOPS: AtomicU64 = AtomicU64::new(0);
    for e in elements {
        if e.kind != rtdesc::TOP_LEVEL || e.layout != 0 || e.count == 0 || e.count as usize > MOST * 8 {
            continue;
        }
        if !TOPS.fetch_add(1, Ordering::Relaxed).is_multiple_of(BOTTOMS_EVERY) {
            continue;
        }
        let Some(bytes) = read(e.descs, e.count as usize * rtdesc::INSTANCE_BYTES) else {
            continue;
        };
        let mut bottoms: Vec<u64> = bytes
            .chunks_exact(rtdesc::INSTANCE_BYTES)
            .map(|i| u64::from_le_bytes(i[56..64].try_into().unwrap()))
            .filter(|&b| b != 0 && b & 0xFF == 0)
            .collect();
        bottoms.sort_unstable();
        bottoms.dedup();
        victory_gpu::nativeas::top_bottoms(e.dest, bottoms);
    }
}
#[cfg(windows)]
const BOTTOMS_EVERY: u64 = 4;

/// `VICTORY_RT_NATIVE_REHYDRATED=1` too: streamed structures get native ones.
fn native_rehydrated() -> bool {
    #[cfg(windows)]
    {
        victory_gpu::nativeas::rehydrated_on()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// `VICTORY_RT_NATIVE_ONLY=1`: the console builder is not called; the
/// host's structures are the only ones ([`victory_gpu::nativeas::native_only`]).
fn native_only() -> bool {
    #[cfg(windows)]
    {
        victory_gpu::nativeas::native_only()
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The compacted-size asks of a batch element: its post-build descriptions
/// (D3D12's, 16 bytes: the destination, then the type) of type 0.
fn posts(e: &Batched) -> Vec<u64> {
    if e.postbuilds == 0 || e.postbuild == 0 {
        return Vec::new();
    }
    let n = (e.postbuilds as usize).min(16);
    read(e.postbuild, n * 16)
        .map(|b| {
            b.chunks_exact(16)
                .filter(|p| u32::from_le_bytes(p[8..12].try_into().unwrap()) == 0)
                .map(|p| u64::from_le_bytes(p[0..8].try_into().unwrap()))
                .filter(|&d| d != 0)
                .collect()
        })
        .unwrap_or_default()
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
        if sums.copies.iter().any(|&n| n != 0) {
            tracing::info!(
                "rt watch copies per second: {:.1} clones, {:.1} compactions, {:.1} other",
                per(sums.copies[0]),
                per(sums.copies[1]),
                per(sums.copies[2] + sums.copies[3] + sums.copies[4]),
            );
        }
        let b = &sums.batched;
        if b.bottom + b.top != 0 {
            let flags: Vec<String> = b
                .flags
                .iter()
                .map(|(f, n)| format!("{f:#x}: {:.1}", per(*n)))
                .collect();
            let formats: Vec<String> = b
                .formats
                .iter()
                .map(|((v, i), n)| format!("{v}/{i}: {:.1}", per(*n)))
                .collect();
            tracing::info!(
                "rt watch batched per second: {:.1} bottom ({:.1} updates, {:.1} geometries, {:.1} boxes, {:.0} triangles), {:.1} top ({:.1} instances); {:.1} at an address not built before, {:.1} again; {:.1} geometries unread; flags [{}]; vertex/index formats [{}]",
                per(b.bottom),
                per(b.updates),
                per(b.geometries),
                per(b.boxes),
                per(b.triangles),
                per(b.top),
                per(b.instances),
                per(b.fresh),
                per(b.again),
                per(b.unread),
                flags.join(", "),
                formats.join(", "),
            );
        }
        *guard = None;
    }
}

/// Whether the title's memory `[at, at + len)` can be read.
#[cfg(windows)]
fn readable(at: u64, len: usize) -> bool {
    // `VICTORY_RT_NATIVE_FAST_READABLE=1` (host structures): a range whose
    // every page lies in a view the card is shown is readable without asking
    // the system page by page (ab-pk7: 100 to 290 ms a frame asking while
    // streamed-in structures came, the title's pages guarded one by one).
    static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if native()
        && *FAST.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_FAST_READABLE").as_deref() == Ok("1"))
        && victory_gpu::um::shown(at, len as u64)
    {
        return true;
    }
    let t0 = std::time::Instant::now();
    let r = readable_now(at, len);
    victory_gpu::nativeas::caller_read(false, t0.elapsed().as_micros() as u64, 0);
    r
}

#[cfg(windows)]
fn readable_now(at: u64, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery,
    };
    let (mut at, Some(end)) = (at as usize, (at as usize).checked_add(len)) else {
        return false;
    };
    while at < end {
        // SAFETY: a query of the address space, into a structure of ours.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        // With host structures only the backing counts: the card
        // reads title memory through its own view, whatever the CPU's
        // protection (pages are guarded to watch writes).
        let shut = info.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 && !native();
        if got == 0 || info.State != MEM_COMMIT || shut
        {
            // With host structures: lazily bound title memory (streamed
            // geometry the card wrote and the CPU never touched) holds its
            // bytes in a pool's view, and the card is shown it when a build
            // reads it by address.
            return native() && victory_gpu::um::backed(at as u64, end - at);
        }
        at = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

#[cfg(not(windows))]
fn readable(_: u64, _: usize) -> bool {
    false
}

/// A copy of the title's memory `[at, at + len)`, if it can be read.
fn read(at: u64, len: usize) -> Option<Vec<u8>> {
    if at == 0 || len == 0 || !readable(at, len) {
        return None;
    }
    #[cfg(windows)]
    {
        // Through a lazily bound page's pool view where the CPU never
        // touched it (and no fault reaches here).
        let mut out = vec![0u8; len];
        let t0 = std::time::Instant::now();
        let r = victory_gpu::um::read_title(at, &mut out).then_some(out);
        victory_gpu::nativeas::caller_read(true, t0.elapsed().as_micros() as u64, len as u64);
        r
    }
    #[cfg(not(windows))]
    None
}

fn hex(bytes: &[u8]) -> String {
    bytes
        .chunks(4)
        .map(|d| {
            let mut w = [0; 4];
            w[..d.len()].copy_from_slice(d);
            format!("{:08x}", u32::from_le_bytes(w))
        })
        .collect::<Vec<_>>()
        .join(" ")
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

/// The geometries of a bottom level element, if they read.
fn geometries(e: &Batched) -> Option<Vec<Geometry>> {
    geometries_at(e.count, e.layout, e.descs)
}

/// `count` geometry descriptions at `descs`, in `layout` (0 an array, 1 an
/// array of pointers).
fn geometries_at(count: u32, layout: u32, descs: u64) -> Option<Vec<Geometry>> {
    let n = count as usize;
    if n == 0 || n > MOST {
        return None;
    }
    match layout {
        0 => read(descs, n * rtdesc::GEOMETRY_BYTES)?
            .chunks_exact(rtdesc::GEOMETRY_BYTES)
            .map(Geometry::parse)
            .collect(),
        1 => read(descs, n * 8)?
            .chunks_exact(8)
            .map(|p| {
                let at = u64::from_le_bytes(p.try_into().unwrap());
                Geometry::parse(&read(at, rtdesc::GEOMETRY_BYTES)?)
            })
            .collect(),
        _ => None,
    }
}

/// Whether this is one of the first [`SAMPLES`] of the shape named `shape`.
fn first(shape: impl Into<String>) -> bool {
    let mut guard = SHAPES.lock().unwrap_or_else(|e| e.into_inner());
    let n = guard
        .get_or_insert_with(HashMap::new)
        .entry(shape.into())
        .or_default();
    *n += 1;
    *n <= SAMPLES
}

/// What an element is and points at, logged as `shape`.
fn describe(shape: &str, call: u64, index: usize, e: &Batched, geometries: Option<&[Geometry]>) {
    tracing::info!(
        shape,
        call,
        index,
        dest = format_args!("{:#x}", e.dest),
        kind = e.kind,
        flags = format_args!("{:#x}", e.flags),
        count = e.count,
        layout = e.layout,
        descs = format_args!("{:#x}", e.descs),
        source = format_args!("{:#x}", e.source),
        scratch = format_args!("{:#x}", e.scratch),
        postbuilds = e.postbuilds,
        postbuild = format_args!("{:#x}", e.postbuild),
        tail = ?e.tail,
        "rt watch: batched element"
    );
    // The requests after the build (a destination and an info type each).
    if e.postbuilds != 0
        && let Some(b) = read(e.postbuild, 16 * (e.postbuilds as usize).min(4))
    {
        tracing::info!(
            shape,
            raw = hex(&b),
            "rt watch: batched element, post-build requests"
        );
    }
    // The memory the descriptions are in: more than they need, to show a
    // stride that is not the public one.
    let size = if e.bottom() {
        2 * rtdesc::GEOMETRY_BYTES + 16
    } else {
        2 * rtdesc::INSTANCE_BYTES
    };
    if let Some(b) = read(e.descs, size) {
        tracing::info!(
            shape,
            raw = hex(&b),
            "rt watch: batched element, descriptions raw"
        );
        if e.bottom() {
            for g in b
                .chunks_exact(rtdesc::GEOMETRY_BYTES)
                .filter_map(Geometry::parse)
            {
                tracing::info!(shape, ?g, "rt watch: batched element, geometry");
            }
        } else if let Some(i) = rtdesc::Instance::parse(&b) {
            tracing::info!(shape, ?i, "rt watch: batched element, first instance");
        }
    }
    // Vertices and indices of the first triangles.
    if let Some(Shape::Triangles(t)) = geometries.and_then(|g| g.first()).map(|g| g.shape) {
        let vertices = read(t.vertices, 64);
        let indices = read(t.indices, 24);
        tracing::info!(
            shape,
            vertices = ?vertices.as_deref().map(hex),
            indices = ?indices.as_deref().map(hex),
            "rt watch: batched element, first vertices and indices"
        );
    }
}

/// Counts what a batch carries, and logs shapes not seen before.
fn observe(call: u64, elements: &[Batched]) {
    let mut seen = DESTINATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(HashSet::new);
    let mut batch = Batches::default();
    for (i, e) in elements.iter().enumerate() {
        if seen.len() < 1 << 22 && seen.insert(e.dest) {
            batch.fresh += 1;
        } else {
            batch.again += 1;
        }
        *batch.flags.entry(e.flags).or_default() += 1;
        batch.updates += u64::from(e.update());
        let mut shapes = Vec::new();
        let mut read_geometries = None;
        if e.bottom() {
            batch.bottom += 1;
            batch.geometries += u64::from(e.count);
            read_geometries = geometries(e);
            match &read_geometries {
                Some(gs) => {
                    for g in gs {
                        match g.shape {
                            Shape::Triangles(t) => {
                                batch.triangles += t.triangles();
                                *batch
                                    .formats
                                    .entry((t.vertex_format, t.index_format))
                                    .or_default() += 1;
                                if t.position_bytes().is_none() || t.index_bytes().is_none() {
                                    shapes.push(format!(
                                        "format {}/{}",
                                        t.vertex_format, t.index_format
                                    ));
                                }
                            }
                            Shape::Boxes(b) => {
                                batch.boxes += b.count;
                                shapes.push("boxes".into());
                            }
                        }
                    }
                }
                None => {
                    batch.unread += u64::from(e.count);
                    shapes.push("unread geometries".into());
                }
            }
            shapes.push(
                if e.count == 1 {
                    "bottom, 1 geometry"
                } else {
                    "bottom, geometries"
                }
                .into(),
            );
        } else {
            batch.top += 1;
            batch.instances += u64::from(e.count);
            shapes.push(format!("kind {}", e.kind));
        }
        if e.update() {
            shapes.push("update".into());
        }
        if e.layout != 0 {
            shapes.push(format!("layout {}", e.layout));
        }
        if e.source != 0 {
            shapes.push("source".into());
        }
        if !e.plain_tail() {
            shapes.push("tail".into());
        }
        if e.postbuilds != 1 {
            shapes.push(format!("postbuilds {}", e.postbuilds));
        }
        let early = call < RAW_CALLS && i < RAW_DESCS;
        let new: Vec<_> = shapes.iter().filter(|s| first(s.as_str())).collect();
        if early || !new.is_empty() {
            let why = if new.is_empty() {
                "first calls".to_string()
            } else {
                new.iter()
                    .map(|s| s.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            describe(&why, call, i, e, read_geometries.as_deref());
        }
    }
    add(|s| {
        let b = &mut s.batched;
        b.bottom += batch.bottom;
        b.top += batch.top;
        b.updates += batch.updates;
        b.geometries += batch.geometries;
        b.triangles += batch.triangles;
        b.boxes += batch.boxes;
        b.instances += batch.instances;
        b.fresh += batch.fresh;
        b.again += batch.again;
        b.unread += batch.unread;
        for (k, n) in batch.flags {
            *b.flags.entry(k).or_default() += n;
        }
        for (k, n) in batch.formats {
            *b.formats.entry(k).or_default() += n;
        }
    });
}

/// A geometry with no triangles (the description array's unused slots).
#[cfg(windows)]
fn empty_geometry(g: &Geometry) -> bool {
    matches!(g.shape, Shape::Triangles(t) if t.vertex_count == 0 || t.triangles() == 0)
}

/// Whether the CPU can read every range of a geometry's buffers: title memory
/// is there. (A build the card reads unbacked memory for can hang it.)
#[cfg(windows)]
fn readable_geometry(g: &Geometry) -> bool {
    match g.shape {
        // The console's quantised positions (format 16: a 32-byte header
        // before them, 8 bytes a vertex) and packed indices (format 53: a
        // header, block records, a dword a triangle, then 16-bit indices,
        // here up to the triangles' dwords), with the stride's low 15 bits.
        Shape::Triangles(t) if t.vertex_format == 16 || t.index_format == 53 => {
            let stride = t.stride & 0x7FFF;
            let Some(last) = t.vertex_count.checked_sub(1) else {
                return false;
            };
            let (vat, vlen) = match t.vertex_format {
                16 => (t.vertices.wrapping_sub(32), 32 + u64::from(last) * stride + 8),
                _ => match t.vertex_extent() {
                    Some(_) => (t.vertices, u64::from(last) * stride + 12),
                    None => return false,
                },
            };
            let indices = match t.index_format {
                0 => true,
                53 => read(t.indices, 8).is_some_and(|h| {
                    let d0 = u32::from_le_bytes(h[0..4].try_into().unwrap());
                    let d1 = u32::from_le_bytes(h[4..8].try_into().unwrap());
                    readable(t.indices, (12 + 16 * u64::from(d0 & 0x1FFFF) + 4 * u64::from(d1)) as usize)
                }),
                _ => t.index_extent().is_some_and(|n| readable(t.indices, n as usize)),
            };
            readable(vat, vlen as usize) && indices && (t.transform == 0 || readable(t.transform, 48))
        }
        Shape::Triangles(t) => {
            let (Some(vertices), Some(indices)) = (t.vertex_extent(), t.index_extent()) else {
                return false;
            };
            readable(t.vertices, vertices as usize)
                && (t.index_format == 0 || readable(t.indices, indices as usize))
                && (t.transform == 0 || readable(t.transform, 48))
        }
        Shape::Boxes(b) => {
            b.count != 0 && readable(b.start, ((b.count - 1) * b.stride + 24) as usize)
        }
    }
}

/// The bottom level elements of a batch, built natively next to the console's.
#[cfg(windows)]
fn build_natively(list: usize, elements: &[Batched]) {
    let began = Instant::now();
    use victory_gpu::nativeas::{Build, Job, Top};
    let builds: Vec<Job> = elements
        .iter()
        .filter_map(|e| {
            if e.bottom() {
                return Some(Job::Bottom(Build {
                    dest: e.dest,
                    source: e.source,
                    flags: e.flags,
                    geometries: geometries(e)?,
                    posts: posts(e),
                }));
            }
            if e.kind != rtdesc::TOP_LEVEL
                || (e.count == 0 && !native_only())
                || e.count as usize > MOST * 8
            {
                return None;
            }
            // What the title's CPU has written of the instances: the
            // structure each names (the last 8 bytes of 64).
            // (Reading it is slow, the memory is write-combined: one build in
            // eight, which is enough to count and to keep structures in use.)
            static TOPS: AtomicU64 = AtomicU64::new(0);
            let sampled = TOPS.fetch_add(1, Ordering::Relaxed).is_multiple_of(8);
            let structures = if e.layout == 0 && sampled {
                read(e.descs, e.count as usize * rtdesc::INSTANCE_BYTES)
                    .map(|b| {
                        b.chunks_exact(rtdesc::INSTANCE_BYTES)
                            .map(|i| u64::from_le_bytes(i[56..64].try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            Some(Job::Top(Top {
                dest: e.dest,
                flags: e.flags,
                count: e.count,
                descs: e.descs,
                layout: e.layout,
                structures,
                posts: posts(e),
            }))
        })
        .collect();
    victory_gpu::nativeas::decoded(began.elapsed().as_micros() as u64);
    victory_gpu::nativeas::record(list as *const victory_gpu::object::Object, builds);
}

extern "system" fn build(this: usize, list: usize, count: u32, descs: usize) {
    let call = BUILD_CALLS.fetch_add(1, Ordering::Relaxed);
    if on() {
        add(|s| {
            s.builds += 1;
            s.build_descs += u64::from(count);
        });
    }
    if descs != 0 && count != 0 && (on() || native() || heat_bottoms()) {
        let n = (count as usize).min(MOST);
        let elements: Vec<Batched> = read(descs as u64, n * rtdesc::BATCHED_BYTES)
            .map(|b| rtdesc::batch(&b, n).collect())
            .unwrap_or_default();
        if on() {
            observe(call, &elements);
        }
        #[cfg(windows)]
        if heat_bottoms() {
            tell_bottoms(&elements);
        }
        #[cfg(windows)]
        if native() {
            build_natively(list, &elements);
            if native_only() {
                return;
            }
        }
    }
    let address = BUILD_AT.load(Ordering::Acquire);
    // SAFETY: bound only once the DLL's export is stored; its shape is the
    // mangled name's (`this`, a command list, a count, the descriptions).
    let original: extern "system" fn(usize, usize, u32, usize) =
        unsafe { std::mem::transmute(address) };
    original(this, list, count, descs);
}

/// What the structures of a rehydration are (bottom level, with their
/// geometry descriptions and the sizes the title gave), for the watch and for
/// native structures of them.
fn rehydrated(
    count: u32,
    descs: usize,
    sizes: usize,
) -> Vec<(u64, u32, u32, u64, Option<Vec<Geometry>>)> {
    let n = (count as usize).min(MOST);
    let Some(bytes) = read(descs as u64, n * BUILD_DESC_BYTES) else {
        return Vec::new();
    };
    let sizes = read(sizes as u64, n * 8).unwrap_or_default();
    bytes
        .chunks_exact(BUILD_DESC_BYTES)
        .enumerate()
        .filter_map(|(i, d)| {
            let word = |at: usize| u32::from_le_bytes(d[at..at + 4].try_into().unwrap());
            let dest = u64::from_le_bytes(d[0..8].try_into().unwrap());
            let (kind, flags, n, layout) = (word(8), word(12), word(16), word(20));
            let geometry = u64::from_le_bytes(d[24..32].try_into().unwrap());
            if kind != rtdesc::BOTTOM_LEVEL {
                return None;
            }
            let size = sizes
                .get(8 * i..8 * i + 8)
                .map_or(0, |s| u64::from_le_bytes(s.try_into().unwrap()));
            Some((dest, flags, n, size, geometries_at(n, layout, geometry)))
        })
        .collect()
}

extern "system" fn rehydrate(
    this: usize,
    list: usize,
    count: u32,
    descs: usize,
    sizes: usize,
) -> i32 {
    let call = REHYDRATE_CALLS.fetch_add(1, Ordering::Relaxed);
    let (mut bottom, mut top, mut geometries, mut instances) = (0u64, 0u64, 0u64, 0u64);
    if descs != 0 && on() {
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
                tracing::info!(
                    call,
                    count,
                    desc = i,
                    kind,
                    flags,
                    n,
                    raw,
                    "rt watch: rehydration"
                );
            }
        }
    }
    let structures = if native_rehydrated() || on() {
        rehydrated(count, descs, sizes)
    } else {
        Vec::new()
    };
    if on() {
        for (i, (dest, flags, n, size, geometries)) in structures.iter().enumerate() {
            if call < RAW_CALLS && i < RAW_DESCS {
                let triangles: u64 = geometries
                    .iter()
                    .flatten()
                    .map(|g| match g.shape {
                        Shape::Triangles(t) => t.triangles(),
                        Shape::Boxes(b) => b.count,
                    })
                    .sum();
                // What the first geometry's buffers hold, if the card's
                // addresses are readable here: real data or not.
                let sample = geometries.iter().flatten().find_map(|g| match g.shape {
                    Shape::Triangles(t) => Some((read(t.vertices, 64), read(t.indices, 24))),
                    Shape::Boxes(_) => None,
                });
                tracing::info!(
                    call,
                    i,
                    dest = format_args!("{dest:#x}"),
                    flags = format_args!("{flags:#x}"),
                    geometries = n,
                    size,
                    triangles,
                    read = geometries.is_some(),
                    first = ?geometries.iter().flatten().next(),
                    vertices = ?sample.as_ref().and_then(|(v, _)| v.as_deref()).map(hex),
                    indices = ?sample.as_ref().and_then(|(_, i)| i.as_deref()).map(hex),
                    "rt watch: rehydration, decoded"
                );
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
    }
    let address = REHYDRATE_AT.load(Ordering::Acquire);
    // SAFETY: as in `build`; five arguments, an `HRESULT` back.
    let original: extern "system" fn(usize, usize, u32, usize, usize) -> i32 =
        unsafe { std::mem::transmute(address) };
    // With the host's structures alone the build does not read the source:
    // S_OK.
    let result = if native_only() { 0 } else { original(this, list, count, descs, sizes) };
    #[cfg(windows)]
    if result >= 0 && native_rehydrated() {
        let jobs: Vec<victory_gpu::nativeas::Job> = structures
            .into_iter()
            .map(|(dest, flags, n, size, geometries)| {
                // The first few structures the CPU finds no geometry of, and why.
                static SAID: AtomicU64 = AtomicU64::new(0);
                let bad = geometries.as_ref().map_or(Some(None), |g| {
                    g.iter().find(|g| !(empty_geometry(g) || readable_geometry(g))).map(|g| Some(*g))
                });
                if let Some(bad) = bad.filter(|_| SAID.fetch_add(1, Ordering::Relaxed) < 12) {
                    tracing::info!(
                        dest = format_args!("{dest:#x}"),
                        geometries = n,
                        read = geometries.is_some(),
                        unreadable = ?bad,
                        "rt native: a streamed-in structure whose geometry the CPU cannot read"
                    );
                }
                let geometries = geometries.unwrap_or_default();
                victory_gpu::nativeas::Job::Rehydrated(victory_gpu::nativeas::Rehydrated {
                    dest,
                    flags,
                    size,
                    backed: !geometries.is_empty()
                        && geometries.iter().all(|g| empty_geometry(g) || readable_geometry(g)),
                    geometries,
                    delayed: false,
                })
            })
            .collect();
        victory_gpu::nativeas::record(list as *const victory_gpu::object::Object, jobs);
    }
    result
}

extern "system" fn copy(this: usize, list: usize, dest: u64, source: u64, mode: u32) {
    if on() {
        add(|s| s.copies[(mode as usize).min(4)] += 1);
    }
    #[cfg(windows)]
    if native() {
        victory_gpu::nativeas::record(
            list as *const victory_gpu::object::Object,
            vec![victory_gpu::nativeas::Job::Copy(victory_gpu::nativeas::Copy {
                dest,
                source,
                mode,
            })],
        );
        if native_only() {
            return;
        }
    }
    let address = COPY_AT.load(Ordering::Acquire);
    // SAFETY: as in `build`; the mangled name's shape (`this`, a command
    // list, two addresses, the mode).
    let original: extern "system" fn(usize, usize, u64, u64, u32) =
        unsafe { std::mem::transmute(address) };
    original(this, list, dest, source, mode);
}

/// The wrapper of export `name` of `dll`, or `address` itself.
fn wrap(dll: &str, name: &str, address: usize) -> usize {
    if address == 0 || !dll.eq_ignore_ascii_case("XboxBvhBuilder.dll") || !(on() || native() || heat_bottoms()) {
        return address;
    }
    let (slot, wrapper) = match name {
        BUILD => (&BUILD_AT, build as *const () as usize),
        REHYDRATE => (&REHYDRATE_AT, rehydrate as *const () as usize),
        COPY => (&COPY_AT, copy as *const () as usize),
        _ => return address,
    };
    match slot.compare_exchange(0, address, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => wrapper,
        Err(bound) if bound == address => wrapper,
        Err(_) => address,
    }
}

/// Resolves through `inner`, binding the structure builder's two exports
/// to the watchers above when `VICTORY_RT_WATCH=1` or `VICTORY_RT_NATIVE_AS=1`.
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
