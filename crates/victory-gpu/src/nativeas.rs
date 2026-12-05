//! Native acceleration structures for the card's own ray-tracing units
//! (`VICTORY_RT_NATIVE_AS=1`; DXR on the host device).
//!
//! The title builds its bottom level structures through the console's
//! structure builder, which writes a node tree of its own that the title's
//! trace programs walk. Next to every such build this records a host
//! `BuildRaytracingAccelerationStructure` of the same triangles, read from
//! the title's own vertex and index buffers (title addresses are the card's
//! in unified memory, [`crate::um::gpu_at`]: no copy), into a structure of
//! ours. A table keeps them: the console structure's address, the native
//! structure that stands for it. Nothing reads them yet, and the console's
//! builder runs unchanged, so this only costs: the line per frame says what
//! (builds, bytes, failures, CPU time; the card's time is the `port: native
//! as build` stamp of `VICTORY_PORT_TIMES=1`).
//!
//! - **Bottom level:** a batch's element becomes one build, or an update
//!   when the title asks for one and the source is in the table with the
//!   same shape ([`victory_formats::rtdesc::signature`]); a structure built
//!   again at the same console address keeps its block of memory while it
//!   fits.
//! - **Results** lie in slabs of [`SLAB`], made as they are needed, in blocks
//!   by size class ([`victory_formats::rtdesc::block_bytes`]) kept on free
//!   lists; a structure not built for a while is dropped from the table
//!   ([`STALE`]), a slab with none in it for [`IDLE`] is let go, and its
//!   memory freed once no list can name it ([`RETIRED`]). The slabs together
//!   are capped (`VICTORY_RT_NATIVE_AS_MB`, default 512): the card is short
//!   of memory already.
//! - **Scratch** is one buffer, bumped along within a batch and rewound for
//!   the next. The card runs the title's lists in the order they were
//!   submitted, and a barrier on every resource opens and closes each batch's
//!   builds, so a later batch's builds never touch scratch before an earlier
//!   one's are done, whenever the lists are recorded.
//! - **Switches:** `VICTORY_RT_NATIVE_AS_UPDATES=0` builds every structure
//!   afresh (no update, and not made to be updated);
//!   `VICTORY_RT_NATIVE_AS_LIMIT=n` builds at most `n` structures of each
//!   batch (0: none, which leaves only the hand-over of the list);
//!   `VICTORY_RT_NATIVE_AS_MB` caps the results,
//!   `VICTORY_RT_NATIVE_SCRATCH_MB` sizes the scratch.
//! - **Top level:** the instance descriptions point at console structures,
//!   and the title or its shaders may have written them just before the
//!   build, so a compute pass over the title's instance memory on the card
//!   ([`REWRITE`]) copies each into a buffer of ours with the structure
//!   replaced by the native one from the table (0, an inactive instance,
//!   without one), and one native build reads that. Transform, id, mask and
//!   flags are the title's. The table of pairs goes up in the list's own
//!   upload memory. Bottom level structures streamed in (rehydrated) are not
//!   in the table yet: their instances are inactive and counted.
//!
//! shortcut: geometry the table has no native structure for (a failure in
//! the line) is left to the console builder, and an update whose source
//! failed is a full build.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use victory_formats::rtdesc::{self, Geometry, Shape};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::external::Recording;
use crate::object::This;

/// Bytes of a slab of results: the card is asked for no more than the
/// structures need, a slab at a time.
const SLAB: u64 = 16 << 20;
/// How long a slab with no structure in it is kept, and how long a slab let
/// go waits for the lists that may still name it.
const IDLE: Duration = Duration::from_secs(5);
const RETIRED: Duration = Duration::from_secs(15);
/// Most instances a top level structure may have.
const INSTANCES: usize = 32768;
/// Frames after which a structure nothing built again is let go.
const STALE: u64 = 600;
/// Most geometries one structure may have.
const GEOMETRIES: usize = 4096;
const ALIGN: u64 = 256;

/// `VICTORY_RT_NATIVE_AS=1`.
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_NATIVE_AS").is_some_and(|v| v == "1"))
}

fn mb(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
        << 20
}

/// `VICTORY_RT_NATIVE_AS_UPDATES` (default on) and
/// `VICTORY_RT_NATIVE_AS_LIMIT` (default no limit).
fn switches() -> (bool, usize) {
    static SWITCHES: OnceLock<(bool, usize)> = OnceLock::new();
    *SWITCHES.get_or_init(|| {
        let updates = std::env::var_os("VICTORY_RT_NATIVE_AS_UPDATES").is_none_or(|v| v != "0");
        let limit = std::env::var("VICTORY_RT_NATIVE_AS_LIMIT")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(usize::MAX);
        tracing::info!(
            updates,
            limit = limit.min(1 << 20),
            "native acceleration structures: switches (VICTORY_RT_NATIVE_AS_UPDATES, VICTORY_RT_NATIVE_AS_LIMIT)"
        );
        (updates, limit)
    })
}

/// A structure to build: a bottom level element of a batch, read.
pub struct Build {
    pub dest: u64,
    pub source: u64,
    pub flags: u32,
    pub geometries: Vec<Geometry>,
}

/// Why a structure was not built natively.
#[derive(Clone, Copy)]
enum Fail {
    /// A buffer is not in unified memory (or its mirror is not made yet).
    Address,
    /// A vertex or index format the card's builder does not take, or a
    /// description that is not one.
    Format,
    /// An address or stride the format does not allow.
    Align,
    /// The host has no size for it.
    Size,
    /// Not room in the batch's scratch.
    Scratch,
    /// Not room for the result (cap, or the card refused memory).
    Memory,
}

const FAILS: [&str; 6] = [
    "address",
    "format",
    "alignment",
    "size",
    "scratch",
    "memory",
];

const BUILDS: usize = 0;
const UPDATES: usize = 1;
const FRESH: usize = 2;
const MOVED: usize = 3;
const RESULT: usize = 4;
const SCRATCH: usize = 5;
const MICROS: usize = 6;
const BATCHES: usize = 7;
const TRIANGLES: usize = 8;
const GEOMETRY: usize = 9;
const SHORT: usize = 10;
const LIMITED: usize = 11;
/// Microseconds: in the recorder without the hand-over of the list, in
/// sizing, in translating addresses, in the host's build calls, and in
/// reading the title's descriptions (the caller's).
const IN_CLOSURE: usize = 12;
const SIZING: usize = 13;
const ADDRESSES: usize = 14;
const ISSUING: usize = 15;
const DECODING: usize = 16;
const TOPS: usize = 17;
const TOP_INSTANCES: usize = 18;
/// Of those, read from the title's CPU view, with a native structure,
/// and with none written (0).
const TOP_READ: usize = 19;
const TOP_NATIVE: usize = 20;
const TOP_BLANK: usize = 21;
const TOP_RESULT: usize = 22;
const FAIL: usize = 23;
/// Since the last line.
static STATS: [AtomicU64; FAIL + FAILS.len()] = [const { AtomicU64::new(0) }; FAIL + FAILS.len()];

fn count(stat: usize, n: u64) {
    STATS[stat].fetch_add(n, Relaxed);
}

/// Microseconds the caller spent reading a batch's descriptions.
pub fn decoded(micros: u64) {
    count(DECODING, micros);
}

struct Api {
    device: ID3D12Device5,
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        let device: ID3D12Device5 = crate::external::host_device()?.cast().ok()?;
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: the feature's own structure and size.
        let asked = unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
        };
        if asked.is_err() || options.RaytracingTier.0 < D3D12_RAYTRACING_TIER_1_0.0 {
            tracing::warn!(
                "native acceleration structures: the host device has no DXR (VICTORY_RT_NATIVE_AS)"
            );
            return None;
        }
        tracing::info!(
            tier = options.RaytracingTier.0,
            "native acceleration structures: the host device builds them (VICTORY_RT_NATIVE_AS)"
        );
        Some(Api { device })
    })
    .as_ref()
}

#[derive(Clone, Copy)]
struct Block {
    slab: u32,
    gpu: u64,
    bytes: u64,
}

struct Slab {
    #[allow(dead_code)]
    buffer: ID3D12Resource,
    gpu: u64,
    size: u64,
    used: u64,
    /// Blocks handed out and not given back.
    live: usize,
    /// Since when no block is live.
    idle: Option<Instant>,
}

struct Entry {
    block: Block,
    signature: u64,
    /// Geometries of a bottom level structure, instances of a top level one.
    geometries: usize,
    top: bool,
    /// The flags the host build was made with.
    flags: u32,
    result: u64,
    scratch: u64,
    update_scratch: u64,
    frame: u64,
}

struct Scratch {
    buffer: Option<(ID3D12Resource, u64)>,
    used: u64,
}

struct State {
    table: HashMap<u64, Entry>,
    /// Changes whenever the table does.
    version: u64,
    slabs: BTreeMap<u32, Slab>,
    next_slab: u32,
    /// Slabs let go, kept until the card is done with the lists that name
    /// them: since when, the buffer, its size.
    retired: Vec<(Instant, ID3D12Resource, u64)>,
    free: HashMap<u64, Vec<Block>>,
    /// Bytes of slabs held (retired ones too), and the most there were.
    held: u64,
    high: u64,
    /// Bytes of blocks handed out.
    in_use: u64,
    cap: u64,
    scratch: Scratch,
    scratch_bytes: u64,
    /// The instances of a top level build, rewritten.
    instances: Option<(ID3D12Resource, u64)>,
    /// Sizes by shape and flags: result, scratch, update scratch.
    sizes: HashMap<(u64, u32), (u64, u64, u64)>,
    next_sweep: u64,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();

fn locked() -> std::sync::MutexGuard<'static, State> {
    STATE
        .get_or_init(|| {
            Mutex::new(State {
                table: HashMap::new(),
                version: 0,
                slabs: BTreeMap::new(),
                next_slab: 0,
                retired: Vec::new(),
                free: HashMap::new(),
                held: 0,
                high: 0,
                in_use: 0,
                cap: mb("VICTORY_RT_NATIVE_AS_MB", 512),
                scratch: Scratch {
                    buffer: None,
                    used: 0,
                },
                scratch_bytes: mb("VICTORY_RT_NATIVE_SCRATCH_MB", 32),
                instances: None,
                sizes: HashMap::new(),
                next_sweep: 0,
            })
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// A default-heap buffer of `size` bytes in `initial`, for structures or
/// scratch.
fn buffer(api: &Api, size: u64, initial: D3D12_RESOURCE_STATES) -> Option<(ID3D12Resource, u64)> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a device-local buffer.
    let made = unsafe {
        api.device.CreateCommittedResource(
            &heap,
            crate::host::not_resident(),
            &desc,
            initial,
            None,
            &mut buffer,
        )
    };
    let buffer = made.ok().and(buffer)?;
    crate::host::resident(&buffer).ok()?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some((buffer, gpu))
}

impl State {
    /// A block of `bytes` (a [`rtdesc::block_bytes`]), from a free list, a
    /// slab with room, or a new slab.
    fn block(&mut self, api: &Api, bytes: u64) -> Option<Block> {
        let block = self.take(api, bytes)?;
        let slab = self.slabs.get_mut(&block.slab)?;
        slab.live += 1;
        slab.idle = None;
        self.in_use += bytes;
        Some(block)
    }

    fn take(&mut self, api: &Api, bytes: u64) -> Option<Block> {
        if let Some(block) = self.free.get_mut(&bytes).and_then(Vec::pop) {
            return Some(block);
        }
        if let Some((&id, slab)) = self
            .slabs
            .iter_mut()
            .find(|(_, s)| s.size - s.used >= bytes)
        {
            let block = Block {
                slab: id,
                gpu: slab.gpu + slab.used,
                bytes,
            };
            slab.used += bytes;
            return Some(block);
        }
        let size = SLAB.max(bytes);
        if self.held + size > self.cap {
            return None;
        }
        let (buffer, gpu) = buffer(
            api,
            size,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        crate::host::name(&buffer, || "native acceleration structures".into());
        self.held += size;
        self.high = self.high.max(self.held);
        let id = self.next_slab;
        self.next_slab += 1;
        self.slabs.insert(
            id,
            Slab {
                buffer,
                gpu,
                size,
                used: bytes,
                live: 0,
                idle: None,
            },
        );
        Some(Block {
            slab: id,
            gpu,
            bytes,
        })
    }

    fn release(&mut self, block: Block) {
        self.free.entry(block.bytes).or_default().push(block);
        self.in_use -= block.bytes;
        if let Some(slab) = self.slabs.get_mut(&block.slab) {
            slab.live -= 1;
            if slab.live == 0 {
                slab.idle = Some(Instant::now());
            }
        }
    }

    /// `bytes` of scratch for a build of the batch being recorded.
    fn scratch(&mut self, api: &Api, bytes: u64) -> Option<u64> {
        let size = self.scratch_bytes;
        let ring = &mut self.scratch;
        if ring.buffer.is_none() {
            let (buffer, gpu) = buffer(api, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
            crate::host::name(&buffer, || "native acceleration structure scratch".into());
            ring.buffer = Some((buffer, gpu));
        }
        let (_, gpu) = ring.buffer.as_ref()?;
        let at = ring.used.next_multiple_of(ALIGN);
        if at + bytes > size {
            count(SHORT, bytes);
            return None;
        }
        ring.used = at + bytes;
        Some(gpu + at)
    }

    /// Drops what no build named for [`STALE`] frames, lets go of slabs
    /// that have been empty for [`IDLE`], and of those let go long enough ago
    /// that no list names them.
    fn sweep(&mut self, frame: u64) {
        if frame < self.next_sweep {
            return;
        }
        self.next_sweep = frame + 64;
        let stale: Vec<u64> = self
            .table
            .iter()
            .filter(|(_, e)| e.frame + STALE < frame)
            .map(|(&at, _)| at)
            .collect();
        for at in stale {
            if let Some(entry) = self.table.remove(&at) {
                self.version += 1;
                self.release(entry.block);
            }
        }
        let empty: Vec<u32> = self
            .slabs
            .iter()
            .filter(|(_, s)| s.live == 0 && s.idle.is_some_and(|t| t.elapsed() >= IDLE))
            .map(|(&id, _)| id)
            .collect();
        for id in empty {
            if let Some(slab) = self.slabs.remove(&id) {
                for blocks in self.free.values_mut() {
                    blocks.retain(|b| b.slab != id);
                }
                self.retired.push((Instant::now(), slab.buffer, slab.size));
            }
        }
        let held = &mut self.held;
        self.retired.retain(|(since, _, size)| {
            let keep = since.elapsed() < RETIRED;
            if !keep {
                *held -= size;
            }
            keep
        });
    }
}

/// The card's address of title memory `[at, at + len)`.
fn host_address(at: u64, len: u64) -> Option<u64> {
    if let Some(gpu) = crate::um::gpu_at(at, len) {
        return Some(gpu);
    }
    let (buffer, offset) = crate::um::mirror_at(at, len)?;
    // SAFETY: a live buffer.
    Some(unsafe { buffer.GetGPUVirtualAddress() } + offset)
}

fn geometry(g: &Geometry) -> Result<D3D12_RAYTRACING_GEOMETRY_DESC, Fail> {
    let flags = D3D12_RAYTRACING_GEOMETRY_FLAGS(g.flags as i32 & 3);
    match g.shape {
        Shape::Triangles(t) => {
            let indexed = t.index_format != 0;
            let (vertices, indices) = (
                t.vertex_extent().ok_or(Fail::Format)?,
                t.index_extent().ok_or(Fail::Format)?,
            );
            let (component, index_format) = (
                t.component_bytes().ok_or(Fail::Format)?,
                t.index_format_uint().ok_or(Fail::Format)?,
            );
            if t.stride == 0 || t.vertex_count == 0 || (indexed && t.index_count == 0) {
                return Err(Fail::Format);
            }
            let index_bytes = t.index_bytes().ok_or(Fail::Format)?;
            if t.stride % component != 0
                || t.stride >= 1 << 32
                || t.vertices % component != 0
                || (indexed && t.indices % index_bytes != 0)
                || t.transform % 16 != 0
            {
                return Err(Fail::Align);
            }
            let vertex_buffer = host_address(t.vertices, vertices).ok_or(Fail::Address)?;
            let index_buffer = if indexed {
                host_address(t.indices, indices).ok_or(Fail::Address)?
            } else {
                0
            };
            let transform = if t.transform != 0 {
                host_address(t.transform, 48).ok_or(Fail::Address)?
            } else {
                0
            };
            Ok(D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: flags,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: transform,
                        IndexFormat: DXGI_FORMAT(index_format as i32),
                        VertexFormat: DXGI_FORMAT(t.vertex_format as i32),
                        IndexCount: if indexed { t.index_count } else { 0 },
                        VertexCount: t.vertex_count,
                        IndexBuffer: index_buffer,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: vertex_buffer,
                            StrideInBytes: t.stride,
                        },
                    },
                },
            })
        }
        Shape::Boxes(b) => {
            if b.stride < 24 || b.count == 0 {
                return Err(Fail::Format);
            }
            if b.start % 8 != 0 || b.stride % 8 != 0 {
                return Err(Fail::Align);
            }
            let start =
                host_address(b.start, (b.count - 1) * b.stride + 24).ok_or(Fail::Address)?;
            Ok(D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: flags,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: b.count,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: start,
                            StrideInBytes: b.stride,
                        },
                    },
                },
            })
        }
    }
}

fn uav_barrier(list: &ID3D12GraphicsCommandList4) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                pResource: std::mem::ManuallyDrop::new(None),
            }),
        },
    };
    // SAFETY: an open list; a barrier on no resource waits for all of them.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

/// The host flags a title's build flags become: not compaction (nothing
/// compacts a structure of ours), made to be updated only if `updatable`,
/// and an update only if `update`.
fn host_flags(
    flags: u32,
    update: bool,
    updatable: bool,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    let kept = rtdesc::PREFER_FAST_TRACE | rtdesc::PREFER_FAST_BUILD | rtdesc::MINIMIZE_MEMORY;
    let mut f = flags & (kept | if updatable { rtdesc::ALLOW_UPDATE } else { 0 });
    if f & rtdesc::PREFER_FAST_TRACE != 0 {
        f &= !rtdesc::PREFER_FAST_BUILD;
    }
    if update {
        f |= rtdesc::PERFORM_UPDATE;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// What a batch has recorded so far.
struct Batch {
    /// The barrier before the first build is in.
    armed: bool,
    built: usize,
    /// Destinations and sources of its builds: a build that reads or
    /// rewrites one of them waits for the build before.
    touched: HashSet<u64>,
    /// The table of native structures for the instance pass: its address and
    /// mask, and the table's version it was made from.
    lookup: Option<(u64, u32, u64)>,
}

/// Records the native build of `b`.
fn one(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    b: &Build,
    frame: u64,
    batch: &mut Batch,
) -> Result<(), Fail> {
    if b.geometries.is_empty() || b.geometries.len() > GEOMETRIES {
        return Err(Fail::Format);
    }
    let (updates, _) = switches();
    let signature = rtdesc::signature(&b.geometries);
    let timed = crate::clock::Instant::now();
    let descs = b
        .geometries
        .iter()
        .map(geometry)
        .collect::<Result<Vec<_>, _>>()?;
    count(ADDRESSES, timed.elapsed().as_micros() as u64);
    // An update needs a source of ours built to be updated, of the same
    // shape: the same geometries with the same counts, formats and flags.
    let source = (updates && b.flags & rtdesc::PERFORM_UPDATE != 0)
        .then(|| state.table.get(&b.source))
        .flatten()
        .filter(|s| {
            !s.top
                && s.signature == signature
                && s.geometries == descs.len()
                && s.flags & rtdesc::ALLOW_UPDATE != 0
                && s.update_scratch > 0
        })
        .map(|s| (s.block.gpu, s.result, s.scratch, s.update_scratch));
    let flags = host_flags(b.flags, source.is_some(), updates);
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: flags,
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: descs.as_ptr(),
        },
    };
    // Sizes: of the source, or of a shape built this way before, or asked
    // of the host (they do not depend on addresses).
    let key = (signature, flags.0 as u32 & !rtdesc::PERFORM_UPDATE);
    let (result, scratch, update_scratch) = match source {
        Some((_, result, scratch, update)) => (result, scratch, update),
        None => sizes(state, api, key, &inputs)?,
    };
    let used_scratch = if source.is_some() {
        update_scratch
    } else {
        scratch
    };
    let scratch_at = state.scratch(api, used_scratch).ok_or(Fail::Scratch)?;
    let (block, fresh) = place(state, api, b.dest, result)?;
    // Before the first build of the batch, everything the title wrote and
    // every earlier build; later, a build that reads or rewrites what one
    // of this batch wrote.
    let source_at = source.map_or(0, |s| s.0);
    if !batch.armed
        || batch.touched.contains(&block.gpu)
        || (source_at != 0 && batch.touched.contains(&source_at))
    {
        uav_barrier(list);
        batch.armed = true;
        batch.touched.clear();
    }
    batch.touched.insert(block.gpu);
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: block.gpu,
        Inputs: inputs,
        SourceAccelerationStructureData: source_at,
        ScratchAccelerationStructureData: scratch_at,
    };
    let timed = crate::clock::Instant::now();
    // SAFETY: an open list; destination and scratch are ranges of our own
    // buffers, the geometry is the title's memory on the card.
    unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
    count(ISSUING, timed.elapsed().as_micros() as u64);
    state.table.insert(
        b.dest,
        Entry {
            block,
            signature,
            geometries: descs.len(),
            top: false,
            flags: key.1,
            result,
            scratch,
            update_scratch,
            frame,
        },
    );
    state.version += 1;
    batch.built += 1;
    count(BUILDS, 1);
    count(UPDATES, u64::from(source.is_some()));
    count(FRESH, u64::from(fresh));
    count(RESULT, result);
    count(SCRATCH, used_scratch);
    count(GEOMETRY, descs.len() as u64);
    count(
        TRIANGLES,
        b.geometries
            .iter()
            .map(|g| match g.shape {
                Shape::Triangles(t) => t.triangles(),
                Shape::Boxes(b) => b.count,
            })
            .sum(),
    );
    Ok(())
}

/// Result, scratch and update scratch sizes for `inputs`, kept by `key`.
fn sizes(
    state: &mut State,
    api: &Api,
    key: (u64, u32),
    inputs: &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS,
) -> Result<(u64, u64, u64), Fail> {
    if let Some(&sizes) = state.sizes.get(&key) {
        return Ok(sizes);
    }
    let timed = crate::clock::Instant::now();
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: inputs over descriptions that outlive the call.
    unsafe {
        api.device
            .GetRaytracingAccelerationStructurePrebuildInfo(inputs, &mut info);
    }
    count(SIZING, timed.elapsed().as_micros() as u64);
    if info.ResultDataMaxSizeInBytes == 0 {
        return Err(Fail::Size);
    }
    let sizes = (
        info.ResultDataMaxSizeInBytes,
        info.ScratchDataSizeInBytes,
        info.UpdateScratchDataSizeInBytes,
    );
    state.sizes.insert(key, sizes);
    Ok(sizes)
}

/// The block for the structure at console address `dest`: the one it has
/// if it still fits, else a new one (and whether it is new).
fn place(state: &mut State, api: &Api, dest: u64, result: u64) -> Result<(Block, bool), Fail> {
    let bytes = rtdesc::block_bytes(result);
    Ok(match state.table.remove(&dest) {
        Some(e) if e.block.bytes >= bytes => (e.block, false),
        other => {
            if let Some(e) = other {
                state.release(e.block);
                count(MOVED, 1);
            }
            (state.block(api, bytes).ok_or(Fail::Memory)?, true)
        }
    })
}

/// A top level structure to build: an element of a batch, read.
pub struct Top {
    pub dest: u64,
    pub flags: u32,
    /// Instances.
    pub count: u32,
    /// Where the instance descriptions are in title memory, and how they
    /// are laid out (0: an array).
    pub descs: u64,
    pub layout: u32,
    /// The structure each instance names as the title's CPU wrote it, if
    /// that could be read: for counting which have native ones.
    pub structures: Vec<u64>,
}

/// One of a batch's elements.
pub enum Job {
    Bottom(Build),
    Top(Top),
}

/// The instance pass: each instance description copied with its structure
/// replaced by the native one for that console address (found in a table of
/// pairs, open addressing), or by 0 (an inactive instance) without one.
const REWRITE: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Part : register(b0) { uint count; uint mask; uint pad0; uint pad1; };
ByteAddressBuffer instances : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer rewritten : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint at = id.x * 64u;
    uint4 a = instances.Load4(at);
    uint4 b = instances.Load4(at + 16u);
    uint4 c = instances.Load4(at + 32u);
    uint4 d = instances.Load4(at + 48u);
    uint2 made = uint2(0u, 0u);
    if ((d.z | d.w) != 0u) {
        uint slot = (d.z * 0x9e3779b1u ^ d.w * 0x85ebca6bu) & mask;
        for (uint i = 0u; i <= mask; i++) {
            uint4 e = table.Load4(((slot + i) & mask) * 16u);
            if ((e.x | e.y) == 0u) break;
            if (e.x == d.z && e.y == d.w) { made = e.zw; break; }
        }
    }
    rewritten.Store4(at, a);
    rewritten.Store4(at + 16u, b);
    rewritten.Store4(at + 32u, c);
    rewritten.Store4(at + 48u, uint4(d.x, d.y, made.x, made.y));
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(api: &Api) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = crate::host::compile(
            REWRITE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = api.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = api
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            crate::host::name(&pso, || "victory: instances of native structures".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// The table of native structures, as the pass reads it, in memory of the
/// list's: its address and mask. Entries are the console address and the
/// native one, 16 bytes each.
fn lookup(state: &State, rec: &Recording<'_>) -> Option<(u64, u32)> {
    let bottoms: Vec<(u64, u64)> = state
        .table
        .iter()
        .filter(|(_, e)| !e.top)
        .map(|(&console, e)| (console, e.block.gpu))
        .collect();
    let slots = (2 * bottoms.len()).max(64).next_power_of_two();
    let (gpu, data) = rec.upload(16 * slots as u64)?;
    // SAFETY: `slots` entries of 16 bytes in memory the list holds.
    let table = unsafe { std::slice::from_raw_parts_mut(data.cast::<[u64; 2]>(), slots) };
    table.fill([0, 0]);
    let mask = slots - 1;
    for (console, native) in bottoms {
        let mix = (console as u32).wrapping_mul(0x9e37_79b1)
            ^ ((console >> 32) as u32).wrapping_mul(0x85eb_ca6b);
        let mut at = mix as usize & mask;
        while table[at] != [0, 0] {
            at = (at + 1) & mask;
        }
        table[at] = [console, native];
    }
    Some((gpu, mask as u32))
}

/// Records the native build of the top level structure `t`: the title's
/// instance descriptions rewritten by a pass of ours, then built.
fn top(
    state: &mut State,
    api: &Api,
    rec: &Recording<'_>,
    list: &ID3D12GraphicsCommandList4,
    t: &Top,
    frame: u64,
    batch: &mut Batch,
) -> Result<(), Fail> {
    let n = t.count as usize;
    if t.layout != 0 || n == 0 || n > INSTANCES {
        return Err(Fail::Format);
    }
    let bytes = (n * rtdesc::INSTANCE_BYTES) as u64;
    if !t.descs.is_multiple_of(16) {
        return Err(Fail::Align);
    }
    let timed = crate::clock::Instant::now();
    let instances = host_address(t.descs, bytes).ok_or(Fail::Address)?;
    count(ADDRESSES, timed.elapsed().as_micros() as u64);
    let pass = pass(api).ok_or(Fail::Format)?;
    let flags = host_flags(t.flags, false, false);
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: flags,
        NumDescs: t.count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
    };
    let key = (u64::from(t.count) | 1 << 62, flags.0 as u32);
    let (result, scratch, _) = sizes(state, api, key, &inputs)?;
    let scratch_at = state.scratch(api, scratch).ok_or(Fail::Scratch)?;
    if state.instances.is_none() {
        let made = buffer(
            api,
            (INSTANCES * rtdesc::INSTANCE_BYTES) as u64,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .ok_or(Fail::Memory)?;
        crate::host::name(&made.0, || "native top level instances".into());
        state.instances = Some(made);
    }
    let rewritten = state.instances.as_ref().map(|i| i.1).ok_or(Fail::Memory)?;
    let (block, fresh) = place(state, api, t.dest, result)?;
    let (table, mask) = match batch.lookup {
        Some((table, mask, version)) if version == state.version => (table, mask),
        _ => {
            let (table, mask) = lookup(state, rec).ok_or(Fail::Memory)?;
            batch.lookup = Some((table, mask, state.version));
            (table, mask)
        }
    };
    // What the title or an earlier build wrote is read, and the pass's
    // stores (and the earlier top level build's reads of them) are done.
    uav_barrier(list);
    let constants = [t.count, mask, 0, 0];
    let timed = crate::clock::Instant::now();
    // SAFETY: an open list; root parameters as the pass's signature has
    // them, addresses of the title's memory on the card and of our buffers.
    unsafe {
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(1, instances);
        list.SetComputeRootShaderResourceView(2, table);
        list.SetComputeRootUnorderedAccessView(3, rewritten);
        list.Dispatch(t.count.div_ceil(64), 1, 1);
    }
    uav_barrier(list);
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: block.gpu,
        Inputs: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: rewritten,
            },
            ..inputs
        },
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch_at,
    };
    // SAFETY: as above; the instances are the pass's output.
    unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
    count(ISSUING, timed.elapsed().as_micros() as u64);
    batch.armed = true;
    batch.touched.clear();
    batch.touched.insert(block.gpu);
    state.table.insert(
        t.dest,
        Entry {
            block,
            signature: key.0,
            geometries: n,
            top: true,
            flags: key.1,
            result,
            scratch,
            update_scratch: 0,
            frame,
        },
    );
    state.version += 1;
    let (native, blank) = t
        .structures
        .iter()
        .fold((0u64, 0u64), |(native, blank), &s| {
            match state.table.get(&s) {
                Some(e) if !e.top => (native + 1, blank),
                _ if s == 0 => (native, blank + 1),
                _ => (native, blank),
            }
        });
    count(TOPS, 1);
    count(TOP_INSTANCES, u64::from(t.count));
    count(TOP_READ, t.structures.len() as u64);
    count(TOP_NATIVE, native);
    count(TOP_BLANK, blank);
    count(TOP_RESULT, result);
    count(FRESH, u64::from(fresh));
    count(SCRATCH, scratch);
    Ok(())
}

/// Records native builds of `jobs` (in a batch's order) at the current
/// position of the title's open list `list`.
pub fn record(list: This, jobs: &[Job]) {
    if jobs.is_empty() {
        return;
    }
    let Some(api) = api() else {
        return;
    };
    let started = crate::clock::Instant::now();
    let mut inside = None;
    crate::external::record_as(list, "port: native as build", |rec| {
        let begun = crate::clock::Instant::now();
        let Ok(commands) = rec.commands().cast::<ID3D12GraphicsCommandList4>() else {
            tracing::warn!("native acceleration structures: the host command list has no DXR");
            return;
        };
        let frame = crate::frame::current();
        let (_, limit) = switches();
        let mut state = locked();
        state.sweep(frame);
        state.scratch.used = 0;
        let mut batch = Batch {
            armed: false,
            built: 0,
            touched: HashSet::new(),
            lookup: None,
        };
        for job in jobs {
            if batch.built >= limit {
                count(LIMITED, 1);
                continue;
            }
            let done = match job {
                Job::Bottom(b) => one(&mut state, api, &commands, b, frame, &mut batch),
                Job::Top(t) => top(&mut state, api, rec, &commands, t, frame, &mut batch),
            };
            batch.built += usize::from(done.is_ok() && matches!(job, Job::Top(_)));
            if let Err(why) = done {
                count(FAIL + why as usize, 1);
            }
        }
        if batch.armed {
            uav_barrier(&commands);
        }
        inside = Some(begun);
    });
    count(BATCHES, 1);
    count(MICROS, started.elapsed().as_micros() as u64);
    if let Some(begun) = inside {
        count(IN_CLOSURE, begun.elapsed().as_micros() as u64);
    }
}

/// For the frame-rate line: what was done per frame since the last one.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Relaxed) as f64 / frames)
        .collect();
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    let (structures, tops, held, retired, high, in_use, free, slabs) = {
        let state = locked();
        (
            state.table.values().filter(|e| !e.top).count(),
            state.table.values().filter(|e| e.top).count(),
            state.slabs.values().map(|s| s.size).sum::<u64>(),
            state.retired.iter().map(|r| r.2).sum::<u64>(),
            state.high,
            state.in_use,
            state
                .free
                .iter()
                .map(|(b, v)| b * v.len() as u64)
                .sum::<u64>(),
            state.slabs.len(),
        )
    };
    let fails: Vec<String> = FAILS
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{:.1} {name}", s[FAIL + i]))
        .collect();
    let ms = |i: usize| s[i] / 1000.0;
    tracing::info!(
        "native acceleration structures per frame: {:.1} bottom built in {:.1} batches ({:.1} updates, {:.1} in a block of their own, {:.1} moved, {:.1} left out by the limit; {:.1} geometries, {:.0} triangles), {:.2} MB results built, {:.2} MB scratch, {:.1} KB scratch asked for in vain; {:.2} ms recording in all, of which {:.2} handing over the list, {:.2} translating addresses, {:.2} asking sizes, {:.2} in the host's build calls; {:.2} ms the caller reading descriptions; failed: {}; held: {structures} bottom and {tops} top level structures, {:.0} MB in use, {:.0} MB free in {slabs} slabs of {:.0} MB, {:.0} MB let go and waiting, high water {:.0} MB",
        s[BUILDS],
        s[BATCHES],
        s[UPDATES],
        s[FRESH],
        s[MOVED],
        s[LIMITED],
        s[GEOMETRY],
        s[TRIANGLES],
        s[RESULT] / (1 << 20) as f64,
        s[SCRATCH] / (1 << 20) as f64,
        s[SHORT] / 1024.0,
        ms(MICROS),
        ms(MICROS) - ms(IN_CLOSURE),
        ms(ADDRESSES),
        ms(SIZING),
        ms(ISSUING),
        ms(DECODING),
        fails.join(", "),
        mb(in_use),
        mb(free),
        mb(held),
        mb(retired),
        mb(high),
    );
    if s[TOPS] != 0.0 || s[TOP_INSTANCES] != 0.0 {
        tracing::info!(
            "native acceleration structures per frame, top level: {:.1} built, {:.0} instances ({:.0} read from the title's CPU view: {:.0} of them with a native structure, {:.0} with none written yet, {:.0} with a structure we have no native one of), {:.2} MB results",
            s[TOPS],
            s[TOP_INSTANCES],
            s[TOP_READ],
            s[TOP_NATIVE],
            s[TOP_BLANK],
            s[TOP_READ] - s[TOP_NATIVE] - s[TOP_BLANK],
            s[TOP_RESULT] / (1 << 20) as f64,
        );
    }
}
