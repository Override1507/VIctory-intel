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
//! - **Results** lie in slabs of 64 MiB, in blocks by size class
//!   ([`victory_formats::rtdesc::block_bytes`]) kept on free lists; a
//!   structure not built for a while is dropped from the table
//!   ([`STALE`]). The slabs together are capped (`VICTORY_RT_NATIVE_AS_MB`,
//!   default 512): the card is short of memory already.
//! - **Scratch** is a ring of one buffer per frame in [`RING`], bumped
//!   along within the frame.
//! - **Top level** (not built yet): the instance descriptions point at
//!   console structures; a compute pass over the title's instance memory
//!   would rewrite each `AccelerationStructure` to the native address from
//!   the table (a structure without one: mask 0), then one native build.
//!
//! shortcut: the scratch ring assumes the card is done with a frame's
//! scratch [`RING`] frames later; the structures nothing reads yet would
//! only come out wrong if not.
//! shortcut: geometry the table has no native structure for (a failure in
//! the line) is left to the console builder, and an update whose source
//! failed is a full build.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use victory_formats::rtdesc::{self, Geometry, Shape};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::object::This;

/// Bytes of a slab of results.
const SLAB: u64 = 64 << 20;
/// Frames a scratch buffer waits before it is written again.
const RING: usize = 4;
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
    /// The host has no size for it.
    Size,
    /// Not room in the frame's scratch.
    Scratch,
    /// Not room for the result (cap, or the card refused memory).
    Memory,
}

const FAILS: [&str; 5] = ["address", "format", "size", "scratch", "memory"];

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
const FAIL: usize = 11;
/// Since the last line.
static STATS: [AtomicU64; FAIL + FAILS.len()] = [const { AtomicU64::new(0) }; FAIL + FAILS.len()];

fn count(stat: usize, n: u64) {
    STATS[stat].fetch_add(n, Relaxed);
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
    gpu: u64,
    bytes: u64,
}

struct Slab {
    #[allow(dead_code)]
    buffer: ID3D12Resource,
    gpu: u64,
    size: u64,
    used: u64,
}

struct Entry {
    block: Block,
    signature: u64,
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
    frame: u64,
}

struct State {
    table: HashMap<u64, Entry>,
    slabs: Vec<Slab>,
    free: HashMap<u64, Vec<Block>>,
    held: u64,
    cap: u64,
    scratch: [Scratch; RING],
    scratch_bytes: u64,
    next_sweep: u64,
}

static STATE: OnceLock<Mutex<State>> = OnceLock::new();

fn locked() -> std::sync::MutexGuard<'static, State> {
    STATE
        .get_or_init(|| {
            Mutex::new(State {
                table: HashMap::new(),
                slabs: Vec::new(),
                free: HashMap::new(),
                held: 0,
                cap: mb("VICTORY_RT_NATIVE_AS_MB", 512),
                scratch: std::array::from_fn(|_| Scratch {
                    buffer: None,
                    used: 0,
                    frame: u64::MAX,
                }),
                scratch_bytes: mb("VICTORY_RT_NATIVE_SCRATCH_MB", 32),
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
    /// A block of `bytes` (a [`rtdesc::block_bytes`]), from a free list, the
    /// last slab or a new slab.
    fn block(&mut self, api: &Api, bytes: u64) -> Option<Block> {
        if let Some(block) = self.free.get_mut(&bytes).and_then(Vec::pop) {
            return Some(block);
        }
        if let Some(slab) = self.slabs.last_mut()
            && slab.size - slab.used >= bytes
        {
            let block = Block {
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
        self.slabs.push(Slab {
            buffer,
            gpu,
            size,
            used: bytes,
        });
        Some(Block { gpu, bytes })
    }

    fn release(&mut self, block: Block) {
        self.free.entry(block.bytes).or_default().push(block);
    }

    /// `bytes` of scratch for a build in `frame`.
    fn scratch(&mut self, api: &Api, frame: u64, bytes: u64) -> Option<u64> {
        let size = self.scratch_bytes;
        let ring = &mut self.scratch[frame as usize % RING];
        if ring.frame != frame {
            ring.frame = frame;
            ring.used = 0;
        }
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

    /// Drops what no build named for [`STALE`] frames.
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
                self.release(entry.block);
            }
        }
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
            if t.stride == 0 || t.index_bytes().is_none() {
                return Err(Fail::Format);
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
                        IndexFormat: DXGI_FORMAT(if indexed { t.index_format as i32 } else { 0 }),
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
/// compacts a structure of ours), and an update only if `update`.
fn host_flags(flags: u32, update: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    let mut f = flags
        & (rtdesc::ALLOW_UPDATE
            | rtdesc::PREFER_FAST_TRACE
            | rtdesc::PREFER_FAST_BUILD
            | rtdesc::MINIMIZE_MEMORY);
    if f & rtdesc::PREFER_FAST_TRACE != 0 {
        f &= !rtdesc::PREFER_FAST_BUILD;
    }
    if update {
        f |= rtdesc::PERFORM_UPDATE;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// Records the native build of `b`. `armed`: the barrier before the first
/// build of the batch is in.
fn one(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    b: &Build,
    frame: u64,
    armed: &mut bool,
) -> Result<(), Fail> {
    if b.geometries.is_empty() || b.geometries.len() > GEOMETRIES {
        return Err(Fail::Format);
    }
    let signature = rtdesc::signature(&b.geometries);
    let descs = b
        .geometries
        .iter()
        .map(geometry)
        .collect::<Result<Vec<_>, _>>()?;
    let source = (b.flags & rtdesc::PERFORM_UPDATE != 0)
        .then(|| state.table.get(&b.source))
        .flatten()
        .filter(|s| {
            s.signature == signature && s.flags & rtdesc::ALLOW_UPDATE != 0 && s.update_scratch > 0
        })
        .map(|s| (s.block.gpu, s.result, s.scratch, s.update_scratch));
    let flags = host_flags(b.flags, source.is_some());
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: flags,
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: descs.as_ptr(),
        },
    };
    // Sizes: of the source, of this address built the same way before, or
    // asked of the host.
    let (result, scratch, update_scratch) = match (source, state.table.get(&b.dest)) {
        (Some((_, result, scratch, update)), _) => (result, scratch, update),
        (None, Some(e)) if e.signature == signature && e.flags == flags.0 as u32 => {
            (e.result, e.scratch, e.update_scratch)
        }
        _ => {
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: inputs over `descs`, which outlives the call.
            unsafe {
                api.device
                    .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info);
            }
            if info.ResultDataMaxSizeInBytes == 0 {
                return Err(Fail::Size);
            }
            (
                info.ResultDataMaxSizeInBytes,
                info.ScratchDataSizeInBytes,
                info.UpdateScratchDataSizeInBytes,
            )
        }
    };
    let used_scratch = if source.is_some() {
        update_scratch
    } else {
        scratch
    };
    let scratch_at = state
        .scratch(api, frame, used_scratch)
        .ok_or(Fail::Scratch)?;
    let bytes = rtdesc::block_bytes(result);
    let (block, fresh) = match state.table.remove(&b.dest) {
        Some(e) if e.block.bytes >= bytes => (e.block, false),
        other => {
            if let Some(e) = other {
                state.release(e.block);
                count(MOVED, 1);
            }
            (state.block(api, bytes).ok_or(Fail::Memory)?, true)
        }
    };
    if !*armed {
        uav_barrier(list);
        *armed = true;
    }
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: block.gpu,
        Inputs: inputs,
        SourceAccelerationStructureData: source.map_or(0, |s| s.0),
        ScratchAccelerationStructureData: scratch_at,
    };
    // SAFETY: an open list; destination and scratch are ranges of our own
    // buffers, the geometry is the title's memory on the card.
    unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
    state.table.insert(
        b.dest,
        Entry {
            block,
            signature,
            flags: flags.0 as u32 & !rtdesc::PERFORM_UPDATE,
            result,
            scratch,
            update_scratch,
            frame,
        },
    );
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

/// Records native builds of `builds` (bottom level, in a batch's order) at
/// the current position of the title's open list `list`.
pub fn record(list: This, builds: &[Build]) {
    if builds.is_empty() {
        return;
    }
    let Some(api) = api() else {
        return;
    };
    let started = crate::clock::Instant::now();
    crate::external::record_as(list, "port: native as build", |rec| {
        let Ok(commands) = rec.commands().cast::<ID3D12GraphicsCommandList4>() else {
            tracing::warn!("native acceleration structures: the host command list has no DXR");
            return;
        };
        let frame = crate::frame::current();
        let mut state = locked();
        state.sweep(frame);
        let mut armed = false;
        for b in builds {
            if let Err(why) = one(&mut state, api, &commands, b, frame, &mut armed) {
                count(FAIL + why as usize, 1);
            }
        }
        if armed {
            uav_barrier(&commands);
        }
    });
    count(BATCHES, 1);
    count(MICROS, started.elapsed().as_micros() as u64);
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
    let (structures, held, free) = {
        let state = locked();
        (
            state.table.len(),
            state.held,
            state
                .free
                .iter()
                .map(|(b, v)| b * v.len() as u64)
                .sum::<u64>(),
        )
    };
    let fails: Vec<String> = FAILS
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{:.1} {name}", s[FAIL + i]))
        .collect();
    tracing::info!(
        "native acceleration structures per frame: {:.1} bottom built in {:.1} batches ({:.1} updates, {:.1} in a block of their own, {:.1} moved; {:.1} geometries, {:.0} triangles), {:.2} MB results built, {:.2} MB scratch, {:.1} KB scratch asked for in vain, {:.2} ms recording; failed: {}; held: {structures} structures, {:.0} MB of slabs, {:.0} MB of it free",
        s[BUILDS],
        s[BATCHES],
        s[UPDATES],
        s[FRESH],
        s[MOVED],
        s[GEOMETRY],
        s[TRIANGLES],
        s[RESULT] / (1 << 20) as f64,
        s[SCRATCH] / (1 << 20) as f64,
        s[SHORT] / 1024.0,
        s[MICROS] / 1000.0,
        fails.join(", "),
        held as f64 / (1 << 20) as f64,
        free as f64 / (1 << 20) as f64,
    );
}
