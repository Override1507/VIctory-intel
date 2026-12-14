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
//!   ([`KEEP_S`] seconds, or [`EVICT_AGE`] when room is short; a top level
//!   build naming one counts as use), a slab with none in it for [`IDLE`] is let go, and its
//!   memory freed once no list can name it ([`RETIRED`]). The slabs together
//!   are capped (`VICTORY_RT_NATIVE_AS_MB`, default 384): the card is short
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
//!   upload memory. A bottom level structure with no native one has an
//!   inactive instance, counted.
//! - **Streamed in** (`VICTORY_RT_NATIVE_REHYDRATED=1`): the static world's
//!   structures are not built from triangles at run time; the title's
//!   rehydration unpacks a console structure in place. Right after that call
//!   in the list a walk of the console structure ([`EXTRACT`]) reads its
//!   triangle leaves into plain vertices (in the input triangle's vertex
//!   order, so facing and barycentrics are the input's), and one native
//!   build of that goes in the table at the console address. Each leaf goes
//!   where the title's geometry and primitive index (in the node's spare
//!   vertex) put it: one native geometry per title geometry, with its flags,
//!   so the native ids are the console's. Leaves whose ids do not fit the
//!   title's counts go to one more geometry after them, opaque if all of the
//!   title's were; slots no leaf took hold zero-area triangles. A table after
//!   the structure in its block says which console leaf pointer (node and
//!   triangle) each native primitive is. The extraction memory is one buffer reused, let go after 30 s
//!   unused. The card writes how many leaves it found; one that found none is
//!   dropped again.
//!
//! - **Compaction** (`VICTORY_RT_NATIVE_AS_COMPACT=1`): a structure that will
//!   not be updated (a batched build whose flags lack `ALLOW_UPDATE`, every
//!   streamed-in one) is built to be compacted, and the batch's end asks the
//!   card for each one's compacted size ([`Compaction`]). A later call
//!   ([`compact`], at its start, [`COMPACT_PER_CALL`] at most) reads the sizes
//!   the card has written, makes a block of that size, and records a compacting
//!   copy into it. The table keeps naming the old block until the card has
//!   run the copy (a stamp written after it says so), then names the new one
//!   and gives the old one up: a top level build recorded meanwhile, in
//!   whatever order the lists run, never names a block not yet written. Every
//!   entry has a generation; a structure built again, given up, or replaced
//!   since the size was asked for has another, and its compaction is dropped.
//!   A streamed-in structure's table of console leaves lies in a pool of
//!   plain buffers then ([`Tables`]), not after the structure: the card
//!   cannot write a structure's buffer except by builds, and a compacting copy
//!   makes the structure alone.
//!
//! shortcut: geometry the table has no native structure for (a failure in
//! the line) is left to the console builder, and an update whose source
//! failed is a full build.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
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
const SLAB: u64 = 8 << 20;
/// How long a slab with no structure in it is kept, and how long a slab let
/// go waits for the lists that may still name it.
const IDLE: Duration = Duration::from_secs(2);
/// A slab with this many structures or fewer is sparse: a structure built
/// again there moves to a fuller one when it can, so the sparse one empties.
const SPARSE: usize = 2;
/// How long a block given up waits before it can be handed out again.
const FREE_DELAY: Duration = Duration::from_secs(3);

/// `VICTORY_RT_NATIVE_FREE_FRAMES=<n>`: a block, table or positions'
/// range given up is handed out again once the title has begun `n` frames
/// since (and [`FREE_MIN`] has passed) instead of after [`FREE_DELAY`]: the
/// top level structures that may name it are built again every frame, and
/// at 8 frames a second three seconds of structures built again held the
/// positions' pool at 512 MB for 70 to 200 MB of positions (ab-as640a).
fn free_frames() -> Option<u64> {
    static N: OnceLock<Option<u64>> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_FREE_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0)
    })
}
const FREE_MIN: Duration = Duration::from_millis(250);

/// `VICTORY_RT_NATIVE_COALESCE=1`: free blocks next to each other in a
/// slab are joined once a second, those at a slab's unused end go back to
/// it, and with no free block of a size up to twice the one wanted the
/// front of a larger one is taken before a slab's unused end or a new
/// slab (ab-as640a: 230 to 370 MB of blocks in use in 602 MB of slabs, 300
/// MB of it free in blocks never joined).
fn coalesce_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_COALESCE").as_deref() == Ok("1"))
}

/// `VICTORY_RT_NATIVE_FULLEST=1`: every structure's block is taken as a
/// packed one's ([`State::take_packed`]): a free block of its size to an
/// eighth more, else a slab's unused end, else the front of a larger free
/// block, each in the fullest slab that has it, before a new slab. Free
/// blocks were taken from any slab and up to twice the size: ab-tr1's slabs
/// at most half full held 212 to 546 MB for 40 to 90 MB of structures.
fn fullest_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_FULLEST").as_deref() == Ok("1"))
}

/// When something was given up: the time and the title's frame.
#[derive(Clone, Copy)]
struct Freed {
    at: Instant,
    frame: u64,
}

impl Freed {
    fn now() -> Self {
        Freed {
            at: Instant::now(),
            frame: crate::frame::current(),
        }
    }

    /// It may be handed out again.
    fn ripe(&self) -> bool {
        match free_frames() {
            Some(n) => crate::frame::current() >= self.frame + n && self.at.elapsed() >= FREE_MIN,
            None => self.at.elapsed() >= FREE_DELAY,
        }
    }
}

/// `VICTORY_RT_NATIVE_AS_MOVES=0`: a structure built again stays in its block.
fn moves_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_NATIVE_AS_MOVES").is_none_or(|v| v != "0"))
}
const RETIRED: Duration = Duration::from_secs(15);

/// `VICTORY_RT_NATIVE_RETIRE_SOON=1`: a slab let go is handed to the host's
/// retirement (dropped once the submissions that may name it have run, about
/// a second) instead of waiting [`RETIRED`]: ab-mem2c held 232 MB of them
/// while the card refused render targets.
fn retire_soon() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_RETIRE_SOON").as_deref() == Ok("1"))
}
/// How long the extraction memory is kept without use.
const WORK_IDLE: Duration = Duration::from_secs(30);
/// Most instances a top level structure may have.
const INSTANCES: usize = 32768;
/// Frames after which a structure nothing built again is let go.
/// Seconds a structure nothing built or named in a top level build is kept
/// (`VICTORY_RT_NATIVE_AS_KEEP_S`, default 20), and how old one must be to
/// be given up when room is short.
const KEEP_S: u64 = 20;
/// [`KEEP_S`] when the host's structures are the only ones ([`native_only`]):
/// a structure the sampled top level reads miss is not lost from the scene.
const KEEP_ONLY_S: u64 = 60;
const EVICT_AGE: Duration = Duration::from_secs(2);
/// Builds refused room: tried again after this, at most this many times,
/// this many a batch.
const AGAIN_AFTER: Duration = Duration::from_millis(500);
const AGAIN_TRIES: u32 = 8;
const AGAIN_PER_BATCH: usize = 16;
/// Most geometries one structure may have.
const GEOMETRIES: usize = 4096;
const ALIGN: u64 = 256;
/// Most structures one call to [`record`] starts compacting.
const COMPACT_PER_CALL: usize = 64;
/// Slots of 16 bytes the card writes compaction sizes and stamps in.
const SIZE_SLOTS: u32 = 2048;
/// How long a compaction that finds no room is kept waiting for some.
const COMPACT_ROOM: Duration = Duration::from_secs(30);
/// Bytes of a slab of tables.
const TABLE_SLAB: u64 = 2 << 20;

/// `VICTORY_RT_NATIVE_AS=1`, or [`native_only`].
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_RT_NATIVE_AS").is_some_and(|v| v == "1") || native_only()
    })
}

/// `VICTORY_RT_NATIVE_ONLY=1`: the host's structures are the only ones. The
/// console builder is not called (`victory-hle` `rtwatch`): batched builds,
/// rehydrations and copies are recorded here alone, streamed-in structures
/// are built from their geometry descriptions (each transform as the
/// title's bytes at the call), a compacted size the title asks for is the
/// host structure's, and each top level structure's console memory gets a
/// header whose root is a box node with no child ([`HEADER`]): a trace
/// program still walking console nodes finds nothing, a rewritten one
/// enters its query.
pub fn native_only() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_NATIVE_ONLY").is_some_and(|v| v == "1"))
}

/// Bytes of slabs held now, for [`room_kept`].
static HELD: AtomicU64 = AtomicU64::new(0);

/// With the host's structures alone, the card's memory the texture queue
/// leaves for slabs not made yet: the slabs' cap less what they hold
/// (`VICTORY_RT_NATIVE_KEEP_ROOM=0` keeps none). Without it the queue
/// fills the card to its line before a new scene's structures are built,
/// and the slabs, render targets and title textures made after it are
/// refused (rtno-13r: 9,400 refusals, 156 builds a frame failed for
/// memory and their instances went without a structure). Besides, a share
/// for the rest of what the host structures take (the positions' pool,
/// scratch, instance buffers): `VICTORY_RT_NATIVE_KEEP_MB`, 512 by default
/// (rtvis-h3 still met 63,522 refusals of the card's memory at 9,130 of
/// 9,601 MB, where the baseline peaks at 8,800 MB with none).
pub(crate) fn room_kept() -> u64 {
    if keep_measured() {
        return measured_kept();
    }
    static CAP: OnceLock<(u64, u64)> = OnceLock::new();
    let (cap, more) = *CAP.get_or_init(|| {
        if native_only() && std::env::var_os("VICTORY_RT_NATIVE_KEEP_ROOM").is_none_or(|v| v != "0") {
            (mb("VICTORY_RT_NATIVE_AS_MB", 1024), mb("VICTORY_RT_NATIVE_KEEP_MB", 512))
        } else {
            (0, 0)
        }
    });
    cap.saturating_sub(HELD.load(Relaxed)) + more
}

/// `VICTORY_RT_NATIVE_KEEP=measured` (with the host's structures alone):
/// [`room_kept`] is what the native structures have held at most (slabs
/// and the positions' pool's memory) less what they hold now, and
/// `VICTORY_RT_NATIVE_KEEP_MARGIN_MB` (256; at 64 ab-pk4 lost the device
/// to the kernel's refusals 112 s in) more, in place of the cap less
/// the slabs and 512 MB more (up to 1.5 GB kept from the texture queue).
/// The most is taken as at least `VICTORY_RT_NATIVE_KEEP_FLOOR_MB` (768):
/// the texture queue fills the card while the world loads, before any
/// structure is built.
fn keep_measured() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        native_only()
            && std::env::var_os("VICTORY_RT_NATIVE_KEEP_ROOM").is_none_or(|v| v != "0")
            && std::env::var("VICTORY_RT_NATIVE_KEEP").as_deref() == Ok("measured")
    })
}

/// Bytes the positions' pool has memory for, for [`measured_kept`].
static POOL_HELD: AtomicU64 = AtomicU64::new(0);
/// The most slab and pool bytes held at once.
static HELD_HIGH: AtomicU64 = AtomicU64::new(0);

fn measured_kept() -> u64 {
    static MORE: OnceLock<(u64, u64)> = OnceLock::new();
    let (margin, floor) = *MORE.get_or_init(|| {
        (
            mb("VICTORY_RT_NATIVE_KEEP_MARGIN_MB", 256),
            mb("VICTORY_RT_NATIVE_KEEP_FLOOR_MB", 768),
        )
    });
    let now = HELD.load(Relaxed) + POOL_HELD.load(Relaxed);
    let high = HELD_HIGH.fetch_max(now, Relaxed).max(now).max(floor);
    high - now + margin
}

fn mb(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
        << 20
}

/// `VICTORY_RT_NATIVE_PACK=1` (with compaction): compacted structures get
/// blocks of their size (to 256 bytes, not a size class), in the fullest
/// slab with room, and up to [`PACK_PER_CALL`] structures that will not be
/// built again are moved a call out of slabs at most [`pack_sparse`] full into
/// fuller ones, so those empty and are let go (st-nat4: 646 MB of slabs
/// held 343 MB of structures).
pub fn pack_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        compact_on() && std::env::var("VICTORY_RT_NATIVE_PACK").as_deref() == Ok("1")
    })
}

/// `VICTORY_RT_NATIVE_PACK_SPARSE` (percent, 50): slabs at most this full
/// are emptied into fuller ones ([`pack_on`]). At 25 ab-pk1 moved 2.6 MB in
/// a run, its slabs 40 to 80 % full.
fn pack_sparse() -> u64 {
    static P: OnceLock<u64> = OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_PACK_SPARSE")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(50)
            .min(90)
    })
}

/// Structures moved out of sparse slabs at most a call ([`pack_on`]).
const PACK_PER_CALL: usize = 32;
/// Only those built at least this long ago.
const PACK_AGE: Duration = Duration::from_secs(4);

/// `VICTORY_RT_NATIVE_AS_COMPACT=1` (with `VICTORY_RT_NATIVE_AS=1`): structures
/// that are not updated are compacted once built. On by default with the
/// host's structures alone (`=0` off): rtvis-h3 held 3,700 structures in
/// 692 MB where rtvis-h2 held 3,135 in 950 MB.
pub fn compact_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var_os("VICTORY_RT_NATIVE_AS_COMPACT");
        on() && (v.as_ref().is_some_and(|v| v == "1")
            || (native_only() && v.is_none_or(|v| v != "0")))
    })
}

/// `VICTORY_RT_NATIVE_REHYDRATED` (with `VICTORY_RT_NATIVE_AS=1`): structures
/// the title streams in get native ones too: `1` or `walk` from the console
/// structure's triangles, `geometry` from the geometry descriptions the title
/// passes (the walk where those cannot be used).
pub fn rehydrated_on() -> bool {
    rehydrated_mode().is_some()
}

/// Whether the streamed-in structures are built from the title's geometry
/// descriptions (else by the walk).
fn rehydrated_mode() -> Option<bool> {
    static MODE: OnceLock<Option<bool>> = OnceLock::new();
    *MODE.get_or_init(|| {
        if !on() {
            return None;
        }
        if native_only() {
            return Some(true);
        }
        match std::env::var("VICTORY_RT_NATIVE_REHYDRATED").ok()?.as_str() {
            "1" | "walk" => Some(false),
            "geometry" => Some(true),
            _ => None,
        }
    })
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
    /// Where the title asks for the compacted size: the title addresses its
    /// post-build descriptions name.
    pub posts: Vec<u64>,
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
    /// A streamed-in structure whose triangle count is not known.
    Capacity,
    /// A streamed-in structure's memory is not on the card.
    Window,
    /// The call's budget of streamed-in triangles is spent.
    Budget,
}

const FAILS: [&str; 9] = [
    "address",
    "format",
    "alignment",
    "size",
    "scratch",
    "memory",
    "no triangle count",
    "structure not on the card",
    "over the triangle budget",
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
/// Streamed-in structures: built, triangles asked for, native result bytes,
/// bytes of tables (primitive index to console leaf), bytes of extracted
/// vertices, and what the card says it found (leaves, empty structures, cut
/// short by depth, over capacity, bad pointers, odd ids, instances or
/// procedural nodes left out); microseconds recording, of which in the
/// extraction steps.
const RH_BUILT: usize = 23;
const RH_TRIANGLES: usize = 24;
const RH_RESULT: usize = 25;
const RH_TABLE: usize = 26;
const RH_VERTICES: usize = 27;
const RH_LEAVES: usize = 28;
const RH_EMPTY: usize = 29;
const RH_DEEP: usize = 30;
const RH_OVER: usize = 31;
const RH_BAD: usize = 32;
const RH_ODD: usize = 33;
const RH_SKIPPED: usize = 34;
const RH_CPU: usize = 35;
const EXTRACTING: usize = 36;
/// Structures dropped as unused for [`KEEP_S`], and given up for room; and
/// microseconds waiting for our lock, sweeping, making the instance table,
/// and placing blocks.
const EXPIRED: usize = 37;
const EVICTED: usize = 38;
const LOCKING: usize = 39;
const SWEEPING: usize = 40;
const LOOKING: usize = 41;
const PLACING: usize = 42;
/// Structures moved out of a sparse slab when built again.
const COMPACTED: usize = 43;
/// Host structures compacted where the title compacts its own
/// ([`native_only`]).
const COMPACTED_REAL: usize = 67;
/// Streamed-in: built from the title's geometry, and not.
const RH_GEOMETRY: usize = 44;
/// Copies: compactions the native structure followed (moved), clones made,
/// copies of a structure with no native one, other modes.
const COPY_MOVED: usize = 45;
const COPY_CLONED: usize = 46;
const COPY_MISSED: usize = 47;
const COPY_OTHER: usize = 48;
/// Instances read whose structure has no native one: never seen, given up
/// (for time or room), failed to build, copied from one with none.
const TOP_NEVER: usize = 49;
const TOP_GONE: usize = 50;
const TOP_FAILED: usize = 51;
const TOP_COPIED: usize = 52;
/// Compaction: sizes asked for, structures compacted, bytes saved, pending
/// ones dropped (built again, given up, replaced), ones that would not have
/// been smaller, ones with no slot to ask in, ones given up for want of room.
const CP_ASKED: usize = 53;
const CP_DONE: usize = 54;
const CP_SAVED: usize = 55;
const CP_DROPPED: usize = 56;
const CP_NOGAIN: usize = 57;
const CP_NOSLOT: usize = 58;
const CP_NOROOM: usize = 59;
/// Streamed-in leaves whose geometry and primitive index did not fit the
/// title's counts (put after the others).
const RH_UNPLACED: usize = 60;
/// Structures a top level build named without a native one of, walked
/// from their record then.
const WALKED_AGAIN: usize = 61;
/// Other levels of detail of streamed-in structures walked.
const LODS_WALKED: usize = 62;
/// Geometry transforms copied at the call ([`copy_transforms`]).
const TRANSFORMS: usize = 63;
/// Compacted sizes the title asked for, answered by the host
/// ([`native_only`]).
const POSTS: usize = 64;
/// Console headers written over top level structures ([`HEADER`]).
const HEADERS: usize = 65;
/// Bottom level structures that found no room in the positions' pool.
const POOL_FULL: usize = 66;
/// Streamed-in structures put off to a later call for the triangle budget.
const DEFERRED: usize = 68;
/// Sampled instance descriptions with flag bits beyond D3D12's (0xf0), and
/// with a mask of 0.
const TOP_XFLAGS: usize = 69;
const TOP_MASK0: usize = 70;
const FAIL: usize = 71;
/// Most streamed-in structures put off at once.
const LATER: usize = 4096;

/// Triangles of a streamed-in structure's geometries.
fn streamed_triangles(r: &Rehydrated) -> u64 {
    r.geometries
        .iter()
        .map(|g| match g.shape {
            Shape::Triangles(t) => t.triangles(),
            Shape::Boxes(b) => b.count,
        })
        .sum()
}
/// Since the last line.
/// Structures cloned after the title's own copies ([`title_copied`]).
const FOLLOWED: usize = FAIL + FAILS.len();
/// Builds refused room and built again later ([`State::again`]).
const AGAIN: usize = FOLLOWED + 1;
/// Title copies of structures still to be built, built at their place too
/// ([`pending_copied`]).
const PENDING_COPIED: usize = AGAIN + 1;
/// Free blocks split for a smaller one ([`State::split`]).
const SPLIT: usize = PENDING_COPIED + 1;
/// Buffers the card refused ([`buffer`]), and those not asked for since.
const REFUSED: usize = SPLIT + 1;
const REFUSED_SKIPPED: usize = REFUSED + 1;
/// Structures moved out of sparse slabs ([`pack`]), their old blocks'
/// bytes, and moves with no room in a fuller slab.
const PACK_MOVED: usize = REFUSED_SKIPPED + 1;
const PACK_MOVED_BYTES: usize = PACK_MOVED + 1;
const PACK_NOROOM: usize = PACK_MOVED_BYTES + 1;
/// Steps the positions' pool grew by ([`Pool::grow`]).
const POOL_GREW: usize = PACK_NOROOM + 1;
/// Of the caller's reading ([`decoded`]): microseconds asking the system
/// about pages, copying title memory, and the bytes copied ([`caller_read`]).
const READ_QUERY: usize = POOL_GREW + 1;
const READ_COPY: usize = READ_QUERY + 1;
const READ_BYTES: usize = READ_COPY + 1;
/// Of translating addresses: microseconds in decoding triangles
/// (`decoded_geometry`).
const DECODE_GEOMETRY: usize = READ_BYTES + 1;
/// Geometries placed indexed in the positions' pool ([`indexed_on`]), and
/// the pool bytes builds asked for against three positions a triangle.
const INDEXED: usize = RETIRED_SOON + 1;
const POOL_ASKED: usize = INDEXED + 1;
const POOL_PLAIN: usize = POOL_ASKED + 1;
/// Updatable structures asked their compacted size once they stayed
/// ([`stayed_asks`]).
const STAYED_ASKED: usize = POOL_PLAIN + 1;
/// [`yield_on`]: yields, structures given up by them and their bytes,
/// slabs emptied for them, structures dropped early, pressures begun,
/// pool steps held back; structures given up built again within a second,
/// 1 to 5, 5 to 30, later.
const YIELDS: usize = STAYED_ASKED + 1;
const YIELD_EVICTED: usize = YIELDS + 1;
const YIELD_BYTES: usize = YIELD_EVICTED + 1;
const YIELD_SLABS: usize = YIELD_BYTES + 1;
const YIELD_EARLY: usize = YIELD_SLABS + 1;
const PRESSURES: usize = YIELD_EARLY + 1;
const YIELD_HELD_BACK: usize = PRESSURES + 1;
const REBUILT: [usize; 4] = [YIELD_HELD_BACK + 1, YIELD_HELD_BACK + 2, YIELD_HELD_BACK + 3, YIELD_HELD_BACK + 4];
/// [`rebuild_on`]: structures parked, parked ones given up for good (not
/// named for [`PARK_KEEP`], or no room for more), instances read naming a
/// parked one, parked ones built again and their triangles, failed, left
/// for the next frame's budget.
const PARKED: usize = REBUILT[3] + 1;
const PARK_EXPIRED: usize = PARKED + 1;
const PARK_FULL: usize = PARK_EXPIRED + 1;
const MISSING_PARKED: usize = PARK_FULL + 1;
const REBUILT_PARKED: usize = MISSING_PARKED + 1;
const REBUILT_TRIANGLES: usize = REBUILT_PARKED + 1;
const REBUILD_FAILED: usize = REBUILT_TRIANGLES + 1;
const REBUILD_LATER: usize = REBUILD_FAILED + 1;
/// [`marks_on`]: the CPU's reads of the marks, structures named in them,
/// parked ones of those put to build again, the marks given out anew.
const MARKS_READS: usize = REBUILD_LATER + 1;
const MARKS_NAMED: usize = MARKS_READS + 1;
const MARKS_PARKED: usize = MARKS_NAMED + 1;
const MARKS_RESET: usize = MARKS_PARKED + 1;
/// [`group_on`]: slabs a yield emptied of cold structures and named ones
/// alike, the cold ones' bytes, named ones parked to build again elsewhere.
const GROUP_SLABS: usize = MARKS_RESET + 1;
const GROUP_COLD_BYTES: usize = GROUP_SLABS + 1;
const GROUP_HOT: usize = GROUP_COLD_BYTES + 1;
/// Batches the list's translating thread recorded ([`late_on`]).
const LATE: usize = DECODE_GEOMETRY + 1;
/// Heaps the positions' pool let go of ([`Pool::shrink`]).
const POOL_SHRANK: usize = LATE + 1;
/// Free blocks joined to a neighbour, and bytes given back to slabs'
/// unused ends ([`State::coalesce`]).
const COALESCED: usize = POOL_SHRANK + 1;
const UNUSED_AGAIN: usize = COALESCED + 1;
/// Slabs handed to the host's retirement ([`retire_soon`]).
const RETIRED_SOON: usize = UNUSED_AGAIN + 1;
static STATS: [AtomicU64; GROUP_HOT + 1] = [const { AtomicU64::new(0) }; GROUP_HOT + 1];

/// The caller's reading of title memory: `copy` false for asking about
/// pages (microseconds), true for a copy of `bytes`.
pub fn caller_read(copy: bool, micros: u64, bytes: u64) {
    match copy {
        false => count(READ_QUERY, micros),
        true => {
            count(READ_COPY, micros);
            count(READ_BYTES, bytes);
        }
    }
}

/// Builds, triangles and the recorder's microseconds since the last stats
/// line (for `VICTORY_FRAME_TIMES`' long frames: the caller takes deltas).
pub(crate) fn frame_counters() -> [u64; 3] {
    [BUILDS, TRIANGLES, MICROS].map(|i| STATS[i].load(Relaxed))
}

fn count(stat: usize, n: u64) {
    STATS[stat].fetch_add(n, Relaxed);
    if stat >= YIELDS {
        YIELD_TOTALS[stat - YIELDS].fetch_add(n, Relaxed);
    }
}

/// Since the start, the yield counters ([`YIELDS`] on).
static YIELD_TOTALS: [AtomicU64; GROUP_HOT + 1 - YIELDS] = [const { AtomicU64::new(0) }; GROUP_HOT + 1 - YIELDS];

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
    /// Blocks handed out and not given back, and their bytes.
    live: usize,
    live_bytes: u64,
    /// Since when no block is live.
    idle: Option<Instant>,
}

/// A geometry's place in the positions' pool as indices and vertices
/// ([`indexed_on`]): byte offsets in the structure's range of the indices
/// (the dword before them holds `vertices`) and of the vertices; 16-bit
/// indices or 32.
#[derive(Clone, Copy)]
struct Indexed {
    indices: u32,
    vertices: u32,
    half: bool,
}

/// A table of console leaves (a streamed-in structure's), in the pool of
/// [`Tables`].
#[derive(Clone, Copy)]
struct TableBlock {
    slab: u32,
    gpu: u64,
    bytes: u64,
}

struct TableSlab {
    #[allow(dead_code)]
    buffer: ID3D12Resource,
    gpu: u64,
    size: u64,
    used: u64,
    live: usize,
    idle: Option<Instant>,
}

/// Plain (unordered access) buffers the tables of streamed-in structures lie
/// in when compaction is on, blocks of 1 KiB multiples on free lists, given
/// up with the same delay as structures. The slabs count against the cap.
#[derive(Default)]
struct Tables {
    slabs: BTreeMap<u32, TableSlab>,
    next: u32,
    free: BTreeMap<u64, Vec<TableBlock>>,
    delayed: VecDeque<(Freed, TableBlock)>,
    in_use: u64,
}

struct Entry {
    /// Its range of the positions' pool ([`Pool`]): offset and bytes.
    pool: Option<(u64, u64)>,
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
    /// For a streamed-in structure: where the table from native primitive
    /// index to the console's leaf pointer is (after the structure, in its
    /// block, or with compaction on in [`Tables`]); else 0.
    table: u64,
    /// The table's block in the pool, if it lies there.
    table_block: Option<TableBlock>,
    /// When it was last built or named by a top level build.
    built: Instant,
    /// Changes whenever the entry is made anew: built, copied, replaced.
    epoch: u64,
    /// A compaction of it may still come: made to be compacted, and not yet
    /// compacted or found not to shrink.
    compactable: bool,
    /// Built at a later call than the title's (put off): top level builds
    /// name it only from then on, when the list that builds it has run (a
    /// top level build in a list that runs before it would name memory not
    /// yet written).
    visible_at: Option<Instant>,
    /// [`rebuild_on`]: the build's geometry descriptions, all in its range
    /// of the positions' pool (what it is built again from when parked).
    descs: Option<std::sync::Arc<[D3D12_RAYTRACING_GEOMETRY_DESC]>>,
}

/// The positions' pool: each bottom level structure built from decoded
/// triangles ([`native_only`]) keeps a copy of them here, for trace
/// programs that read a hit triangle's vertices (the console's triangle
/// nodes hold them). A structure's range: a dword per geometry, the byte
/// offset of its triangles from the range's start, then the triangles, 36
/// bytes each (three positions, after the geometry's transform). Ranges are
/// taken first fit and given back after [`FREE_DELAY`].
struct Pool {
    #[allow(dead_code)]
    buffer: ID3D12Resource,
    gpu: u64,
    size: u64,
    /// Bytes that have memory: all of `size`, or with [`pool_grow`] those
    /// its heaps are mapped to.
    limit: u64,
    /// With [`pool_grow`], the heap of each [`POOL_STEP`] of the buffer, if
    /// it has one.
    steps: Vec<Option<ID3D12Heap>>,
    /// Free ranges: offset, bytes.
    free: BTreeMap<u64, u64>,
    delayed: VecDeque<(Freed, u64, u64)>,
    used: u64,
    high: u64,
    /// When it last grew, and heaps let go of ([`pool_shrink`]), kept until
    /// the lists that may still name their tiles have run.
    grew: Option<Instant>,
    dropped: VecDeque<(Instant, ID3D12Heap)>,
}

/// `VICTORY_RT_NATIVE_POOL_SHRINK=1` (with [`pool_grow`]): a heap at the
/// end of the positions' pool that is all free while two are is let go
/// (its tiles unmapped on the title's queue), when the pool has not grown
/// for [`SHRINK_AFTER`]; it grew to its whole 512 MB for 70 to 200 MB of
/// positions when structures streamed in (ab-as640a) and stayed so.
///
/// `VICTORY_RT_NATIVE_POOL_SHRINK=holes`: any step of the pool that is all
/// free, while a step's worth more is, is let go, not only the last (in
/// ab-mem2c the pool held 208 MB for 59 to 111 MB of positions and its end
/// was never free); growing maps the lowest step without memory first, and
/// a range is taken in the step with the least free ([`Pool::fullest`]; in
/// ab-tr1 no step was ever all free, the pool at 288 MB for 76 MB).
fn pool_shrink() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        matches!(
            std::env::var("VICTORY_RT_NATIVE_POOL_SHRINK").as_deref(),
            Ok("1" | "holes")
        )
    })
}

fn pool_holes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_POOL_SHRINK").as_deref() == Ok("holes"))
}
const SHRINK_AFTER: Duration = Duration::from_secs(5);
/// A heap let go is released this long after its tiles were unmapped.
const DROP_AFTER: Duration = Duration::from_secs(5);

/// `VICTORY_RT_NATIVE_POOL=0`: no positions' pool (rewritten traces read a
/// hit triangle's vertices as 0).
fn pool_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_POOL").as_deref() != Ok("0"))
}

/// `VICTORY_RT_NATIVE_POOL_MB` (default 256, 512 with [`pool_grow`], where
/// only what is used has memory): the positions' pool's size.
fn pool_bytes() -> u64 {
    let default = if pool_grow() { 512 } else { 256 };
    mb("VICTORY_RT_NATIVE_POOL_MB", default).clamp(1 << 20, 4095 << 20)
}

/// `VICTORY_RT_NATIVE_POOL_GROW=1`: the positions' pool is a reserved
/// buffer of [`pool_bytes`] whose memory comes in heaps of [`POOL_STEP`]
/// as ranges are wanted, mapped on the queue the title's lists run on
/// before the list that first writes them (st-nat4 held 256 MB for 132 to
/// 248 MB of positions). Where the card has no reserved buffers, the pool
/// is made whole as before.
fn pool_grow() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_POOL_GROW").as_deref() == Ok("1"))
}

/// The positions' pool grows by this much ([`pool_grow`]).
const POOL_STEP: u64 = 16 << 20;
const TILE: u64 = 64 << 10;

/// A reserved buffer of `size` bytes, no memory mapped to it.
fn reserved(api: &Api, size: u64) -> Option<(ID3D12Resource, u64)> {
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
    // SAFETY: plain creation of a reserved buffer.
    let made = unsafe {
        api.device.CreateReservedResource(
            &desc,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            None,
            &mut buffer,
        )
    };
    if let Err(e) = &made {
        tracing::warn!(error = %e, "native structures: no reserved buffer for the positions' pool");
    }
    let buffer = made.ok().and(buffer)?;
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    Some((buffer, gpu))
}

impl Pool {
    fn make(api: &Api) -> Option<Pool> {
        let size = pool_bytes().next_multiple_of(TILE);
        let grown = pool_grow().then(|| reserved(api, size)).flatten();
        let (buffer, gpu, limit) = match grown {
            Some((buffer, gpu)) => (buffer, gpu, 0),
            None => {
                let (buffer, gpu) = buffer(api, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
                (buffer, gpu, size)
            }
        };
        crate::host::name(&buffer, || "native structures, positions' pool".into());
        crate::nativetlas::pool_made(&buffer, size);
        POOL_HELD.store(limit, Relaxed);
        Some(Pool {
            buffer,
            gpu,
            size,
            limit,
            steps: if limit > 0 {
                Vec::new()
            } else {
                (0..size.div_ceil(POOL_STEP)).map(|_| None).collect()
            },
            free: if limit > 0 { BTreeMap::from([(0, size)]) } else { BTreeMap::new() },
            delayed: VecDeque::new(),
            used: 0,
            high: 0,
            grew: None,
            dropped: VecDeque::new(),
        })
    }

    /// Maps memory to the next [`POOL_STEP`] of the reserved buffer, at the
    /// queue's present end: before any list recorded from now on runs.
    fn grow(&mut self, api: &Api) -> bool {
        let Some(index) = self.steps.iter().position(Option::is_none) else {
            return false;
        };
        if pressure() && self.limit >= PRESSURE_POOL.load(Relaxed) {
            count(YIELD_HELD_BACK, 1);
            return false;
        }
        let from = index as u64 * POOL_STEP;
        let step = POOL_STEP.min(self.size - from);
        let Some(host) = crate::host::host() else {
            return false;
        };
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: step,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let Some(heap) = asking(step, || {
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain creation of a heap.
            let made = unsafe { api.device.CreateHeap(&desc, &mut heap) };
            made.ok().and(heap)
        }) else {
            return false;
        };
        let tiles = (step / TILE) as u32;
        let at = D3D12_TILED_RESOURCE_COORDINATE {
            X: (from / TILE) as u32,
            Y: 0,
            Z: 0,
            Subresource: 0,
        };
        let region = D3D12_TILE_REGION_SIZE {
            NumTiles: tiles,
            UseBox: false.into(),
            Width: tiles,
            Height: 1,
            Depth: 1,
        };
        let flags = D3D12_TILE_RANGE_FLAG_NONE;
        let start = 0u32;
        // SAFETY: the reserved buffer's tiles of a step without memory,
        // which no range handed out names, to the whole of a new heap.
        unsafe {
            host.queue().UpdateTileMappings(
                &self.buffer,
                1,
                Some(&at),
                Some(&region),
                &heap,
                1,
                Some(&flags),
                Some(&start),
                Some(&tiles),
                D3D12_TILE_MAPPING_FLAG_NONE,
            )
        };
        self.steps[index] = Some(heap);
        self.insert(from, step);
        self.limit += step;
        POOL_HELD.store(self.limit, Relaxed);
        count(POOL_GREW, 1);
        self.grew = Some(Instant::now());
        true
    }

    /// Lets go of the last heap while it and the one before are free, or
    /// with [`pool_holes`] of any all free while a step's worth more is
    /// ([`pool_shrink`]); one a call.
    fn shrink(&mut self) {
        while self.dropped.front().is_some_and(|d| d.0.elapsed() >= DROP_AFTER) {
            self.dropped.pop_front();
        }
        if !pool_shrink()
            || self.steps.iter().all(Option::is_none)
            || self.grew.is_some_and(|g| g.elapsed() < SHRINK_AFTER)
        {
            return;
        }
        let Some(host) = crate::host::host() else {
            return;
        };
        let free: u64 = self.free.values().sum();
        let mapped: Vec<usize> = self
            .steps
            .iter()
            .enumerate()
            .filter(|s| s.1.is_some())
            .map(|s| s.0)
            .rev()
            .collect();
        let candidates = if pool_holes() { &mapped[..] } else { &mapped[..1] };
        // A step all in one free range, and that range.
        let found = candidates.iter().find_map(|&index| {
            let from = index as u64 * POOL_STEP;
            let step = POOL_STEP.min(self.size - from);
            let (&at, &n) = self.free.range(..=from).next_back()?;
            (at + n >= from + step && free >= 2 * step).then_some((index, from, step, at, n))
        });
        let Some((index, from, step, at, n)) = found else {
            return;
        };
        let tiles = (step / TILE) as u32;
        let coordinate = D3D12_TILED_RESOURCE_COORDINATE {
            X: (from / TILE) as u32,
            Y: 0,
            Z: 0,
            Subresource: 0,
        };
        let region = D3D12_TILE_REGION_SIZE {
            NumTiles: tiles,
            UseBox: false.into(),
            Width: tiles,
            Height: 1,
            Depth: 1,
        };
        let flags = D3D12_TILE_RANGE_FLAG_NULL;
        // SAFETY: the reserved buffer's tiles of a step, which no range
        // handed out (or waiting to be free again) names, to no memory.
        unsafe {
            host.queue().UpdateTileMappings(
                &self.buffer,
                1,
                Some(&coordinate),
                Some(&region),
                None::<&ID3D12Heap>,
                1,
                Some(&flags),
                None,
                Some(&tiles),
                D3D12_TILE_MAPPING_FLAG_NONE,
            )
        };
        let Some(heap) = self.steps[index].take() else {
            return;
        };
        self.dropped.push_back((Instant::now(), heap));
        self.free.remove(&at);
        if from > at {
            self.free.insert(at, from - at);
        }
        if at + n > from + step {
            self.free.insert(from + step, at + n - from - step);
        }
        self.limit -= step;
        POOL_HELD.store(self.limit, Relaxed);
        count(POOL_SHRANK, 1);
    }

    /// A range of `len` bytes (a multiple of 16), first fit; the pool grown
    /// for it if it may.
    fn take(&mut self, api: &Api, len: u64) -> Option<u64> {
        while self.delayed.front().is_some_and(|d| d.0.ripe()) {
            let (_, at, n) = self.delayed.pop_front().expect("front");
            self.insert(at, n);
        }
        while !self.free.values().any(|&n| n >= len) {
            if !self.grow(api) {
                return None;
            }
        }
        let (at, n) = if pool_holes() {
            self.fullest(len)?
        } else {
            self.free.iter().find(|e| *e.1 >= len).map(|(&a, &n)| (a, n))?
        };
        self.free.remove(&at);
        if n > len {
            self.free.insert(at + len, n - len);
        }
        self.used += len;
        self.high = self.high.max(self.used);
        Some(at)
    }

    /// With [`pool_holes`]: the free range of at least `len` bytes that
    /// starts in the step with the least free, so the emptier steps empty
    /// and can be let go.
    fn fullest(&self, len: u64) -> Option<(u64, u64)> {
        let mut free = vec![0u64; self.size.div_ceil(POOL_STEP) as usize];
        for (&at, &n) in &self.free {
            let mut from = at;
            while from < at + n {
                let step = from / POOL_STEP;
                let end = ((step + 1) * POOL_STEP).min(at + n);
                free[step as usize] += end - from;
                from = end;
            }
        }
        self.free
            .iter()
            .filter(|e| *e.1 >= len)
            .min_by_key(|e| (free[(*e.0 / POOL_STEP) as usize], *e.0))
            .map(|(&a, &n)| (a, n))
    }

    fn give(&mut self, at: u64, len: u64) {
        self.used -= len;
        self.delayed.push_back((Freed::now(), at, len));
    }

    /// A free range, joined with its neighbours.
    fn insert(&mut self, mut at: u64, mut len: u64) {
        if let Some((&p, &pn)) = self.free.range(..at).next_back()
            && p + pn == at
        {
            self.free.remove(&p);
            at = p;
            len += pn;
        }
        if let Some(&nn) = self.free.get(&(at + len)) {
            self.free.remove(&(at + len));
            len += nn;
        }
        self.free.insert(at, len);
    }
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
    free: BTreeMap<u64, Vec<Block>>,
    /// Blocks given up and not yet free, oldest first.
    delayed: VecDeque<(Freed, Block)>,
    delayed_bytes: u64,
    /// Bytes of slabs held (retired ones too), and the most there were.
    held: u64,
    high: u64,
    /// Bytes of blocks handed out.
    in_use: u64,
    cap: u64,
    scratch: Scratch,
    scratch_bytes: u64,
    /// The instances of each top level structure's builds, rewritten, by
    /// console address: their own memory, as a build in a list the card
    /// may still be running reads them while a later list rewrites another
    /// structure's (lists submitted apart are not ordered for that).
    instances: HashMap<u64, (ID3D12Resource, u64, u32, Instant)>,
    /// The ring batched builds' sanitized triangles go to ([`SANITIZE`]),
    /// and how far it is used.
    sanitized: Option<(ID3D12Resource, u64, u64)>,
    /// `VICTORY_RT_NATIVE_TOP_OWN=1`: top level structures in buffers of
    /// their own (result, scratch), to rule out sharing.
    tops_own: HashMap<u64, (ID3D12Resource, u64, u64, ID3D12Resource, u64, u64)>,
    /// The memory streamed-in structures are extracted in, the buffers let
    /// go of, when it was last used, and its largest size.
    work: Option<Work>,
    work_retired: Vec<(Instant, ID3D12Resource)>,
    work_used: Instant,
    work_high: u64,
    results: Option<Results>,
    /// The sizes the card says compacted structures have, and the pool of
    /// tables.
    compaction: Option<Compaction>,
    /// Updatable structures (console address, generation) asked their
    /// compacted size once they stayed ([`stayed_asks`]).
    stayed: HashSet<(u64, u64)>,
    /// [`yield_on`]: structures given up for targets or early, by console
    /// address, and when (to count those built again), and the next time a
    /// yield may give up more.
    yielded: HashMap<u64, Instant>,
    next_yield: Instant,
    /// [`rebuild_on`]: structures given up whose triangles stay in the
    /// positions' pool, by console address, and those a top level build
    /// named since, to build again (in that order).
    parked: HashMap<u64, Parked>,
    rebuilds: VecDeque<u64>,
    /// [`marks_on`]: the card's marks of the structures instances name.
    marks: Option<Marks>,
    mark_ids: HashMap<u64, u32>,
    tables: Tables,
    /// The generation the last entry got.
    epoch: u64,
    /// Sizes by shape and flags: result, scratch, update scratch.
    sizes: HashMap<(u64, u32), (u64, u64, u64)>,
    /// What became of console addresses no longer (or never) in the table
    /// ([`Seen`]), for the line's count of instances without a native one.
    seen: HashMap<u64, Seen>,
    /// What a bottom level structure was built or streamed in as, by
    /// console address: one a top level build names without a native one
    /// of is walked from it then ([`RECORDS`]).
    records: HashMap<u64, Rehydrated>,
    /// Per top level structure read on the CPU: instances with a native
    /// structure, and those read, at its last such build.
    cover: BTreeMap<u64, (u64, u64)>,
    /// Addresses of instances without a native structure, a few, for the log.
    missing: Vec<u64>,
    next_sweep: Instant,
    next_evict: Instant,
    /// Copies of the bottom level structures' triangles ([`native_only`]).
    pool: Option<Pool>,
    /// Where the title was told each structure's compacted size, by its
    /// console address ([`native_only`]): a compaction copy reads it there.
    answers: HashMap<u64, u64>,
    /// Streamed-in structures put off for the triangle budget ([`streamed`]).
    later: VecDeque<(Instant, Rehydrated)>,
    /// Bottom level builds refused room ([`native_only`]), built again
    /// once their time comes: by console address, when, the build and the
    /// tries made. The title builds a structure of a scene once; one
    /// refused stays without a native one unless it is built again.
    again: HashMap<u64, (Instant, Build, u32)>,
    /// Tries of put-off streamed-in structures refused room, by address.
    later_tries: HashMap<u64, u8>,
    /// The title's frame and the streamed-in triangles built in it
    /// ([`streamed_frame`]).
    streamed_in_frame: (u64, u64),
}

/// What became of a console address that left the table or never got in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Seen {
    Gone,
    Failed,
    /// The destination of a copy of a structure with no native one.
    Copied,
}

/// Records [`State::records`] keeps before it starts over, and how many
/// structures a top level build walks again.
const RECORDS: usize = 1 << 16;
const WALKS_PER_TOP: usize = 8;
/// Other levels of detail a top level build walks at most.
const LODS_PER_TOP: usize = 32;
/// Addresses [`State::seen`] keeps before it starts over.
const SEEN: usize = 1 << 18;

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
                free: BTreeMap::new(),
                delayed: VecDeque::new(),
                delayed_bytes: 0,
                held: 0,
                high: 0,
                in_use: 0,
                cap: mb("VICTORY_RT_NATIVE_AS_MB", if native_only() { 1024 } else { 384 }),
                scratch: Scratch {
                    buffer: None,
                    used: 0,
                },
                scratch_bytes: mb("VICTORY_RT_NATIVE_SCRATCH_MB", 32),
                instances: HashMap::new(),
                sanitized: None,
                tops_own: HashMap::new(),
                work: None,
                work_retired: Vec::new(),
                work_used: Instant::now(),
                work_high: 0,
                results: None,
                compaction: None,
                stayed: HashSet::new(),
                yielded: HashMap::new(),
                next_yield: Instant::now(),
                parked: HashMap::new(),
                rebuilds: VecDeque::new(),
                marks: None,
                mark_ids: HashMap::new(),
                tables: Tables::default(),
                epoch: 0,
                sizes: HashMap::new(),
                seen: HashMap::new(),
                records: HashMap::new(),
                cover: BTreeMap::new(),
                missing: Vec::new(),
                next_sweep: Instant::now(),
                next_evict: Instant::now(),
                pool: None,
                answers: HashMap::new(),
                later: VecDeque::new(),
                again: HashMap::new(),
                later_tries: HashMap::new(),
                streamed_in_frame: (0, 0),
            })
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

/// Since the process began: the time (ms past [`refused_since`]'s start) of
/// the last buffer the card refused, and its size.
static REFUSED_AT: AtomicU64 = AtomicU64::new(u64::MAX);
static REFUSED_BYTES: AtomicU64 = AtomicU64::new(u64::MAX);

/// How long after the card refused a buffer none as large is asked for
/// (`VICTORY_RT_NATIVE_REFUSED_MS`, 250; 0 asks every time). Each asking
/// with the card full costs the driver a pass over what it could move out:
/// st-nat3 asked 516,908 times for 8 MiB slabs in 30 s of world.
fn refused_wait() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_REFUSED_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(250)
    })
}

fn refused_since() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// A default-heap buffer of `size` bytes in `initial`, for structures or
/// scratch; none for a while after the card refused one at least as small.
fn buffer(api: &Api, size: u64, initial: D3D12_RESOURCE_STATES) -> Option<(ID3D12Resource, u64)> {
    asking(size, || buffer_now(api, size, initial))
}

/// `make` for `size` bytes of the card's memory, unless the card refused
/// as much a short while ago ([`refused_wait`]); a refusal noted.
fn asking<T>(size: u64, make: impl FnOnce() -> Option<T>) -> Option<T> {
    let now = refused_since();
    let at = REFUSED_AT.load(Relaxed);
    if at != u64::MAX
        && size >= REFUSED_BYTES.load(Relaxed)
        && now.saturating_sub(at) < refused_wait()
    {
        count(REFUSED_SKIPPED, 1);
        return None;
    }
    let made = make();
    match made {
        Some(_) if size >= REFUSED_BYTES.load(Relaxed) => {
            REFUSED_AT.store(u64::MAX, Relaxed);
            REFUSED_BYTES.store(u64::MAX, Relaxed);
        }
        Some(_) => {}
        None => {
            count(REFUSED, 1);
            REFUSED_AT.store(now, Relaxed);
            REFUSED_BYTES.store(size, Relaxed);
        }
    }
    made
}

fn buffer_now(api: &Api, size: u64, initial: D3D12_RESOURCE_STATES) -> Option<(ID3D12Resource, u64)> {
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
        self.settle();
        if fullest_on() {
            if let Some(block) = self.take_packed(api, bytes, None, true, u64::MAX) {
                return Some(block);
            }
            self.evict(bytes);
            if let Some(block) = self.take_packed(api, bytes, None, true, u64::MAX) {
                return Some(block);
            }
            let block = self.split(bytes)?;
            return self.adopt(block);
        }
        let block = match self.take(api, bytes, None, true, u64::MAX) {
            Some(block) => block,
            None => {
                self.evict(bytes);
                match self.take(api, bytes, None, true, u64::MAX) {
                    Some(block) => block,
                    None => self.split(bytes)?,
                }
            }
        };
        self.adopt(block)
    }

    /// With no block of its size class free, no slab with room and no new
    /// slab to be had: the front of the smallest larger free block, the
    /// rest left free (rtvis-i1: 16 to 90 builds a second refused room
    /// with 250 MB free in blocks of other sizes).
    fn split(&mut self, bytes: u64) -> Option<Block> {
        let size = *self
            .free
            .range(bytes..)
            .find(|(_, blocks)| !blocks.is_empty())?
            .0;
        let b = self.free.get_mut(&size)?.pop()?;
        let rest = b.bytes - bytes;
        if rest >= 64 << 10 {
            self.free.entry(rest).or_default().push(Block {
                slab: b.slab,
                gpu: b.gpu + bytes,
                bytes: rest,
            });
            count(SPLIT, 1);
            Some(Block { bytes, ..b })
        } else {
            Some(b)
        }
    }

    /// Counts a block `take` made as handed out.
    fn adopt(&mut self, block: Block) -> Option<Block> {
        let slab = self.slabs.get_mut(&block.slab)?;
        slab.live += 1;
        slab.live_bytes += block.bytes;
        slab.idle = None;
        self.in_use += block.bytes;
        Some(block)
    }

    /// The generation for an entry made anew.
    fn next_epoch(&mut self) -> u64 {
        self.epoch += 1;
        self.epoch
    }

    /// Gives up an entry's blocks.
    fn discard(&mut self, e: Entry) {
        if let (Some((at, len)), Some(pool)) = (e.pool, self.pool.as_mut()) {
            pool.give(at, len);
        }
        self.release(e.block);
        if let Some(t) = e.table_block {
            self.release_table(t);
        }
    }

    /// Gives up the structures longest unbuilt (at least [`EVICT_AGE`]) for
    /// room of at least four times `bytes`.
    fn evict(&mut self, bytes: u64) {
        let want = (4 * bytes).max(4 << 20);
        // Room is on its way: blocks already given up are not free yet.
        if Instant::now() < self.next_evict || self.delayed_bytes >= want {
            return;
        }
        // With compaction on, those that may still shrink go first: they are
        // the larger, and their compaction would only have taken room.
        let shrinking = compact_on();
        let mut old: Vec<(bool, Instant, u64)> = self
            .table
            .iter()
            .filter(|(_, e)| e.built.elapsed() >= EVICT_AGE)
            .map(|(&at, e)| (shrinking && !e.compactable, e.built, at))
            .collect();
        old.sort_unstable();
        let mut freed = 0;
        for (_, _, at) in old {
            if freed >= want {
                break;
            }
            if let Some(e) = self.table.remove(&at) {
                freed += e.block.bytes;
                if rebuild_on() {
                    self.yielded.insert(at, Instant::now());
                }
                self.park(at, e);
                self.version += 1;
                self.note(at, Seen::Gone);
                count(EVICTED, 1);
            }
        }
        if freed == 0 {
            self.next_evict = Instant::now() + Duration::from_millis(250);
        }
    }

    /// A block from a free list (of this size class or up to twice it, and
    /// under `below`, which is above `bytes`), a slab with room, or
    /// (`create`) a new slab; not in slab `avoid`.
    fn take(
        &mut self,
        api: &Api,
        bytes: u64,
        avoid: Option<u32>,
        create: bool,
        below: u64,
    ) -> Option<Block> {
        let fit = self
            .free
            .range(bytes..=bytes.saturating_mul(2).min(below - 1))
            .find_map(|(&size, blocks)| {
                blocks
                    .iter()
                    .rposition(|b| Some(b.slab) != avoid)
                    .map(|at| (size, at))
            });
        if let Some((size, at)) = fit {
            return self
                .free
                .get_mut(&size)
                .map(|blocks| blocks.swap_remove(at));
        }
        if coalesce_on() {
            let larger = self
                .free
                .range(bytes.saturating_mul(2).saturating_add(1)..)
                .find_map(|(&size, blocks)| {
                    blocks
                        .iter()
                        .rposition(|b| Some(b.slab) != avoid)
                        .map(|at| (size, at))
                });
            if let Some((size, at)) = larger
                && size - bytes >= 64 << 10
                && let Some(b) = self.free.get_mut(&size).map(|blocks| blocks.swap_remove(at))
            {
                self.free.entry(size - bytes).or_default().push(Block {
                    slab: b.slab,
                    gpu: b.gpu + bytes,
                    bytes: size - bytes,
                });
                count(SPLIT, 1);
                return Some(Block { bytes, ..b });
            }
        }
        if let Some((&id, slab)) = self
            .slabs
            .iter_mut()
            .find(|(id, s)| Some(**id) != avoid && s.size - s.used >= bytes)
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
        if !create || self.held + size > self.cap_now() {
            return None;
        }
        let (buffer, gpu) = buffer(
            api,
            size,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        crate::host::name(&buffer, || "native acceleration structures".into());
        self.held += size;
        HELD.store(self.held, Relaxed);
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
                live_bytes: 0,
                idle: None,
            },
        );
        Some(Block {
            slab: id,
            gpu,
            bytes,
        })
    }

    /// Joins free blocks next to each other in a slab, and gives those at a
    /// slab's unused end back to it ([`coalesce_on`]).
    fn coalesce(&mut self) {
        let mut all: Vec<Block> = self.free.values_mut().flat_map(|v| v.drain(..)).collect();
        self.free.clear();
        all.sort_unstable_by_key(|b| (b.slab, b.gpu));
        let before = all.len();
        let mut joined: Vec<Block> = Vec::with_capacity(all.len());
        for b in all {
            match joined.last_mut() {
                Some(last) if last.slab == b.slab && last.gpu + last.bytes == b.gpu => last.bytes += b.bytes,
                _ => joined.push(b),
            }
        }
        count(COALESCED, (before - joined.len()) as u64);
        for b in joined {
            if let Some(slab) = self.slabs.get_mut(&b.slab)
                && b.gpu + b.bytes == slab.gpu + slab.used
            {
                slab.used -= b.bytes;
                count(UNUSED_AGAIN, b.bytes);
                continue;
            }
            self.free.entry(b.bytes).or_default().push(b);
        }
    }

    /// Whether a slab is at most [`pack_sparse`] percent full ([`pack_on`]).
    fn sparse(&self, slab: u32) -> bool {
        self.slabs
            .get(&slab)
            .is_some_and(|s| s.live_bytes <= s.size / 100 * pack_sparse())
    }

    /// [`pack_on`]: a block of `bytes` in the fullest slab that has room
    /// (a free block of up to an eighth more, else its unused end), one
    /// fuller than `than` bytes and not sparse if `than` is given; else (with
    /// `create`) a new slab. Counted as handed out.
    fn take_packed(
        &mut self,
        api: &Api,
        bytes: u64,
        than: Option<u64>,
        create: bool,
        below: u64,
    ) -> Option<Block> {
        let fuller = |s: &Slab| {
            than.is_none_or(|t| s.live_bytes > t && s.live_bytes > s.size / 100 * pack_sparse())
        };
        let mut best: Option<(u64, Option<(u64, usize)>, u32)> = None;
        let most = bytes + bytes / 8;
        for (&size, blocks) in self.free.range(bytes..=most) {
            for (at, b) in blocks.iter().enumerate() {
                let Some(s) = self.slabs.get(&b.slab).filter(|s| fuller(s)) else {
                    continue;
                };
                if best.is_none_or(|(l, ..)| s.live_bytes > l) {
                    best = Some((s.live_bytes, Some((size, at)), b.slab));
                }
            }
        }
        for (&id, s) in &self.slabs {
            if s.size - s.used >= bytes && fuller(s) && best.is_none_or(|(l, ..)| s.live_bytes > l) {
                best = Some((s.live_bytes, None, id));
            }
        }
        // Else the front of a larger free block in such a slab, the rest
        // left free (ab-pk3r: 5,683 moves found no room of their size).
        if best.is_none() {
            for (&size, blocks) in self.free.range(most + 1..) {
                for (at, b) in blocks.iter().enumerate() {
                    let Some(s) = self.slabs.get(&b.slab).filter(|s| fuller(s)) else {
                        continue;
                    };
                    if best.is_none_or(|(l, ..)| s.live_bytes > l) {
                        best = Some((s.live_bytes, Some((size, at)), b.slab));
                    }
                }
                if best.is_some() {
                    break;
                }
            }
        }
        let block = match best {
            Some((_, Some((size, at)), _)) => {
                let b = self.free.get_mut(&size)?.swap_remove(at);
                let rest = b.bytes - bytes;
                if b.bytes > most && rest >= 4 << 10 {
                    self.free.entry(rest).or_default().push(Block {
                        slab: b.slab,
                        gpu: b.gpu + bytes,
                        bytes: rest,
                    });
                    count(SPLIT, 1);
                    Block { bytes, ..b }
                } else {
                    b
                }
            }
            Some((_, None, id)) => {
                let slab = self.slabs.get_mut(&id)?;
                let block = Block {
                    slab: id,
                    gpu: slab.gpu + slab.used,
                    bytes,
                };
                slab.used += bytes;
                block
            }
            None if create => self.take(api, bytes, None, true, below)?,
            None => return None,
        };
        self.adopt(block)
    }

    /// Gives a block up. It is not handed out again for [`FREE_DELAY`]: a
    /// top level structure built since may still name it.
    fn release(&mut self, block: Block) {
        self.in_use -= block.bytes;
        self.delayed_bytes += block.bytes;
        self.delayed.push_back((Freed::now(), block));
    }

    /// A table of `bytes` in the pool: from a free list, a slab with room, or
    /// a new slab (under the cap).
    fn table_block(&mut self, api: &Api, bytes: u64) -> Option<TableBlock> {
        self.settle();
        let bytes = bytes.next_multiple_of(1024);
        let pool = &mut self.tables;
        let fit = pool
            .free
            .range(bytes..=bytes.saturating_mul(2))
            .find_map(|(&size, blocks)| (!blocks.is_empty()).then_some(size));
        let block = if let Some(block) = fit.and_then(|size| pool.free.get_mut(&size)?.pop()) {
            block
        } else if let Some((&id, slab)) = pool
            .slabs
            .iter_mut()
            .find(|(_, s)| s.size - s.used >= bytes)
        {
            let block = TableBlock {
                slab: id,
                gpu: slab.gpu + slab.used,
                bytes,
            };
            slab.used += bytes;
            block
        } else {
            let size = TABLE_SLAB.max(bytes);
            if self.held + size > self.cap_now() {
                self.evict(bytes);
                return None;
            }
            let (buffer, gpu) = buffer(api, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
            crate::host::name(&buffer, || "native structure leaf tables".into());
            self.held += size;
            HELD.store(self.held, Relaxed);
            self.high = self.high.max(self.held);
            let id = self.tables.next;
            self.tables.next += 1;
            self.tables.slabs.insert(
                id,
                TableSlab {
                    buffer,
                    gpu,
                    size,
                    used: bytes,
                    live: 0,
                    idle: None,
                },
            );
            TableBlock {
                slab: id,
                gpu,
                bytes,
            }
        };
        let slab = self.tables.slabs.get_mut(&block.slab)?;
        slab.live += 1;
        slab.idle = None;
        self.tables.in_use += block.bytes;
        Some(block)
    }

    /// Gives a table up, with the delay of [`Self::release`].
    fn release_table(&mut self, block: TableBlock) {
        self.tables.in_use -= block.bytes;
        self.tables.delayed.push_back((Freed::now(), block));
    }

    /// Notes what became of console address `at`.
    fn note(&mut self, at: u64, what: Seen) {
        if self.seen.len() >= SEEN {
            self.seen.clear();
        }
        self.seen.insert(at, what);
    }

    /// Makes the blocks given up long enough ago free.
    fn settle(&mut self) {
        while let Some(&(since, block)) = self.delayed.front() {
            if !since.ripe() {
                break;
            }
            self.delayed.pop_front();
            self.delayed_bytes -= block.bytes;
            self.free.entry(block.bytes).or_default().push(block);
            if let Some(slab) = self.slabs.get_mut(&block.slab) {
                slab.live -= 1;
                slab.live_bytes = slab.live_bytes.saturating_sub(block.bytes);
                if slab.live == 0 {
                    slab.idle = Some(Instant::now());
                }
            }
        }
        while let Some(&(since, block)) = self.tables.delayed.front() {
            if !since.ripe() {
                break;
            }
            self.tables.delayed.pop_front();
            self.tables.free.entry(block.bytes).or_default().push(block);
            if let Some(slab) = self.tables.slabs.get_mut(&block.slab) {
                slab.live -= 1;
                if slab.live == 0 {
                    slab.idle = Some(Instant::now());
                }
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

    /// A slab let go: kept for [`RETIRED`], or with [`retire_soon`] handed
    /// to the host's retirement and no longer counted as held.
    fn retire(&mut self, buffer: ID3D12Resource, size: u64) {
        if retire_soon() {
            self.held -= size;
            count(RETIRED_SOON, 1);
            crate::host::retire_resource(buffer);
        } else {
            self.retired.push((Instant::now(), buffer, size));
        }
    }

    /// Drops what no build or top level build named for [`KEEP_S`] seconds
    /// (not the streamed-in, which nothing builds again: only room takes
    /// those),
    /// lets go of slabs that have been empty for [`IDLE`], and of those let
    /// go long enough ago that no list names them. Once a second.
    fn sweep(&mut self) {
        let now = Instant::now();
        if now < self.next_sweep {
            return;
        }
        self.next_sweep = now + Duration::from_secs(1);
        self.settle();
        if coalesce_on() {
            self.coalesce();
        }
        let keep = Duration::from_secs(
            std::env::var("VICTORY_RT_NATIVE_AS_KEEP_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(if native_only() { KEEP_ONLY_S } else { KEEP_S }),
        );
        let early = early();
        let keep = if early { keep.min(KEEP_EARLY) } else { keep };
        let stale: Vec<u64> = self
            .table
            .iter()
            .filter(|(_, e)| e.table == 0 && e.built.elapsed() >= keep)
            .map(|(&at, _)| at)
            .collect();
        for at in stale {
            if let Some(entry) = self.table.remove(&at) {
                self.version += 1;
                if early {
                    count(YIELD_EARLY, 1);
                }
                if rebuild_on() {
                    self.yielded.insert(at, now);
                }
                self.park(at, entry);
                self.note(at, Seen::Gone);
                count(EXPIRED, 1);
            }
        }
        // Parked structures not named for [`PARK_KEEP`] are given up.
        let old: Vec<u64> = self
            .parked
            .iter()
            .filter(|(_, p)| p.since.elapsed() >= PARK_KEEP)
            .map(|(&at, _)| at)
            .collect();
        for at in old {
            self.unpark(at);
            count(PARK_EXPIRED, 1);
        }
        // Under [`pressure`] an empty slab goes at once, and what is held
        // is the most native memory may hold until it ends.
        let idle_for = if pressure() { Duration::ZERO } else { IDLE };
        let empty: Vec<u32> = self
            .slabs
            .iter()
            .filter(|(_, s)| s.live == 0 && s.idle.is_some_and(|t| t.elapsed() >= idle_for))
            .map(|(&id, _)| id)
            .collect();
        for id in empty {
            if let Some(slab) = self.slabs.remove(&id) {
                for blocks in self.free.values_mut() {
                    blocks.retain(|b| b.slab != id);
                }
                self.retire(slab.buffer, slab.size);
            }
        }
        let empty: Vec<u32> = self
            .tables
            .slabs
            .iter()
            .filter(|(_, s)| s.live == 0 && s.idle.is_some_and(|t| t.elapsed() >= IDLE))
            .map(|(&id, _)| id)
            .collect();
        for id in empty {
            if let Some(slab) = self.tables.slabs.remove(&id) {
                for blocks in self.tables.free.values_mut() {
                    blocks.retain(|b| b.slab != id);
                }
                self.retire(slab.buffer, slab.size);
            }
        }
        if self.work_used.elapsed() >= WORK_IDLE
            && let Some(w) = self.work.take()
        {
            self.work_retired.push((Instant::now(), w.buffer));
        }
        self.work_retired
            .retain(|(since, _)| since.elapsed() < RETIRED);
        let held = &mut self.held;
        self.retired.retain(|(since, _, size)| {
            let keep = since.elapsed() < RETIRED;
            if !keep {
                *held -= size;
            }
            keep
        });
        HELD.store(self.held, Relaxed);
        if pressure() {
            PRESSURE_HELD.fetch_min(self.held, Relaxed);
            if let Some(pool) = self.pool.as_ref() {
                PRESSURE_POOL.fetch_min(pool.limit, Relaxed);
            }
        }
        if self.yielded.len() > 1 << 16 {
            self.yielded.clear();
        }
    }

    /// The slabs' cap now: under [`pressure`] no more than was held when it
    /// began (or since, less).
    fn cap_now(&self) -> u64 {
        if pressure() {
            self.cap.min(PRESSURE_HELD.load(Relaxed))
        } else {
            self.cap
        }
    }

    /// [`yield_on`]: for the bytes targets the card refused asked for (and
    /// [`YIELD_MARGIN`] more), the structures in slabs none of whose
    /// structures a top level build named for [`COLD`] (nor a top level
    /// structure lies in) are given up, the slabs used longest ago first,
    /// [`YIELD_EVERY`] at most often. Their blocks are free after the usual
    /// delay (lists recorded since may name them) and the slabs go to the
    /// host's retirement at the next sweep (it waits for the lists the card
    /// may still run).
    fn yield_room(&mut self) {
        let want = YIELD_ASKED.swap(0, Relaxed);
        let now = Instant::now();
        if want == 0 || now < self.next_yield {
            return;
        }
        self.next_yield = now + YIELD_EVERY;
        count(YIELDS, 1);
        let want = want + YIELD_MARGIN;
        let mut slabs: HashMap<u32, (Instant, bool, Vec<u64>)> = HashMap::new();
        for (&at, e) in &self.table {
            let s = slabs.entry(e.block.slab).or_insert((e.built, false, Vec::new()));
            s.0 = s.0.max(e.built);
            if e.top || now.duration_since(e.built) < COLD || e.visible_at.is_some_and(|t| t > now) {
                s.1 = true;
            } else {
                s.2.push(at);
            }
        }
        let mut cold: Vec<(Instant, u32, Vec<u64>)> = slabs
            .into_iter()
            .filter(|(_, (_, hot, ats))| !hot && !ats.is_empty())
            .map(|(id, (used, _, ats))| (used, id, ats))
            .collect();
        cold.sort_unstable_by_key(|(used, id, _)| (*used, *id));
        let mut freed = 0;
        for (_, id, ats) in cold {
            if freed >= want {
                break;
            }
            freed += self.slabs.get(&id).map_or(0, |s| s.size);
            for at in ats {
                if let Some(e) = self.table.remove(&at) {
                    count(YIELD_BYTES, e.block.bytes);
                    count(YIELD_EVICTED, 1);
                    self.park(at, e);
                    self.note(at, Seen::Gone);
                    self.yielded.insert(at, now);
                }
            }
            count(YIELD_SLABS, 1);
            self.version += 1;
        }
        if group_on() && freed < want {
            self.group_room(want - freed, now);
        }
        self.next_sweep = now;
    }

    /// [`group_on`]: when slabs all cold free too little, slabs at least
    /// half cold by bytes are emptied, those with the most cold bytes first:
    /// the cold structures parked as a yield parks them, the named ones
    /// parked and put first to build again (into the room other slabs have,
    /// the fullest first), so named structures gather in fewer slabs and
    /// the emptied ones go. Named ones moved are at most half the room free
    /// in slabs; a slab with a top level structure, one not yet visible, an
    /// updated one or one that could not be built again is left.
    fn group_room(&mut self, want: u64, now: Instant) {
        struct Group {
            cold: Vec<u64>,
            cold_bytes: u64,
            hot: Vec<u64>,
            hot_bytes: u64,
            pool_bytes: u64,
            left: bool,
        }
        let mut slabs: HashMap<u32, Group> = HashMap::new();
        for (&at, e) in &self.table {
            let g = slabs.entry(e.block.slab).or_insert(Group {
                cold: Vec::new(),
                cold_bytes: 0,
                hot: Vec::new(),
                hot_bytes: 0,
                pool_bytes: 0,
                left: false,
            });
            let movable = !e.top
                && e.table == 0
                && e.table_block.is_none()
                && e.descs.is_some()
                && e.flags & rtdesc::ALLOW_UPDATE == 0;
            g.pool_bytes += e.pool.map_or(0, |p| p.1);
            if e.top || e.visible_at.is_some_and(|t| t > now) {
                g.left = true;
            } else if now.duration_since(e.built) >= COLD {
                g.cold.push(at);
                g.cold_bytes += e.block.bytes;
            } else if movable && e.pool.is_some() {
                g.hot.push(at);
                g.hot_bytes += e.block.bytes;
            } else {
                g.left = true;
            }
        }
        let room: u64 = self.free.values().flatten().map(|b| b.bytes).sum::<u64>()
            + self.slabs.values().map(|s| s.size - s.used).sum::<u64>();
        let mut moving = room / 2;
        let mut parked: u64 = self.parked.values().map(|p| p.pool.1).sum();
        let most = self.pool.as_ref().map_or(PARK_MB << 20, |p| (p.limit / 2).max(PARK_MB << 20));
        let mut chosen: Vec<(u64, u32, Group)> = slabs
            .into_iter()
            .filter(|(id, g)| {
                !g.left
                    && !g.hot.is_empty()
                    && 2 * g.cold_bytes >= self.slabs.get(id).map_or(u64::MAX, |s| s.live_bytes)
            })
            .map(|(id, g)| (g.cold_bytes, id, g))
            .collect();
        chosen.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
        let mut freed = 0;
        for (_, id, g) in chosen {
            if freed >= want {
                break;
            }
            if g.hot_bytes > moving || parked + g.pool_bytes > most {
                continue;
            }
            moving -= g.hot_bytes;
            parked += g.pool_bytes;
            freed += self.slabs.get(&id).map_or(0, |s| s.size);
            for at in g.cold {
                if let Some(e) = self.table.remove(&at) {
                    count(YIELD_BYTES, e.block.bytes);
                    count(YIELD_EVICTED, 1);
                    count(GROUP_COLD_BYTES, e.block.bytes);
                    self.park(at, e);
                    self.note(at, Seen::Gone);
                    self.yielded.insert(at, now);
                }
            }
            for at in g.hot.into_iter().rev() {
                if let Some(e) = self.table.remove(&at) {
                    count(GROUP_HOT, 1);
                    self.park(at, e);
                    self.note(at, Seen::Gone);
                    self.yielded.insert(at, now);
                    if self.parked.contains_key(&at) {
                        self.rebuilds.push_front(at);
                    }
                }
            }
            count(GROUP_SLABS, 1);
            count(YIELD_SLABS, 1);
            self.version += 1;
        }
    }

    /// A structure built at `at`: if a yield gave it up, how soon after.
    fn built_again(&mut self, at: u64) {
        self.unpark(at);
        if let Some(when) = self.yielded.remove(&at) {
            let s = when.elapsed().as_secs();
            count(
                match s {
                    0 => REBUILT[0],
                    1..5 => REBUILT[1],
                    5..30 => REBUILT[2],
                    _ => REBUILT[3],
                },
                1,
            );
        }
    }
}

impl State {
    /// Gives up a structure's block; with [`rebuild_on`], one whose
    /// triangles lie in its own range of the positions' pool keeps the
    /// range and its descriptions, to be built again when a top level build
    /// names it ([`State::parked`], at most [`PARK_MB`] of the pool).
    fn park(&mut self, at: u64, e: Entry) {
        let parkable = rebuild_on() && !e.top && e.table == 0 && e.table_block.is_none();
        let (Some(descs), Some(range), true) = (e.descs.clone(), e.pool, parkable) else {
            self.discard(e);
            return;
        };
        let held: u64 = self.parked.values().map(|p| p.pool.1).sum();
        let most = self.pool.as_ref().map_or(PARK_MB << 20, |p| (p.limit / 2).max(PARK_MB << 20));
        if held + range.1 > most {
            self.discard(e);
            count(PARK_FULL, 1);
            return;
        }
        let triangles = descs
            .iter()
            .map(|d| {
                // SAFETY: bottom level descriptions of triangles (ours).
                let t = unsafe { d.Anonymous.Triangles };
                u64::from(if t.IndexFormat.0 == 0 { t.VertexCount } else { t.IndexCount } / 3)
            })
            .sum();
        self.release(e.block);
        self.parked.insert(
            at,
            Parked {
                descs,
                pool: range,
                signature: e.signature,
                flags: e.flags,
                triangles,
                since: Instant::now(),
            },
        );
        count(PARKED, 1);
    }

    /// Parked structures, those parked longest ago first, given up for good
    /// for `bytes` of the pool.
    fn unpark_oldest(&mut self, bytes: u64) {
        let mut old: Vec<(Instant, u64, u64)> = self.parked.iter().map(|(&at, p)| (p.since, at, p.pool.1)).collect();
        old.sort_unstable();
        let mut freed = 0;
        for (_, at, len) in old {
            if freed >= bytes {
                break;
            }
            self.unpark(at);
            freed += len;
            count(PARK_FULL, 1);
        }
    }

    /// A parked structure's range of the pool given back (built anew, or
    /// given up for good).
    fn unpark(&mut self, at: u64) {
        if let Some(p) = self.parked.remove(&at)
            && let Some(pool) = self.pool.as_mut()
        {
            pool.give(p.pool.0, p.pool.1);
        }
    }
}

/// [`marks_on`]: a dword per structure the instance pass sets to the frame
/// for each instance naming it, and the CPU's copy of them, made every
/// [`MARKS_EVERY`] and read [`MARKS_READ`] after (a mark that changed since
/// the read before: named since).
struct Marks {
    buffer: ID3D12Resource,
    gpu: u64,
    back: ID3D12Resource,
    data: usize,
    prev: Vec<u32>,
    copied: Option<Instant>,
    next_copy: Instant,
}

const MARKS: u32 = 1 << 18;
const MARKS_EVERY: Duration = Duration::from_millis(500);
const MARKS_READ: Duration = Duration::from_secs(1);

/// `VICTORY_RT_NATIVE_MARKS=1` (with [`rebuild_on`]): structures are named
/// by the card's marks of every instance of every top level build, not by
/// the CPU's reads of one build in eight: a structure unnamed for the cold
/// time is one no instance named, and a parked one an instance names is
/// built again.
fn marks_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| rebuild_on() && std::env::var("VICTORY_RT_NATIVE_MARKS").as_deref() == Ok("1"))
}

impl State {
    /// Marks for every structure and parked one without one (the buffer
    /// made at first; all given out again when full).
    fn mark_all(&mut self, api: &Api) {
        if self.marks.is_none() {
            let bytes = 4 * u64::from(MARKS);
            let Some((buffer, gpu)) = buffer(api, bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) else {
                return;
            };
            crate::host::name(&buffer, || "native structure marks".into());
            let Some(back) = crate::host::host().and_then(|h| h.read_back_buffer(bytes)) else {
                return;
            };
            let mut data = std::ptr::null_mut();
            // SAFETY: mapping a read-back buffer of ours.
            if unsafe { back.Map(0, None, Some(&mut data)) }.is_err() {
                return;
            }
            self.marks = Some(Marks {
                buffer,
                gpu,
                back,
                data: data as usize,
                prev: vec![0; MARKS as usize],
                copied: None,
                next_copy: Instant::now(),
            });
        }
        let missing: Vec<u64> = self
            .table
            .iter()
            .filter(|(_, e)| !e.top)
            .map(|(&at, _)| at)
            .chain(self.parked.keys().copied())
            .filter(|at| !self.mark_ids.contains_key(at))
            .collect();
        if self.mark_ids.len() + missing.len() > MARKS as usize {
            self.mark_ids.clear();
            count(MARKS_RESET, 1);
            return;
        }
        for at in missing {
            let id = self.mark_ids.len() as u32;
            self.mark_ids.insert(at, id);
        }
    }

    /// Copies the marks for the CPU every [`MARKS_EVERY`], and reads a copy
    /// [`MARKS_READ`] old: a structure whose mark changed was named since the
    /// read before (counts as used then), a parked one is built again.
    fn tend_marks(&mut self, list: &ID3D12GraphicsCommandList4) {
        let Some(m) = self.marks.as_mut() else {
            return;
        };
        let now = Instant::now();
        match m.copied {
            None if now >= m.next_copy => {
                transition(list, &m.buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
                // SAFETY: an open list, both buffers of `MARKS` dwords.
                unsafe { list.CopyBufferRegion(&m.back, 0, &m.buffer, 0, 4 * u64::from(MARKS)) };
                transition(list, &m.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                m.copied = Some(now);
            }
            Some(at) if now.duration_since(at) >= MARKS_READ => {
                m.copied = None;
                m.next_copy = now + MARKS_EVERY;
                let data = m.data as *const u32;
                let mut named = Vec::new();
                for (&console, &id) in &self.mark_ids {
                    // SAFETY: inside the mapping of `MARKS` dwords.
                    let v = unsafe { data.add(id as usize).read_volatile() };
                    if v != m.prev[id as usize] {
                        m.prev[id as usize] = v;
                        named.push(console);
                    }
                }
                count(MARKS_READS, 1);
                count(MARKS_NAMED, named.len() as u64);
                for console in named {
                    if let Some(e) = self.table.get_mut(&console) {
                        e.built = e.built.max(at);
                    } else if self.parked.contains_key(&console) && !self.rebuilds.contains(&console) {
                        self.rebuilds.push_back(console);
                        count(MARKS_PARKED, 1);
                    }
                }
            }
            _ => {}
        }
    }
}

/// A structure given up whose triangles were kept ([`State::park`]).
struct Parked {
    descs: std::sync::Arc<[D3D12_RAYTRACING_GEOMETRY_DESC]>,
    pool: (u64, u64),
    signature: u64,
    flags: u32,
    triangles: u64,
    since: Instant,
}

/// `VICTORY_RT_NATIVE_REBUILD=1` (native-only): structures given up (by a
/// yield, [`yield_on`], unnamed for the keep time, or for room) keep their
/// triangles in the positions' pool (the exact build input: decoded once, not read from title memory
/// again), and are built again from them when a top level build the CPU
/// reads names them, [`REBUILD_K`] thousand triangles a frame at most; given
/// up for good when not named for [`PARK_KEEP`].
pub(crate) fn rebuild_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| native_only() && std::env::var("VICTORY_RT_NATIVE_REBUILD").as_deref() == Ok("1"))
}

const PARK_KEEP: Duration = Duration::from_secs(600);
/// Parked structures hold at most half the positions' pool's memory (and
/// this many MB at least); a build the pool has no room for gives the
/// oldest back.
const PARK_MB: u64 = 64;

/// `VICTORY_RT_NATIVE_REBUILD_K` (200): thousands of triangles built again a
/// frame (the streaming bursts that stalled were 931 thousand).
fn rebuild_budget() -> u64 {
    static K: OnceLock<u64> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_REBUILD_K")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(200)
            * 1000
    })
}

/// Builds parked structures named since, within the frame's budget.
fn rebuild_parked(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    batch: &mut Batch,
) {
    static SPENT: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
    let frame = crate::frame::current();
    let budget = rebuild_budget();
    while let Some(&at) = state.rebuilds.front() {
        let Some(p) = state.parked.get(&at) else {
            state.rebuilds.pop_front();
            continue;
        };
        {
            let mut spent = SPENT.lock().unwrap_or_else(|e| e.into_inner());
            if spent.0 != frame {
                *spent = (frame, 0);
            }
            if spent.1 > 0 && spent.1 + p.triangles > budget {
                count(REBUILD_LATER, 1);
                return;
            }
            spent.1 += p.triangles;
        }
        state.rebuilds.pop_front();
        if state.table.contains_key(&at) {
            state.unpark(at);
            continue;
        }
        let p = state.parked.remove(&at).expect("looked up");
        match rebuild_one(state, api, list, batch, at, &p) {
            Ok(()) => {
                count(REBUILT_PARKED, 1);
                count(REBUILT_TRIANGLES, p.triangles);
                // Its range is the entry's now.
                state.parked.remove(&at);
                state.built_again(at);
            }
            Err(why) => {
                count(FAIL + why as usize, 1);
                count(REBUILD_FAILED, 1);
                state.parked.insert(at, p);
                if matches!(why, Fail::Memory | Fail::Scratch) {
                    return;
                }
            }
        }
    }
}

fn rebuild_one(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    batch: &mut Batch,
    at: u64,
    p: &Parked,
) -> Result<(), Fail> {
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(p.flags as i32),
        NumDescs: p.descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: p.descs.as_ptr(),
        },
    };
    let key = (p.signature, p.flags);
    let (result, scratch, update_scratch) = sizes(state, api, key, &inputs)?;
    let scratch_at = match state.scratch(api, scratch) {
        Some(at) => at,
        None if batch.armed => {
            uav_barrier(list);
            batch.touched.clear();
            state.scratch.used = 0;
            state.scratch(api, scratch).ok_or(Fail::Scratch)?
        }
        None => return Err(Fail::Scratch),
    };
    let (block, _) = place(state, api, at, result)?;
    if !batch.armed || batch.touched.contains(&block.gpu) {
        uav_barrier(list);
        batch.armed = true;
        batch.touched.clear();
    }
    batch.touched.insert(block.gpu);
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: block.gpu,
        Inputs: inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch_at,
    };
    // SAFETY: an open list; destination and scratch are ranges of our own
    // buffers, the geometry our range of the positions' pool, kept as it was
    // written for the structure's first build.
    unsafe { list.BuildRaytracingAccelerationStructure(&desc, None) };
    let compact = compact_on() && p.flags & rtdesc::ALLOW_COMPACTION != 0 && p.flags & rtdesc::ALLOW_UPDATE == 0;
    let epoch = state.next_epoch();
    state.table.insert(
        at,
        Entry {
            pool: Some(p.pool),
            block,
            signature: p.signature,
            geometries: p.descs.len(),
            top: false,
            flags: p.flags,
            result,
            scratch,
            update_scratch,
            table: 0,
            table_block: None,
            built: Instant::now(),
            epoch,
            compactable: compact,
            visible_at: None,
            descs: Some(p.descs.clone()),
        },
    );
    if compact {
        batch.emits.push((at, epoch));
    }
    state.version += 1;
    count(BUILDS, 1);
    Ok(())
}

/// `VICTORY_TARGETS_YIELD=1` (with `VICTORY_TARGETS_FIRST=1`, the host's
/// structures alone): native structures make way for render targets. A
/// refused target has slabs of structures no top level build named for
/// [`COLD`] given up ([`State::yield_room`]); for [`PRESSURE_MS`] after,
/// native memory does not grow (slabs, the positions' pool) and empty slabs
/// go at once; and ([`early`]) in the first [`EARLY`] after the first
/// build, structures unnamed for [`KEEP_EARLY`] are dropped (not kept for
/// 60 s).
/// `VICTORY_TARGETS_YIELD_GROUP=1` (with [`yield_on`] and [`rebuild_on`]):
/// a yield that frees too little from slabs all cold also empties slabs at
/// least half cold, building their named structures again elsewhere
/// ([`State::group_room`]).
fn group_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        yield_on() && rebuild_on() && std::env::var("VICTORY_TARGETS_YIELD_GROUP").as_deref() == Ok("1")
    })
}

pub(crate) fn yield_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        native_only()
            && crate::resource::targets_first::on()
            && std::env::var("VICTORY_TARGETS_YIELD").as_deref() == Ok("1")
    })
}

const COLD: Duration = Duration::from_secs(3);
const YIELD_MARGIN: u64 = 64 << 20;
const YIELD_EVERY: Duration = Duration::from_millis(500);
const PRESSURE_MS: u64 = 5_000;
const EARLY: Duration = Duration::from_secs(60);
const KEEP_EARLY: Duration = Duration::from_secs(10);
/// Bytes refused targets asked for since the last yield.
static YIELD_ASKED: AtomicU64 = AtomicU64::new(0);
/// Until when (the host's milliseconds) native memory is under pressure,
/// and the slabs' and the pool's most bytes meanwhile.
static PRESSURE_UNTIL: AtomicU64 = AtomicU64::new(0);
static PRESSURE_HELD: AtomicU64 = AtomicU64::new(u64::MAX);
static PRESSURE_POOL: AtomicU64 = AtomicU64::new(u64::MAX);
static FIRST_BUILT: OnceLock<Instant> = OnceLock::new();

fn pressure() -> bool {
    yield_on() && crate::host::now_ms() < PRESSURE_UNTIL.load(Relaxed)
}

/// `VICTORY_TARGETS_YIELD_EARLY=1` (with [`yield_on`]): structures dropped
/// early (ab-y1r 1519, ab-y2 1425; built again 100 and 84: in ab-y2 34% of
/// the instances read were left without one).
fn early() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    yield_on()
        && *ON.get_or_init(|| std::env::var("VICTORY_TARGETS_YIELD_EARLY").as_deref() == Ok("1"))
        && FIRST_BUILT.get().is_some_and(|t| t.elapsed() < EARLY)
}

/// The card refused a target of `bytes` ([`yield_on`]): native memory is
/// under pressure from now, and gives way at once if its lock is free (else
/// at its next call).
pub(crate) fn yield_for(bytes: u64) {
    if !yield_on() {
        return;
    }
    let now = crate::host::now_ms();
    if PRESSURE_UNTIL.load(Relaxed) <= now {
        PRESSURE_HELD.store(HELD.load(Relaxed), Relaxed);
        PRESSURE_POOL.store(POOL_HELD.load(Relaxed), Relaxed);
        count(PRESSURES, 1);
    }
    PRESSURE_UNTIL.store(now + PRESSURE_MS, Relaxed);
    YIELD_ASKED.fetch_add(bytes, Relaxed);
    if let Some(m) = STATE.get()
        && let Ok(mut state) = m.try_lock()
    {
        state.yield_room();
    }
}

/// The card's address of title memory `[at, at + len)`.
fn host_address(at: u64, len: u64) -> Option<u64> {
    // A title buffer's copy, where the title's shaders read and write it
    // (instances or vertices a pass of the title wrote are there, not in
    // unified memory).
    if copies_on()
        && let Some(copy) = crate::shadow::peek(at, len)
        && copy.offset_in(at).is_some()
        && copy.left(at) >= len
    {
        return Some(copy.gpu(at));
    }
    if let Some(gpu) = crate::um::gpu_at(at, len) {
        return Some(gpu);
    }
    let (buffer, offset) = crate::um::mirror_at(at, len)?;
    // SAFETY: a live buffer.
    Some(unsafe { buffer.GetGPUVirtualAddress() } + offset)
}

/// A batched build's triangles copied to plain positions (three per
/// triangle) with every triangle that has a vertex that is not a finite
/// number, or an index past the vertices, made zero-area on a vertex of its
/// own that is (or the origin): the host's builder takes such a vertex into
/// the structure's bounds, and no ray then enters any top level structure
/// naming it.
const SANITIZE: &str = r#"
#define RS "RootConstants(num32BitConstants=12, b0), SRV(t0), SRV(t1), UAV(u0), SRV(t2)"
cbuffer Part : register(b0) {
    uint triangles; uint vformat; uint stride; uint iformat; uint vcount; uint first; uint voff; uint ioff;
    uint swap; uint header; uint vat; uint unused;
};
ByteAddressBuffer verts : register(t0);
ByteAddressBuffer inds : register(t1);
RWByteAddressBuffer outv : register(u0);
ByteAddressBuffer xform : register(t2);
uint half_at(uint at) {
    uint w = verts.Load(at & ~3u);
    return (at & 2u) != 0u ? w >> 16 : w & 0xffffu;
}
float snorm16(uint h) { int v = int(h << 16) >> 16; return max(float(v) / 32767.0, -1.0); }
float3 fetch(uint i) {
    if (vformat == 16u) {
        // The console's quantised position (after larp's POSITIONS): a
        // 32-byte header before the vertices (offset, mode; scale at +16),
        // 8 bytes a vertex.
        uint4 head = verts.Load4(voff);
        float3 offset = asfloat(head.xyz);
        float3 scale = asfloat(verts.Load3(voff + 16u));
        uint2 d = verts.Load2(voff + 32u + stride * i);
        float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
        float3 p = q * scale + offset;
        return head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    }
    uint at = voff + i * stride;
    if (vformat == 6u || vformat == 2u) return asfloat(verts.Load3(at));
    if (vformat == 10u) return float3(f16tof32(half_at(at)), f16tof32(half_at(at + 2u)), f16tof32(half_at(at + 4u)));
    if (vformat == 34u) return float3(f16tof32(half_at(at)), f16tof32(half_at(at + 2u)), 0.0);
    if (vformat == 13u) return float3(snorm16(half_at(at)), snorm16(half_at(at + 2u)), snorm16(half_at(at + 4u)));
    return float3(snorm16(half_at(at)), snorm16(half_at(at + 2u)), 0.0);
}
uint u16(uint at) {
    uint w = inds.Load(at & ~3u);
    return (at & 2u) != 0u ? w >> 16 : w & 0xffffu;
}
uint3 corners(uint t) {
    if (iformat == 0u) return uint3(3u * t, 3u * t + 1u, 3u * t + 2u);
    if (iformat == 42u) return inds.Load3(ioff + 12u * t);
    if (iformat == 57u) return uint3(u16(ioff + 6u * t), u16(ioff + 6u * t + 2u), u16(ioff + 6u * t + 4u));
    // The console's packed indices (after larp's DECODE): a 12-byte header
    // (block records in dword 0 bits 16:0, triangle dwords in dword 1), the
    // 16-byte block records, a dword a triangle (corners in bits 6:0,
    // 13:7, 20:14, block in 31:21), then the 16-bit indices; a block's base
    // is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0.
    uint blocks = inds.Load(ioff) & 0x1FFFFu;
    uint words = inds.Load(ioff + 4u);
    uint first = 12u + 16u * blocks;
    if (t >= words) return uint3(0xffffffffu, 0xffffffffu, 0xffffffffu);
    uint tri = inds.Load(ioff + first + 4u * t);
    uint2 rec = inds.Load2(ioff + 12u + 16u * (tri >> 21));
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint at = ioff + first + 4u * words;
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    return uint3(u16(at + 2u * (base + c0)), u16(at + 2u * (base + c1)), u16(at + 2u * (base + c2)));
}
// A position past a million units (the world is a few thousand across) is
// bytes that are not positions yet: streamed-in geometry the title has not
// written (VICTORY_RT_NATIVE_CHECK found ones near 1e17 seconds after the call).
bool good(float3 p) { return all(abs(p) < 1e6); }
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint t = id.x;
    if (t >= triangles) return;
    uint3 c = corners(t);
    bool inside = c.x < vcount && c.y < vcount && c.z < vcount;
    float3 p0 = inside ? fetch(c.x) : float3(0.0, 0.0, 0.0);
    float3 p1 = inside ? fetch(c.y) : p0;
    float3 p2 = inside ? fetch(c.z) : p0;
    if (!inside || !good(p0) || !good(p1) || !good(p2)) {
        float3 q = good(p0) ? p0 : good(p1) ? p1 : good(p2) ? p2 : float3(0.0, 0.0, 0.0);
        if ((header & 0x40000u) != 0u) q.x = asfloat(0x7fc00000u);
        p0 = q; p1 = q; p2 = q;
    }
    // Into the pool: the geometry's transform applied, and its header dword
    // (the byte offset of its first triangle).
    if ((header & 0x20000u) != 0u) {
        float4 r0 = asfloat(xform.Load4(0u));
        float4 r1 = asfloat(xform.Load4(16u));
        float4 r2 = asfloat(xform.Load4(32u));
        p0 = float3(dot(r0, float4(p0, 1.0)), dot(r1, float4(p0, 1.0)), dot(r2, float4(p0, 1.0)));
        p1 = float3(dot(r0, float4(p1, 1.0)), dot(r1, float4(p1, 1.0)), dot(r2, float4(p1, 1.0)));
        p2 = float3(dot(r0, float4(p2, 1.0)), dot(r1, float4(p2, 1.0)), dot(r2, float4(p2, 1.0)));
    }
    if ((header & 0x10000u) != 0u && t == 0u) outv.Store(4u * (header & 0xffffu), first * 36u);
    uint at = (first + t) * 36u;
    outv.Store3(at, asuint(p0));
    outv.Store3(at + 12u, asuint(p1));
    outv.Store3(at + 24u, asuint(p2));
}
float3 placed(float3 p) {
    if ((header & 0x20000u) == 0u) return p;
    float4 r0 = asfloat(xform.Load4(0u));
    float4 r1 = asfloat(xform.Load4(16u));
    float4 r2 = asfloat(xform.Load4(32u));
    return float3(dot(r0, float4(p, 1.0)), dot(r1, float4(p, 1.0)), dot(r2, float4(p, 1.0)));
}
// Indexed (VICTORY_RT_NATIVE_INDEXED): the geometry's vertices once each at
// byte `vat`, transformed, and one more after them, (0, 0, 0) or with an x
// that is not a number, for the triangles the plain pass collapses to it.
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void vertices(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i > vcount) return;
    float3 p = float3(0.0, 0.0, 0.0);
    if (i < vcount) p = fetch(i);
    else if ((header & 0x40000u) != 0u) p.x = asfloat(0x7fc00000u);
    outv.Store3(vat + 12u * i, asuint(placed(p)));
}
// A triangle's corners as the plain pass places them: a triangle with a
// corner past the vertices or one that is not a position collapses to its
// first good corner, or to the vertex after the last.
uint3 tri_corners(uint t) {
    uint3 c = corners(t);
    if (!(c.x < vcount && c.y < vcount && c.z < vcount)) return uint3(vcount, vcount, vcount);
    float3 p0 = fetch(c.x);
    float3 p1 = fetch(c.y);
    float3 p2 = fetch(c.z);
    if (good(p0) && good(p1) && good(p2)) return c;
    if ((header & 0x40000u) != 0u) return uint3(vcount, vcount, vcount);
    uint q = good(p0) ? c.x : good(p1) ? c.y : good(p2) ? c.z : vcount;
    return uint3(q, q, q);
}
// The indices at byte `first`, 32-bit or (header bit 19) 16-bit, a thread
// two triangles; the header dword the byte offset with the kind in bits
// 31:30 (1: 32-bit, 2: 16-bit), the dword before the indices `vat`.
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void indices(uint3 id : SV_DispatchThreadID) {
    bool narrow = (header & 0x80000u) != 0u;
    if ((header & 0x10000u) != 0u && id.x == 0u) {
        outv.Store(4u * (header & 0xffffu), first | ((narrow ? 2u : 1u) << 30));
        outv.Store(first - 4u, vat);
    }
    if (!narrow) {
        uint t = id.x;
        if (t >= triangles) return;
        outv.Store3(first + 12u * t, tri_corners(t));
        return;
    }
    uint t0 = 2u * id.x;
    if (t0 >= triangles) return;
    uint3 a = tri_corners(t0);
    uint3 b = t0 + 1u < triangles ? tri_corners(t0 + 1u) : uint3(0u, 0u, 0u);
    outv.Store3(first + 12u * id.x, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
"#;

fn sanitizer(api: &Api) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| sanitize_pass(api, windows::core::s!("main"))).as_ref()
}

/// The indexed passes of [`SANITIZE`]: vertices, then indices
/// ([`indexed_on`]).
fn indexed_passes(api: &Api) -> Option<(&'static Pass, &'static Pass)> {
    static PASSES: OnceLock<Option<(Pass, Pass)>> = OnceLock::new();
    PASSES
        .get_or_init(|| {
            Some((
                sanitize_pass(api, windows::core::s!("vertices"))?,
                sanitize_pass(api, windows::core::s!("indices"))?,
            ))
        })
        .as_ref()
        .map(|(v, i)| (v, i))
}

/// `VICTORY_RT_NATIVE_COMPACT_UPDATED=1` (with compaction): structures built
/// to be updated are compacted too, as those that are not: the size is asked
/// at the full build, and an update before the copy (a new generation) drops
/// it, so only those that stay are compacted. An update of a compacted one
/// reads it and writes a block of the full build size (then not compacted
/// again until built again). The title's own compactions of these (which
/// moved them at full size) are then followed by ours, of exact sizes the
/// card wrote in our slots, never the title's answer slot that
/// `VICTORY_RT_NATIVE_COMPACT=1` reads. In ab-kind1 such structures held
/// 156 to 282 MB of 290 to 580 MB.
fn compact_updated() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_COMPACT_UPDATED").as_deref() == Ok("1"))
}

/// `VICTORY_RT_NATIVE_INDEXED=1`: a geometry with an index buffer keeps in
/// the positions' pool its vertices once each (12 bytes) and 16- or 32-bit
/// indices, where that is less than three positions a triangle (36 bytes);
/// the same positions, transformed and collapsed as before. The pool held
/// 250 to 310 MB at its peak (ab-tr1 to ab-tr7).
pub fn indexed_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_INDEXED").as_deref() == Ok("1"))
}

fn sanitize_pass(api: &Api, entry: windows::core::PCSTR) -> Option<Pass> {
    {
        let code = match crate::host::compile(SANITIZE, entry, windows::core::s!("cs_5_1")) {
            Ok(code) => code,
            Err(e) => {
                // SAFETY: a nul-terminated literal.
                let entry = unsafe { entry.to_string() }.unwrap_or_default();
                tracing::warn!(entry, error = ?e, "native acceleration structures: a triangle pass does not compile");
                return None;
            }
        };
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
            crate::host::name(&pso, || "victory: finite triangles of a build".into());
            Some(Pass { root, pso })
        }
    }
}

/// `VICTORY_RT_NATIVE_SANITIZE` (on unless `0`): batched builds read their
/// triangles through [`SANITIZE`].
fn sanitize_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_SANITIZE").as_deref() != Ok("0"))
}

/// Bytes of the ring the sanitized triangles of builds go to: builds of
/// several frames fit before one is overwritten.
const SANITIZED: u64 = 96 << 20;

/// Bytes of the console's packed index buffer (format 53) at `ib`, from its
/// header and block records (as larp's `packed_indices`); none where its
/// header is not readable.
fn packed_len(ib: u64) -> Option<u64> {
    let head = title_words(ib, 2)?;
    let blocks = u64::from(head[0] & 0x1FFFF);
    let indices = 12 + 16 * blocks + 4 * u64::from(head[1]);
    let furthest = title_words(ib + 12, 4 * blocks as usize)
        .map(|r| {
            r.chunks_exact(4)
                .map(|w| u64::from(((w[0] << 2) & 0x1_0000) | (w[1] & 0xFFFF)))
                .max()
                .unwrap_or(0)
        })
        .unwrap_or(0x1FFFF);
    Some(indices + 2 * furthest + 256 + 4)
}

/// Geometry `g`'s triangles decoded by [`SANITIZE`] into plain positions,
/// three a triangle, and the description of those: what the build reads.
/// Takes the console's quantised vertex format 16 and packed index format
/// 53 (decoders after larp's `POSITIONS` and `DECODE`) besides the D3D12
/// formats that can hold numbers that are not finite; `None` for a format it
/// does not take (the description then goes as it is). `pooled`: the
/// structure's range of the pool on the card, the geometry's first triangle
/// in it and its index ([`Pool`]); its triangles go there, transformed.
fn decoded_geometry(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    g: &Geometry,
    copied: Option<u64>,
    pooled: Option<(u64, u32, u32, Option<Indexed>)>,
) -> Result<Option<D3D12_RAYTRACING_GEOMETRY_DESC>, Fail> {
    let Shape::Triangles(t) = g.shape else {
        return Ok(None);
    };
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and
    // 2 of a packed index buffer's triangles.
    let stride = t.stride & 0x7FFF;
    let swap = t.stride & 0x8000 != 0;
    let (position, quantised) = match t.vertex_format {
        16 => (8, true),
        6 => (12, false),
        2 => (16, false),
        10 | 13 => (8, false),
        34 | 37 => (4, false),
        _ => return Ok(None),
    };
    if !matches!(t.index_format, 0 | 42 | 57 | 53) {
        return Ok(None);
    }
    let triangles = t.triangles();
    if triangles == 0 || t.vertex_count == 0 || stride == 0 {
        return Err(Fail::Format);
    }
    let pass = sanitizer(api).ok_or(Fail::Format)?;
    let bytes = 36 * triangles;
    if bytes > SANITIZED / 4 {
        return Err(Fail::Capacity);
    }
    let len = u64::from(t.vertex_count - 1) * stride + position;
    let (vat, vlen) = if quantised {
        (t.vertices.checked_sub(32).ok_or(Fail::Format)?, len + 32)
    } else {
        (t.vertices, len)
    };
    let vgpu = host_address(vat, vlen).ok_or(Fail::Address)?;
    let (igpu, iformat) = match t.index_format {
        0 => (vgpu, 0),
        53 => {
            let ilen = packed_len(t.indices).ok_or(Fail::Address)?;
            (host_address(t.indices, ilen).ok_or(Fail::Address)?, 53)
        }
        f => {
            let size = if f == 57 { 2 } else { 4 };
            (
                host_address(t.indices, u64::from(t.index_count) * size).ok_or(Fail::Address)?,
                f,
            )
        }
    };
    let transform = transform_at(t.transform, copied)?;
    if let Some((range, _, geom, Some(ix))) = pooled {
        let (vpass, ipass) = indexed_passes(api).ok_or(Fail::Format)?;
        let transformed = transform != 0;
        let constants = [
            triangles as u32,
            t.vertex_format,
            stride as u32,
            iformat,
            t.vertex_count,
            ix.indices,
            (vgpu & 3) as u32,
            (igpu & 3) as u32,
            u32::from(swap),
            geom | 1 << 16
                | u32::from(transformed) << 17
                | u32::from(inactive_nan()) << 18
                | u32::from(ix.half) << 19,
            ix.vertices,
            0,
        ];
        let threads = if ix.half { triangles.div_ceil(2) } else { triangles } as u32;
        // SAFETY: as below, for both passes.
        unsafe {
            for (pass, groups) in [
                (vpass, (t.vertex_count + 1).div_ceil(64)),
                (ipass, threads.div_ceil(64)),
            ] {
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootSignature(&pass.root);
                list.SetComputeRoot32BitConstants(0, 12, constants.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, vgpu & !3);
                list.SetComputeRootShaderResourceView(2, igpu & !3);
                list.SetComputeRootUnorderedAccessView(3, range);
                list.SetComputeRootShaderResourceView(4, if transformed { transform } else { vgpu & !3 });
                list.Dispatch(groups, 1, 1);
            }
        }
        count(INDEXED, 1);
        return Ok(Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(g.flags as i32 & 3),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT(if ix.half { 57 } else { 42 }),
                    VertexFormat: DXGI_FORMAT(6),
                    IndexCount: 3 * triangles as u32,
                    VertexCount: t.vertex_count + 1,
                    IndexBuffer: range + u64::from(ix.indices),
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: range + u64::from(ix.vertices),
                        StrideInBytes: 12,
                    },
                },
            },
        }));
    }
    // Into the pool's range of the structure (the transform applied by the
    // pass: the copy is of the positions the structure holds), else the ring.
    let (out, at, header) = match pooled {
        Some((range, first, geom, _)) => (range, 36 * u64::from(first), geom | 1 << 16),
        None => {
            if state.sanitized.is_none() {
                let (buffer, gpu) = buffer(api, SANITIZED, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
                    .ok_or(Fail::Memory)?;
                crate::host::name(&buffer, || "native structure decoded triangles".into());
                state.sanitized = Some((buffer, gpu, 0));
            }
            let (_, gpu, used) = state.sanitized.as_mut().expect("made");
            if *used + bytes > SANITIZED {
                *used = 0;
            }
            let at = *used;
            *used += bytes.next_multiple_of(256);
            (*gpu, at, 0)
        }
    };
    let transformed = pooled.is_some() && transform != 0;
    let constants = [
        triangles as u32,
        t.vertex_format,
        stride as u32,
        iformat,
        t.vertex_count,
        (at / 36) as u32,
        (vgpu & 3) as u32,
        (igpu & 3) as u32,
        u32::from(swap),
        header | u32::from(transformed) << 17 | u32::from(inactive_nan()) << 18,
        0,
        0,
    ];
    // SAFETY: an open list; root parameters as the pass's signature has
    // them, the title's buffers on the card and buffers of ours.
    unsafe {
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRoot32BitConstants(0, 12, constants.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(1, vgpu & !3);
        list.SetComputeRootShaderResourceView(2, igpu & !3);
        list.SetComputeRootUnorderedAccessView(3, out);
        list.SetComputeRootShaderResourceView(4, if transformed { transform } else { vgpu & !3 });
        list.Dispatch((triangles as u32).div_ceil(64), 1, 1);
    }
    Ok(Some(D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(g.flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: if pooled.is_some() { 0 } else { transform },
                IndexFormat: DXGI_FORMAT(0),
                VertexFormat: DXGI_FORMAT(6),
                IndexCount: 0,
                VertexCount: 3 * triangles as u32,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: out + at,
                    StrideInBytes: 12,
                },
            },
        },
    }))
}

/// `VICTORY_RT_NATIVE_COPIES=1`: native builds read title
/// buffers through their copies ([`host_address`]).
fn copies_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_COPIES").as_deref() == Ok("1"))
}

/// `VICTORY_RT_NATIVE_INACTIVE_NAN=1`: triangles the decode pass cannot
/// use, and empty geometry slots, get a vertex x that is not a number
/// (inactive in D3D12: left out of the structure) instead of collapsing to
/// a point (active, of no area).
fn inactive_nan() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_INACTIVE_NAN").as_deref() == Ok("1"))
}

/// A geometry of one triangle of no area at the origin (the host's builder
/// may not take vertices that are not numbers as inactive), in
/// `rec`'s upload memory: where the title's description has no triangles,
/// so that the geometries after it keep their index.
fn inactive(rec: &Recording<'_>, flags: u32) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
    let (gpu, data) = rec.upload(36)?;
    // SAFETY: 36 bytes of upload memory the list holds.
    unsafe { std::ptr::write_bytes(data, 0, 36) };
    if inactive_nan() {
        // SAFETY: as above; the x of each vertex.
        unsafe {
            for k in 0..3 {
                data.add(12 * k).cast::<u32>().write_unaligned(0x7fc0_0000);
            }
        }
    }
    Some(D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: 0,
                IndexFormat: DXGI_FORMAT(0),
                VertexFormat: DXGI_FORMAT(6),
                IndexCount: 0,
                VertexCount: 3,
                IndexBuffer: 0,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: gpu,
                    StrideInBytes: 12,
                },
            },
        },
    })
}

/// The address a build reads a geometry's transform at (title address
/// `at`, 0 for none): its copy taken at the call (`copied`), else the
/// title's memory on the card.
fn transform_at(at: u64, copied: Option<u64>) -> Result<u64, Fail> {
    match (at, copied) {
        (0, _) => Ok(0),
        (_, Some(gpu)) => Ok(gpu),
        (at, None) => host_address(at, 48).ok_or(Fail::Address),
    }
}

/// The geometries' transforms as the title's bytes now, in `rec`'s upload
/// memory, 48 bytes each: the title writes a transform where it makes the
/// record that holds it, and nothing on the card but the console's builder
/// read it, at the call (larp found this; larpcity/larp `rt.rs`
/// `place_transforms`). `None` for a geometry without one or whose bytes
/// cannot be read.
fn copy_transforms(rec: &Recording<'_>, geometries: &[Geometry]) -> Vec<Option<u64>> {
    let at = |g: &Geometry| match g.shape {
        Shape::Triangles(t) if t.transform != 0 => Some(t.transform),
        _ => None,
    };
    let n = geometries.iter().filter(|g| at(g).is_some()).count();
    let mut out = vec![None; geometries.len()];
    if n == 0 {
        return out;
    }
    let Some((gpu, data)) = rec.upload(48 * n as u64) else {
        return out;
    };
    let mut k = 0u64;
    for (i, g) in geometries.iter().enumerate() {
        let Some(words) = at(g).and_then(|a| title_words(a, 12)) else {
            continue;
        };
        // SAFETY: `n` slots of 48 bytes in upload memory the list holds;
        // slot `k` is below `n`.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), data.add(48 * k as usize), 48) };
        out[i] = Some(gpu + 48 * k);
        k += 1;
    }
    count(TRANSFORMS, k);
    out
}

fn geometry(g: &Geometry, copied: Option<u64>) -> Result<D3D12_RAYTRACING_GEOMETRY_DESC, Fail> {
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
            let transform = transform_at(t.transform, copied)?;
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

/// The host flags a title's build flags become: made to be compacted only
/// if `compaction` (the title's own compaction is of its structure, not
/// ours), made to be updated only if `updatable`, and an update only if
/// `update`.
fn host_flags(
    flags: u32,
    update: bool,
    updatable: bool,
    compaction: bool,
) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    let kept = rtdesc::PREFER_FAST_TRACE | rtdesc::PREFER_FAST_BUILD | rtdesc::MINIMIZE_MEMORY;
    let mut f = flags & (kept | if updatable { rtdesc::ALLOW_UPDATE } else { 0 });
    if compaction {
        f |= rtdesc::ALLOW_COMPACTION;
    }
    if f & rtdesc::PREFER_FAST_TRACE != 0 {
        f &= !rtdesc::PREFER_FAST_BUILD;
    }
    // `VICTORY_RT_NATIVE_BUILD=fast|trace|plain`: every build prefers a
    // fast build, a fast trace, or neither (to tell the host builder's
    // paths apart); `MINIMIZE_MEMORY` goes too.
    match std::env::var("VICTORY_RT_NATIVE_BUILD").as_deref() {
        Ok("fast") => f = f & !(rtdesc::PREFER_FAST_TRACE | rtdesc::MINIMIZE_MEMORY) | rtdesc::PREFER_FAST_BUILD,
        Ok("trace") => f = f & !(rtdesc::PREFER_FAST_BUILD | rtdesc::MINIMIZE_MEMORY) | rtdesc::PREFER_FAST_TRACE,
        Ok("plain") => f &= !(rtdesc::PREFER_FAST_BUILD | rtdesc::PREFER_FAST_TRACE | rtdesc::MINIMIZE_MEMORY),
        _ => {}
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
    /// Results slots of streamed-in structures to copy to the CPU's side.
    slots: Vec<u32>,
    /// Triangles of streamed-in structures this batch may still extract and
    /// build: one list that holds minutes of the card's work is timed out.
    budget: u64,
    /// Structures built to be compacted (console address, generation), whose
    /// compacted sizes are asked for at the batch's end.
    emits: Vec<(u64, u64)>,
    /// The title's compacted-size asks of this batch's structures: the host
    /// structure's address and the title address of the answer.
    posts: Vec<(u64, u64)>,
}

/// `VICTORY_RT_NATIVE_TRANSFORMS=1`: geometry transforms are copied at the
/// call also while the console builder runs (always with [`native_only`]).
fn copy_transforms_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_TRANSFORMS").as_deref() == Ok("1"))
}

/// The answers to the batch's compacted-size asks, after its builds (the
/// caller's barrier): each host structure's own post-build size, written by
/// the card at the title's address, where the title reads it after the list
/// has run.
fn answer_posts(list: &ID3D12GraphicsCommandList4, posts: &[(u64, u64)]) {
    for &(structure, at) in posts {
        let Some(dest) = host_address(at, 8).filter(|d| d % 8 == 0) else {
            continue;
        };
        let desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
            DestBuffer: dest,
            InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
        };
        // SAFETY: an open list; the structure is ours, built with
        // ALLOW_COMPACTION before the barrier; the destination is title
        // memory on the card.
        unsafe { list.EmitRaytracingAccelerationStructurePostbuildInfo(&desc, &[structure]) };
        count(POSTS, 1);
    }
}

/// The console header of a top level structure the host's stands for
/// ([`native_only`]): its root pointer (header +48) names a 32-bit box node
/// at +64 (pointer `(64 >> 3) | 5`) with no child and four inverted boxes.
/// A program walking console nodes there finds nothing; a rewritten one,
/// whose loop is entered past the root test, takes the host's.
const HEADER: &str = r#"
#define RS "UAV(u0)"
RWByteAddressBuffer at : register(u0);
[RootSignature(RS)]
[numthreads(32, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i == 0u) at.Store(48u, 13u);
    if (i < 4u) at.Store(64u + 4u * i, 0xffffffffu);
    if (i < 24u) at.Store(80u + 4u * i, (i % 6u) < 3u ? asuint(1.0) : asuint(-1.0));
}
"#;

fn header_pass(api: &Api) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| compiled(api, HEADER, "victory: console header of a host structure"))
        .as_ref()
}

/// A compute pass of ours from HLSL `code` (cs_5_1, root signature inside).
fn compiled(api: &Api, code: &str, name: &'static str) -> Option<Pass> {
    let code = crate::host::compile(code, windows::core::s!("main"), windows::core::s!("cs_5_1"))
        .ok()?;
    // SAFETY: the code lives through the calls; the root signature is inside
    // it.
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
        crate::host::name(&pso, || name.into());
        Some(Pass { root, pso })
    }
}

/// Writes [`HEADER`] at the top level structure's console address `dest`.
fn write_header(api: &Api, list: &ID3D12GraphicsCommandList4, dest: u64) {
    let (Some(pass), Some(at)) = (header_pass(api), host_address(dest, 192)) else {
        return;
    };
    if at % 4 != 0 {
        return;
    }
    // SAFETY: an open list; the root UAV is title memory on the card, the
    // console structure's first 192 bytes, which nothing but trace programs
    // reads once its builder no longer runs.
    unsafe {
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRootUnorderedAccessView(0, at);
        list.Dispatch(1, 1, 1);
    }
    count(HEADERS, 1);
}

/// Records the native build of `b`; a range of the pool taken for it goes
/// back if it is not built.
fn one(
    state: &mut State,
    api: &Api,
    rec: &Recording<'_>,
    list: &ID3D12GraphicsCommandList4,
    b: &Build,
    batch: &mut Batch,
    fixed: bool,
) -> Result<(), Fail> {
    let mut taken = None;
    let done = one_built(state, api, rec, list, b, batch, fixed, &mut taken);
    if let (Some((at, len)), Some(pool)) = (taken, state.pool.as_mut()) {
        pool.give(at, len);
    }
    done
}

/// [`one`]; `taken` holds the pool range taken until the structure holds it.
#[allow(clippy::too_many_arguments)]
fn one_built(
    state: &mut State,
    api: &Api,
    rec: &Recording<'_>,
    list: &ID3D12GraphicsCommandList4,
    b: &Build,
    batch: &mut Batch,
    fixed: bool,
    taken: &mut Option<(u64, u64)>,
) -> Result<(), Fail> {
    if b.geometries.is_empty() || b.geometries.len() > GEOMETRIES {
        return Err(Fail::Format);
    }
    if !fixed && b.source == 0 {
        log_bounds(&Rehydrated {
            dest: b.dest,
            flags: b.flags,
            size: 0,
            geometries: b.geometries.clone(),
            backed: true,
            delayed: false,
        });
    }
    let (updates, _) = switches();
    let signature = rtdesc::signature(&b.geometries);
    let timed = crate::clock::Instant::now();
    let copied = if native_only() || copy_transforms_on() {
        copy_transforms(rec, &b.geometries)
    } else {
        vec![None; b.geometries.len()]
    };
    // A range of the positions' pool for a copy of the triangles: a header
    // dword per geometry, then the triangles in geometry order.
    let counts: Vec<u64> = b
        .geometries
        .iter()
        .map(|g| match g.shape {
            Shape::Triangles(t) if t.vertex_count != 0 => t.triangles(),
            _ => 0,
        })
        .collect();
    // Each geometry's place: three positions a triangle at a multiple of 36
    // bytes, or with [`indexed_on`] its vertices once and indices where
    // that is less ([`Indexed`]).
    let mut cursor = 4 * counts.len() as u64;
    let places: Vec<(u32, Option<Indexed>)> = b
        .geometries
        .iter()
        .zip(&counts)
        .map(|(g, &n)| {
            if indexed_on()
                && n > 0
                && let Shape::Triangles(t) = g.shape
                && t.index_format != 0
            {
                let v = u64::from(t.vertex_count) + 1;
                let half = v <= 0xFFFF;
                let ibytes = if half { 12 * n.div_ceil(2) } else { 12 * n };
                let start = cursor.next_multiple_of(4) + 4;
                if 4 + ibytes + 12 * v < 36 * n && start + ibytes + 12 * v < 1 << 30 {
                    cursor = start + ibytes + 12 * v;
                    return (
                        0,
                        Some(Indexed {
                            indices: start as u32,
                            vertices: (start + ibytes) as u32,
                            half,
                        }),
                    );
                }
            }
            let first = cursor.div_ceil(36);
            cursor = 36 * (first + n);
            (first as u32, None)
        })
        .collect();
    let pool_len = cursor.next_multiple_of(16);
    count(POOL_ASKED, pool_len);
    count(POOL_PLAIN, 36 * counts.iter().sum::<u64>());
    // The range of what stood there before is used again when it has the
    // size (an update, or the same shape built again: the copy is written
    // anew before the build reads it), else given back.
    let old = state.table.get_mut(&b.dest).and_then(|e| e.pool.take());
    let reused = old.filter(|o| o.1 == pool_len);
    if let Some(old) = old.filter(|_| reused.is_none())
        && let Some(pool) = state.pool.as_mut()
    {
        pool.give(old.0, old.1);
    }
    let pooled = if native_only() && sanitize_on() && pool_on() {
        if state.pool.is_none() {
            state.pool = Pool::make(api);
        }
        state
            .pool
            .as_mut()
            .and_then(|p| reused.map(|r| r.0).or_else(|| p.take(api, pool_len)).map(|at| (p.gpu, at)))
            .inspect(|&(_, at)| *taken = Some((at, pool_len)))
    } else {
        None
    };
    if native_only() && pooled.is_none() {
        count(POOL_FULL, 1);
        // Room for it later: the parked structures parked longest ago give
        // their ranges back.
        if rebuild_on() {
            state.unpark_oldest(pool_len);
        }
    }
    let mut descs = Vec::with_capacity(b.geometries.len());
    for (i, (g, &copied)) in b.geometries.iter().zip(&copied).enumerate() {
        let (first, ix) = places[i];
        let here = pooled.map(|(gpu, at)| (gpu + at, first, i as u32, ix));
        if native_only()
            && let Shape::Triangles(t) = g.shape
            && (t.triangles() == 0 || t.vertex_count == 0)
        {
            descs.push(inactive(rec, g.flags).ok_or(Fail::Memory)?);
            continue;
        }
        // `VICTORY_RT_NATIVE_SWAPPED=skip`: a streamed-in geometry whose
        // stride has bit 15 is left out (an inactive slot).
        if fixed
            && let Shape::Triangles(t) = g.shape
            && t.stride & 0x8000 != 0
            && std::env::var("VICTORY_RT_NATIVE_SWAPPED").as_deref() == Ok("skip")
        {
            descs.push(inactive(rec, g.flags).ok_or(Fail::Memory)?);
            continue;
        }
        let d = match sanitize_on() {
            true => {
                let t0 = crate::clock::Instant::now();
                let d = decoded_geometry(state, api, list, g, copied, here);
                count(DECODE_GEOMETRY, t0.elapsed().as_micros() as u64);
                d?
            }
            false => None,
        };
        descs.push(match d {
            Some(d) => d,
            None => geometry(g, copied)?,
        });
    }
    count(ADDRESSES, timed.elapsed().as_micros() as u64);
    // `VICTORY_RT_NATIVE_STREAMED=decode`: a streamed-in structure's
    // triangles are decoded and not built (to tell the two apart).
    if fixed && std::env::var("VICTORY_RT_NATIVE_STREAMED").as_deref() == Ok("decode") {
        return Err(Fail::Size);
    }
    let signature = if sanitize_on() {
        // What the builds read now is written.
        uav_barrier(list);
        signature ^ 0x5a17_5a17_5a17_5a17
    } else {
        signature
    };
    // An update needs a source of ours built to be updated, of the same
    // shape: the same geometries with the same counts, formats and flags.
    let source = (updates && b.flags & rtdesc::PERFORM_UPDATE != 0)
        .then(|| state.table.get(&b.source))
        .flatten()
        .filter(|s| {
            !s.top
                && s.table == 0
                && s.signature == signature
                && s.geometries == descs.len()
                && s.flags & rtdesc::ALLOW_UPDATE != 0
                && s.update_scratch > 0
        })
        .map(|s| (s.block.gpu, s.result, s.scratch, s.update_scratch));
    // A streamed-in structure is not updated: with compaction on it is not
    // made to be either, and an update's source is the only update there is.
    let updatable = updates && !(fixed && compact_on());
    let kept_updatable = updatable && b.flags & rtdesc::ALLOW_UPDATE != 0;
    // With [`compact_updated`], an updatable structure is made to be
    // compacted on its build and its updates alike (an update's flags are
    // its source's), and asked its size on its full build only.
    let ours = compact_on() && compact_updated() && kept_updatable;
    let compact = compact_on() && source.is_none() && (!kept_updatable || ours);
    // The title's own compaction, when the host's structures are the only
    // ones: its compacted-size asks are answered by the host structure
    // (made to be compacted on its build and its updates alike, as D3D12
    // has an update's flags be its source's).
    let titled = native_only() && b.flags & rtdesc::ALLOW_COMPACTION != 0;
    let source = source.filter(|_| {
        let s = state.table.get(&b.source).map_or(0, |s| s.flags);
        (s & rtdesc::ALLOW_COMPACTION != 0) == (compact || titled || ours) || !native_only()
    });
    let flags = host_flags(b.flags, source.is_some(), updatable, compact || titled || ours);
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
        // A compacted source is updated into a block of the full size the
        // build asks for (an update may not fit the compacted one).
        Some((_, _, scratch, update)) if ours => (sizes(state, api, key, &inputs)?.0, scratch, update),
        Some((_, result, scratch, update)) => (result, scratch, update),
        None => sizes(state, api, key, &inputs)?,
    };
    let used_scratch = if source.is_some() {
        update_scratch
    } else {
        scratch
    };
    let scratch_at = match state.scratch(api, used_scratch) {
        Some(at) => at,
        // The ring is spent: the builds before are waited for and it starts
        // over.
        None if native_only() && batch.armed => {
            uav_barrier(list);
            batch.touched.clear();
            state.scratch.used = 0;
            state.scratch(api, used_scratch).ok_or(Fail::Scratch)?
        }
        None => return Err(Fail::Scratch),
    };
    let before = state.table.get(&b.dest).map(|e| (e.block.gpu, e.visible_at));
    let (block, fresh) = place(state, api, b.dest, result)?;
    // `VICTORY_RT_NATIVE_VISIBLE_ALL=1`: a structure in a block it was not
    // in before is named by top level builds only after [`VISIBLE_AFTER`]
    // (a list recorded later may run before the one that builds it).
    let visible_at = match before {
        Some((gpu, at)) if gpu == block.gpu => at,
        _ if visible_all() => Some(Instant::now() + VISIBLE_AFTER),
        _ => None,
    };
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
    let epoch = state.next_epoch();
    if source.is_none() {
        state.built_again(b.dest);
    }
    let kept_descs = (rebuild_on() && taken.is_some() && sanitize_on())
        .then(|| std::sync::Arc::from(descs.as_slice()));
    state.table.insert(
        b.dest,
        Entry {
            pool: taken.take(),
            block,
            signature,
            geometries: descs.len(),
            top: false,
            flags: key.1,
            result,
            scratch,
            update_scratch,
            table: 0,
            table_block: None,
            built: Instant::now(),
            epoch,
            compactable: compact,
            visible_at,
            descs: kept_descs,
        },
    );
    if compact {
        batch.emits.push((b.dest, epoch));
    }
    if titled && let Some(&p) = b.posts.first() {
        state.answers.insert(b.dest, p);
    }
    if titled {
        batch.posts.extend(b.posts.iter().map(|&p| (block.gpu, p)));
    }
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
    let timed = crate::clock::Instant::now();
    let placed = place_block(state, api, dest, result);
    count(PLACING, timed.elapsed().as_micros() as u64);
    placed
}

fn place_block(
    state: &mut State,
    api: &Api,
    dest: u64,
    result: u64,
) -> Result<(Block, bool), Fail> {
    let bytes = rtdesc::block_bytes(result);
    Ok(match state.table.remove(&dest) {
        Some(e) if e.block.bytes >= bytes => {
            if let Some(t) = e.table_block {
                state.release_table(t);
            }
            // In a sparse slab: to a fuller one, if there is room there.
            // With [`fullest_on`], also from a slab at most [`pack_sparse`]
            // full, into the fullest with room: structures built again in
            // place held such slabs (ab-tr4: 43 of 85 slabs, 360 MB, for
            // 47 MB of structures).
            let live = state.slabs.get(&e.block.slab).map_or(0, |s| s.live_bytes);
            let sparse = moves_on()
                && state.slabs.len() > 1
                && state
                    .slabs
                    .get(&e.block.slab)
                    .is_some_and(|s| s.live <= SPARSE);
            let thin = moves_on() && fullest_on() && !sparse && state.sparse(e.block.slab);
            if thin && let Some(moved) = state.take_packed(api, bytes, Some(live), false, u64::MAX) {
                state.release(e.block);
                count(COMPACTED, 1);
                return Ok((moved, false));
            }
            match sparse
                .then(|| state.take(api, bytes, Some(e.block.slab), false, u64::MAX))
                .flatten()
            {
                Some(moved) => {
                    let id = moved.slab;
                    if let Some(slab) = state.slabs.get_mut(&id) {
                        slab.live += 1;
                        slab.live_bytes += moved.bytes;
                        slab.idle = None;
                    }
                    state.in_use += moved.bytes;
                    state.release(e.block);
                    count(COMPACTED, 1);
                    (moved, false)
                }
                None => (e.block, false),
            }
        }
        other => {
            if let Some(e) = other {
                state.discard(e);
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
    /// As [`Build::posts`].
    pub posts: Vec<u64>,
}

/// A copy the title asks of the structure builder: destination, source
/// and `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE`.
pub struct Copy {
    pub dest: u64,
    pub source: u64,
    pub mode: u32,
}

/// `VICTORY_HEAT_WALKED_BLAS=1`: the bottom level structures below walked
/// top levels are heated for page residency (`memory::heat_bottoms_on`).
pub fn heat_bottoms_on() -> bool {
    crate::memory::heat_bottoms_on()
}

/// The top level structure at `top` was built with instances naming
/// `bottoms` (distinct), for [`heat_bottoms_on`].
pub fn top_bottoms(top: u64, bottoms: Vec<u64>) {
    crate::memory::top_bottoms(top, bottoms);
}

/// The title copied `len` bytes of its memory from `from` to `to` on the
/// list `list` (a buffer copy, not the builder's): with the host's
/// structures alone, each native bottom level structure whose console
/// address lies in the source is cloned to the same place in the
/// destination (the title's streaming moves streamed-in structures so: a
/// console structure's node pointers are relative, the bytes work where
/// they land). `VICTORY_RT_NATIVE_FOLLOW_COPIES=0` leaves them.
pub fn title_copied(list: This, to: u64, from: u64, len: u64) {
    static ON: OnceLock<bool> = OnceLock::new();
    if !native_only()
        || len < 256
        || !*ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_FOLLOW_COPIES").as_deref() != Ok("0"))
    {
        return;
    }
    let end = from.saturating_add(len);
    let jobs: Vec<Job> = {
        let Some(state) = STATE.get().and_then(|s| s.try_lock().ok()) else {
            return;
        };
        state
            .table
            .iter()
            .filter(|&(&at, e)| !e.top && at >= from && at < end)
            .map(|(&at, _)| Job::Copy(Copy { dest: to + (at - from), source: at, mode: 0 }))
            .collect()
    };
    if jobs.is_empty() {
        return;
    }
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < 16 {
        tracing::info!(
            to = format_args!("{to:#x}"),
            from = format_args!("{from:#x}"),
            len,
            structures = jobs.len(),
            "native acceleration structures: the title copied memory holding structures; cloned"
        );
    }
    count(FOLLOWED, jobs.len() as u64);
    record(list, jobs);
}

/// One of a batch's elements.
pub enum Job {
    Bottom(Build),
    Top(Top),
    Rehydrated(Rehydrated),
    Copy(Copy),
}

/// Follows a copy: a compaction moves the native structure to the
/// destination (the source is the title's to reuse), a clone builds a copy
/// of it there (a streamed-in structure's table of console leaves is not
/// copied: the clone has none).
/// Keeps what a bottom level structure was made from ([`State::records`]).
fn remember(state: &mut State, r: Rehydrated) {
    if state.records.len() >= RECORDS {
        state.records.clear();
    }
    state.records.insert(r.dest, r);
}

/// A copy from `source`, whose native structure is still to be built (in
/// [`State::later`] or [`State::again`]): `dest` gets the same build, in
/// place of the source's where `moved`. Whether there was one.
fn pending_copied(state: &mut State, source: u64, dest: u64, moved: bool) -> bool {
    let mut found = false;
    let mut more = Vec::new();
    for (due, r) in state.later.iter_mut().filter(|(_, r)| r.dest == source) {
        found = true;
        if moved {
            r.dest = dest;
        } else {
            more.push((*due, Rehydrated { dest, ..r.clone() }));
        }
    }
    state.later.extend(more);
    if let Some((due, b, tries)) = if moved { state.again.remove(&source) } else { None } {
        state.again.insert(dest, (due, Build { dest, ..b }, tries));
        found = true;
    } else if let Some((due, b, tries)) = state.again.get(&source) {
        let copied = Build {
            dest,
            source: 0,
            flags: b.flags,
            geometries: b.geometries.clone(),
            posts: Vec::new(),
        };
        let (due, tries) = (*due, *tries);
        state.again.insert(dest, (due, copied, tries));
        found = true;
    }
    found
}

fn copy(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    c: &Copy,
    batch: &mut Batch,
) -> Result<(), Fail> {
    const CLONE: u32 = 0;
    const COMPACT: u32 = 1;
    if c.mode != CLONE && c.mode != COMPACT {
        count(COPY_OTHER, 1);
        return Ok(());
    }
    if c.dest == c.source {
        return Ok(());
    }
    if let Some(r) = state.records.get(&c.source).cloned() {
        remember(state, Rehydrated { dest: c.dest, ..r });
    }
    let shape = state.table.get(&c.source).filter(|e| !e.top).map(|e| (e.flags, e.block));
    // With the host's structures alone, the title's compaction compacts the
    // host structure to the size it was told (the card wrote it there before
    // the title read it).
    let told = state.answers.remove(&c.source);
    if c.mode == COMPACT
        && native_only()
        // `VICTORY_RT_NATIVE_COMPACT=1`: the title's answer slot may hold
        // another structure's size by the time it compacts (not yet safe).
        && std::env::var("VICTORY_RT_NATIVE_COMPACT").as_deref() == Ok("1")
        && let Some(size) = told
            .and_then(|at| title_words(at, 2))
            .map(|w| u64::from(w[0]) | u64::from(w[1]) << 32)
        && let Some((sflags, sblock)) = shape
        && sflags & rtdesc::ALLOW_COMPACTION != 0
        && size > 0
        && rtdesc::block_bytes(size) < sblock.bytes
    {
        let from = sblock.gpu;
        let block = state.block(api, rtdesc::block_bytes(size)).ok_or(Fail::Memory)?;
        if !batch.armed || batch.touched.contains(&from) {
            uav_barrier(list);
            batch.armed = true;
            batch.touched.clear();
        }
        batch.touched.insert(block.gpu);
        // SAFETY: an open list; both ranges are blocks of our slabs, the
        // source built with ALLOW_COMPACTION before in list order.
        unsafe {
            list.CopyRaytracingAccelerationStructure(
                block.gpu,
                from,
                D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            )
        };
        let mut entry = state.table.remove(&c.source).expect("looked up");
        let old = std::mem::replace(&mut entry.block, block);
        entry.result = size;
        entry.built = Instant::now();
        entry.epoch = state.next_epoch();
        state.release(old);
        if let Some(old) = state.table.insert(c.dest, entry) {
            state.discard(old);
        }
        state.note(c.source, Seen::Gone);
        state.version += 1;
        count(COMPACTED_REAL, 1);
        return Ok(());
    }
    let Some(source) = state.table.get(&c.source).filter(|e| !e.top) else {
        // Built later (put off, or refused room): the copy is built then
        // too, from the same descriptions (a compaction moves it there).
        if native_only() && pending_copied(state, c.source, c.dest, c.mode == COMPACT) {
            count(PENDING_COPIED, 1);
            return Ok(());
        }
        count(COPY_MISSED, 1);
        state.note(c.dest, Seen::Copied);
        return Ok(());
    };
    if c.mode == COMPACT {
        let mut entry = state.table.remove(&c.source).expect("looked up");
        entry.built = Instant::now();
        // The structure stays in its block: a compaction asked for or under
        // way follows it to the new address.
        let epoch = entry.epoch;
        if let Some(old) = state.table.insert(c.dest, entry) {
            state.discard(old);
        }
        if let Some(cp) = state.compaction.as_mut() {
            for w in cp
                .waiting
                .iter_mut()
                .filter(|w| w.dest == c.source && w.epoch == epoch)
            {
                w.dest = c.dest;
            }
        }
        state.note(c.source, Seen::Gone);
        state.version += 1;
        count(COPY_MOVED, 1);
        return Ok(());
    }
    let (from, result, signature, geometries, flags, scratch, update_scratch) = (
        source.block.gpu,
        source.result,
        source.signature,
        source.geometries,
        source.flags,
        source.scratch,
        source.update_scratch,
    );
    let (block, _) = place(state, api, c.dest, result)?;
    let epoch = state.next_epoch();
    if !batch.armed || batch.touched.contains(&from) || batch.touched.contains(&block.gpu) {
        uav_barrier(list);
        batch.armed = true;
        batch.touched.clear();
    }
    batch.touched.insert(block.gpu);
    // SAFETY: an open list; both ranges are blocks of our slabs, the source
    // a structure built before in list order.
    unsafe {
        list.CopyRaytracingAccelerationStructure(
            block.gpu,
            from,
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
        )
    };
    state.table.insert(
        c.dest,
        Entry {
            pool: None,
            block,
            signature,
            geometries,
            top: false,
            flags,
            result,
            scratch,
            update_scratch,
            table: 0,
            table_block: None,
            built: Instant::now(),
            epoch,
            compactable: false,
            visible_at: None,
            descs: None,
        },
    );
    state.version += 1;
    count(COPY_CLONED, 1);
    Ok(())
}

/// The instance pass: each instance description copied with its structure
/// replaced by the native one for that console address (found in a table of
/// pairs, open addressing), or by 0 (an inactive instance) without one.
const REWRITE: &str = r#"
#define RS "RootConstants(num32BitConstants=9, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), SRV(t2), UAV(u2)"
cbuffer Part : register(b0) {
    uint count; uint mask; uint mode; uint slot; uint hidden_mark; uint hide_too; uint table_at;
    uint tag; uint marking;
};
ByteAddressBuffer instances : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer rewritten : register(u0);
RWByteAddressBuffer stats : register(u1);
ByteAddressBuffer frames : register(t2);
// With `marking`, a dword per structure (its mark in the table, after the
// pool ranges) the pass sets to `tag` for each instance that names it.
RWByteAddressBuffer marks : register(u2);
uint frame_hash(uint3 k) {
    uint h = k.x * 0x9e3779b1u ^ k.y * 0x85ebca6bu ^ k.z * 0xc2b2ae35u;
    h ^= h >> 15;
    h *= 0x2c1b3c6du;
    return h ^ (h >> 13);
}
// The row of the console's instance node with this key (structure base in
// 256-byte units, id and mask, contribution), or ~0.
uint frame_of(uint3 k) {
    uint at = frame_hash(k) & (hidden_mark - 1u);
    for (uint i = 0u; i < hidden_mark; i++) {
        uint row = ((at + i) & (hidden_mark - 1u)) * 80u;
        if (frames.Load(row + 48u) == 0u) return 0xffffffffu;
        if (all(frames.Load3(row + 56u) == k)) return row;
    }
    return 0xffffffffu;
}
// The entry's structure and, in pool_at, its range of the positions' pool.
static uint pool_at = 0xffffffffu;
static uint mark_at = 0xffffffffu;
uint2 find(uint lo, uint hi) {
    uint x = (lo >> 8) | (hi << 24);
    uint h = x * 0x9e3779b1u;
    h ^= h >> 15;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    uint at = h & mask;
    for (uint i = 0u; i <= mask; i++) {
        uint4 e = table.Load4(((at + i) & mask) * 16u);
        if ((e.x | e.y) == 0u) break;
        if (e.x == lo && e.y == hi) {
            pool_at = table.Load((mask + 1u) * 16u + ((at + i) & mask) * 4u);
            if (marking != 0u) mark_at = table.Load((mask + 1u) * 20u + ((at + i) & mask) * 4u);
            return e.zw;
        }
    }
    return uint2(0u, 0u);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint at0 = slot * 64u;
    if (mode == 1u) {
        if (id.x == 0u) {
            stats.Store4(at0, uint4(0u, 0u, 0u, 0u));
            stats.Store4(at0 + 16u, uint4(0u, 0u, 0u, 0u));
            stats.Store4(at0 + 32u, uint4(0u, 0u, 0u, 0u));
            stats.Store4(at0 + 48u, uint4(0u, 0u, 0u, 0u));
        }
        return;
    }
    if (mode == 2u) {
        if (id.x == 0u) stats.Store(at0 + 60u, 0x7e57u);
        return;
    }
    if (id.x >= count) return;
    uint at = id.x * 64u;
    uint4 a = instances.Load4(at);
    uint4 b = instances.Load4(at + 16u);
    uint4 c = instances.Load4(at + 32u);
    uint4 d = instances.Load4(at + 48u);
    uint2 made = uint2(0u, 0u);
    if ((d.z | d.w) != 0u) made = find(d.z, d.w);
    if (marking != 0u && mark_at != 0xffffffffu) marks.Store(mark_at * 4u, tag);
    // A streamed-in structure (bit 0 of its native address in the table)
    // keeps its leaves in a frame of its own, which the console's instance
    // node maps the world into: its object-to-world is that node's inverse.
    bool streamed = (made.x & 1u) != 0u;
    made.x &= ~1u;
    bool walked = (mode & 32u) != 0u && frames.Load(hidden_mark * 80u) == 1u;
    // The console's instance node of this description: its row is the
    // description's index (the node's +0x70), valid where the walk reached it.
    uint fat = walked && id.x < hidden_mark && frames.Load(id.x * 80u + 48u) != 0u ? id.x * 80u : 0xffffffffu;
    // The console's walk reached no node of this instance: the title hid
    // it (an inverted box above it).
    bool hidden = walked && fat == 0xffffffffu && (d.z | d.w) != 0u && hide_too;
    if (hidden) made = uint2(0u, 0u);
    bool framed = streamed && fat != 0xffffffffu;
    // The level of detail the console's instance names (a root of its
    // own), where one is built from it.
    if (framed) {
        uint root = frames.Load(fat + 52u);
        uint2 other = find(d.z, d.w + (root << 8));
        if ((other.x | other.y) != 0u) made = uint2(other.x & ~1u, other.y);
    }
    if (framed) {
        float3 tr = asfloat(frames.Load3(fat));
        float3 r0 = asfloat(frames.Load3(fat + 12u));
        float3 r1 = asfloat(frames.Load3(fat + 24u));
        float3 r2 = asfloat(frames.Load3(fat + 36u));
        float3 c0 = cross(r1, r2);
        float3 c1 = cross(r2, r0);
        float3 c2 = cross(r0, r1);
        float det = dot(r0, c0);
        if (abs(det) > 1e-30) {
            float3 i0 = float3(c0.x, c1.x, c2.x) / det;
            float3 i1 = float3(c0.y, c1.y, c2.y) / det;
            float3 i2 = float3(c0.z, c1.z, c2.z) / det;
            float3 t2 = -float3(dot(i0, tr), dot(i1, tr), dot(i2, tr));
            a = asuint(float4(i0, t2.x));
            b = asuint(float4(i1, t2.y));
            c = asuint(float4(i2, t2.z));
        } else {
            framed = false;
        }
    }
    // An instance whose transform is not finite (or all zero) would give
    // the whole native structure bounds that no ray enters: none.
    float4 fa = asfloat(a), fb = asfloat(b), fc = asfloat(c);
    bool finite = all(abs(fa) < 1e30) && all(abs(fb) < 1e30) && all(abs(fc) < 1e30);
    bool zero = all(fa.xyz == 0.0) && all(fb.xyz == 0.0) && all(fc.xyz == 0.0);
    // A transform that flattens the structure to a plane, a line or a point
    // (an instance the title hides by a scale of 0 on an axis) has no
    // inverse: the card's object ray is all zero and every ray that reaches
    // it hits at a distance of 0. On the console it is a box of no volume.
    float det = dot(fa.xyz, cross(fb.xyz, fc.xyz));
    bool singular = abs(det) < 1e-12;
    bool bad = !finite || zero || singular;
    if (bad) made = uint2(0u, 0u);
    if ((mode & 16u) != 0u && !streamed) made = uint2(0u, 0u);
    rewritten.Store4(at, a);
    rewritten.Store4(at + 16u, b);
    rewritten.Store4(at + 32u, c);
    // Of the flags byte only the four D3D12 instance flags: the title's can
    // hold 0xC0 (as larp found).
    rewritten.Store4(at + 48u, uint4(d.x, d.y & 0x0FFFFFFFu, made.x, made.y));
    // The instance table: the instance's structure's range of the pool.
    if (table_at != 0u) rewritten.Store(table_at + 4u * id.x, (made.x | made.y) == 0u ? 0xffffffffu : pool_at);
    if ((mode & 15u) == 3u) {
        uint o;
        if (hidden) stats.InterlockedAdd(at0 + 20u, 1u, o);
        stats.InterlockedAdd(at0, 1u, o);
        if ((d.z | d.w) == 0u) stats.InterlockedAdd(at0 + 4u, 1u, o);
        else if ((made.x | made.y) == 0u) stats.InterlockedAdd(at0 + 8u, 1u, o);
        else stats.InterlockedAdd(at0 + 12u, 1u, o);

        if (bad) stats.InterlockedAdd(at0 + 20u, 1u, o);
        if (streamed) stats.InterlockedAdd(at0 + 24u, 1u, o);
        if (walked && fat == 0xffffffffu) stats.InterlockedAdd(at0 + 16u, 1u, o);
        if (framed) stats.InterlockedAdd(at0 + 28u, 1u, o);
        if (id.x == count / 2u) {
            stats.Store4(at0 + 32u, a);
            stats.Store3(at0 + 48u, b.xyz);
        }
    }
}
"#;

/// The console's top level structure walked on the card, a level a
/// dispatch (as [`EXTRACT`] walks a bottom level one): each instance node's
/// world-to-object frame (translation, then the 3x3 rows; node bytes
/// 64-111) goes to its instance index's 64 bytes of `frames`, valid at +48,
/// with the node's structure root at +52. Mode 2 clears `count` rows.
const TOPWALK: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Part : register(b0) { uint mode; uint level; uint window; uint qcap; uint rows; uint mark; };
ByteAddressBuffer nodes : register(t0);
RWByteAddressBuffer ctl : register(u0);
RWByteAddressBuffer frames : register(u1);
uint queue(uint j, uint i) { return 256u + (j * qcap + i) * 4u; }
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint t = id.x;
    if (mode == 2u) {
        if (t < mark) frames.Store(t * 80u + 48u, 0u);
        if (t == 0u) frames.Store(mark * 80u, 0u);
        return;
    }
    if (mode == 0u) {
        if (t != 0u) return;
        for (uint i = 0u; i < 16u; i++) ctl.Store(i * 4u, 0u);
        uint root = 0xffffffffu;
        if (window >= 64u) root = nodes.Load(48u);
        if (root == 0xffffffffu || root == 0u || (root >> 3) >= (window >> 6)) return;
        ctl.Store(queue(0u, 0u), root);
        ctl.Store(0u, 1u);
        // The walk ran: instances it does not reach are hidden.
        frames.Store(mark * 80u, 1u);
        return;
    }
    uint inq = level % 3u;
    uint outq = (level + 1u) % 3u;
    if (t == 0u) ctl.Store(((level + 2u) % 3u) * 4u, 0u);
    uint n = min(ctl.Load(inq * 4u), qcap);
    if (t >= n) return;
    uint ptr = ctl.Load(queue(inq, t));
    uint kind = ptr & 7u;
    uint idx = ptr >> 3;
    if (idx + 1u >= (window >> 6)) return;
    uint off = idx << 6;
    if (kind == 4u || kind == 5u) {
        uint4 c = nodes.Load4(off);
        [unroll] for (uint j = 0u; j < 4u; j++) {
            // A box with a minimum above its maximum is never entered: the
            // title hides instances so.
            float3 lo, hi;
            if (kind == 5u) {
                lo = asfloat(nodes.Load3(off + 16u + 24u * j));
                hi = asfloat(nodes.Load3(off + 28u + 24u * j));
            } else {
                uint h0 = 6u * j;
                float b[6];
                [unroll] for (uint k = 0u; k < 6u; k++) {
                    uint w = nodes.Load(off + 16u + ((h0 + k) / 2u) * 4u);
                    b[k] = f16tof32(((h0 + k) & 1u) != 0u ? w >> 16 : w & 0xffffu);
                }
                lo = float3(b[0], b[1], b[2]);
                hi = float3(b[3], b[4], b[5]);
            }
            bool hidden = any(lo > hi);
            if (c[j] != 0xffffffffu && !hidden) {
                uint o;
                ctl.InterlockedAdd(outq * 4u, 1u, o);
                if (o < qcap) ctl.Store(queue(outq, o), c[j]);
            }
        }
    } else if (kind == 6u) {
        // Its row is the instance description's index (node +0x70).
        uint4 ids = nodes.Load4(off + 48u);
        uint index = nodes.Load(off + 112u) & 0xffffffu;
        if (index < mark) {
            uint row = index * 80u;
            frames.Store4(row, nodes.Load4(off + 64u));
            frames.Store4(row + 16u, nodes.Load4(off + 80u));
            frames.Store4(row + 32u, nodes.Load4(off + 96u));
            frames.Store(row + 52u, ids.z & 0x1fffffffu);
            frames.Store3(row + 56u, uint3(ids.w, ids.x, ids.y & 0xffffffu));
            frames.Store(row + 48u, 1u);
        }
    }
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn topwalk(api: &Api) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = crate::host::compile(
            TOPWALK,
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
            crate::host::name(&pso, || {
                "victory: frames of a console top level structure".into()
            });
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

fn pass(api: &Api) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = crate::host::compile(
            REWRITE,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )
        .inspect_err(|e| tracing::warn!(error = ?e, "native acceleration structures: the instance pass does not compile"))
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

/// `VICTORY_RT_NATIVE_FRAMES` (`1` turns it on): streamed-in structures'
/// instances take the console's instance frames ([`TOPWALK`]).
fn frames_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_FRAMES").as_deref() == Ok("1"))
}

/// `VICTORY_RT_NATIVE_HIDE` (`1` turns it on): instances the console's walk
/// does not reach (an inverted box above them) are left out.
fn hide_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_HIDE").as_deref() == Ok("1"))
}

/// Records [`TOPWALK`] over the console's structure at `t.dest` into
/// `frames` (64 bytes an instance); rows it finds nothing for stay invalid.
fn walk_top(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    t: &Top,
    frames: u64,
    room: u32,
) {
    let Some(pass) = topwalk(api) else { return };
    let mut window = (u64::from(t.count) * 512 + (64 << 10)).min(64 << 20);
    let nodes = loop {
        if let Some(at) = host_address(t.dest, window) {
            break at;
        }
        if window <= 64 << 10 {
            return;
        }
        window /= 2;
    };
    let qcap = (2 * t.count + 1024).next_multiple_of(64);
    let Some(work) = state.work(api, 256 + 12 * u64::from(qcap)) else {
        return;
    };
    // SAFETY: an open list; root parameters as the pass's signature has
    // them, the structure is title memory on the card, the rest is ours.
    unsafe {
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRootShaderResourceView(1, nodes);
        list.SetComputeRootUnorderedAccessView(2, work);
        list.SetComputeRootUnorderedAccessView(3, frames);
        let step = |constants: [u32; 6], threads: u32| {
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(threads.div_ceil(64).max(1), 1, 1);
            uav_barrier(list);
        };
        step([2, 0, window as u32, qcap, t.count, 2 * room], 2 * room);
        step([0, 0, window as u32, qcap, t.count, 2 * room], 1);
        for level in 0..24u32 {
            let width = (1u32 << (2 * level).min(30)).min(qcap);
            step([1, level, window as u32, qcap, t.count, 2 * room], width);
        }
    }
}

/// The table of native structures, as the pass reads it, in memory of the
/// list's: its address and mask. Entries are the console address and the
/// native one, 16 bytes each.
/// A structure with no range of the positions' pool, in the instance table.
const NO_POOL: u32 = 0xffff_ffff;

/// Where a top level structure's instance table lies in its buffer of
/// rewritten instances (for `room` instances): after them and the frames.
fn table_offset(room: u32) -> u64 {
    u64::from(room) * rtdesc::INSTANCE_BYTES as u64 + 2 * u64::from(room) * 80 + 64
}

fn lookup(state: &State, rec: &Recording<'_>) -> Option<(u64, u32)> {
    let timed = crate::clock::Instant::now();
    let entries = state.table.values().filter(|e| !e.top).count() + state.parked.len();
    let slots = (2 * entries).max(64).next_power_of_two();
    let marking = state.marks.is_some();
    let mut marked = vec![u32::MAX; if marking { slots } else { 0 }];
    // Made in memory the CPU reads fast: upload memory is write-combined, and
    // probing it for a free slot took tens of milliseconds a table.
    let mut table = vec![[0u64; 2]; slots];
    // After the entries, a dword each: the structure's range in the
    // positions' pool, or [`NO_POOL`].
    let mut pooled = vec![NO_POOL; slots];
    let mask = slots - 1;
    let now = Instant::now();
    for (&console, e) in state
        .table
        .iter()
        .filter(|(_, e)| !e.top && e.visible_at.is_none_or(|at| at <= now))
    {
        let mut at = slot_hash(console) as usize & mask;
        while table[at] != [0, 0] {
            at = (at + 1) & mask;
        }
        table[at] = [
            console,
            e.block.gpu | u64::from(e.table != 0 && frames_on()),
        ];
        pooled[at] = e.pool.map_or(NO_POOL, |p| p.0 as u32);
        if marking {
            marked[at] = state.mark_ids.get(&console).copied().unwrap_or(u32::MAX);
        }
    }
    // Parked structures: in the table with no native structure (their
    // instances stay inactive), for their marks.
    if marking {
        for &console in state.parked.keys() {
            let mut at = slot_hash(console) as usize & mask;
            while table[at] != [0, 0] {
                at = (at + 1) & mask;
            }
            table[at] = [console, 0];
            marked[at] = state.mark_ids.get(&console).copied().unwrap_or(u32::MAX);
        }
    }
    let (gpu, data) = rec.upload(if marking { 24 } else { 20 } * slots as u64)?;
    // SAFETY: `slots` entries of 16 bytes and as many dwords (twice with
    // marks) in memory the list holds; written once and not read.
    unsafe {
        std::ptr::copy_nonoverlapping(table.as_ptr().cast::<u8>(), data, 16 * slots);
        std::ptr::copy_nonoverlapping(pooled.as_ptr().cast::<u8>(), data.add(16 * slots), 4 * slots);
        if marking {
            std::ptr::copy_nonoverlapping(marked.as_ptr().cast::<u8>(), data.add(20 * slots), 4 * slots);
        }
    }
    count(LOOKING, timed.elapsed().as_micros() as u64);
    Some((gpu, mask as u32))
}

/// Where a console address starts its probe in the table: the 256-byte
/// units of the address, mixed (the pass does the same).
fn slot_hash(console: u64) -> u32 {
    let x = (console as u32 >> 8) | ((console >> 32) as u32) << 24;
    let mut h = x.wrapping_mul(0x9e37_79b1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^ h >> 13
}

/// Records the native build of the top level structure `t`: the title's
/// instance descriptions rewritten by a pass of ours, then built.
fn top(
    state: &mut State,
    api: &Api,
    rec: &Recording<'_>,
    list: &ID3D12GraphicsCommandList4,
    t: &Top,
    batch: &mut Batch,
) -> Result<(), Fail> {
    // With the host's structures alone, the console memory gets a header
    // with no child first, whatever becomes of the build.
    if native_only() {
        write_header(api, list, t.dest);
    }
    // `VICTORY_RT_NATIVE_TOP_MAX`: only that many instances of each build
    // (to find whether a large one is what goes wrong).
    let most = std::env::var("VICTORY_RT_NATIVE_TOP_MAX")
        .ok()
        .and_then(|v| v.trim().parse::<u32>().ok());
    let capped;
    let t = match most {
        Some(most) if t.count > most => {
            capped = Top {
                dest: t.dest,
                flags: t.flags,
                count: most,
                descs: t.descs,
                layout: t.layout,
                structures: t.structures.clone(),
                posts: Vec::new(),
            };
            &capped
        }
        _ => t,
    };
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
    // Bottom level structures it names that we have no native one of are
    // walked from the console's now: the title names them in this build,
    // so they are where the record says.
    let again_on =
        !native_only() && std::env::var("VICTORY_RT_NATIVE_WALK_AGAIN").as_deref() != Ok("0");
    let again: Vec<Rehydrated> = t
        .structures
        .iter()
        .filter(|_| again_on)
        .filter(|&&s| s != 0 && !state.table.contains_key(&s))
        .filter_map(|s| state.records.get(s).cloned())
        .take(WALKS_PER_TOP)
        .collect();
    for r in &again {
        if rehydrate(state, api, rec, list, r, batch).is_ok() {
            count(WALKED_AGAIN, 1);
        }
    }
    // Other levels of detail of streamed-in structures the console's
    // instances name, every two seconds a structure.
    if frames_on() {
        static LAST: Mutex<Option<HashMap<u64, Instant>>> = Mutex::new(None);
        let due = {
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            let last = last.get_or_insert_with(HashMap::new);
            let due = last
                .get(&t.dest)
                .is_none_or(|t| t.elapsed() >= Duration::from_secs(2));
            if due {
                last.insert(t.dest, Instant::now());
            }
            due
        };
        if due {
            let roots: Vec<(Rehydrated, u32)> = other_roots(t.dest)
                .into_iter()
                .filter(|&(base, root)| {
                    !state.table.contains_key(&root_key(base, root))
                        && state.table.get(&base).is_some_and(|e| e.table != 0)
                })
                .filter_map(|(base, root)| state.records.get(&base).cloned().map(|r| (r, root)))
                .take(LODS_PER_TOP)
                .collect();
            for (r, root) in &roots {
                if rehydrate_from(
                    state,
                    api,
                    rec,
                    list,
                    r,
                    batch,
                    *root,
                    root_key(r.dest, *root),
                )
                .is_ok()
                {
                    count(LODS_WALKED, 1);
                }
            }
        }
    }
    let flags = host_flags(t.flags, false, false, false);
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        Flags: flags,
        NumDescs: t.count,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: 0 },
    };
    let key = (u64::from(t.count) | 1 << 62, flags.0 as u32);
    let (_, scratch, _) = sizes(state, api, key, &inputs)?;
    // The block holds more instances than this build has, so that it stays
    // where it is (the trace programs' directory names it, `nativetlas`).
    let room = t.count.max(1024).next_power_of_two().min(INSTANCES as u32);
    let (result, _, _) = sizes(
        state,
        api,
        (u64::from(room) | 1 << 62, flags.0 as u32),
        &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            NumDescs: room,
            ..inputs
        },
    )?;
    let scratch_at = state.scratch(api, scratch).ok_or(Fail::Scratch)?;
    if state.instances.get(&t.dest).is_none_or(|i| i.2 < room) {
        // Those of structures not built for a while go first (retired with
        // the delay every buffer of ours gets).
        let stale: Vec<u64> = state
            .instances
            .iter()
            .filter(|(_, i)| i.3.elapsed() >= Duration::from_secs(10))
            .map(|(&d, _)| d)
            .collect();
        for d in stale {
            if let Some(i) = state.instances.remove(&d) {
                state.work_retired.push((Instant::now(), i.0));
            }
        }
        let (buffer, gpu) = buffer(
            api,
            table_offset(room) + 4 * u64::from(room),
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )
        .ok_or(Fail::Memory)?;
        crate::host::name(&buffer, || "native top level instances and frames".into());
        if let Some(old) = state
            .instances
            .insert(t.dest, (buffer, gpu, room, Instant::now()))
        {
            state.work_retired.push((Instant::now(), old.0));
        }
    }
    let rewritten = {
        let i = state.instances.get_mut(&t.dest).ok_or(Fail::Memory)?;
        i.3 = Instant::now();
        i.1
    };
    // Where the instance pass writes the instance table ([`native_only`]).
    let table_at = if native_only() { table_offset(room) } else { 0 };
    let (block, fresh) = place(state, api, t.dest, result)?;
    let epoch = state.next_epoch();
    let (table, mask) = match batch.lookup {
        Some((table, mask, version)) if version == state.version => (table, mask),
        _ => {
            if marks_on() {
                state.mark_all(api);
            }
            let (table, mask) = lookup(state, rec).ok_or(Fail::Memory)?;
            batch.lookup = Some((table, mask, state.version));
            (table, mask)
        }
    };
    // What the title or an earlier build wrote is read, and the pass's
    // stores (and the earlier top level build's reads of them) are done.
    uav_barrier(list);
    // The frames of the console's instance nodes, for streamed-in
    // structures ([`TOPWALK`]): the console's build of this structure ran
    // before, in the list.
    let frames = rewritten + u64::from(room) * rtdesc::INSTANCE_BYTES as u64;
    if frames_on() {
        walk_top(state, api, list, t, frames, room);
    }
    // Every so often, the card's counts of what the instances name.
    static TOLD: AtomicU64 = AtomicU64::new(0);
    let told = TOLD
        .fetch_add(1, Relaxed)
        .is_multiple_of(17)
        .then(|| state.slot(api))
        .flatten();
    if std::env::var("VICTORY_RT_NATIVE_CHECK").as_deref() == Ok("1") {
        static LAST: Mutex<Option<HashMap<u64, Instant>>> = Mutex::new(None);
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let last = last.get_or_insert_with(HashMap::new);
        if last
            .get(&t.dest)
            .is_none_or(|t| t.elapsed() >= Duration::from_secs(5))
        {
            last.insert(t.dest, Instant::now());
            let streamed: HashSet<u64> = state
                .table
                .iter()
                .filter(|(_, e)| e.table != 0)
                .map(|(&a, _)| a)
                .collect();
            check_top(t.dest, t.descs, &streamed);
        }
    }
    if let (Some(slot), Some(results)) = (told, state.results.as_mut()) {
        results.pending.push(Pending {
            slot,
            dest: t.dest,
            since: Instant::now(),
            top: true,
        });
        batch.slots.push(slot);
    }
    let results_gpu = state.results.as_ref().map_or(0, |r| r.gpu);
    // Hidden instances only where the walk ran (its mark row past the rows).
    // The table of the console's instance frames has `2 * room` rows; the
    // walk's mark follows it.
    let hidden_mark = 2 * room;
    let hide = if frames_on() { 32 } else { 0 };
    let hide_too = u32::from(hide_on());
    // [`marks_on`]: the pass marks the structures the instances name.
    let marks_gpu = state.marks.as_ref().map(|m| m.gpu);
    let mark_tag = (crate::frame::current() as u32).max(1);
    let timed = crate::clock::Instant::now();
    // SAFETY: an open list; root parameters as the pass's signature has
    // them, addresses of the title's memory on the card and of our buffers.
    unsafe {
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRootShaderResourceView(1, instances);
        list.SetComputeRootShaderResourceView(2, table);
        list.SetComputeRootUnorderedAccessView(3, rewritten);
        list.SetComputeRootUnorderedAccessView(4, results_gpu.max(rewritten));
        list.SetComputeRootShaderResourceView(5, frames);
        list.SetComputeRootUnorderedAccessView(6, marks_gpu.unwrap_or(rewritten));
        let only_streamed =
            if std::env::var("VICTORY_RT_NATIVE_ONLY_STREAMED").as_deref() == Ok("1") {
                16
            } else {
                0
            };
        let run = |mode: u32, threads: u32| {
            let mode = if mode == 0 || mode == 3 {
                mode | only_streamed | hide
            } else {
                mode
            };
            let constants = [
                t.count,
                mask,
                mode,
                told.unwrap_or(0),
                hidden_mark,
                hide_too,
                table_at as u32,
                mark_tag,
                u32::from(marks_gpu.is_some()),
            ];
            list.SetComputeRoot32BitConstants(0, 9, constants.as_ptr().cast(), 0);
            list.Dispatch(threads.div_ceil(64).max(1), 1, 1);
        };
        if told.is_some() {
            run(1, 1);
            uav_barrier(list);
            run(3, t.count);
            uav_barrier(list);
            run(2, 1);
        } else {
            run(0, t.count);
        }
    }
    uav_barrier(list);
    let (dest_gpu, scratch_at) = if std::env::var("VICTORY_RT_NATIVE_TOP_OWN").as_deref() == Ok("1")
    {
        if state
            .tops_own
            .get(&t.dest)
            .is_none_or(|o| o.2 < result || o.5 < scratch)
        {
            let r = buffer(
                api,
                result,
                D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
            )
            .ok_or(Fail::Memory)?;
            let sc = buffer(api, scratch.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
                .ok_or(Fail::Memory)?;
            if let Some(old) = state
                .tops_own
                .insert(t.dest, (r.0, r.1, result, sc.0, sc.1, scratch))
            {
                state.work_retired.push((Instant::now(), old.0));
                state.work_retired.push((Instant::now(), old.3));
            }
        }
        let o = state.tops_own.get(&t.dest).expect("made");
        (o.1, o.4)
    } else {
        (block.gpu, scratch_at)
    };
    let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: dest_gpu,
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
    let itable = (native_only() && state.pool.is_some())
        .then(|| state.instances.get(&t.dest).map(|i| (i.0.clone(), table_at, t.count)))
        .flatten();
    log_instances(t);
    // The sampled descriptions' flag bits beyond D3D12's four, and masks of 0.
    if !t.structures.is_empty()
        && let Some(d) = title_words(t.descs, 16 * t.count as usize)
    {
        let hi = d.chunks_exact(16).filter(|i| i[13] >> 24 & 0xF0 != 0).count();
        let none = d.chunks_exact(16).filter(|i| i[12] >> 24 == 0).count();
        count(TOP_XFLAGS, hi as u64);
        count(TOP_MASK0, none as u64);
    }
    crate::nativetlas::built(t.dest, dest_gpu, itable, if table_at != 0 { rewritten + table_at } else { 0 });
    count(ISSUING, timed.elapsed().as_micros() as u64);
    batch.armed = true;
    batch.touched.clear();
    batch.touched.insert(block.gpu);
    state.table.insert(
        t.dest,
        Entry {
            pool: None,
            block,
            signature: key.0,
            geometries: n,
            top: true,
            flags: key.1,
            result,
            scratch,
            update_scratch: 0,
            table: 0,
            table_block: None,
            built: Instant::now(),
            epoch,
            compactable: false,
            visible_at: None,
            descs: None,
        },
    );
    state.version += 1;
    let now = Instant::now();
    let (mut native, mut blank) = (0u64, 0u64);
    for &s in &t.structures {
        match state.table.get_mut(&s) {
            Some(e) if !e.top => {
                e.built = now;
                native += 1;
            }
            _ if s == 0 => blank += 1,
            _ => {
                if state.parked.contains_key(&s) {
                    count(MISSING_PARKED, 1);
                    if !state.rebuilds.contains(&s) {
                        state.rebuilds.push_back(s);
                    }
                }
                count(
                    match state.seen.get(&s) {
                        None => TOP_NEVER,
                        Some(Seen::Gone) => TOP_GONE,
                        Some(Seen::Failed) => TOP_FAILED,
                        Some(Seen::Copied) => TOP_COPIED,
                    },
                    1,
                );
                if state.missing.len() < 8 && !state.missing.contains(&s) {
                    state.missing.push(s);
                }
            }
        }
    }
    if !t.structures.is_empty() {
        state
            .cover
            .insert(t.dest, (native, t.structures.len() as u64 - blank));
    }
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

/// How long after a put-off build is recorded top level builds name it.
const VISIBLE_AFTER: Duration = Duration::from_millis(1500);

/// `VICTORY_RT_NATIVE_VISIBLE_ALL=1`: every bottom level structure built
/// into a block it was not in waits [`VISIBLE_AFTER`] before top level
/// builds name it.
fn visible_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RT_NATIVE_VISIBLE_ALL").is_some_and(|v| v == "1"))
}

/// `VICTORY_RT_NATIVE_STREAMED_DELAY_MS`: how long after the call a
/// streamed-in structure is built from its geometry at the earliest.
fn streamed_delay() -> Option<Duration> {
    static D: OnceLock<Option<Duration>> = OnceLock::new();
    *D.get_or_init(|| {
        // With the host's structures alone 2 s unless told (built at the
        // call, the geometry is often not written yet: rtvis-c1 was black,
        // rtvis-e1 with the delay close to the console's).
        std::env::var("VICTORY_RT_NATIVE_STREAMED_DELAY_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .or(native_only().then_some(2000))
            .filter(|&ms| ms > 0)
            .map(Duration::from_millis)
    })
}

/// `VICTORY_RT_NATIVE_STREAMED_FRAME_K=<k>`: at most that many thousand
/// streamed-in triangles are built from their geometry in one of the
/// title's frames, over all its lists (one larger goes alone); the rest
/// waits for the next frames. Off unless set: each list then holds the
/// call's budget (`VICTORY_RT_NATIVE_REHYDRATED_TRIANGLES_K`) alone, and
/// what streams in at once is built at once.
fn streamed_frame() -> Option<u64> {
    static K: OnceLock<Option<u64>> = OnceLock::new();
    *K.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_STREAMED_FRAME_K")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&k| k > 0)
            .map(|k| k * 1000)
    })
}

/// Whether `n` more streamed-in triangles fit this frame's
/// [`streamed_frame`] budget (always without one).
fn frame_room(state: &mut State, n: u64) -> bool {
    let Some(most) = streamed_frame() else {
        return true;
    };
    let now = crate::frame::current();
    if state.streamed_in_frame.0 != now {
        state.streamed_in_frame = (now, 0);
    }
    let spent = state.streamed_in_frame.1;
    spent == 0 || spent + n <= most
}

/// A structure the title streamed in (rehydrated), at its console address:
/// the console builder unpacks it in place, and ours is built from what is
/// there then.
#[derive(Clone)]
pub struct Rehydrated {
    pub dest: u64,
    pub flags: u32,
    /// The size the title gave (0: none).
    pub size: u64,
    /// The geometry descriptions the title passed; their counts say how many
    /// triangles the structure has.
    pub geometries: Vec<Geometry>,
    /// The CPU could read every vertex and index range of the geometries.
    pub backed: bool,
    /// Put off once already ([`streamed_delay`]).
    pub delayed: bool,
}

/// Extraction of a console structure's triangles, one dispatch a step. The
/// structure is read where it lies in title memory (`t0`), its triangles go
/// to `u0` as plain vertices (9 dwords each), the pointer of each leaf to
/// `u1` (the table from a native primitive index to the console's leaf), `u2`
/// holds the walk's counters and three queues of node pointers, `u3` a line
/// of results per structure that the CPU reads back.
///
/// The walk goes one level of the tree a dispatch: a thread takes a node
/// pointer out of the level's queue; a box node (kind 4, 5) puts its children
/// in the next queue, a triangle (kind 0-3) is written out with its vertices
/// put in the input triangle's order (the id byte says which of the node's
/// vertices were the input's second and third, `crate::bvh` has the format),
/// anything else is counted. Node pointers are 29 bits of 64-byte units from
/// the structure's base, and none is followed past `window`.
const EXTRACT: &str = r#"
#define RS "RootConstants(num32BitConstants=9, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3), SRV(t1)"
cbuffer Part : register(b0) {
    uint mode; uint level; uint window; uint cap; uint qcap; uint slot; uint geoms; uint placed;
    uint from;
};
ByteAddressBuffer nodes : register(t0);
ByteAddressBuffer ranges : register(t1);
RWByteAddressBuffer verts : register(u0);
RWByteAddressBuffer leaves : register(u1);
RWByteAddressBuffer ctl : register(u2);
RWByteAddressBuffer stats : register(u3);
static const uint TV[12] = { 0, 1, 2, 1, 3, 2, 2, 3, 4, 2, 4, 0 };
uint queue(uint j, uint i) { return 256u + (j * qcap + i) * 4u; }
void bump(uint at) { uint o; ctl.InterlockedAdd(at, 1u, o); }
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint t = id.x;
    if (mode == 0u) {
        if (t != 0u) return;
        for (uint i = 0u; i < 16u; i++) ctl.Store(i * 4u, 0u);
        uint root = 0xffffffffu;
        if (window >= 64u) root = from != 0u ? from : nodes.Load(48u);
        if (root == 0xffffffffu || root == 0u || (root >> 3) >= (window >> 6)) {
            ctl.Store(20u, 1u);
            return;
        }
        ctl.Store(queue(0u, 0u), root);
        ctl.Store(0u, 1u);
    } else if (mode == 1u) {
        uint inq = level % 3u;
        uint outq = (level + 1u) % 3u;
        if (t == 0u) ctl.Store(((level + 2u) % 3u) * 4u, 0u);
        uint n = min(ctl.Load(inq * 4u), qcap);
        if (t >= n) return;
        uint ptr = ctl.Load(queue(inq, t));
        uint kind = ptr & 7u;
        uint idx = ptr >> 3;
        if (idx >= (window >> 6)) { bump(20u); return; }
        uint off = idx << 6;
        if (kind == 4u || kind == 5u) {
            bump(48u);
            uint4 c = nodes.Load4(off);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                uint cp = c[j];
                if (cp != 0xffffffffu) {
                    uint o;
                    ctl.InterlockedAdd(outq * 4u, 1u, o);
                    if (o < qcap) ctl.Store(queue(outq, o), cp); else bump(16u);
                }
            }
        } else if (kind < 4u) {
            uint4 a = nodes.Load4(off);
            uint4 b = nodes.Load4(off + 16u);
            uint4 c = nodes.Load4(off + 32u);
            uint4 d = nodes.Load4(off + 48u);
            uint w[15] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x, c.y, c.z, c.w, d.x, d.y, d.z };
            // Pointer kind 0 names the node's first triangle and the ones
            // after it that its id dword has (the title's nodes hold two);
            // another kind names that triangle alone.
            uint last = (kind == 0u) ? 3u : kind;
            for (uint k = kind; k <= last; k++) {
                uint idb = (d.w >> (8u * k)) & 255u;
                uint ia = idb & 3u;
                uint ib = (idb >> 2u) & 3u;
                bool ok = ia < 3u && ib < 3u && ia != ib;
                if (!ok && k != kind) continue;
                uint f = 3u - ia - ib;
                if (!ok) { ia = 1u; ib = 2u; f = 0u; bump(24u); }
                uint v0 = TV[k * 3u + f] * 3u;
                uint v1 = TV[k * 3u + ia] * 3u;
                uint v2 = TV[k * 3u + ib] * 3u;
                // A vertex that is not a finite number would give the whole
                // structure (and every top level one naming it) bounds no
                // ray enters: the triangle is left out.
                float3 p0 = asfloat(uint3(w[v0], w[v0 + 1u], w[v0 + 2u]));
                float3 p1 = asfloat(uint3(w[v1], w[v1 + 1u], w[v1 + 2u]));
                float3 p2 = asfloat(uint3(w[v2], w[v2 + 1u], w[v2 + 2u]));
                if (!(all(abs(p0) < 1e30) && all(abs(p1) < 1e30) && all(abs(p2) < 1e30))) {
                    bump(24u);
                    continue;
                }
                uint leaf = (ptr & 0xfffffff8u) | k;
                // At the title's geometry and primitive index (the node's
                // spare vertex holds them) where those fit, else after.
                uint o = 0xffffffffu;
                if (k < 2u && d.x >> 8 < geoms) {
                    uint2 r = ranges.Load2((d.x >> 8) * 8u);
                    uint prim = k == 0u ? d.y : d.z;
                    if (prim < r.y) {
                        uint was;
                        leaves.InterlockedCompareExchange((r.x + prim) * 4u, 0xffffffffu, leaf, was);
                        if (was == 0xffffffffu) o = r.x + prim;
                    }
                }
                if (o == 0xffffffffu) {
                    ctl.InterlockedAdd(52u, 1u, o);
                    o += placed;
                    if (o >= cap) { bump(16u); continue; }
                    leaves.Store(o * 4u, leaf);
                }
                bump(12u);
                uint before;
                ctl.InterlockedMax(60u, o + 1u, before);
                bump(32u + k * 4u);
                uint at = o * 36u;
                verts.Store3(at, uint3(w[v0], w[v0 + 1u], w[v0 + 2u]));
                verts.Store3(at + 12u, uint3(w[v1], w[v1 + 1u], w[v1 + 2u]));
                verts.Store3(at + 24u, uint3(w[v2], w[v2 + 1u], w[v2 + 2u]));
            }
        } else {
            bump(28u);
        }
    } else if (mode == 2u) {
        if (t >= cap) return;
        if (leaves.Load(t * 4u) != 0xffffffffu) return;
        // A zero-area triangle on a vertex the structure has: no NaNs and
        // no new extent for the card's builder to sort out.
        uint3 v = uint3(0u, 0u, 0u);
        uint seen = ctl.Load(60u);
        if (seen > 0u) v = verts.Load3((seen - 1u) * 36u);
        verts.Store3(t * 36u, v);
        verts.Store3(t * 36u + 12u, v);
        verts.Store3(t * 36u + 24u, v);
    } else if (mode == 4u) {
        if (t < cap) leaves.Store(t * 4u, 0xffffffffu);
    } else {
        if (t != 0u) return;
        uint at = slot * 64u;
        stats.Store4(at, uint4(ctl.Load(12u), ctl.Load(16u), ctl.Load(20u), ctl.Load(24u)));
        stats.Store4(at + 16u, uint4(ctl.Load(28u), ctl.Load((level % 3u) * 4u), cap, ctl.Load(32u)));
        stats.Store4(at + 32u, uint4(ctl.Load(36u), ctl.Load(40u), ctl.Load(44u), ctl.Load(48u)));
        stats.Store4(at + 48u, uint4(ctl.Load(52u), 0u, 0u, 0x600df00du));
    }
}
"#;

/// Results the card keeps for the CPU: slots of 64 bytes.
const SLOTS: u32 = 4096;
const MAGIC: u32 = 0x600d_f00d;
/// The most extraction memory (`VICTORY_RT_NATIVE_REHYDRATED_MB`, default 128).
const WORK_MB: u64 = 128;

struct Extract {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn extract(api: &Api) -> Option<&'static Extract> {
    static PASS: OnceLock<Option<Extract>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = crate::host::compile(
            EXTRACT,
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
            crate::host::name(&pso, || "victory: triangles of a console structure".into());
            Some(Extract { root, pso })
        }
    })
    .as_ref()
}

/// Memory the extraction works in, one buffer reused for every structure
/// (the card runs the list's steps in order, with barriers between).
struct Work {
    buffer: ID3D12Resource,
    gpu: u64,
    size: u64,
}

/// The card's results and the CPU's view of them.
struct Results {
    buffer: ID3D12Resource,
    gpu: u64,
    back: ID3D12Resource,
    data: usize,
    next: u32,
    pending: Vec<Pending>,
}

/// A line of results asked for and not read yet.
struct Pending {
    slot: u32,
    dest: u64,
    since: Instant,
    /// A top level build's instance counts, not an extraction's results.
    top: bool,
}

/// The queue size, the vertices' offset and the size of the work memory for
/// `cap` triangles: 256 bytes of counters, three queues, the vertices.
fn work_layout(cap: u32) -> (u32, u64, u64) {
    let qcap = (cap + 1024).next_multiple_of(64);
    let vertices = 256 + 3 * 4 * u64::from(qcap);
    (
        qcap,
        vertices,
        vertices + (36 * u64::from(cap)).next_multiple_of(256),
    )
}

/// Steps of the walk for `cap` triangles: a tree of four-wide boxes is
/// about log4 deep and the builder's is not far from that.
fn levels(cap: u32) -> u32 {
    let d = (32 - cap.max(1).leading_zeros()).div_ceil(2);
    (4 + 2 * d).min(48)
}

fn transition(
    list: &ID3D12GraphicsCommandList4,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let barrier = D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrow of the interface, not owned by the barrier.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    };
    // SAFETY: an open list and a live resource.
    unsafe { list.ResourceBarrier(&[barrier]) };
}

impl State {
    /// The extraction memory, at least `total` bytes.
    fn work(&mut self, api: &Api, total: u64) -> Option<u64> {
        self.work_used = Instant::now();
        if let Some(w) = &self.work
            && w.size >= total
        {
            return Some(w.gpu);
        }
        let limit = mb("VICTORY_RT_NATIVE_REHYDRATED_MB", WORK_MB);
        if total > limit {
            return None;
        }
        let size = total.next_power_of_two().max(8 << 20).min(limit.max(total));
        let (buffer, gpu) = buffer(api, size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
        crate::host::name(&buffer, || "native structure extraction".into());
        if let Some(old) = self.work.take() {
            self.work_retired.push((Instant::now(), old.buffer));
        }
        self.work_high = self.work_high.max(size);
        self.work = Some(Work { buffer, gpu, size });
        Some(gpu)
    }

    /// A slot for a structure's results, with the readback made on first use.
    fn slot(&mut self, api: &Api) -> Option<u32> {
        if self.results.is_none() {
            let (buffer, gpu) = buffer(
                api,
                u64::from(SLOTS) * 64,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )?;
            crate::host::name(&buffer, || "native structure extraction results".into());
            let back = crate::host::host()?.read_back_buffer(u64::from(SLOTS) * 64)?;
            let mut data = std::ptr::null_mut();
            // SAFETY: mapping a read-back buffer of ours; zeroed before use.
            unsafe {
                back.Map(0, None, Some(&mut data)).ok()?;
                std::ptr::write_bytes(data.cast::<u8>(), 0, SLOTS as usize * 64);
            }
            self.results = Some(Results {
                buffer,
                gpu,
                back,
                data: data as usize,
                next: 0,
                pending: Vec::new(),
            });
        }
        let results = self.results.as_mut()?;
        let slot = results.next;
        results.next = (slot + 1) % SLOTS;
        results.pending.retain(|p| p.slot != slot);
        // SAFETY: inside the mapping; the card writes whole words.
        unsafe {
            (results.data as *mut u32)
                .add(16 * slot as usize + 15)
                .write_volatile(0);
        }
        Some(slot)
    }
}

/// Reads what the card has written of the results asked for: counts them,
/// and drops the native structure of one with no triangle in it (the
/// console's structure was not where we looked).
fn poll(state: &mut State) {
    let Some(results) = state.results.as_mut() else {
        return;
    };
    let data = results.data;
    let mut empty = Vec::new();
    results.pending.retain(|p| {
        let at = (data + 64 * p.slot as usize) as *mut u32;
        // SAFETY: inside the mapping.
        let word = |i: usize| unsafe { at.add(i).read_volatile() };
        if p.top {
            if word(15) != 0x7e57 {
                static LATE: AtomicU64 = AtomicU64::new(0);
                if p.since.elapsed() > Duration::from_secs(2) && LATE.fetch_add(1, Relaxed) < 4 {
                    tracing::info!(
                        slot = p.slot,
                        words = ?(0..16).map(word).collect::<Vec<_>>(),
                        "native acceleration structures: a top level build's counts not back"
                    );
                }
                return p.since.elapsed() < Duration::from_secs(60);
            }
            static SHOWN: AtomicU64 = AtomicU64::new(0);
            if SHOWN.fetch_add(1, Relaxed) < 48 {
                tracing::info!(
                    dest = format_args!("{:#x}", p.dest),
                    instances = word(0),
                    no_structure = word(1),
                    no_native = word(2),
                    native = word(3),
                    no_console_node = word(4),
                    bad_or_hidden = word(5),
                    streamed = word(6),
                    framed = word(7),
                    middle_rows = ?(8..15).map(|i| f32::from_bits(word(i))).collect::<Vec<_>>(),
                    "native acceleration structures: a top level build's instances as the card read them"
                );
            }
            // SAFETY: as above.
            unsafe { at.add(15).write_volatile(0) };
            return false;
        }
        if word(15) != MAGIC {
            return p.since.elapsed() < Duration::from_secs(60);
        }
        let (leaves, over, bad, odd, skipped, deep, cap) = (
            word(0),
            word(1),
            word(2),
            word(3),
            word(4),
            word(5),
            word(6),
        );
        // SAFETY: as above.
        unsafe { at.add(15).write_volatile(0) };
        static SHOWN: AtomicU64 = AtomicU64::new(0);
        if SHOWN.fetch_add(1, Relaxed) < 32 {
            tracing::info!(
                dest = format_args!("{:#x}", p.dest),
                asked = cap,
                leaves,
                kinds = ?[word(7), word(8), word(9), word(10)],
                boxes = word(11),
                odd,
                bad,
                skipped,
                over,
                deep,
                "native acceleration structures: a streamed-in structure's extraction"
            );
        }
        count(RH_LEAVES, u64::from(leaves.min(cap)));
        count(
            RH_OVER,
            u64::from(over) + u64::from(leaves.saturating_sub(cap)),
        );
        count(RH_BAD, u64::from(bad));
        count(RH_ODD, u64::from(odd));
        count(RH_UNPLACED, u64::from(word(12)));
        count(RH_SKIPPED, u64::from(skipped));
        count(RH_DEEP, u64::from(deep != 0));
        if leaves == 0 {
            empty.push(p.dest);
        }
        false
    });
    for dest in empty {
        count(RH_EMPTY, 1);
        if state.table.get(&dest).is_some_and(|e| e.table != 0)
            && let Some(e) = state.table.remove(&dest)
        {
            state.version += 1;
            state.discard(e);
        }
    }
}

/// Records the extraction of a streamed-in structure's triangles and the
/// native build of them, at the position of the list after the title's own
/// rehydration (which unpacks the console structure in place).
fn rehydrate(
    state: &mut State,
    api: &Api,
    rec: &Recording<'_>,
    list: &ID3D12GraphicsCommandList4,
    r: &Rehydrated,
    batch: &mut Batch,
) -> Result<(), Fail> {
    rehydrate_from(state, api, rec, list, r, batch, 0, r.dest)
}

/// The key of the native structure walked from root `root` of the console
/// structure at `base` (not its header's): instances that name another
/// root of it (a level of detail) take that one ([`TOPWALK`]).
fn root_key(base: u64, root: u32) -> u64 {
    base + (u64::from(root) << 40)
}

/// [`rehydrate`] from root node `root` (0: the one the header names), the
/// native structure entered in the table at `key`.
#[allow(clippy::too_many_arguments)]
fn rehydrate_from(
    state: &mut State,
    api: &Api,
    rec: &Recording<'_>,
    list: &ID3D12GraphicsCommandList4,
    r: &Rehydrated,
    batch: &mut Batch,
    root: u32,
    key_at: u64,
) -> Result<(), Fail> {
    let timed = crate::clock::Instant::now();
    if r.geometries.is_empty() || r.geometries.len() >= GEOMETRIES {
        return Err(Fail::Capacity);
    }
    // Each of the title's geometries a range of the vertices, at its own
    // index: (first triangle, triangles, flags).
    let mut ranges = Vec::with_capacity(r.geometries.len());
    let mut triangles = 0u64;
    let mut opaque = true;
    for g in &r.geometries {
        let Shape::Triangles(t) = g.shape else {
            return Err(Fail::Format);
        };
        ranges.push((triangles as u32, t.triangles() as u32, g.flags & 3));
        triangles += t.triangles();
        opaque &= g.flags & rtdesc::GEOMETRY_OPAQUE != 0;
    }
    // Without counts, what the size can hold of 32-byte shares.
    let placed = if triangles == 0 {
        ranges.clear();
        0
    } else {
        triangles
    };
    let triangles = if triangles == 0 {
        r.size / 32
    } else {
        triangles
    };
    // Room after the placed triangles for leaves whose ids do not fit.
    let triangles = triangles + if placed == 0 { 0 } else { placed / 16 + 64 };
    if triangles == 0 || triangles > 1 << 24 {
        return Err(Fail::Capacity);
    }
    if triangles > batch.budget {
        return Err(Fail::Budget);
    }
    batch.budget -= triangles;
    let cap = triangles as u32;
    let placed = placed as u32;
    ranges.push((placed, cap - placed, u32::from(opaque)));
    // Where the structure lies: room for 192 bytes a triangle (the title's
    // size is not one: tens of gigabytes), shrunk until the card has it.
    let mut window = (u64::from(cap) * 192 + (64 << 10)).min(128 << 20);
    let structure = loop {
        if let Some(at) = host_address(r.dest, window) {
            break at;
        }
        if window <= 64 << 10 {
            return Err(Fail::Window);
        }
        window /= 2;
    };
    let pass = extract(api).ok_or(Fail::Format)?;
    sample_title_triangle(r, cap);
    let (qcap, vertices_at, total) = work_layout(cap);
    let work = state.work(api, total).ok_or(Fail::Memory)?;
    let vertices = work + vertices_at;
    let (ranges_gpu, data) = rec.upload(8 * ranges.len() as u64).ok_or(Fail::Memory)?;
    let pairs: Vec<[u32; 2]> = ranges.iter().map(|&(first, n, _)| [first, n]).collect();
    // SAFETY: that many bytes in memory the list holds; written once.
    unsafe { std::ptr::copy_nonoverlapping(pairs.as_ptr().cast::<u8>(), data, 8 * pairs.len()) };
    let geometry: Vec<Geometry> = ranges
        .iter()
        .map(|&(_, n, flags)| Geometry {
            flags,
            shape: Shape::Triangles(rtdesc::Triangles {
                transform: 0,
                index_format: 0,
                vertex_format: 6,
                index_count: 0,
                vertex_count: 3 * n,
                indices: 0,
                vertices: 0,
                stride: 12,
            }),
        })
        .collect();
    let descs: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> = ranges
        .iter()
        .map(|&(first, n, flags)| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: 0,
                    IndexFormat: DXGI_FORMAT(0),
                    VertexFormat: DXGI_FORMAT(6),
                    IndexCount: 0,
                    VertexCount: 3 * n,
                    IndexBuffer: 0,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: vertices + 36 * u64::from(first),
                        StrideInBytes: 12,
                    },
                },
            },
        })
        .collect();
    let flags = host_flags(r.flags, false, false, compact_on());
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
        Flags: flags,
        NumDescs: descs.len() as u32,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
            pGeometryDescs: descs.as_ptr(),
        },
    };
    let key = (rtdesc::signature(&geometry), flags.0 as u32);
    let (result, scratch, _) = sizes(state, api, key, &inputs)?;
    let scratch_at = state.scratch(api, scratch).ok_or(Fail::Scratch)?;
    let table_at = result.next_multiple_of(ALIGN);
    let table_bytes = 4 * u64::from(cap);
    // With compaction on the table lies in the pool, not after the structure:
    // the structure's own block is then all a compacting copy has to make.
    let pooled = compact_on();
    let (block, fresh) = place(
        state,
        api,
        key_at,
        if pooled {
            result
        } else {
            table_at + table_bytes
        },
    )?;
    let table_block = if pooled {
        let Some(t) = state.table_block(api, table_bytes) else {
            state.release(block);
            return Err(Fail::Memory);
        };
        Some(t)
    } else {
        None
    };
    let Some(slot) = state.slot(api) else {
        if let Some(t) = table_block {
            state.release_table(t);
        }
        return Err(Fail::Memory);
    };
    let results = state.results.as_mut().ok_or(Fail::Memory)?;
    let results_gpu = results.gpu;
    results.pending.push(Pending {
        slot,
        dest: key_at,
        since: Instant::now(),
        top: false,
    });
    let table = table_block.map_or(block.gpu + table_at, |t| t.gpu);
    batch.slots.push(slot);
    // What the title's rehydration wrote is read, and what the last
    // structure's extraction and build did is done.
    uav_barrier(list);
    let steps = levels(cap);
    let geoms = ranges.len() as u32 - 1;
    let constants = |mode: u32, level: u32| {
        [
            mode,
            level,
            window as u32,
            cap,
            qcap,
            slot,
            geoms,
            placed,
            root,
        ]
    };
    let timed_passes = crate::clock::Instant::now();
    // SAFETY: an open list; root parameters as the pass's signature has them,
    // the structure is title memory on the card, the rest is ours.
    unsafe {
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRootShaderResourceView(1, structure);
        list.SetComputeRootUnorderedAccessView(2, vertices);
        list.SetComputeRootUnorderedAccessView(3, table);
        list.SetComputeRootUnorderedAccessView(4, work);
        list.SetComputeRootUnorderedAccessView(5, results_gpu);
        list.SetComputeRootShaderResourceView(6, ranges_gpu);
        let step = |constants: [u32; 9], threads: u64| {
            list.SetComputeRoot32BitConstants(0, 9, constants.as_ptr().cast(), 0);
            list.Dispatch(threads.div_ceil(64).max(1) as u32, 1, 1);
            uav_barrier(list);
        };
        step(constants(4, 0), u64::from(cap));
        step(constants(0, 0), 1);
        for level in 0..steps {
            let width = (1u64 << (2 * level).min(40)).min(u64::from(qcap));
            step(constants(1, level), width);
        }
        step(constants(2, 0), u64::from(cap));
        step(constants(3, steps), 1);
    }
    count(EXTRACTING, timed_passes.elapsed().as_micros() as u64);
    let build = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
        DestAccelerationStructureData: block.gpu,
        Inputs: inputs,
        SourceAccelerationStructureData: 0,
        ScratchAccelerationStructureData: scratch_at,
    };
    let timed_build = crate::clock::Instant::now();
    // SAFETY: as above; the vertices are what the extraction wrote.
    unsafe { list.BuildRaytracingAccelerationStructure(&build, None) };
    count(ISSUING, timed_build.elapsed().as_micros() as u64);
    uav_barrier(list);
    batch.armed = true;
    batch.touched.clear();
    batch.touched.insert(block.gpu);
    let epoch = state.next_epoch();
    state.built_again(key_at);
    state.table.insert(
        key_at,
        Entry {
            pool: None,
            block,
            signature: key.0,
            geometries: descs.len(),
            top: false,
            flags: key.1,
            result,
            scratch,
            update_scratch: 0,
            table,
            table_block,
            built: Instant::now(),
            epoch,
            compactable: pooled,
            visible_at: None,
            descs: None,
        },
    );
    if pooled {
        batch.emits.push((key_at, epoch));
    }
    state.version += 1;
    batch.built += 1;
    count(RH_BUILT, 1);
    count(RH_TRIANGLES, u64::from(cap));
    count(RH_RESULT, result);
    count(RH_TABLE, table_bytes);
    count(RH_VERTICES, 36 * u64::from(cap));
    count(FRESH, u64::from(fresh));
    count(SCRATCH, scratch);
    count(RH_CPU, timed.elapsed().as_micros() as u64);
    Ok(())
}

/// `VICTORY_RT_NATIVE_CHECK=1`: a few streamed-in structures' first title
/// triangle (geometry 0, primitive 0) from the title's buffers, compared
/// later with the console's leaf of the same ids ([`check_samples`]).
static SAMPLES: Mutex<Vec<(Instant, u64, [f32; 9], String)>> = Mutex::new(Vec::new());

/// Title memory read on the CPU, if it is the title's (in unified memory).
fn title_words(at: u64, words: usize) -> Option<Vec<u32>> {
    if at == 0 || !crate::um::covers(at, 4 * words as u64) {
        return None;
    }
    // Through a lazily bound page's pool view where the CPU never touched
    // it; none where a page is reserved and holds nothing (a read faults).
    let mut out = vec![0u32; words];
    // SAFETY: plain words, viewed as their bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), 4 * words) };
    crate::um::read_title(at, bytes).then_some(out)
}

fn sample_title_triangle(r: &Rehydrated, cap: u32) {
    if std::env::var("VICTORY_RT_NATIVE_CHECK").as_deref() != Ok("1") || cap > 50_000 {
        return;
    }
    let mut samples = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
    if samples.len() >= 12 {
        return;
    }
    let Some(Shape::Triangles(t)) = r.geometries.first().map(|g| g.shape) else {
        return;
    };
    let Some(v) = title_triangle(&t, 0) else {
        return;
    };
    let mut tri = [0f32; 9];
    for (k, p) in v.iter().enumerate() {
        tri[3 * k..3 * k + 3].copy_from_slice(p);
    }
    // Each geometry: triangles, and `s` where its stride has bit 15.
    let shapes = r
        .geometries
        .iter()
        .map(|g| match g.shape {
            Shape::Triangles(t) => format!("{}{}", t.triangles(), if t.stride & 0x8000 != 0 { "s" } else { "" }),
            Shape::Boxes(b) => format!("{}b", b.count),
        })
        .collect::<Vec<_>>()
        .join(",");
    samples.push((Instant::now(), r.dest, tri, shapes));
}

/// Triangle `tri` of a geometry as the title's buffers hold it now, decoded
/// on the CPU as the decode pass does (formats 6, 2 and 16; indices 0, 57,
/// 42 and 53), the geometry's transform applied.
fn title_triangle(t: &rtdesc::Triangles, tri: u64) -> Option<[[f32; 3]; 3]> {
    let stride = u64::from(t.stride & 0x7FFF);
    let swap = t.stride & 0x8000 != 0;
    let word = |at: u64| title_words(at, 1).map(|w| w[0]);
    let half = |at: u64| word(at & !3).map(|w| if at & 2 != 0 { w >> 16 } else { w & 0xffff });
    let fetch = |i: u64| -> Option<[f32; 3]> {
        if t.vertex_format == 16 {
            let head = title_words(t.vertices - 32, 8)?;
            let offset = [head[0], head[1], head[2]].map(f32::from_bits);
            let scale = [head[4], head[5], head[6]].map(f32::from_bits);
            let d = title_words(t.vertices + stride * i, 2)?;
            let q = [
                (d[0] >> 8) as f32,
                (((d[1] & 0xFFFF) << 8) | (d[0] & 0xFF)) as f32,
                (d[1] >> 16) as f32,
            ];
            let p = [0, 1, 2].map(|k| q[k] * scale[k] + offset[k]);
            Some(match head[3] {
                0 => [p[2], p[1], p[0]],
                1 => [p[1], p[2], p[0]],
                _ => p,
            })
        } else if t.vertex_format == 6 || t.vertex_format == 2 {
            let v = title_words(t.vertices + stride * i, 3)?;
            Some([v[0], v[1], v[2]].map(f32::from_bits))
        } else {
            None
        }
    };
    let corners: [u64; 3] = match t.index_format {
        0 => [3 * tri, 3 * tri + 1, 3 * tri + 2],
        57 => [0, 1, 2].map(|k| half(t.indices + 6 * tri + 2 * k).unwrap_or(0) as u64),
        42 => [0, 1, 2].map(|k| word(t.indices + 12 * tri + 4 * k).unwrap_or(0) as u64),
        53 => {
            let blocks = u64::from(word(t.indices)? & 0x1FFFF);
            let words = u64::from(word(t.indices + 4)?);
            let first = 12 + 16 * blocks;
            if tri >= words {
                return None;
            }
            let d = word(t.indices + first + 4 * tri)?;
            let rec = title_words(t.indices + 12 + 16 * u64::from(d >> 21), 2)?;
            let base = u64::from((((rec[0] >> 14) & 1) << 16) | (rec[1] & 0xFFFF));
            let at = t.indices + first + 4 * words;
            let mut c = [d & 0x7F, (d >> 7) & 0x7F, (d >> 14) & 0x7F].map(u64::from);
            if swap {
                c.swap(0, 2);
            }
            c.map(|c| half(at + 2 * (base + c)).unwrap_or(0) as u64)
        }
        _ => return None,
    };
    let m = (t.transform != 0)
        .then(|| title_words(t.transform, 12))
        .flatten()
        .map(|w| w.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>());
    let mut out = [[0f32; 3]; 3];
    for (k, &i) in corners.iter().enumerate() {
        let mut p = fetch(i)?;
        if let Some(m) = m.as_ref() {
            p = [0, 1, 2].map(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]);
        }
        out[k] = p;
    }
    Some(out)
}

/// The (structure, root) pairs of the console's top level structure at
/// `dest` (as built last time) whose root is not the one the structure's
/// header names: instances of another level of detail. Walked on the CPU.
fn other_roots(dest: u64) -> Vec<(u64, u32)> {
    let Some(root) = title_words(dest + 48, 1).map(|w| w[0]) else {
        return Vec::new();
    };
    let mut stack = vec![root];
    let mut out = HashSet::new();
    let mut visits = 0u32;
    while let Some(p) = stack.pop() {
        visits += 1;
        if visits > 200_000 || p == u32::MAX {
            continue;
        }
        let at = dest + u64::from(p >> 3) * 64;
        let Some(w) = title_words(at, 16) else {
            continue;
        };
        match p & 7 {
            4 | 5 => stack.extend(w[..4].iter().copied().filter(|&c| c != u32::MAX)),
            6 => {
                let base = u64::from(w[15]) << 8;
                let node_root = w[14] & 0x1fff_ffff;
                if title_words(base + 48, 1).is_some_and(|h| h[0] != node_root) {
                    out.insert((base, node_root));
                }
            }
            _ => {}
        }
    }
    out.into_iter().collect()
}

/// `VICTORY_RT_NATIVE_CHECK=1`: the console's top level structure at `dest`
/// walked on the CPU (as built last time): its instance nodes' structure
/// base and root, against the root that structure's own header names.
fn check_top(dest: u64, descs: u64, streamed: &HashSet<u64>) {
    let Some(root) = title_words(dest + 48, 1).map(|w| w[0]) else {
        return;
    };
    let mut stack = vec![root];
    let (mut instances, mut same_root, mut other_root, mut visits) = (0u32, 0u32, 0u32, 0u32);
    let mut examples = Vec::new();
    let mut frames = Vec::new();
    let mut masks = [0u32; 2];
    let mut mask_lines = Vec::new();
    let mut mask_differ = 0u32;
    while let Some(p) = stack.pop() {
        visits += 1;
        if visits > 100_000 || p == u32::MAX {
            continue;
        }
        let at = dest + u64::from(p >> 3) * 64;
        let Some(w) = title_words(at, 16) else {
            continue;
        };
        match p & 7 {
            4 | 5 => stack.extend(w[..4].iter().copied().filter(|&c| c != u32::MAX)),
            6 => {
                instances += 1;
                let base = u64::from(w[15]) << 8;
                // A streamed-in structure's instance: its node's matrix, the
                // title's transform of the same instance, the structure's
                // header.
                // Masks and flags as the console's node and the title's
                // description have them, a few of each kind.
                let index = title_words(at + 112, 1).map(|w| w[0] & 0xffff);
                let desc = index.and_then(|i| title_words(descs + u64::from(i) * 64, 16));
                if let Some(d) = &desc {
                    let kind = usize::from(streamed.contains(&base));
                    if masks[kind] < 6 {
                        masks[kind] += 1;
                        let node_words = (w[12], w[13]);
                        let differ = node_words != (d[12], d[13]);
                        mask_lines.push(format!(
                            "{} {base:#x} index {index:?}: node id/mask {:#010x} flags/contribution {:#010x}, title {:#010x} {:#010x}{}",
                            if kind == 1 { "streamed" } else { "built" },
                            w[12],
                            w[13],
                            d[12],
                            d[13],
                            if differ { " DIFFER" } else { "" }
                        ));
                    }
                    if (w[12], w[13] >> 24) != (d[12], d[13] >> 24) {
                        mask_differ += 1;
                    }
                }
                if streamed.contains(&base) && frames.len() < 4 {
                    let node = title_words(at, 32);
                    let index = node.as_ref().map(|n| n[28] & 0xffff);
                    let desc = index.and_then(|i| title_words(descs + u64::from(i) * 64, 12));
                    let header = title_words(base, 12);
                    let f = |v: Option<Vec<u32>>, r: std::ops::Range<usize>| {
                        v.map(|v| v[r].iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>())
                    };
                    frames.push(format!(
                        "{base:#x} index {index:?}: node matrix {:?}, title transform {:?}, header words {:x?}, header floats {:?}",
                        f(node.clone(), 16..28),
                        f(desc, 0..12),
                        header,
                        f(header.clone(), 0..12)
                    ));
                }
                let node_root = w[14] & 0x1fff_ffff;
                let header = title_words(base + 48, 1).map(|h| h[0]);
                if header == Some(node_root) {
                    same_root += 1;
                } else {
                    other_root += 1;
                    if examples.len() < 6 {
                        examples.push(format!(
                            "{base:#x}: node root {node_root:#x}, header {header:x?}"
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    tracing::info!(
        dest = format_args!("{dest:#x}"),
        instances,
        same_root,
        other_root,
        visits,
        examples = ?examples,
        "native acceleration structures: the console's top level structure's instance nodes, walked on the CPU"
    );
    for f in frames {
        tracing::info!("native acceleration structures: a streamed-in structure's instance: {f}");
    }
    tracing::info!(
        dest = format_args!("{dest:#x}"),
        mask_differ,
        "native acceleration structures: instance id/mask and flags, the console's node against the title's description: {}",
        mask_lines.join("; ")
    );
}

/// The console's leaf of geometry 0, primitive 0 of each sample, walked on
/// the CPU, logged beside the title's triangle.
fn check_samples() {
    let mut samples = SAMPLES.lock().unwrap_or_else(|e| e.into_inner());
    let mut left = Vec::new();
    for (since, dest, tri, shapes) in samples.drain(..) {
        if since.elapsed() < Duration::from_secs(2) {
            left.push((since, dest, tri, shapes));
            continue;
        }
        let Some(root) = title_words(dest + 48, 1).map(|w| w[0]) else {
            continue;
        };
        let mut stack = vec![root];
        let mut found = None;
        let mut visits = 0;
        // Every leaf's geometry index, and how many leaves each has.
        let mut census: BTreeMap<u32, u32> = BTreeMap::new();
        while let Some(p) = stack.pop() {
            visits += 1;
            if visits > 200_000 || p == u32::MAX {
                continue;
            }
            let at = dest + u64::from(p >> 3) * 64;
            let Some(w) = title_words(at, 16) else {
                continue;
            };
            match p & 7 {
                4 | 5 => stack.extend(w[..4].iter().copied().filter(|&c| c != u32::MAX)),
                k if k < 4 => {
                    *census.entry(w[12] >> 8).or_default() += 1;
                    if found.is_none() && w[12] >> 8 == 0 && w[13] == 0 {
                        found = Some(w);
                    }
                }
                _ => {}
            }
        }
        tracing::info!(
            dest = format_args!("{dest:#x}"),
            title = ?tri,
            console = ?found.as_ref().map(|w| w[..12].iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>()),
            ids = ?found.as_ref().map(|w| [w[12], w[13], w[14], w[15]]),
            visits,
            geometries = shapes,
            console_leaves_by_geometry = ?census,
            "native acceleration structures: a streamed-in structure's first title triangle and the console's leaf of it"
        );
    }
    *samples = left;
}

/// Copies the results of `slots` to where the CPU reads them.
fn copy_results(state: &State, list: &ID3D12GraphicsCommandList4, slots: &[u32]) {
    let Some(results) = &state.results else {
        return;
    };
    transition(
        list,
        &results.buffer,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    for &slot in slots {
        // SAFETY: an open list, slots inside both buffers.
        unsafe {
            list.CopyBufferRegion(
                &results.back,
                64 * u64::from(slot),
                &results.buffer,
                64 * u64::from(slot),
                64,
            );
        }
    }
    transition(
        list,
        &results.buffer,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
}

/// `VICTORY_RT_NATIVE_BOUNDS=1`: the first streamed-in structures' geometry
/// decoded on the CPU as [`SANITIZE`] decodes it, logged with its bounds
/// after its transform, the transform, and the console structure's first
/// 64 bytes (to see whether the geometry is where the title's instances
/// expect it).
fn log_bounds(r: &Rehydrated) {
    static ON: OnceLock<bool> = OnceLock::new();
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    if !*ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_BOUNDS").as_deref() == Ok("1")) {
        return;
    }
    let n = SHOWN.fetch_add(1, Relaxed);
    if n >= 64 {
        return;
    }
    let (mut all_lo, mut all_hi) = ([f32::MAX; 3], [f32::MIN; 3]);
    for (gi, g) in r.geometries.iter().enumerate().take(64) {
        let Shape::Triangles(t) = g.shape else { continue };
        let stride = t.stride & 0x7FFF;
        let swap = t.stride & 0x8000 != 0;
        let word = |at: u64| title_words(at, 1).map(|w| w[0]);
        let half = |at: u64| word(at & !3).map(|w| if at & 2 != 0 { w >> 16 } else { w & 0xffff });
        let fetch = |i: u64| -> Option<[f32; 3]> {
            if t.vertex_format == 16 {
                let head = title_words(t.vertices - 32, 8)?;
                let offset = [head[0], head[1], head[2]].map(f32::from_bits);
                let scale = [head[4], head[5], head[6]].map(f32::from_bits);
                let d = title_words(t.vertices + stride * i, 2)?;
                let q = [
                    (d[0] >> 8) as f32,
                    (((d[1] & 0xFFFF) << 8) | (d[0] & 0xFF)) as f32,
                    (d[1] >> 16) as f32,
                ];
                let p = [0, 1, 2].map(|k| q[k] * scale[k] + offset[k]);
                Some(match head[3] {
                    0 => [p[2], p[1], p[0]],
                    1 => [p[1], p[2], p[0]],
                    _ => p,
                })
            } else if t.vertex_format == 6 || t.vertex_format == 2 {
                let v = title_words(t.vertices + stride * i, 3)?;
                Some([v[0], v[1], v[2]].map(f32::from_bits))
            } else {
                None
            }
        };
        let corners = |tri: u64| -> Option<[u64; 3]> {
            match t.index_format {
                0 => Some([3 * tri, 3 * tri + 1, 3 * tri + 2]),
                57 => Some([0, 1, 2].map(|k| half(t.indices + 6 * tri + 2 * k).unwrap_or(0) as u64)),
                42 => Some([0, 1, 2].map(|k| word(t.indices + 12 * tri + 4 * k).unwrap_or(0) as u64)),
                53 => {
                    let blocks = u64::from(word(t.indices)? & 0x1FFFF);
                    let words = u64::from(word(t.indices + 4)?);
                    let first = 12 + 16 * blocks;
                    if tri >= words {
                        return None;
                    }
                    let d = word(t.indices + first + 4 * tri)?;
                    let rec = title_words(t.indices + 12 + 16 * u64::from(d >> 21), 2)?;
                    let base = u64::from((((rec[0] >> 14) & 1) << 16) | (rec[1] & 0xFFFF));
                    let at = t.indices + first + 4 * words;
                    let mut c = [d & 0x7F, (d >> 7) & 0x7F, (d >> 14) & 0x7F].map(u64::from);
                    if swap {
                        c.swap(0, 2);
                    }
                    Some(c.map(|c| half(at + 2 * (base + c)).unwrap_or(0) as u64))
                }
                _ => None,
            }
        };
        let m = (t.transform != 0)
            .then(|| title_words(t.transform, 12))
            .flatten()
            .map(|w| w.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>());
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        let mut seen = 0;
        for tri in 0..t.triangles().min(4096) {
            let Some(c) = corners(tri) else { continue };
            for i in c {
                let Some(mut p) = fetch(i) else { continue };
                if let Some(m) = m.as_ref() {
                    p = [0, 1, 2].map(|r| m[4 * r] * p[0] + m[4 * r + 1] * p[1] + m[4 * r + 2] * p[2] + m[4 * r + 3]);
                }
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
                seen += 1;
            }
        }
        for k in 0..3 {
            all_lo[k] = all_lo[k].min(lo[k]);
            all_hi[k] = all_hi[k].max(hi[k]);
        }
        if n >= 16 || gi >= 3 {
            continue;
        }
        tracing::info!(
            dest = format_args!("{:#x}", r.dest),
            geometry = gi,
            of = r.geometries.len(),
            formats = format_args!("{}/{}", t.vertex_format, t.index_format),
            stride = t.stride,
            vertices = t.vertex_count,
            indices = t.index_count,
            seen,
            lo = ?lo,
            hi = ?hi,
            transform = ?m,
            header = ?title_words(r.dest, 16),
            "native acceleration structures: a streamed-in geometry on the CPU (VICTORY_RT_NATIVE_BOUNDS)"
        );
    }
    BOUNDED.lock().unwrap_or_else(|e| e.into_inner()).push(r.dest);
    CHECKS.lock().unwrap_or_else(|e| e.into_inner()).push((Instant::now(), r.dest, all_lo, all_hi, r.size != 0));
}

/// Structures [`log_bounds`] decoded, to compare with the console builder's
/// bounds in its header (+16, six floats) once it has run: when, the
/// address, the decoded bounds, and whether it was streamed in.
#[allow(clippy::type_complexity)]
static CHECKS: Mutex<Vec<(Instant, u64, [f32; 3], [f32; 3], bool)>> = Mutex::new(Vec::new());

/// [`CHECKS`] two seconds old: the decoded bounds against the console
/// structure's header (with the console builder running, parity mode).
fn compare_bounds() {
    let mut checks = CHECKS.lock().unwrap_or_else(|e| e.into_inner());
    let (due, wait): (Vec<_>, Vec<_>) =
        checks.drain(..).partition(|c| c.0.elapsed() >= Duration::from_secs(2));
    *checks = wait;
    for (_, dest, lo, hi, streamed) in due {
        let console = title_words(dest + 16, 6).map(|w| w.iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>());
        tracing::info!(
            dest = format_args!("{dest:#x}"),
            streamed,
            lo = ?lo,
            hi = ?hi,
            console = ?console,
            "native acceleration structures: decoded bounds against the console header (VICTORY_RT_NATIVE_BOUNDS)"
        );
    }
}

/// The structures [`log_bounds`] logged.
static BOUNDED: Mutex<Vec<u64>> = Mutex::new(Vec::new());

/// [`log_bounds`]: the transforms of instances of the structures it logged,
/// as the title's CPU wrote them, a few.
/// Each top level structure's last build: where its instance descriptions
/// were and how many (for [`describe_instances`]).
static LAST_DESCS: Mutex<Option<HashMap<u64, (u64, u32)>>> = Mutex::new(None);

/// Parity's instance histogram's leaders (`(index, lanes)`) for the top
/// level structure at console address `top`: each description as its last
/// build read it (diagnostics: the title may have written the array again).
pub fn describe_instances(top: u64, leaders: &[(u32, u32)]) {
    let Some((descs, count)) = LAST_DESCS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&top).copied())
    else {
        tracing::info!(top = format_args!("{top:#x}"), "rt parity: no build of this top level structure seen");
        return;
    };
    let state = STATE.get().and_then(|s| s.try_lock().ok());
    for &(index, lanes) in leaders {
        if index >= count {
            tracing::info!(index, lanes, count, "rt parity: extra native hits' instance past the last build's");
            continue;
        }
        let d = title_words(descs + 64 * u64::from(index), 16).unwrap_or_default();
        if d.len() < 16 {
            continue;
        }
        let blas = u64::from(d[15]) << 32 | u64::from(d[14]);
        let native = state.as_ref().and_then(|s| s.table.get(&blas)).map(|e| {
            format!(
                "geometries {} streamed {} result {} age {:.1}s",
                e.geometries,
                e.table != 0,
                e.result,
                e.built.elapsed().as_secs_f32()
            )
        });
        let f = |k: usize| f32::from_bits(d[k]);
        tracing::info!(
            top = format_args!("{top:#x}"),
            index,
            lanes,
            id = d[12] & 0xFF_FFFF,
            mask = format_args!("{:#x}", d[12] >> 24),
            flags = format_args!("{:#x}", d[13] >> 24),
            blas = format_args!("{blas:#x}"),
            translation = format_args!("{:.1} {:.1} {:.1}", f(3), f(7), f(11)),
            scale = format_args!("{:.3} {:.3} {:.3}", f(0), f(5), f(10)),
            native = native.as_deref().unwrap_or("none"),
            "rt parity: an instance with extra native hits"
        );
    }
}

/// Parity's sampled lane ([`victory_shader::emit::rt_count::SAMPLE_WORDS`],
/// `w` from its slot word on) in the top level structure at `top`: the
/// native hit's triangle found again from the title's geometry (the last
/// build's description of its instance), the object ray intersected with it
/// on the CPU, and how far the ray's origin is from its plane.
pub fn explain_sample(top: u64, w: &[u32]) {
    let f = |k: usize| f32::from_bits(w[k]);
    let (index, id, geometry, primitive) = (w[9], w[10], w[11], w[12]);
    let o = [f(13), f(14), f(15)];
    let d = [f(16), f(17), f(18)];
    let desc = LAST_DESCS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|m| m.get(&top).copied())
        .and_then(|(descs, count)| (index < count).then(|| title_words(descs + 64 * u64::from(index), 16)))
        .flatten();
    let blas = desc.as_ref().map(|d| u64::from(d[15]) << 32 | u64::from(d[14]));
    let desc_id = desc.as_ref().map(|d| d[12] & 0xFF_FFFF);
    let record = blas.and_then(|b| {
        STATE
            .get()
            .and_then(|s| s.try_lock().ok())
            .and_then(|s| s.records.get(&b).map(|r| r.geometries.clone()))
    });
    let tri = record
        .as_ref()
        .and_then(|g| g.get(geometry as usize))
        .and_then(|g| match g.shape {
            Shape::Triangles(t) => title_triangle(&t, u64::from(primitive)),
            _ => None,
        });
    let sub = |a: [f32; 3], b: [f32; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
    };
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    // Moller-Trumbore in the object space; the plane distance along the
    // normal (unit).
    let cpu = tri.map(|[a, b, c]| {
        let (e1, e2) = (sub(b, a), sub(c, a));
        let p = cross(d, e2);
        let det = dot(e1, p);
        let s = sub(o, a);
        let u = dot(s, p) / det;
        let q = cross(s, e1);
        let v = dot(d, q) / det;
        let t = dot(e2, q) / det;
        let n = cross(e1, e2);
        let len = dot(n, n).sqrt();
        let plane = dot(s, n) / len;
        (t, u, v, plane, det)
    });
    tracing::info!(
        top = format_args!("{top:#x}"),
        slot = w[0],
        origin = format_args!("{:.3} {:.3} {:.3}", f(1), f(2), f(3)),
        dir = format_args!("{:.3} {:.3} {:.3}", f(4), f(5), f(6)),
        console_t = f(7),
        native_t = f(8),
        index,
        id,
        desc_id = ?desc_id,
        blas = ?blas.map(|b| format!("{b:#x}")),
        geometries = record.as_ref().map_or(0, Vec::len),
        geometry,
        primitive,
        object_origin = format_args!("{:.4} {:.4} {:.4}", o[0], o[1], o[2]),
        object_dir = format_args!("{:.4} {:.4} {:.4}", d[0], d[1], d[2]),
        bary = format_args!("{:.3} {:.3}", f(19), f(20)),
        front = w[21],
        console_hit = format_args!("{:#x}", w[22]),
        triangle = ?tri,
        cpu_t_u_v_plane_det = ?cpu,
        "rt parity: a lane whose native hit is at its own surface"
    );
}

fn log_instances(t: &Top) {
    if t.layout == 0 {
        LAST_DESCS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get_or_insert_with(HashMap::new)
            .insert(t.dest, (t.descs, t.count));
    }
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    let logged = BOUNDED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for (i, s) in t.structures.iter().enumerate() {
        if !logged.contains(s) || SHOWN.fetch_add(1, Relaxed) >= 16 {
            continue;
        }
        let d = title_words(t.descs + 64 * i as u64, 16).unwrap_or_default();
        tracing::info!(
            top = format_args!("{:#x}", t.dest),
            structure = format_args!("{s:#x}"),
            transform = ?d.iter().take(12).map(|&x| f32::from_bits(x)).collect::<Vec<_>>(),
            id_mask = format_args!("{:#x}", d.get(12).copied().unwrap_or(0)),
            flags = format_args!("{:#x}", d.get(13).copied().unwrap_or(0)),
            "native acceleration structures: an instance of a logged streamed-in structure (VICTORY_RT_NATIVE_BOUNDS)"
        );
    }
}

/// A streamed-in structure: built from the geometry the title passed when
/// that mode is on and the geometry can be used, else by the walk of the
/// console structure. The first few are logged, with why one was not built.
fn streamed(
    state: &mut State,
    api: &Api,
    rec: &Recording<'_>,
    list: &ID3D12GraphicsCommandList4,
    r: &Rehydrated,
    batch: &mut Batch,
) -> Result<(), Fail> {
    static SHOWN: AtomicU64 = AtomicU64::new(0);
    // `VICTORY_RT_NATIVE_STREAMED=off`: no streamed-in structure is built.
    if std::env::var("VICTORY_RT_NATIVE_STREAMED").as_deref() == Ok("off") {
        return Err(Fail::Format);
    }
    log_bounds(r);
    let mut how = "walk";
    let mut done = None;
    // One list holds no more than the budget's triangles of them: the
    // rest waits for later calls (a list of seconds of the card's work is
    // timed out).
    let from_geometry = rehydrated_mode() == Some(true) && r.backed;
    // `VICTORY_RT_NATIVE_STREAMED_DELAY_MS=<n>`: a streamed-in structure
    // is built from its geometry that long after the call at the earliest
    // (the console's rehydration reads only the dehydrated bytes: the
    // geometry may not hold its triangles yet at the call).
    if from_geometry && !r.delayed && streamed_delay().is_some() && state.later.len() < LATER {
        let mut r = r.clone();
        r.delayed = true;
        state.later.push_back((Instant::now() + streamed_delay().expect("some"), r));
        count(DEFERRED, 1);
        return Ok(());
    }
    if from_geometry {
        let n = streamed_triangles(r);
        if (n > batch.budget || !frame_room(state, n)) && state.later.len() < LATER {
            state.later.push_back((Instant::now(), r.clone()));
            count(DEFERRED, 1);
            return Ok(());
        }
        batch.budget = batch.budget.saturating_sub(n);
        state.streamed_in_frame.1 += n;
    }
    if rehydrated_mode() == Some(true) && r.backed {
        sample_title_triangle(r, 0);
        // Zero-count slots in the description array are not geometry (with
        // the host's structures alone they stay, as inactive triangles: the
        // native geometry index is the title's).
        let geometries: Vec<Geometry> = r
            .geometries
            .iter()
            .copied()
            .filter(|g| native_only() || match g.shape {
                Shape::Triangles(t) => t.vertex_count != 0 && t.index_count + t.vertex_count != 0,
                Shape::Boxes(b) => b.count != 0,
            })
            .collect();
        let build = Build {
            dest: r.dest,
            source: 0,
            flags: r.flags,
            geometries,
            posts: Vec::new(),
        };
        match one(state, api, rec, list, &build, batch, true) {
            Ok(()) => {
                count(RH_GEOMETRY, 1);
                how = "geometry";
                done = Some(Ok(()));
            }
            Err(why) => {
                if SHOWN.fetch_add(1, Relaxed) < 24 {
                    tracing::info!(
                        dest = format_args!("{:#x}", r.dest),
                        why = FAILS[why as usize],
                        "native acceleration structures: a streamed-in structure's geometry was not usable, walking"
                    );
                }
            }
        }
    }
    // With the host's structures alone there is no console structure to walk.
    let done = match done {
        Some(done) => done,
        None if native_only() => {
            how = "none";
            Err(if r.backed { Fail::Format } else { Fail::Address })
        }
        None => rehydrate(state, api, rec, list, r, batch),
    };
    if SHOWN.fetch_add(1, Relaxed) < 24 {
        tracing::info!(
            dest = format_args!("{:#x}", r.dest),
            how,
            geometries = r.geometries.len(),
            size = r.size,
            built = done.is_ok(),
            why = ?done.err().map(|why| FAILS[why as usize]),
            "native acceleration structures: a streamed-in structure"
        );
    }
    done
}

/// Writes into the compaction slots (16 bytes each: the size the card
/// emitted in the first eight, a stamp in the next four): mode 0 zeroes the
/// sizes of `count` slots from `first`, mode 1 stamps them `tag`, `tag + 1`,
/// and so on.
const STAMP: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer Part : register(b0) { uint mode; uint first; uint count; uint tag; };
RWByteAddressBuffer slots : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint at = (first + id.x) * 16u;
    if (mode == 0u) {
        slots.Store2(at, uint2(0u, 0u));
    } else {
        slots.Store(at + 8u, tag + id.x);
    }
}
"#;

fn stamper(api: &Api) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = crate::host::compile(
            STAMP,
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
            crate::host::name(&pso, || "victory: compaction stamps".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// What a slot of [`Compaction`] is waiting for.
enum Stage {
    /// The compacted size of a build the card is to emit.
    Size,
    /// The compacting copy into `block` (of `size` bytes of structure) is
    /// recorded; the stamp says the card has run it.
    Copy { block: Block, size: u64, moved: bool },
}

/// A slot asked for and not read yet. Its tag is what the card writes in the
/// slot's stamp after the work, in the same list: seen in the CPU's copy, it
/// says the list ran as far as that, and nothing else writes that tag.
struct Wait {
    slot: u32,
    tag: u32,
    dest: u64,
    epoch: u64,
    since: Instant,
    stage: Stage,
}

/// The card's compaction sizes and stamps ([`STAMP`]) and the CPU's copy of
/// them. A slot is made for one use: the CPU's copy is zeroed then, and the
/// slot is not made again until its use was read (its stamp seen), so no
/// copy of an earlier use is still to come.
struct Compaction {
    buffer: ID3D12Resource,
    gpu: u64,
    back: ID3D12Resource,
    data: usize,
    busy: Vec<bool>,
    next_tag: u32,
    waiting: Vec<Wait>,
}

/// A word of a compaction slot in the CPU's copy: 0 the size, 2 the stamp.
fn slot_word(data: usize, slot: u32, word: usize) -> u32 {
    // SAFETY: inside the mapping; the card writes whole words.
    unsafe {
        ((data + 16 * slot as usize) as *const u32)
            .add(word)
            .read_volatile()
    }
}

impl State {
    /// `n` free slots in a row, made busy: the first one and its tag (the
    /// ones after it follow on).
    fn slot_run(&mut self, api: &Api, n: u32) -> Option<(u32, u32)> {
        if self.compaction.is_none() {
            let bytes = u64::from(SIZE_SLOTS) * 16;
            let (buffer, gpu) = buffer(api, bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)?;
            crate::host::name(&buffer, || "native structure compaction sizes".into());
            let back = crate::host::host()?.read_back_buffer(bytes)?;
            let mut data = std::ptr::null_mut();
            // SAFETY: mapping a read-back buffer of ours; zeroed before use.
            unsafe {
                back.Map(0, None, Some(&mut data)).ok()?;
                std::ptr::write_bytes(data.cast::<u8>(), 0, bytes as usize);
            }
            self.compaction = Some(Compaction {
                buffer,
                gpu,
                back,
                data: data as usize,
                busy: vec![false; SIZE_SLOTS as usize],
                next_tag: 1,
                waiting: Vec::new(),
            });
        }
        let cp = self.compaction.as_mut()?;
        let n = n as usize;
        let (mut run, mut start) = (0, None);
        for (i, busy) in cp.busy.iter().enumerate() {
            run = if *busy { 0 } else { run + 1 };
            if run == n {
                start = Some(i + 1 - n);
                break;
            }
        }
        let start = start?;
        let tag = cp.next_tag;
        cp.next_tag = tag.checked_add(n as u32)?;
        cp.busy[start..start + n].fill(true);
        // SAFETY: inside the mapping; no copy to these slots is still to
        // come (their last use was read).
        unsafe { std::ptr::write_bytes((cp.data + 16 * start) as *mut u8, 0, 16 * n) };
        Some((start as u32, tag))
    }

    fn free_slot(&mut self, slot: u32) {
        if let Some(cp) = self.compaction.as_mut() {
            cp.busy[slot as usize] = false;
        }
    }
}

/// Runs the stamp pass: `mode`, `first`, `count` and `tag` as [`STAMP`] has
/// them.
fn stamp(
    list: &ID3D12GraphicsCommandList4,
    pass: &Pass,
    gpu: u64,
    (mode, first, count, tag): (u32, u32, u32, u32),
) {
    let constants = [mode, first, count, tag];
    // SAFETY: an open list; root parameters as the pass's signature has them,
    // a buffer of ours.
    unsafe {
        list.SetPipelineState(&pass.pso);
        list.SetComputeRootSignature(&pass.root);
        list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
        list.SetComputeRootUnorderedAccessView(1, gpu);
        list.Dispatch(count.div_ceil(64), 1, 1);
    }
}

/// Copies `count` slots from `first` to where the CPU reads them.
fn to_cpu(cp: &Compaction, list: &ID3D12GraphicsCommandList4, first: u32, count: u32) {
    transition(
        list,
        &cp.buffer,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    // SAFETY: an open list, slots inside both buffers.
    unsafe {
        list.CopyBufferRegion(
            &cp.back,
            16 * u64::from(first),
            &cp.buffer,
            16 * u64::from(first),
            16 * u64::from(count),
        );
    }
    transition(
        list,
        &cp.buffer,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
}

/// At the end of a batch, after the barrier that follows its builds: asks
/// the card for the compacted size of each structure built to be compacted
/// that is still the entry it was built as, and for the CPU's copy of the
/// answers (sizes zeroed first, so a size that was not written reads 0; the
/// stamp after them). The builds are done before the card gets to the
/// emits, in the list's order.
fn ask_sizes(
    state: &mut State,
    api: &Api,
    list: &ID3D12GraphicsCommandList4,
    emits: &[(u64, u64)],
) {
    let Some(pass) = stamper(api) else {
        return;
    };
    let asked: Vec<(u64, u64, u64)> = emits
        .iter()
        .filter_map(|&(dest, epoch)| {
            let e = state.table.get(&dest)?;
            (e.epoch == epoch && e.compactable && !e.top).then_some((dest, epoch, e.block.gpu))
        })
        .collect();
    let mut rest = &asked[..];
    while !rest.is_empty() {
        let mut n = rest.len().min(128) as u32;
        let run = loop {
            if let Some(run) = state.slot_run(api, n) {
                break Some(run);
            }
            if n == 1 {
                break None;
            }
            n /= 2;
        };
        let Some((first, tag)) = run else {
            count(CP_NOSLOT, rest.len() as u64);
            return;
        };
        let Some(cp) = state.compaction.as_ref() else {
            return;
        };
        let gpu = cp.gpu;
        stamp(list, pass, gpu, (0, first, n, 0));
        uav_barrier(list);
        for (i, &(_, _, source)) in rest[..n as usize].iter().enumerate() {
            let desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: gpu + 16 * (u64::from(first) + i as u64),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            };
            // SAFETY: an open list; the destination is a slot of our buffer
            // (in unordered access state), the source a structure built
            // earlier in the list.
            unsafe { list.EmitRaytracingAccelerationStructurePostbuildInfo(&desc, &[source]) };
        }
        // The emits are issued at this barrier, and their writes done
        // before the stamps.
        uav_barrier(list);
        stamp(list, pass, gpu, (1, first, n, tag));
        to_cpu(cp, list, first, n);
        let now = Instant::now();
        if let Some(cp) = state.compaction.as_mut() {
            for (i, &(dest, epoch, _)) in rest[..n as usize].iter().enumerate() {
                cp.waiting.push(Wait {
                    slot: first + i as u32,
                    tag: tag + i as u32,
                    dest,
                    epoch,
                    since: now,
                    stage: Stage::Size,
                });
            }
        }
        count(CP_ASKED, u64::from(n));
        rest = &rest[n as usize..];
    }
}

/// How long an updatable structure is neither built nor updated before it
/// is asked its compacted size ([`compact_updated`]).
const STAYED: Duration = Duration::from_secs(2);

/// Most updatable structures one call asks their compacted size.
const STAYED_PER_CALL: usize = 32;

/// [`compact_updated`]: updatable structures made to be compacted that
/// were neither built nor updated for [`STAYED`], and not asked since, are
/// asked their compacted size (their full builds' asks were mostly dropped
/// by an update soon after: ab-cu2, 151 of 166). An update after that
/// drops the compaction as ever (another generation).
fn stayed_asks(state: &mut State, emits: &mut Vec<(u64, u64)>) {
    let State { table, stayed, .. } = state;
    if stayed.len() > 2 * table.len() + 1024 {
        stayed.retain(|(at, epoch)| table.get(at).is_some_and(|e| e.epoch == *epoch));
    }
    let mut n = 0;
    for (&at, e) in table.iter_mut() {
        if n >= STAYED_PER_CALL {
            break;
        }
        if e.top
            || e.flags & rtdesc::ALLOW_UPDATE == 0
            || e.flags & rtdesc::ALLOW_COMPACTION == 0
            || e.compactable
            || e.built.elapsed() < STAYED
            || !stayed.insert((at, e.epoch))
        {
            continue;
        }
        e.compactable = true;
        emits.push((at, e.epoch));
        n += 1;
    }
    count(STAYED_ASKED, n as u64);
}

/// [`pack_on`]: moves of structures out of slabs at most [`pack_sparse`] full,
/// the sparsest first, into fuller slabs with room, up to [`PACK_PER_CALL`]
/// (and [`COMPACT_PER_CALL`] copies in all). Only structures that are not
/// updated, built [`PACK_AGE`] ago, not visible later, with no table in
/// their block and no copy of theirs on its way.
fn pack(state: &mut State, api: &Api, keep: &[Wait], starts: &mut Vec<Start>) {
    let busy: HashSet<u64> = keep
        .iter()
        .map(|w| w.dest)
        .chain(starts.iter().map(|s| s.wait.dest))
        .collect();
    let now = Instant::now();
    let mut found: Vec<(u64, u64, u64, u64, u64)> = state
        .table
        .iter()
        .filter(|(at, e)| {
            !e.top
                && !e.compactable
                && e.flags & rtdesc::ALLOW_UPDATE == 0
                && e.built.elapsed() >= PACK_AGE
                && !(e.table != 0 && e.table_block.is_none())
                && e.visible_at.is_none_or(|t| t <= now)
                && !busy.contains(at)
                && state.sparse(e.block.slab)
        })
        .map(|(&at, e)| {
            let live = state.slabs.get(&e.block.slab).map_or(0, |s| s.live_bytes);
            (live, at, e.epoch, e.result, e.block.gpu)
        })
        .collect();
    found.sort_unstable();
    let mut moved = 0;
    for (live, at, epoch, result, from) in found {
        if moved >= PACK_PER_CALL || starts.len() >= COMPACT_PER_CALL {
            break;
        }
        let bytes = result.max(256).next_multiple_of(256);
        let Some(block) = state.take_packed(api, bytes, Some(live), false, u64::MAX) else {
            count(PACK_NOROOM, 1);
            continue;
        };
        starts.push(Start {
            wait: Wait {
                slot: u32::MAX,
                tag: 0,
                dest: at,
                epoch,
                since: now,
                stage: Stage::Size,
            },
            size: result,
            block,
            from,
            moved: true,
        });
        moved += 1;
    }
}

/// A compacting copy to start.
struct Start {
    wait: Wait,
    size: u64,
    block: Block,
    from: u64,
    /// A move out of a sparse slab ([`pack_on`]): a clone, with no slot of
    /// its own before the copy.
    moved: bool,
}

/// At the start of a call, in the list: reads what the card has written of
/// the sizes and stamps asked for. A size read of an entry that is still the
/// one it was asked of gets a block of that size (at most
/// [`COMPACT_PER_CALL`] a call) and a compacting copy into it; the entry keeps
/// the old block, which the copy reads, until a stamp after the copy is seen,
/// when the card has run it: then the entry names the new block and the old
/// one is given up (delayed, for the lists that name it). One whose entry was
/// built again, given up or replaced is dropped (a block made for it given
/// up unused).
fn compact(state: &mut State, api: &Api, list: &ID3D12GraphicsCommandList4) {
    let Some(cp) = state.compaction.as_mut() else {
        return;
    };
    if cp.waiting.is_empty() && !pack_on() {
        return;
    }
    let data = cp.data;
    let waiting = std::mem::take(&mut cp.waiting);
    let mut keep = Vec::with_capacity(waiting.len());
    let mut starts: Vec<Start> = Vec::new();
    for wait in waiting {
        if slot_word(data, wait.slot, 2) != wait.tag {
            keep.push(wait);
            continue;
        }
        if let Stage::Copy { block, size, moved } = wait.stage {
            // The copy has run: the entry, if it is still the one, is the new
            // block's.
            state.free_slot(wait.slot);
            let old = state
                .table
                .get_mut(&wait.dest)
                .filter(|e| e.epoch == wait.epoch && !e.top)
                .map(|e| {
                    e.compactable = false;
                    e.result = size;
                    std::mem::replace(&mut e.block, block)
                });
            match old {
                Some(old) if moved => {
                    count(PACK_MOVED, 1);
                    count(PACK_MOVED_BYTES, old.bytes);
                    state.release(old);
                    state.version += 1;
                }
                Some(old) => {
                    count(CP_DONE, 1);
                    count(CP_SAVED, old.bytes.saturating_sub(block.bytes));
                    state.release(old);
                    state.version += 1;
                }
                None => {
                    count(CP_DROPPED, 1);
                    state.release(block);
                }
            }
            continue;
        }
        let Some(e) = state
            .table
            .get(&wait.dest)
            .filter(|e| e.epoch == wait.epoch && e.compactable && !e.top)
        else {
            state.free_slot(wait.slot);
            count(CP_DROPPED, 1);
            continue;
        };
        let (old, result, from) = (e.block.bytes, e.result, e.block.gpu);
        let size = u64::from(slot_word(data, wait.slot, 0));
        let bytes = match pack_on() {
            true => size.max(256).next_multiple_of(256),
            false => rtdesc::block_bytes(size),
        };
        if size == 0 || size > result || bytes >= old {
            if let Some(e) = state.table.get_mut(&wait.dest) {
                e.compactable = false;
            }
            state.free_slot(wait.slot);
            count(CP_NOGAIN, 1);
            continue;
        }
        if starts.len() >= COMPACT_PER_CALL {
            keep.push(wait);
            continue;
        }
        state.settle();
        let block = match pack_on() {
            true => state.take_packed(api, bytes, None, true, old),
            false => state
                .take(api, bytes, None, true, old)
                .and_then(|b| state.adopt(b)),
        };
        match block {
            Some(block) => starts.push(Start {
                wait,
                size,
                block,
                from,
                moved: false,
            }),
            None if wait.since.elapsed() >= COMPACT_ROOM => {
                state.free_slot(wait.slot);
                count(CP_NOROOM, 1);
            }
            None => keep.push(wait),
        }
    }
    if pack_on() && starts.len() < COMPACT_PER_CALL {
        pack(state, api, &keep, &mut starts);
    }
    let pass = stamper(api);
    let mut run = None;
    let mut k = if pass.is_some() {
        starts.len() as u32
    } else {
        0
    };
    while k > 0 {
        run = state.slot_run(api, k);
        if run.is_some() {
            break;
        }
        k /= 2;
    }
    // Blocks made for copies there is no slot to ask the stamp in are given
    // up unused; those structures try again next call.
    for s in starts.split_off(k as usize) {
        state.release(s.block);
        count(CP_NOSLOT, 1);
        if !s.moved {
            keep.push(s.wait);
        }
    }
    let gpu = state.compaction.as_ref().map(|cp| cp.gpu);
    if let (Some((first, tag)), Some(pass), Some(gpu)) = (run, pass, gpu)
        && k > 0
    {
        // The builds were done before their sizes were read, and the title's
        // work recorded before the copies reads the old blocks.
        uav_barrier(list);
        for s in &starts {
            // SAFETY: an open list; the destination is a block of ours made
            // for this and not named by any entry yet, the source a
            // structure whose build the card has run (its size was read).
            unsafe {
                list.CopyRaytracingAccelerationStructure(
                    s.block.gpu,
                    s.from,
                    match s.moved {
                        true => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_CLONE,
                        false => D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
                    },
                )
            };
        }
        uav_barrier(list);
        stamp(list, pass, gpu, (1, first, k, tag));
        if let Some(cp) = state.compaction.as_ref() {
            to_cpu(cp, list, first, k);
        }
        for (i, s) in starts.drain(..).enumerate() {
            if !s.moved {
                state.free_slot(s.wait.slot);
            }
            keep.push(Wait {
                slot: first + i as u32,
                tag: tag + i as u32,
                dest: s.wait.dest,
                epoch: s.wait.epoch,
                since: s.wait.since,
                stage: Stage::Copy {
                    block: s.block,
                    size: s.size,
                    moved: s.moved,
                },
            });
        }
    }
    if let Some(cp) = state.compaction.as_mut() {
        cp.waiting.extend(keep);
    }
}

/// `VICTORY_RT_NATIVE_LATE_RECORD=1`: [`record`] writes the jobs into the
/// title list's stream of calls (`list::thin`) and the thread of ours that
/// translates the list records them there, in their place among the list's
/// calls (so before its later dispatches), instead of waiting on the title's
/// thread until that thread has caught up with the list (ab-fr1: 20 to 360
/// ms a frame "handing over the list" while structures streamed in).
fn late_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_LATE_RECORD").as_deref() == Ok("1"))
}

/// Records native builds of `jobs` (in a batch's order) at the current
/// position of the title's open list `list`.
/// Diagnostics: batches of native builds recorded so far, and how many each
/// stamped program had seen at its last dispatch ([`built_in`]). By host
/// list (st-b58r) or by the title's frame (st-b58b) none matched: the title
/// builds after its traces in a frame.
#[cfg(feature = "diagnostics")]
static BUILT_SEQ: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static BUILT_SEEN: Mutex<BTreeMap<usize, u64>> = Mutex::new(BTreeMap::new());

/// Diagnostics: whether native builds were recorded since program `key`'s
/// last dispatch (on the same queue, it may wait for them).
#[cfg(feature = "diagnostics")]
pub(crate) fn built_in(key: usize) -> bool {
    let now = BUILT_SEQ.load(Relaxed);
    let mut seen = BUILT_SEEN.lock().unwrap_or_else(|e| e.into_inner());
    seen.insert(key, now).is_some_and(|was| was != now)
}

pub fn record(list: This, jobs: Vec<Job>) {
    if jobs.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    console::seen(&jobs);
    if late_on() {
        match crate::list::thin::defer_external(list, Box::new(move |back| record_now(back, &jobs))) {
            Ok(()) => count(LATE, 1),
            Err(now) => now(list),
        }
        return;
    }
    record_now(list, &jobs);
}

fn record_now(list: This, jobs: &[Job]) {
    let Some(api) = api() else {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 4 {
            tracing::warn!(jobs = jobs.len(), "native acceleration structures: jobs before the host's DXR is there, lost");
        }
        return;
    };
    let started = crate::clock::Instant::now();
    let mut inside = None;
    let ran = crate::external::record_as(list, "port: native as build", |rec| {
        let begun = crate::clock::Instant::now();
        #[cfg(feature = "diagnostics")]
        BUILT_SEQ.fetch_add(1, Relaxed);
        let Ok(commands) = rec.commands().cast::<ID3D12GraphicsCommandList4>() else {
            tracing::warn!("native acceleration structures: the host command list has no DXR");
            return;
        };
        let (_, limit) = switches();
        let waited = crate::clock::Instant::now();
        let mut state = locked();
        count(LOCKING, waited.elapsed().as_micros() as u64);
        let swept = crate::clock::Instant::now();
        if yield_on() {
            FIRST_BUILT.get_or_init(Instant::now);
            state.yield_room();
        }
        state.sweep();
        if let Some(pool) = state.pool.as_mut() {
            pool.shrink();
        }
        crate::nativetlas::sweep();
        count(SWEEPING, swept.elapsed().as_micros() as u64);
        state.scratch.used = 0;
        if compact_on() {
            compact(&mut state, api, &commands);
        }
        let mut batch = Batch {
            armed: false,
            built: 0,
            touched: HashSet::new(),
            lookup: None,
            slots: Vec::new(),
            emits: Vec::new(),
            posts: Vec::new(),
            budget: std::env::var("VICTORY_RT_NATIVE_REHYDRATED_TRIANGLES_K")
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(2000)
                * 1000,
        };
        // Streamed-in structures put off by earlier calls, as the budget lets.
        let full = batch.budget;
        while rehydrated_mode() == Some(true)
            && let Some(n) = state
                .later
                .front()
                .filter(|(due, _)| *due <= Instant::now())
                .map(|(_, r)| streamed_triangles(r))
            && (n <= batch.budget || batch.budget == full)
            && frame_room(&mut state, n)
        {
            // One larger than the whole budget goes alone.
            batch.budget = batch.budget.max(n);
            let (_, r) = state.later.pop_front().expect("front");
            let result = streamed(&mut state, api, rec, &commands, &r, &mut batch);
            if result.is_ok()
                && let Some(e) = state.table.get_mut(&r.dest)
            {
                e.visible_at = Some(Instant::now() + VISIBLE_AFTER);
            }
            if let Err(why) = result {
                count(FAIL + why as usize, 1);
                let tries = state.later_tries.entry(r.dest).or_insert(0);
                *tries += 1;
                if matches!(why, Fail::Memory | Fail::Scratch) && *tries < AGAIN_TRIES as u8 {
                    state.later.push_back((Instant::now() + AGAIN_AFTER, r));
                } else {
                    state.later_tries.remove(&r.dest);
                    if !state.table.contains_key(&r.dest) {
                        state.note(r.dest, Seen::Failed);
                    }
                }
            } else {
                state.later_tries.remove(&r.dest);
            }
        }
        // Builds refused room before, a few a batch, while none fails.
        if native_only() && !state.again.is_empty() {
            let now = Instant::now();
            let mut due: Vec<u64> = state
                .again
                .iter()
                .filter(|(_, (when, ..))| *when <= now)
                .map(|(&at, _)| at)
                .collect();
            due.sort_unstable();
            due.truncate(AGAIN_PER_BATCH);
            for at in due {
                let Some((_, b, tries)) = state.again.remove(&at) else {
                    continue;
                };
                // Built since, or no longer asked for.
                if state.table.contains_key(&at) {
                    continue;
                }
                match one(&mut state, api, rec, &commands, &b, &mut batch, false) {
                    Ok(()) => count(AGAIN, 1),
                    Err(why) => {
                        count(FAIL + why as usize, 1);
                        if matches!(why, Fail::Memory | Fail::Scratch) && tries + 1 < AGAIN_TRIES {
                            state.again.insert(at, (now + AGAIN_AFTER, b, tries + 1));
                        }
                        break;
                    }
                }
            }
        }
        if marks_on() {
            state.tend_marks(&commands);
        }
        if rebuild_on() && !state.rebuilds.is_empty() {
            rebuild_parked(&mut state, api, &commands, &mut batch);
        }
        for job in jobs {
            if native_only()
                && let Job::Bottom(Build { dest, .. }) | Job::Rehydrated(Rehydrated { dest, .. }) = job
            {
                state.again.remove(dest);
            }
            match job {
                // No console structure to walk again from a record.
                _ if native_only() => {}
                Job::Bottom(b) if b.source == 0 => remember(
                    &mut state,
                    Rehydrated {
                        dest: b.dest,
                        flags: b.flags,
                        size: 0,
                        geometries: b.geometries.clone(),
                        backed: false,
                        delayed: false,
                    },
                ),
                Job::Rehydrated(r) => remember(&mut state, r.clone()),
                _ => {}
            }
            if batch.built >= limit {
                count(LIMITED, 1);
                continue;
            }
            let done = match job {
                Job::Bottom(b) => one(&mut state, api, rec, &commands, b, &mut batch, false),
                Job::Top(t) => top(&mut state, api, rec, &commands, t, &mut batch),
                Job::Rehydrated(r) => streamed(&mut state, api, rec, &commands, r, &mut batch),
                Job::Copy(c) => copy(&mut state, api, &commands, c, &mut batch),
            };
            batch.built += usize::from(done.is_ok() && matches!(job, Job::Top(_)));
            if let Err(why) = done {
                static SAID: AtomicU64 = AtomicU64::new(0);
                if !matches!(why, Fail::Format | Fail::Address) && SAID.fetch_add(1, Relaxed) < 24 {
                    let what = match job {
                        Job::Bottom(b) => format!("build {:#x} ({} geometries, source {:#x})", b.dest, b.geometries.len(), b.source),
                        Job::Top(t) => format!("top {:#x} ({} instances)", t.dest, t.count),
                        Job::Rehydrated(r) => format!("rehydrate {:#x}", r.dest),
                        Job::Copy(c) => format!("copy {:#x}<-{:#x} mode {}", c.dest, c.source, c.mode),
                    };
                    tracing::info!(why = FAILS[why as usize], what, "native acceleration structures: a job failed");
                }
                count(FAIL + why as usize, 1);
                if let Job::Top(t) = job {
                    crate::nativetlas::failed(t.dest);
                }
                if let Job::Bottom(Build { dest, .. }) | Job::Rehydrated(Rehydrated { dest, .. }) =
                    job
                {
                    // What stood there before is not what the title built
                    // now: with the host's structures alone it goes.
                    if native_only()
                        && let Some(old) = state.table.remove(dest)
                    {
                        state.version += 1;
                        state.discard(old);
                    }
                    if !state.table.contains_key(dest) {
                        state.note(*dest, Seen::Failed);
                    }
                }
                if native_only()
                    && matches!(why, Fail::Memory | Fail::Scratch)
                    && let Job::Bottom(b) = job
                    && b.source == 0
                {
                    state.again.insert(
                        b.dest,
                        (
                            Instant::now() + AGAIN_AFTER,
                            Build {
                                dest: b.dest,
                                source: 0,
                                flags: b.flags,
                                geometries: b.geometries.clone(),
                                posts: Vec::new(),
                            },
                            0,
                        ),
                    );
                }
            }
        }
        if batch.armed {
            uav_barrier(&commands);
        }
        if !batch.posts.is_empty() {
            answer_posts(&commands, &batch.posts);
        }
        if compact_on() && compact_updated() {
            stayed_asks(&mut state, &mut batch.emits);
        }
        if !batch.emits.is_empty() {
            ask_sizes(&mut state, api, &commands, &batch.emits);
        }
        if !batch.slots.is_empty() {
            copy_results(&state, &commands, &batch.slots);
        }
        inside = Some(begun);
    });
    // The list was not one of ours to record into: the jobs are lost (a
    // structure the title names later is never seen).
    if ran.is_none() {
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let dests: Vec<String> = jobs
                .iter()
                .take(6)
                .map(|j| match j {
                    Job::Bottom(b) => format!("build {:#x}", b.dest),
                    Job::Top(t) => format!("top {:#x}", t.dest),
                    Job::Rehydrated(r) => format!("rehydrate {:#x}", r.dest),
                    Job::Copy(c) => format!("copy {:#x}<-{:#x}", c.dest, c.source),
                })
                .collect();
            tracing::warn!(jobs = jobs.len(), ?dests, "native acceleration structures: jobs on a list not recorded here, lost");
        }
    }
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
    poll(&mut locked());
    check_samples();
    compare_bounds();
    let s: Vec<f64> = STATS
        .iter()
        .map(|s| s.swap(0, Relaxed) as f64 / frames)
        .collect();
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    #[cfg(feature = "diagnostics")]
    console::census(&locked());
    {
        let state = locked();
        let width = |r: &ID3D12Resource| {
            // SAFETY: a live resource.
            unsafe { r.GetDesc() }.Width
        };
        let slabs: u64 = state.slabs.values().map(|s| s.size).sum();
        let retired: u64 = state.retired.iter().map(|r| r.2).sum();
        let tables: u64 = state.tables.slabs.values().map(|s| s.size).sum();
        let pool = state.pool.as_ref().map_or(0, |p| p.limit);
        let scratch = state.scratch.buffer.as_ref().map_or(0, |b| width(&b.0));
        let instances: u64 = state.instances.values().map(|i| width(&i.0)).sum();
        let sanitized = state.sanitized.as_ref().map_or(0, |s| width(&s.0));
        let tops_own: u64 = state
            .tops_own
            .values()
            .map(|t| width(&t.0) + width(&t.3))
            .sum();
        let work = state.work.as_ref().map_or(0, |w| w.size)
            + state.work_retired.iter().map(|w| width(&w.1)).sum::<u64>();
        let small = state.results.as_ref().map_or(0, |r| width(&r.buffer))
            + state.compaction.as_ref().map_or(0, |c| width(&c.buffer));
        let all = slabs + retired + tables + pool + scratch + instances + sanitized + tops_own + work + small;
        tracing::info!(
            "native acceleration structures' card memory: {:.0} MB in all: {:.0} MB structure slabs ({:.0} MB of blocks in use), {:.0} MB slabs let go and waiting, {:.0} MB leaf table slabs, {:.0} MB positions' pool ({:.0} MB in use), {:.0} MB scratch, {:.0} MB instance tables ({}), {:.0} MB sanitized triangles, {:.0} MB top level structures of their own, {:.0} MB extraction memory, {:.1} MB results and compaction sizes; since the last line the card refused {} allocations for want of memory, {} of them host textures",
            mb(all),
            mb(slabs),
            mb(state.in_use),
            mb(retired),
            mb(tables),
            mb(pool),
            mb(state.pool.as_ref().map_or(0, |p| p.used)),
            mb(scratch),
            mb(instances),
            state.instances.len(),
            mb(sanitized),
            mb(tops_own),
            mb(work),
            mb(small),
            crate::residency::OUT_OF_MEMORY.swap(0, Relaxed),
            crate::residency::NO_TEXTURE.swap(0, Relaxed),
        );
        // What keeps sparse slabs from emptying: the live bytes in them by
        // why a structure is not moved out ([`pack`]).
        let mut kinds = [0u64; 6];
        // All structures: top level, updated, still to compact, compacted
        // or built at their size, and the rest (with ALLOW_COMPACTION from
        // the title but updated too: the title compacts those, we do not).
        let mut all = [0u64; 5];
        // Of the updatable: bytes built or updated within 2 s, and the
        // others' (they stay: what compacting them could save).
        let mut updatable = [0u64; 2];
        for e in state.table.values() {
            if !e.top && e.flags & rtdesc::ALLOW_UPDATE != 0 {
                updatable[usize::from(e.built.elapsed() >= Duration::from_secs(2))] += e.block.bytes;
            }
            let i = if e.top {
                0
            } else if e.flags & rtdesc::ALLOW_UPDATE != 0 {
                if e.flags & rtdesc::ALLOW_COMPACTION != 0 { 4 } else { 1 }
            } else if e.compactable {
                2
            } else {
                3
            };
            all[i] += e.block.bytes;
        }
        if yield_on() {
            let t = YIELD_TOTALS.each_ref().map(|c| c.load(Relaxed));
            tracing::info!(
                "native structures for targets since the start: {} yields gave up {} structures ({} MB, {} slabs), {} dropped early, {} pressures begun, {} pool steps held back; given up and built again {} within a second, {} in 1-5 s, {} in 5-30 s, {} later",
                t[0],
                t[1],
                t[2] >> 20,
                t[3],
                t[4],
                t[5],
                t[6],
                t[7],
                t[8],
                t[9],
                t[10],
            );
            let parked: u64 = state.parked.values().map(|p| p.pool.1).sum();
            tracing::info!(
                "native structures parked since the start: {} parked, {} given up for good after {} s unnamed, {} not parked for room; {} instances read named a parked one; {} built again ({} thousand triangles), {} failed, {} times the frame's budget was spent; now {} parked ({} MB of the pool), {} to build",
                t[PARKED - YIELDS],
                t[PARK_EXPIRED - YIELDS],
                PARK_KEEP.as_secs(),
                t[PARK_FULL - YIELDS],
                t[MISSING_PARKED - YIELDS],
                t[REBUILT_PARKED - YIELDS],
                t[REBUILT_TRIANGLES - YIELDS] / 1000,
                t[REBUILD_FAILED - YIELDS],
                t[REBUILD_LATER - YIELDS],
                state.parked.len(),
                parked >> 20,
                state.rebuilds.len(),
            );
            if marks_on() {
                tracing::info!(
                    "native structure marks since the start: {} reads, {} structures named in them, {} parked ones put to build again, {} times given out anew; {} marks given out",
                    t[MARKS_READS - YIELDS],
                    t[MARKS_NAMED - YIELDS],
                    t[MARKS_PARKED - YIELDS],
                    t[MARKS_RESET - YIELDS],
                    state.mark_ids.len(),
                );
            }
            if group_on() {
                tracing::info!(
                    "native slabs emptied by grouping since the start: {} slabs, {} MB of cold structures given up, {} named structures parked to build again elsewhere",
                    t[GROUP_SLABS - YIELDS],
                    t[GROUP_COLD_BYTES - YIELDS] >> 20,
                    t[GROUP_HOT - YIELDS],
                );
            }
        }
        tracing::info!(
            "native structures by kind: {:.0} MB top level, {:.0} MB updated, {:.0} MB updated and compactable by the title's flags, {:.0} MB still to compact, {:.0} MB compacted or not to be; of the updated {:.0} MB built or updated within 2 s, {:.0} MB longer ago",
            mb(all[0]),
            mb(all[1]),
            mb(all[4]),
            mb(all[2]),
            mb(all[3]),
            mb(updatable[0]),
            mb(updatable[1]),
        );
        for e in state.table.values() {
            if !state.sparse(e.block.slab) {
                continue;
            }
            let kind = if e.top {
                0
            } else if e.flags & rtdesc::ALLOW_UPDATE != 0 {
                1
            } else if e.compactable {
                2
            } else if e.built.elapsed() < PACK_AGE {
                3
            } else if e.table != 0 && e.table_block.is_none() {
                4
            } else {
                5
            };
            kinds[kind] += e.block.bytes;
        }
        let sparse = state.slabs.keys().filter(|&&id| state.sparse(id)).count();
        let sparse_size: u64 = state
            .slabs
            .values()
            .filter(|s| s.live_bytes <= s.size / 100 * pack_sparse())
            .map(|s| s.size)
            .sum();
        tracing::info!(
            "native structure slabs at most {}% full: {} of {} ({:.0} MB); in them {:.0} MB top level, {:.0} MB updated, {:.0} MB still to compact, {:.0} MB built less than {} s ago, {:.0} MB with a table and no block of it, {:.0} MB movable",
            pack_sparse(),
            sparse,
            state.slabs.len(),
            mb(sparse_size),
            mb(kinds[0]),
            mb(kinds[1]),
            mb(kinds[2]),
            mb(kinds[3]),
            PACK_AGE.as_secs(),
            mb(kinds[4]),
            mb(kinds[5]),
        );
    }
    let (structures, tops, held, retired, high, in_use, free, slabs, largest) = {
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
            state
                .table
                .values()
                .map(|e| e.block.bytes)
                .max()
                .unwrap_or(0),
        )
    };
    let fails: Vec<String> = FAILS
        .iter()
        .enumerate()
        .map(|(i, name)| format!("{:.1} {name}", s[FAIL + i]))
        .collect();
    let ms = |i: usize| s[i] / 1000.0;
    {
        let (pool, later, again) = {
            let st = locked();
            let pool = st.pool.as_ref().map_or("not made".to_string(), |p| {
                format!(
                    "{:.0} of {:.0} MB in use ({:.0} MB with memory), most {:.0} MB",
                    mb(p.used),
                    mb(p.size),
                    mb(p.limit),
                    mb(p.high)
                )
            });
            (pool, st.later.len(), st.again.len())
        };
        tracing::info!(
            "native acceleration structures alone per frame: {:.1} streamed-in built from geometry, {:.1} transforms copied at the call, {:.1} compacted sizes answered, {:.1} console headers written, {:.1} sampled instances with flags 0xf0 and {:.1} with mask 0, {:.1} compacted as the title compacts, {:.1} streamed-in put off ({} waiting), {:.1} structures without room in the positions' pool, {:.2} cloned after the title's copies, {:.1} refused room and built again ({} waiting), {:.1} copies of structures still to be built, {:.1} free blocks split, {:.1} buffers the card refused and {:.1} not asked for after a refusal, {:.1} moved out of sparse slabs ({:.2} MB) and {:.1} with no room to move to, {:.2} steps the positions' pool grew and {:.2} it shrank, {:.1} free blocks joined and {:.2} MB given back to slabs' unused ends, {:.1} batches recorded by the list's own thread, {:.2} slabs handed to the host's retirement, {:.1} geometries indexed and {:.2} MB of the positions' pool asked for against {:.2} MB as three positions a triangle, {:.1} updatable structures asked their compacted size once they stayed; yields for targets {:.2} ({:.1} structures, {:.2} MB, {:.2} slabs), {:.1} dropped early, {:.2} pressures begun, {:.2} pool steps held back; given up and built again {:.2} within a second, {:.2} in 1-5 s, {:.2} in 5-30 s, {:.2} later; pool {}",
            s[RH_GEOMETRY],
            s[TRANSFORMS],
            s[POSTS],
            s[HEADERS],
            s[TOP_XFLAGS],
            s[TOP_MASK0],
            s[COMPACTED_REAL],
            s[DEFERRED],
            later,
            s[POOL_FULL],
            s[FOLLOWED],
            s[AGAIN],
            again,
            s[PENDING_COPIED],
            s[SPLIT],
            s[REFUSED],
            s[REFUSED_SKIPPED],
            s[PACK_MOVED],
            s[PACK_MOVED_BYTES] / (1 << 20) as f64,
            s[PACK_NOROOM],
            s[POOL_GREW],
            s[POOL_SHRANK],
            s[COALESCED],
            s[UNUSED_AGAIN] / (1 << 20) as f64,
            s[LATE],
            s[RETIRED_SOON],
            s[INDEXED],
            s[POOL_ASKED] / (1 << 20) as f64,
            s[POOL_PLAIN] / (1 << 20) as f64,
            s[STAYED_ASKED],
            s[YIELDS],
            s[YIELD_EVICTED],
            s[YIELD_BYTES] / (1 << 20) as f64,
            s[YIELD_SLABS],
            s[YIELD_EARLY],
            s[PRESSURES],
            s[YIELD_HELD_BACK],
            s[REBUILT[0]],
            s[REBUILT[1]],
            s[REBUILT[2]],
            s[REBUILT[3]],
            pool,
        );
    }
    tracing::info!(
        "native acceleration structures per frame: {:.1} bottom built in {:.1} batches ({:.1} updates, {:.1} in a block of their own, {:.1} moved, {:.1} left out by the limit; {:.1} geometries, {:.0} triangles), {:.2} MB results built, {:.2} MB scratch, {:.1} KB scratch asked for in vain; {:.2} ms recording in all, of which {:.2} handing over the list, {:.2} translating addresses, {:.2} asking sizes, {:.2} in the host's build calls, {:.2} waiting for our lock, {:.2} sweeping, {:.2} making the instance table, {:.2} placing blocks, {:.2} decoding triangles (of the translating); {:.2} ms the caller reading descriptions, of which {:.2} asking about pages and {:.2} copying {:.0} KB; failed: {}; held: {structures} bottom and {tops} top level structures, {:.0} MB in use, {:.0} MB free in {slabs} slabs of {:.0} MB, {:.0} MB let go and waiting, high water {:.0} MB; {:.0} KB a structure on average, the largest {:.1} MB; freed per frame: {:.1} on rebuild into a bigger block, {:.1} unused for the keep time, {:.1} given up for room, {:.1} moved out of a sparse slab",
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
        ms(LOCKING),
        ms(SWEEPING),
        ms(LOOKING),
        ms(PLACING),
        ms(DECODE_GEOMETRY),
        ms(DECODING),
        ms(READ_QUERY),
        ms(READ_COPY),
        s[READ_BYTES] / 1024.0,
        fails.join(", "),
        mb(in_use),
        mb(free),
        mb(held),
        mb(retired),
        mb(high),
        in_use as f64 / 1024.0 / (structures + tops).max(1) as f64,
        mb(largest),
        s[MOVED],
        s[EXPIRED],
        s[EVICTED],
        s[COMPACTED],
    );
    if compact_on() {
        let (waiting, copying, tables, table_slabs, table_free, compactable) = {
            let state = locked();
            let waiting = state
                .compaction
                .as_ref()
                .map_or(&[][..], |c| &c.waiting[..]);
            (
                waiting.len(),
                waiting
                    .iter()
                    .filter(|w| matches!(w.stage, Stage::Copy { .. }))
                    .count(),
                state.tables.in_use,
                state.tables.slabs.len(),
                state
                    .tables
                    .free
                    .iter()
                    .map(|(b, v)| b * v.len() as u64)
                    .sum::<u64>(),
                state
                    .table
                    .values()
                    .filter(|e| !e.top && e.compactable)
                    .count(),
            )
        };
        tracing::info!(
            "native acceleration structures per frame, compaction: {:.1} sizes asked for, {:.2} compacted ({:.2} MB saved), {:.2} dropped (built again, given up or replaced), {:.2} would not shrink, {:.2} given up for want of room, {:.2} not asked for want of a slot; pending: {waiting} ({copying} copying), {compactable} structures still to compact; leaf tables: {:.2} MB in use, {:.2} MB free in {table_slabs} slabs",
            s[CP_ASKED],
            s[CP_DONE],
            s[CP_SAVED] / (1 << 20) as f64,
            s[CP_DROPPED],
            s[CP_NOGAIN],
            s[CP_NOROOM],
            s[CP_NOSLOT],
            mb(tables),
            mb(table_free),
        );
    }
    if s[RH_BUILT] != 0.0
        || s[RH_GEOMETRY] != 0.0
        || s[RH_LEAVES] != 0.0
        || s[FAIL + 6] != 0.0
        || s[FAIL + 7] != 0.0
    {
        let (work, high) = {
            let state = locked();
            (state.work.as_ref().map_or(0, |w| w.size), state.work_high)
        };
        tracing::info!(
            "native acceleration structures per frame, streamed in: {:.1} from their geometry, {:.1} by the walk ({:.0} triangles asked for, {:.2} MB native results, {:.2} MB tables, {:.2} MB of vertices extracted); the card found {:.0} leaves ({:.2} structures empty and dropped, {:.2} cut short by depth, {:.0} over capacity, {:.1} bad pointers, {:.1} odd ids, {:.1} past the title's ids, {:.1} instances or procedural nodes left out); {:.2} ms recording, of which {:.2} the extraction steps; extraction memory {:.0} MB held, {:.0} MB at most",
            s[RH_GEOMETRY],
            s[RH_BUILT],
            s[RH_TRIANGLES],
            s[RH_RESULT] / (1 << 20) as f64,
            s[RH_TABLE] / (1 << 20) as f64,
            s[RH_VERTICES] / (1 << 20) as f64,
            s[RH_LEAVES],
            s[RH_EMPTY],
            s[RH_DEEP],
            s[RH_OVER],
            s[RH_BAD],
            s[RH_ODD],
            s[RH_UNPLACED],
            s[RH_SKIPPED],
            ms(RH_CPU),
            ms(EXTRACTING),
            mb(work),
            mb(high),
        );
    }
    if s[TOPS] != 0.0 || s[TOP_INSTANCES] != 0.0 {
        let (missing, near) = {
            let mut state = locked();
            let missing = std::mem::take(&mut state.missing);
            let cover: Vec<String> = state
                .cover
                .iter()
                .map(|(d, (n, all))| format!("{d:#x}: {n}/{all}"))
                .collect();
            tracing::info!(
                "native acceleration structures, top level structures read: instances with a native structure of those not blank, at the last build read: {}",
                cover.join(", ")
            );
            state.cover.clear();
            // How far past the nearest structure of the table below each:
            // an address inside a structure we know.
            let near: Vec<String> = missing
                .iter()
                .map(|&m| {
                    state
                        .table
                        .keys()
                        .filter(|&&k| k <= m)
                        .max()
                        .map_or("none".into(), |&k| format!("{:#x}", m - k))
                })
                .collect();
            (missing, near)
        };
        tracing::info!(
            "native acceleration structures per frame, top level: {:.1} built, {:.0} instances ({:.0} read from the title's CPU view, one top level build in eight: {:.0} of them with a native structure, {:.0} with none written yet, {:.0} with a structure we have no native one of: {:.0} never seen, {:.0} given up, {:.0} failed, {:.0} copied from none; {:.2} walked again from their record, {:.2} other levels of detail walked), {:.2} MB results; copies: {:.2} compactions followed, {:.2} clones, {:.2} of structures we have none of, {:.2} other; missing e.g. {:x?} (past the nearest below: {:?})",
            s[TOPS],
            s[TOP_INSTANCES],
            s[TOP_READ],
            s[TOP_NATIVE],
            s[TOP_BLANK],
            s[TOP_READ] - s[TOP_NATIVE] - s[TOP_BLANK],
            s[TOP_NEVER],
            s[TOP_GONE],
            s[TOP_FAILED],
            s[TOP_COPIED],
            s[WALKED_AGAIN],
            s[LODS_WALKED],
            s[TOP_RESULT] / (1 << 20) as f64,
            s[COPY_MOVED],
            s[COPY_CLONED],
            s[COPY_MISSED],
            s[COPY_OTHER],
            missing,
            near,
        );
    }
}

/// Diagnostics: where the title's own structure memory lies, by pool of
/// title memory (`crate::um::home`), for keeping pools that hold only dead
/// console structures off the card with the host's structures alone.
#[cfg(feature = "diagnostics")]
mod console {
    use super::{Job, State};
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Mutex;

    /// Console structures by address: their bytes as far as known, whether
    /// a top level one, and how the size was found (0 the title's, 1 the gap
    /// to the next result of its batch, 2 none: the host structure's).
    static SEEN: Mutex<Option<HashMap<u64, (u64, bool, u8)>>> = Mutex::new(None);

    /// The largest gap between two results of a batch taken as the first's
    /// size.
    const GAP: u64 = 32 << 20;

    pub(super) fn seen(jobs: &[Job]) {
        let mut guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let map = guard.get_or_insert_with(HashMap::new);
        let mut results: Vec<(u64, bool)> = Vec::new();
        for job in jobs {
            match job {
                Job::Bottom(b) => results.push((b.dest, false)),
                Job::Top(t) => results.push((t.dest, true)),
                Job::Rehydrated(r) => {
                    let known = (r.size > 0).then_some((r.size, 0)).unwrap_or((0, 2));
                    map.insert(r.dest, (known.0, false, known.1));
                }
                Job::Copy(c) => {
                    let from = map.get(&c.source).copied().unwrap_or((0, false, 2));
                    // A compaction's destination has the size the title was
                    // told (the host structure's): sized at the census.
                    let how = if c.mode == 1 { 2 } else { from.2 };
                    map.insert(c.dest, (if how == 2 { 0 } else { from.0 }, from.1, how));
                }
            }
        }
        results.sort_unstable();
        for (i, &(dest, top)) in results.iter().enumerate() {
            let gap = results.get(i + 1).map(|n| n.0 - dest).filter(|&g| g > 0 && g <= GAP);
            match gap {
                Some(g) => {
                    map.insert(dest, (g, top, 1));
                }
                None => {
                    map.entry(dest).or_insert((0, top, 2));
                }
            }
        }
    }

    /// One line every 5 s: per pool, the console structures' MB (those the
    /// host still has a structure for), sized how, and whether the pool is
    /// on the card.
    pub(super) fn census(state: &State) {
        static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
        {
            let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
            if last.is_some_and(|t| t.elapsed().as_secs() < 5) {
                return;
            }
            *last = Some(std::time::Instant::now());
        }
        let guard = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let Some(map) = guard.as_ref() else { return };
        // pool -> (vram, bytes by how [title, gap, host], structures)
        let mut pools: BTreeMap<u32, (bool, [u64; 3], u64)> = BTreeMap::new();
        let mut homeless = (0u64, 0u64);
        for (&at, e) in &state.table {
            // A batch's results need not lie end to end, and a streamed-in
            // structure's size may be in other units (st-pk1: 4.5 GB of gaps
            // and 25 TB of the title's sizes): sizes past twice the host
            // structure's are taken as the host structure's.
            let (bytes, how) = match map.get(&at) {
                Some(&(b, _, h)) if h < 2 && b <= 2 * e.result.max(64 << 10) => (b, h as usize),
                _ => (e.result, 2),
            };
            match crate::um::home(at as usize) {
                Some(h) => {
                    let p = pools.entry(h.pool).or_insert((h.vram, [0; 3], 0));
                    p.0 |= h.vram;
                    p.1[how] += bytes;
                    p.2 += 1;
                }
                None => {
                    homeless.0 += bytes;
                    homeless.1 += 1;
                }
            }
        }
        let mb = |b: u64| b as f64 / (1 << 20) as f64;
        let (mut card, mut ram) = (0u64, 0u64);
        let each: Vec<String> = pools
            .iter()
            .map(|(id, (vram, b, n))| {
                let all = b.iter().sum::<u64>();
                if *vram {
                    card += all;
                } else {
                    ram += all;
                }
                format!(
                    "pool {id} {}: {:.1} MB in {n} ({:.1} the title's size, {:.1} batch gaps, {:.1} host sizes)",
                    if *vram { "card" } else { "RAM" },
                    mb(all),
                    mb(b[0]),
                    mb(b[1]),
                    mb(b[2])
                )
            })
            .collect();
        tracing::info!(
            "console acceleration structures in title memory (those with a host structure): {:.0} MB in pools on the card, {:.0} MB in pools in RAM, {:.1} MB in {} outside title memory; the title's builder is {}; {}",
            mb(card),
            mb(ram),
            mb(homeless.0),
            homeless.1,
            if super::native_only() { "not called (host structures alone)" } else { "called" },
            each.join("; ")
        );
    }
}
