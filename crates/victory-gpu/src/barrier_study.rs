//! How many of the title's waits a list would need if each were recorded
//! only in front of the first draw or dispatch that touches what it names
//! (diagnostics, `VICTORY_BARRIER_STUDY=1`; nothing recorded changes).
//!
//! Today every barrier group that waits becomes one global wait for every
//! shader before it, although the title names the buffers and textures
//! each barrier is for. Waits held back until an operation touches one of
//! them would let the operations in between overlap with what ran before.
//! The study keeps, per list, the resources named by waits not yet
//! "recorded", and for each later operation checks what it reads and
//! writes: its table views (resources), the memory of its constant
//! buffers and root views (address ranges), and whether it reaches memory
//! through raw addresses or views the host cannot tell (then any named
//! buffer counts as touched, any named texture too for views it cannot
//! tell). The first operation that touches one records the wait.
//!
//! Beside it, the dependency graph of each list: an operation depends on an
//! earlier one of the list when one writes what the other reads or writes
//! (resources of views; buffer memory written through views against
//! constant, vertex, index and root view memory; raw-address stores and
//! stores through views the host cannot tell against everything). Its level
//! is one more than the deepest earlier operation it depends on; copies and
//! indirect executions wait for all. The line compares the deepest level
//! with the steps the title's waits make (groups of operations between two
//! waits): how much independent work runs one chain after another.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the study runs.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BARRIER_STUDY").is_some_and(|v| v == "1"))
}

/// A named texture, a named buffer (resource, then the byte range of its
/// memory the barrier names) or every resource.
pub(crate) const NAME_TEXTURE: u64 = 1;
pub(crate) const NAME_BUFFER: u64 = 2;
pub(crate) const NAME_ALL: u64 = 3;

/// What an operation reaches.
#[derive(Default)]
pub(crate) struct Access {
    /// Resources of its views (textures and buffers).
    pub(crate) resources: Vec<usize>,
    /// Memory of its constant buffers, vertex and index buffers.
    pub(crate) ranges: Vec<(u64, u64)>,
    /// Addresses of its root views: each reaches only the buffer its
    /// address is in.
    pub(crate) rooted: Vec<u64>,
    /// Memory through raw addresses (flat or global loads and stores).
    pub(crate) raw: bool,
    /// Views the host cannot tell (heap-indexed, or a table slot without a
    /// view it knows).
    pub(crate) unknown: bool,
    /// Resources it writes (unordered views of a program that stores,
    /// render targets, depth).
    pub(crate) written: Vec<usize>,
    /// Memory of the buffers among them.
    pub(crate) written_ranges: Vec<(u64, u64)>,
    /// Stores through raw addresses, root views or views the host cannot
    /// tell.
    pub(crate) raw_writes: bool,
}

/// An operation of the graph and its level.
struct Node {
    level: u32,
    a: Access,
}

/// Why an operation is one level deeper than another.
#[derive(Clone, Copy)]
enum Dep {
    RawWrite,
    BufferMemory,
    Unknown,
    Resource,
}

fn overlaps(written: &[(u64, u64)], b: &Access) -> bool {
    written.iter().any(|&(lo, hi)| {
        b.ranges.iter().any(|&(blo, bhi)| blo < hi && lo < bhi)
            || b.rooted.iter().any(|&at| lo <= at && at < hi)
    })
}

/// Whether `d` depends on the earlier `p`, and why.
fn depends(p: &Access, d: &Access) -> Option<Dep> {
    if p.raw_writes || d.raw_writes {
        return Some(Dep::RawWrite);
    }
    if (!p.written_ranges.is_empty() && (d.raw || overlaps(&p.written_ranges, d)))
        || (!d.written_ranges.is_empty() && (p.raw || overlaps(&d.written_ranges, p)))
    {
        return Some(Dep::BufferMemory);
    }
    if (!p.written.is_empty() && d.unknown) || (!d.written.is_empty() && p.unknown) {
        return Some(Dep::Unknown);
    }
    if p.written.iter().any(|r| d.resources.contains(r))
        || d.written.iter().any(|r| p.resources.contains(r))
    {
        return Some(Dep::Resource);
    }
    None
}

/// Operations of a list the graph keeps; older ones count as depended on.
const WINDOW: usize = 384;

#[derive(Default)]
pub(crate) struct Study {
    textures: Vec<usize>,
    /// Resource, memory start and end.
    buffers: Vec<(usize, u64, u64)>,
    all: bool,
    /// Operations since the last wait asked for.
    ops: u32,
    nodes: std::collections::VecDeque<Node>,
    /// The level every later operation is at least at.
    floor: u32,
    deepest: u32,
    /// Groups of operations between the title's waits, and whether the
    /// current one has any.
    steps: u32,
    in_step: bool,
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum C {
    Asked,
    AskedEmpty,
    AskedOld,
    Ops,
    OpsFree,
    ForAll,
    ForTexture,
    ForTextureUnknown,
    ForBufferView,
    ForBufferRange,
    ForBufferRaw,
    ForBufferUnknown,
    ForSync,
    LeftAtEnd,
    Named,
    Depth,
    Steps,
    Lists,
    DepRaw,
    DepBuffer,
    DepUnknown,
    DepResource,
    DepNone,
}

static COUNTS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];

fn count(c: C) {
    COUNTS[c as usize].fetch_add(1, Relaxed);
}

impl Study {
    fn pending(&self) -> bool {
        self.all || !self.textures.is_empty() || !self.buffers.is_empty()
    }

    fn clear(&mut self) {
        self.textures.clear();
        self.buffers.clear();
        self.all = false;
    }

    /// A barrier group (or old-style barrier) that waits, with the names
    /// [`crate::waits::names`] gave (none: every resource).
    pub(crate) fn asked(&mut self, names: &[u64], old: bool) {
        count(if old { C::AskedOld } else { C::Asked });
        self.in_step = false;
        if self.ops == 0 && self.pending() {
            count(C::AskedEmpty);
        }
        self.ops = 0;
        if names.is_empty() {
            self.all = true;
        }
        for name in names.chunks_exact(4) {
            COUNTS[C::Named as usize].fetch_add(1, Relaxed);
            match name[0] {
                NAME_TEXTURE => self.textures.push(name[1] as usize),
                NAME_BUFFER => self.buffers.push((name[1] as usize, name[2], name[3])),
                _ => self.all = true,
            }
        }
        if self.textures.len() + self.buffers.len() > 4096 {
            self.all = true;
        }
    }

    /// Something that waits for all before it, whatever the title asked
    /// (copies, transitions, the host's own passes).
    pub(crate) fn sync(&mut self) {
        if self.pending() {
            count(C::ForSync);
        }
        self.clear();
        self.in_step = false;
        self.floor = self.deepest;
    }

    /// The list ends.
    pub(crate) fn end(&mut self) {
        if self.pending() {
            count(C::LeftAtEnd);
        }
        self.clear();
        if self.steps > 0 {
            COUNTS[C::Depth as usize].fetch_add(u64::from(self.deepest), Relaxed);
            COUNTS[C::Steps as usize].fetch_add(u64::from(self.steps), Relaxed);
            count(C::Lists);
        }
        self.nodes.clear();
        (self.floor, self.deepest, self.steps, self.in_step) = (0, 0, 0, false);
    }

    /// The operation's place in the list's dependency graph.
    fn graph(&mut self, a: Access) {
        if !self.in_step {
            self.steps += 1;
            self.in_step = true;
        }
        let mut level = self.floor;
        let mut why = None;
        for n in &self.nodes {
            if n.level >= level
                && let Some(d) = depends(&n.a, &a)
            {
                level = n.level;
                why = Some(d);
            }
        }
        let level = level + 1;
        count(match why {
            Some(Dep::RawWrite) => C::DepRaw,
            Some(Dep::BufferMemory) => C::DepBuffer,
            Some(Dep::Unknown) => C::DepUnknown,
            Some(Dep::Resource) => C::DepResource,
            None => C::DepNone,
        });
        self.deepest = self.deepest.max(level);
        if self.nodes.len() == WINDOW
            && let Some(old) = self.nodes.pop_front()
        {
            self.floor = self.floor.max(old.level);
        }
        self.nodes.push_back(Node { level, a });
    }

    /// A draw or dispatch reaching `a`.
    pub(crate) fn op(&mut self, a: Access) {
        count(C::Ops);
        self.ops += 1;
        self.held(&a);
        self.graph(a);
    }

    fn held(&mut self, a: &Access) {
        if !self.pending() {
            return;
        }
        let why = if self.all {
            Some(C::ForAll)
        } else if self.textures.iter().any(|t| a.resources.contains(t)) {
            Some(C::ForTexture)
        } else if !self.textures.is_empty() && a.unknown {
            Some(C::ForTextureUnknown)
        } else if self.buffers.iter().any(|(r, ..)| a.resources.contains(r)) {
            Some(C::ForBufferView)
        } else if self.buffers.iter().any(|&(_, lo, hi)| {
            a.ranges.iter().any(|&(alo, ahi)| alo < hi && lo < ahi)
                || a.rooted.iter().any(|&at| lo <= at && at < hi)
        }) {
            Some(C::ForBufferRange)
        } else if !self.buffers.is_empty() && a.raw {
            Some(C::ForBufferRaw)
        } else if !self.buffers.is_empty() && a.unknown {
            Some(C::ForBufferUnknown)
        } else {
            None
        };
        match why {
            Some(why) => {
                count(why);
                self.clear();
            }
            None => count(C::OpsFree),
        }
    }
}

/// With the frame line: the study's counts per frame over `frames`.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let c = COUNTS
        .each_ref()
        .map(|c| c.swap(0, Relaxed) as f64 / frames);
    if c[C::Ops as usize] == 0.0 {
        return;
    }
    let recorded: f64 = [
        C::ForAll,
        C::ForTexture,
        C::ForTextureUnknown,
        C::ForBufferView,
        C::ForBufferRange,
        C::ForBufferRaw,
        C::ForBufferUnknown,
    ]
    .iter()
    .map(|&w| c[w as usize])
    .sum();
    tracing::info!(
        "barrier study per frame: {:.0} waits asked ({:.0} old-style, {:.0} with nothing between, {:.0} names), {:.0} draws and dispatches; held back to the first that touches what they name: {:.0} waits recorded in front of an operation (global {:.0}, texture {:.0}, texture maybe by an unknown view {:.0}, buffer view {:.0}, buffer memory {:.0}, buffer maybe by raw address {:.0}, buffer maybe by an unknown view {:.0}), {:.0} at a sync anyway, {:.0} left at the list's end; {:.0} operations ran past a held wait",
        c[C::Asked as usize] + c[C::AskedOld as usize],
        c[C::AskedOld as usize],
        c[C::AskedEmpty as usize],
        c[C::Named as usize],
        c[C::Ops as usize],
        recorded,
        c[C::ForAll as usize],
        c[C::ForTexture as usize],
        c[C::ForTextureUnknown as usize],
        c[C::ForBufferView as usize],
        c[C::ForBufferRange as usize],
        c[C::ForBufferRaw as usize],
        c[C::ForBufferUnknown as usize],
        c[C::ForSync as usize],
        c[C::LeftAtEnd as usize],
        c[C::OpsFree as usize],
    );
    tracing::info!(
        "dependency graph per frame: {:.0} lists, {:.0} steps between the title's waits, {:.0} levels deep at most (sum over lists); an operation's deepest dependency: none {:.0}, raw-address store {:.0}, buffer memory {:.0}, view not known {:.0}, a resource {:.0}",
        c[C::Lists as usize],
        c[C::Steps as usize],
        c[C::Depth as usize],
        c[C::DepNone as usize],
        c[C::DepRaw as usize],
        c[C::DepBuffer as usize],
        c[C::DepUnknown as usize],
        c[C::DepResource as usize],
    );
}
