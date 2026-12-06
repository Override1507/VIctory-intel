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
}

#[derive(Default)]
pub(crate) struct Study {
    textures: Vec<usize>,
    /// Resource, memory start and end.
    buffers: Vec<(usize, u64, u64)>,
    all: bool,
    /// Operations since the last wait asked for.
    ops: u32,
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
}

static COUNTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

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
    }

    /// The list ends.
    pub(crate) fn end(&mut self) {
        if self.pending() {
            count(C::LeftAtEnd);
        }
        self.clear();
    }

    /// A draw or dispatch reaching `a`.
    pub(crate) fn op(&mut self, a: &Access) {
        count(C::Ops);
        self.ops += 1;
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
}
