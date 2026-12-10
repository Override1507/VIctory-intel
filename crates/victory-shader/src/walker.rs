//! The Xbox compiler's inline ray query, recognised in console GFX10 code.
//!
//! A DXR inline ray query compiles to an emulated traversal: a per-lane loop
//! around `image_bvh64_intersect_ray` with its own stack, the instance
//! transform and the title's candidate code. This module finds each such loop
//! in the SSA form ([`crate::ir`]) and extracts a [`Trace`]: what the loop
//! traces (the ray registers, the structure view, the instance mask), the
//! *candidate region* (where a triangle candidate is accepted or not, and
//! the merge into the committed hit), which registers carry the committed
//! hit, and which node fields the program reads through its pointers. A later
//! step replaces a loop by a native ray query; this module analyses only.
//!
//! The template (read in `f22a76fc`):
//!
//! - One node test per loop. Its address operands: the 64-bit node pointer
//!   (`(structure base >> 3) + pointer`), the extent, the origin, direction
//!   and inverse direction. Its descriptor is the constants `0, 1<<31, -1,
//!   0x890003ff`. Result: hit distance numerator and denominator, then the I
//!   and J barycentric numerators.
//! - The kind register is `pointer & 7` (0-3 triangle, 4/5 box, 6 instance).
//! - Node bytes 48..63 are loaded for non-box nodes: a triangle's +48 dword
//!   (bit 0 opaque, bit 7 second triangle, bits 8+ geometry index) or an
//!   instance's ID, mask (byte 3), contribution and flags.
//! - The instance mask test is one of `v_and_b32 (mask << 24), node48` (a
//!   literal, or `s_lshl_b32 / v_lshlrev_b32 (r, 24)` of a loop invariant
//!   register), `node48 >> n` or `node48 > 2^n - 1` with n in 24..31 (the
//!   compiler drops the clear low bits of a constant mask).
//! - The candidate region starts with `s_mov_b32 sX, exec_lo` (`s_mov_b64` in
//!   wave64), `v_cmpx_gt_u32 exec_lo, 4, kind` and ends at `s_mov_b32 exec_lo, sX`:
//!   triangle distance and barycentrics from the result, the range, cull and
//!   opaque tests, the title's candidate code, then the accept merge
//!   (`v_cmp_eq_u32 vcc, -1, accept` and a `v_cndmask_b32` per committed
//!   value) and the moves of the merged values into the committed registers.
//!   Other shapes of the commit: a `v_cndmask_b32` on a compare of the title's
//!   own code (the old value is `d` itself or moved back), or, without title
//!   code, plain writes of the candidate values by the accepted lanes. The
//!   ray flags register is the one the cull test `bfe_i32(flags, 2, 2)`
//!   reads; without the opaque test every triangle is opaque.
//! - Registers are shared between lanes: a read in an else block (`s_andn2
//!   exec, saved, exec`) sees the value from before the then side, whatever
//!   the then side wrote. Reads after the loop may be shared with other
//!   traversals (`Trace::after_views`).
//! - Node fields are read with `global_load_dword` at `((p >> 3) << 6)` plus
//!   a structure base: the top level base for an instance node, the bottom
//!   level base (instance +60, shifted left by 8) for a triangle node.
//!
//! The 32-bit form ([`Nodes::Bits32`], [`bvh32`], read in `a1b20bc4`) walks
//! with `image_bvh_intersect_ray` and one pointer for the whole wave: two
//! nested loops, the outer at the top level and the inner in the instance's
//! bottom level structure. It is one [`Trace`] for the outer loop.

use std::cell::RefCell;
use std::rc::Rc;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::gfx10::{Fields, Instruction, Operand};
use crate::ir::{Block, Exit, Inst, Program, Reg, Value as Ssa};
use crate::raytrace::View;

mod bvh32;

/// Which node test the loop is built on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nodes {
    /// `image_bvh64_intersect_ray`: one loop per ray, the instance level and
    /// the bottom level in the same loop.
    Bits64,
    /// `image_bvh_intersect_ray`: one node pointer for the wave, the top
    /// level loop around the bottom level loop; see [`Trace`].
    Bits32,
}

/// What a committed register holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Value {
    /// Hit distance (numerator times the reciprocal of the denominator).
    T,
    /// The facing value: 0xfe or 0xff, xor the geometry's flag bit.
    Facing,
    /// The triangle (leaf) node pointer.
    Leaf,
    /// The instance node pointer.
    Instance,
    BaryI,
    BaryJ,
}

/// A node field the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Field {
    /// Instance +48: instance ID (low 24 bits), mask (top byte).
    InstanceId,
    /// Instance +52: contribution (low 24 bits), flags (top byte).
    Contribution,
    /// Instance +60: bottom level base in 256-byte units.
    BlasBase,
    /// Instance +0x70: instance index.
    InstanceIndex,
    /// Triangle node +48: geometry index << 8 | flags.
    Geometry,
    /// Triangle node +52 + 4k, k the triangle in the node: primitive index.
    Primitive,
    /// Triangle node +60: the byte per triangle that says which of the
    /// node's vertices barycentrics I and J weigh.
    Selector,
    /// Bottom level structure +60: the vertices' scale exponents (a dword
    /// that is not negative: none).
    BlasScale,
    /// Three dwords of the triangle node's vertices, at an offset the
    /// program computes (12 bytes a vertex) from the selector.
    Vertex,
    /// Four dwords of an instance node at +0, +16 or +32: that row of the
    /// instance's object-to-world matrix.
    ObjectToWorld(u8),
    Other(i32),
}

/// The ray inclusion mask against the instances' mask byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mask {
    /// A literal in the code.
    Const(u8),
    /// A register (SGPR or VGPR) whose low byte is the mask, loop invariant;
    /// the code shifts it up by 24 before the test.
    Reg(Reg),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Recipe {
    pub loops: Vec<Trace>,
}

/// A traversal loop and what a native ray query needs of it.
///
/// For [`Nodes::Bits32`] the loop is the outer (top level) one, which holds
/// the inner (bottom level) loop. Where a field means something else there,
/// its doc says so.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Trace {
    pub form: Nodes,
    /// The instruction before the header that the recipe replaces by its
    /// jump: the preheader's `s_branch` into the header (64-bit form), or
    /// the one that falls through into it (32-bit form: an `s_nop`, or the
    /// preheader's last instruction, one word and plain, which the recipe's
    /// code then runs a copy of).
    pub entry: usize,
    /// Block offsets: the loop's header, its one entry (the preheader) and
    /// its one exit. 32-bit form: the preheader falls through into the
    /// header (no `s_branch`; see `entry`); the exit is the one block every
    /// way out of the loop reaches (the loop's own exits are blocks of one
    /// `s_branch`).
    pub header: usize,
    pub entry_from: usize,
    pub exit: usize,
    /// The node test whose result is the candidate, and its first result
    /// VGPR (distance numerator, denominator, I and J numerators). 32-bit
    /// form: the bottom level test; the top level test is `top_test`.
    pub test: usize,
    pub result: u8,
    /// 32-bit form: the top level node test.
    pub top_test: Option<usize>,
    /// VGPRs of the test's operands (their values at the loop entry are the
    /// ray's). 32-bit form: of the top level test.
    pub extent: u8,
    pub origin: [u8; 3],
    pub direction: [u8; 3],
    /// The TLAS the loop starts at.
    pub view: View,
    pub mask: Mask,
    /// The node pointer register, the kind register (`pointer & 7`), the
    /// register of the +48 dword and the ray flags register. 32-bit form:
    /// the bottom level pointer, the kind register the region opens on
    /// (`pointer & 7`), the triangle node's +48 dword (opacity bit 0; no
    /// instance word, the instance's is read into SGPRs) and the VGPR with
    /// the instance's flag bits the cull and opaque tests read.
    pub pointer: u8,
    pub kind: u8,
    pub node48: u8,
    pub flags: u8,
    /// Whether the region tests triangles for opacity; without the test the
    /// compiler took every triangle as opaque.
    pub opaque_test: bool,
    /// The opacity bits (instance flags bits 4-5, as the test reads them) where
    /// the loop's instance step sets them to a constant: 1 force opaque, 2
    /// force non-opaque (every triangle goes to the region), 0 by the
    /// triangle's flag; `None` where they come from the instance.
    pub opacity: Option<u8>,
    /// The ray's minimum distance register, `None` when it is 0.
    pub tmin: Option<u8>,
    /// Candidate region `[start, end)` in bytes.
    pub region: std::ops::Range<usize>,
    /// The accept flag (0 or -1), `None` if the region has no merge. 32-bit
    /// form: always `None`: the compiler reuses the accept register for the
    /// merged instance pointer, and a candidate is accepted where the
    /// committed distance changed (the region's range test makes it a
    /// strictly closer one).
    pub accept: Option<u8>,
    /// Committed register and what it holds.
    pub committed: Vec<(u8, Value)>,
    /// Candidate pointer registers.
    pub leaf: u8,
    /// The candidate instance pointer: a VGPR, or in the 32-bit form the
    /// SGPR of the top level pointer (one instance for the whole wave); the
    /// recipe sets it to a non-null stand-in before the region.
    pub instance: Reg,
    pub region_loads: Vec<(usize, Field)>,
    pub after_loads: Vec<(usize, Field)>,
    /// The views the bases of the after loads come from: `view`, and more
    /// when the code after the loop is shared with other traversals (the
    /// base is then that of the traversal the lane came from).
    pub after_views: Vec<View>,
    /// VGPRs the region reads that it did not write.
    pub region_inputs: Vec<u8>,
    /// Of those, the ones that carry a value around the loop and are not
    /// otherwise named (the title's trackers).
    pub trackers: Vec<u8>,
    /// Of those, the ones defined before the loop and not changed in it
    /// (inputs of the title's code).
    pub invariants: Vec<u8>,
    /// VGPRs the region writes that something after it reads.
    pub region_outputs: Vec<u8>,
    /// VGPRs read after the exit that hold a value from the loop.
    pub live_out: Vec<u8>,
    /// The iteration limit flag (-1 when the loop gave up). 32-bit form:
    /// `None`; the console's limit (65535 node tests) ends a lane like a hit
    /// without committing one, and the native query has no limit.
    pub abort_flag: Option<u8>,
    /// 32-bit form: a lane's search ends at its first accepted candidate
    /// (opaque or the region's), as with the ray flag
    /// `ACCEPT_FIRST_HIT_AND_END_SEARCH`; the committed distance is that
    /// hit's, not the closest. Always `false` for the 64-bit form, where the
    /// loop keeps searching for a closer one.
    pub first_hit: bool,
    /// 32-bit form: the ray flags the loop starts with, a constant (the
    /// instance flags are the only ones the region sees); `None` for the
    /// 64-bit form (not analysed).
    pub ray_flags: Option<u32>,
}

/// Every traversal loop of the program, each recognised or why not.
pub fn loops(insts: &[Instruction], p: &Program) -> Vec<Result<Trace, String>> {
    let tests: Vec<usize> = insts
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
        .map(|i| i.offset)
        .collect();
    if tests.is_empty() {
        return Vec::new();
    }
    let cx = Cx::new(p);
    let all = find_loops(p);
    // A loop of 32-bit node tests that holds another is the outer one of a
    // 32-bit traversal; the inner one is reported with it.
    let wide = |l: &Loop| {
        l.tests
            .iter()
            .all(|&(b, i)| p.blocks[b].insts[i].name() == "image_bvh_intersect_ray")
    };
    let inside = |o: &Loop, l: &Loop| o.header != l.header && o.body.is_subset(&l.body);
    let mut out: Vec<Result<Trace, String>> = all
        .iter()
        .filter(|o| !all.iter().any(|l| inside(o, l) && wide(l)))
        .map(|l| {
            let nested: Vec<&Loop> = all.iter().filter(|o| inside(o, l)).collect();
            let res = match nested.as_slice() {
                [] => analyse(&cx, l, &all),
                [inner] if wide(l) => bvh32::analyse(&cx, insts, l, inner, &all),
                _ if wide(l) => Err("contains several traversal loops".into()),
                _ => Err("contains another traversal loop".into()),
            };
            res.map_err(|e| format!("loop at {:#x}: {e}", p.blocks[l.header].offset))
        })
        .collect();
    for t in tests {
        let inside = all.iter().any(|l| {
            l.tests
                .iter()
                .any(|&(b, i)| p.blocks[b].insts[i].machine.offset == t)
        });
        if !inside {
            out.push(Err(format!("node test at {t:#x} is in no loop")));
        }
    }
    out
}

/// The program's traversal loops, all of them recognised, else the first
/// reason.
pub fn recipe(insts: &[Instruction], p: &Program) -> Result<Recipe, String> {
    let all = loops(insts, p);
    if all.is_empty() {
        return Err("no node test".into());
    }
    let loops = all.into_iter().collect::<Result<Vec<_>, _>>()?;
    Ok(Recipe { loops })
}

struct Loop {
    header: usize,
    body: BTreeSet<usize>,
    entries: Vec<usize>,
    exits: BTreeSet<usize>,
    /// (block, index) of every node test in the body.
    tests: Vec<(usize, usize)>,
}

/// The loops that contain a node test: natural loops by back edges in
/// reverse postorder.
fn find_loops(p: &Program) -> Vec<Loop> {
    let n = p.blocks.len();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        rpo[b] = k;
    }
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for &h in &order {
        let latches: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| rpo[q] != usize::MAX && rpo[q] >= rpo[h])
            .collect();
        if latches.is_empty() || !seen.insert(h) {
            continue;
        }
        let mut body: BTreeSet<usize> = [h].into();
        let mut work = latches;
        while let Some(b) = work.pop() {
            if body.insert(b) {
                work.extend(
                    p.blocks[b]
                        .preds
                        .iter()
                        .copied()
                        .filter(|&q| rpo[q] != usize::MAX),
                );
            }
        }
        let tests: Vec<(usize, usize)> = body
            .iter()
            .flat_map(|&b| {
                p.blocks[b]
                    .insts
                    .iter()
                    .enumerate()
                    .filter(|(_, i)| i.name().starts_with("image_bvh"))
                    .map(move |(k, _)| (b, k))
            })
            .collect();
        if tests.is_empty() {
            continue;
        }
        let exits: BTreeSet<usize> = body
            .iter()
            .flat_map(|&b| p.blocks[b].exit.successors())
            .filter(|s| !body.contains(s))
            .collect();
        let entries: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|q| !body.contains(q))
            .collect();
        out.push(Loop {
            header: h,
            body,
            entries,
            exits,
            tests,
        });
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Def {
    Inst(usize, usize),
    Phi(usize, usize),
}

impl Def {
    fn block(self) -> usize {
        match self {
            Def::Inst(b, _) | Def::Phi(b, _) => b,
        }
    }
}

/// A source operand: a constant or the SSA value it reads.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Src {
    C(u32),
    V(Ssa),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
enum Role {
    Leaf,
    Instance,
}

/// One term of a symbolic 32-bit address.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Atom {
    /// A node pointer register.
    Ptr(Role),
    /// `pointer >> 3`.
    Shr3(Role),
    /// `pointer & 7`.
    Low3(Role),
    /// `(pointer >> 3) << 6`.
    Node(Role),
    /// `(pointer & 7) * 4` (the triangle's slot).
    Slot4(Role),
    /// The top level structure's base (low dword, 256-byte aligned).
    Tlas,
    /// The dword at this offset of an instance node.
    Loaded(i32),
    /// That dword shifted left by 8.
    LoadedShl8(i32),
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct Lin {
    atoms: Vec<Atom>,
    c: u32,
}

impl Lin {
    fn konst(c: u32) -> Lin {
        Lin {
            atoms: Vec::new(),
            c,
        }
    }
    fn atom(a: Atom) -> Lin {
        Lin {
            atoms: vec![a],
            c: 0,
        }
    }
    fn add(&self, o: &Lin) -> Lin {
        let mut atoms = self.atoms.clone();
        atoms.extend(&o.atoms);
        atoms.sort();
        Lin {
            atoms,
            c: self.c.wrapping_add(o.c),
        }
    }
}

struct Cx<'a> {
    p: &'a Program,
    defs: HashMap<Ssa, Def>,
    /// Machine offset to (block, index).
    loc: HashMap<usize, (usize, usize)>,
}

/// The instructions that run before an else block, under the exec of its
/// then side: the lanes of the else block do not run them.
struct Then {
    /// Instruction ranges `(block, from, to)`.
    ranges: Vec<(usize, usize, usize)>,
}

impl Then {
    fn contains(&self, b: usize, i: usize) -> bool {
        self.ranges.iter().any(|&(rb, lo, hi)| rb == b && (lo..hi).contains(&i))
    }
}

fn reg_of(op: &Operand) -> Option<Reg> {
    match *op {
        Operand::Scalar { code, .. } if code != crate::gfx10::NULL => Some(Reg::S(code)),
        Operand::Vector { reg, .. } => Some(Reg::V(reg)),
        _ => None,
    }
}

fn const_bits(c: u8) -> Option<u32> {
    Some(match c {
        128..=192 => u32::from(c) - 128,
        193..=208 => (192 - i32::from(c)) as u32,
        240 => 0.5f32.to_bits(),
        241 => (-0.5f32).to_bits(),
        242 => 1.0f32.to_bits(),
        243 => (-1.0f32).to_bits(),
        244 => 2.0f32.to_bits(),
        245 => (-2.0f32).to_bits(),
        246 => 4.0f32.to_bits(),
        247 => (-4.0f32).to_bits(),
        _ => return None,
    })
}

/// The operands an instruction reads, in order, for the forms the analysis
/// looks at.
fn ops(inst: &Inst) -> &[Operand] {
    match &inst.fields {
        Fields::Valu(v) => &v.src,
        Fields::Sop { src, .. } => src,
        _ => &[],
    }
}

/// A VALU instruction without modifiers that change what its operands mean.
fn plain(inst: &Inst) -> bool {
    match &inst.fields {
        Fields::Valu(v) => {
            v.abs == 0
                && v.neg == 0
                && v.opsel == 0
                && !v.clamp
                && v.omod == 0
                && v.sdwa.is_none()
                && v.dpp.is_none()
        }
        Fields::Sop { .. } => true,
        _ => false,
    }
}

/// VGPRs named as source operands.
fn explicit_v(inst: &Inst) -> HashSet<u8> {
    let mut s = HashSet::new();
    let mut add = |op: &Operand| {
        if let Operand::Vector { reg, dwords } = *op {
            for i in 0..dwords {
                s.insert(reg + i);
            }
        }
    };
    let name = inst.name();
    let stores = name.contains("store") || name.contains("atomic");
    match &inst.fields {
        Fields::Valu(v) => v.src.iter().for_each(&mut add),
        Fields::Flat {
            addr, data, saddr, ..
        } => {
            addr.iter().for_each(&mut add);
            data.iter().for_each(&mut add);
            saddr.iter().for_each(&mut add);
        }
        Fields::Ds { addr, data, .. } => {
            addr.iter().for_each(&mut add);
            data.iter().for_each(&mut add);
        }
        Fields::Buffer { data, addr, .. } => {
            add(addr);
            if stores {
                data.iter().for_each(&mut add);
            }
        }
        Fields::Image { data, addr, .. } => {
            addr.iter().for_each(&mut add);
            if stores {
                add(data);
            }
        }
        _ => {}
    }
    s
}

/// The registers an instruction really reads: its reads, without the old
/// value of a VGPR it only overwrites.
fn eff_reads(inst: &Inst) -> Vec<(Reg, Ssa)> {
    let ex = explicit_v(inst);
    inst.reads
        .iter()
        .copied()
        .filter(|(r, _)| match r {
            Reg::V(n) => ex.contains(n) || inst.write(*r).is_none(),
            _ => true,
        })
        .collect()
}

fn is_mem_read(name: &str) -> bool {
    name.contains("_load")
        || name.starts_with("ds_read")
        || name.ends_with("_rtn")
        || name.starts_with("image_sample")
        || name.starts_with("image_gather")
}

fn is_flat_load(name: &str) -> bool {
    name.starts_with("global_load_") || name.starts_with("flat_load_")
}

fn is_write_effect(name: &str) -> bool {
    name.contains("store")
        || name.contains("atomic")
        || name.starts_with("ds_write")
        || name.starts_with("ds_wrxchg")
        || name.starts_with("exp")
        || name.starts_with("s_barrier")
        || name.starts_with("s_sendmsg")
}

impl<'a> Cx<'a> {
    fn new(p: &'a Program) -> Self {
        let mut defs = HashMap::new();
        let mut loc = HashMap::new();
        for (b, blk) in p.blocks.iter().enumerate() {
            for (i, ph) in blk.phis.iter().enumerate() {
                defs.insert(ph.value, Def::Phi(b, i));
            }
            for (i, inst) in blk.insts.iter().enumerate() {
                loc.insert(inst.machine.offset, (b, i));
                for (_, v) in &inst.writes {
                    defs.insert(*v, Def::Inst(b, i));
                }
            }
        }
        Cx { p, defs, loc }
    }

    fn inst(&self, b: usize, i: usize) -> &'a Inst {
        &self.p.blocks[b].insts[i]
    }

    fn def_inst(&self, v: Ssa) -> Option<(&'a Inst, usize, usize)> {
        match self.defs.get(&v)? {
            Def::Inst(b, i) => Some((self.inst(*b, *i), *b, *i)),
            Def::Phi(..) => None,
        }
    }

    /// The register a value was written to.
    fn reg_written(inst: &Inst, v: Ssa) -> Option<Reg> {
        inst.writes.iter().find(|w| w.1 == v).map(|w| w.0)
    }

    /// The value through trivial phis and plain copies.
    fn through(&self, mut v: Ssa) -> Ssa {
        for _ in 0..64 {
            match self.defs.get(&v) {
                Some(&Def::Phi(b, i)) => {
                    let ph = &self.p.blocks[b].phis[i];
                    let mut it = ph.args.iter().copied().filter(|&a| a != v);
                    match it.next() {
                        Some(f) if it.all(|a| a == f) => v = f,
                        _ => return v,
                    }
                }
                Some(&Def::Inst(b, i)) => {
                    let inst = self.inst(b, i);
                    let copy = matches!(inst.name(), "v_mov_b32" | "s_mov_b32") && plain(inst);
                    let from = copy
                        .then(|| ops(inst).first().and_then(reg_of))
                        .flatten()
                        .and_then(|r| inst.read(r));
                    match from {
                        Some(f) => v = f,
                        None => return v,
                    }
                }
                None => return v,
            }
        }
        v
    }

    fn same(&self, a: Ssa, b: Ssa) -> bool {
        a == b || self.through(a) == self.through(b)
    }

    /// The views a `base >> 8` value (a pair's low dword) can come from:
    /// through merges (a cycle adds nothing) and `v_readfirstlane_b32`, every
    /// one of them.
    fn views_of(&self, v: Ssa, depth: u32) -> Option<Vec<View>> {
        self.views_seen(v, depth, &mut HashSet::new())
            .filter(|v| !v.is_empty())
    }

    fn views_seen(&self, v: Ssa, depth: u32, seen: &mut HashSet<Ssa>) -> Option<Vec<View>> {
        if depth > 16 {
            return None;
        }
        let v = self.through(v);
        if !seen.insert(v) {
            return Some(Vec::new());
        }
        if let Some(&Def::Phi(b, i)) = self.defs.get(&v) {
            let args = &self.p.blocks[b].phis[i].args;
            let mut out: Vec<View> = Vec::new();
            for &a in args.iter().filter(|&&a| a != v) {
                for x in self.views_seen(a, depth + 1, seen)? {
                    if !out.contains(&x) {
                        out.push(x);
                    }
                }
            }
            return Some(out);
        }
        if let Some((inst, ..)) = self.def_inst(v)
            && inst.name() == "v_readfirstlane_b32"
            && let Some(src) = self.src_val(inst, 0)
        {
            return self.views_seen(src, depth + 1, seen);
        }
        self.view_of(v).ok().map(|x| vec![x])
    }

    /// The SGPR an else (`s_andn2_b32 exec, saved, exec`) takes the saved
    /// exec from.
    fn else_saved(first: &Inst) -> Option<u8> {
        match &first.fields {
            Fields::Sop {
                dst: Some(Operand::Scalar { code: 126, .. }),
                src,
                ..
            } if matches!(first.name(), "s_andn2_b32" | "s_andn2_b64") => match src.as_slice() {
                [Operand::Scalar { code, .. }, Operand::Scalar { code: 126, .. }] => Some(*code),
                _ => None,
            },
            _ => None,
        }
    }

    /// The then side of the else that the instruction `(rb, ri)` is under,
    /// found on a straight line of blocks back from it.
    fn then_of(&self, rb: usize, ri: usize) -> Option<Then> {
        let blocks = &self.p.blocks;
        let restore_of = |i: &Inst| -> Option<u8> {
            match &i.fields {
                Fields::Sop { dst: Some(Operand::Scalar { code: 126, .. }), src, .. }
                    if matches!(i.name(), "s_mov_b32" | "s_mov_b64") =>
                {
                    match src.as_slice() {
                        [Operand::Scalar { code, .. }] => Some(*code),
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        let (mut b, mut hi) = (rb, ri);
        let mut restored: Vec<u8> = Vec::new();
        let (eb, ek, saved) = 'find: loop {
            for k in (0..hi).rev() {
                let i = &blocks[b].insts[k];
                if let Some(s) = Self::else_saved(i) {
                    break 'find (b, k, s);
                }
                restored.extend(restore_of(i));
            }
            if blocks[b].preds.len() != 1 || b == blocks[b].preds[0] {
                return None;
            }
            b = blocks[b].preds[0];
            hi = blocks[b].insts.len();
            if restored.len() > 64 {
                return None;
            }
        };
        // The reader must not be past the else side's end.
        if restored.contains(&saved) {
            return None;
        }
        let writes_saved = |i: &Inst| i.write(Reg::S(saved)).is_some();
        let mut ranges = Vec::new();
        let mut opener = false;
        let mut seen: HashSet<usize> = HashSet::new();
        let mut work: Vec<(usize, usize)> = vec![(eb, ek)];
        while let Some((q, hi)) = work.pop() {
            match blocks[q].insts[..hi].iter().rposition(writes_saved) {
                Some(w) => {
                    ranges.push((q, w + 1, hi));
                    opener = true;
                }
                None => {
                    ranges.push((q, 0, hi));
                    for &pq in &blocks[q].preds {
                        if seen.insert(pq) {
                            work.push((pq, blocks[pq].insts.len()));
                        }
                    }
                }
            }
            if ranges.len() > 256 {
                return None;
            }
        }
        opener.then_some(Then { ranges })
    }

    /// For a phi at the entry of an else block (`s_andn2_b32 exec, saved,
    /// exec`), the value arriving along the edge that skips the then side.
    /// The lanes that run the else side did not run the then side, which
    /// writes only its own lanes, so the value they hold is the one from
    /// before it.
    fn else_arg(&self, v: Ssa) -> Option<Ssa> {
        let Some(&Def::Phi(b, i)) = self.defs.get(&v) else {
            return None;
        };
        let blk = &self.p.blocks[b];
        Self::else_saved(blk.insts.first()?)?;
        let skips: Vec<usize> = (0..blk.preds.len())
            .filter(|&k| {
                matches!(self.p.blocks[blk.preds[k]].exit, Exit::Branch { taken, .. } if taken == b)
            })
            .collect();
        match skips.as_slice() {
            [k] if blk.preds.len() == 2 => Some(blk.phis[i].args[*k]),
            _ => None,
        }
    }

    /// Source operand `k` of a VALU or SOP instruction.
    fn src(&self, inst: &Inst, k: usize) -> Option<Src> {
        let op = ops(inst).get(k)?;
        match op {
            Operand::Const(c) => const_bits(*c).map(Src::C),
            Operand::Literal(l) => Some(Src::C(*l)),
            Operand::Scalar { .. } | Operand::Vector { .. } => {
                Some(Src::V(inst.read(reg_of(op)?)?))
            }
            _ => None,
        }
    }

    fn konst(&self, v: Ssa) -> Option<u32> {
        let v = self.through(v);
        let (inst, _, _) = self.def_inst(v)?;
        if !plain(inst) {
            return None;
        }
        let c = match self.src(inst, 0)? {
            Src::C(c) => c,
            Src::V(_) => return None,
        };
        match inst.name() {
            "v_mov_b32" | "s_mov_b32" => Some(c),
            "s_brev_b32" => Some(c.reverse_bits()),
            _ => None,
        }
    }

    fn src_const(&self, inst: &Inst, k: usize) -> Option<u32> {
        match self.src(inst, k)? {
            Src::C(c) => Some(c),
            Src::V(v) => self.konst(v),
        }
    }

    fn src_val(&self, inst: &Inst, k: usize) -> Option<Ssa> {
        match self.src(inst, k)? {
            Src::V(v) => Some(v),
            Src::C(_) => None,
        }
    }

    /// The defining instruction of a value, through copies and trivial phis.
    fn def_of(&self, v: Ssa) -> Option<&'a Inst> {
        self.def_inst(self.through(v)).map(|d| d.0)
    }

    /// A `v_readlane_b32` of the first active lane (`s_ff1_i32_b32`) of a VGPR
    /// the same block filled from an SGPR with the same exec mask: the SGPR's
    /// value.
    fn broadcast(&self, v: Ssa) -> Option<Ssa> {
        let (rl, rb, ri) = self.def_inst(self.through(v))?;
        if rl.name() != "v_readlane_b32" {
            return None;
        }
        let lane = self.def_of(self.src_val(rl, 1)?)?;
        if lane.name() != "s_ff1_i32_b32" {
            return None;
        }
        let vec = self.src_val(rl, 0)?;
        let (mov, mb, mi) = self.def_inst(vec)?;
        let from_sgpr = mov.name() == "v_mov_b32"
            && plain(mov)
            && matches!(ops(mov), [Operand::Scalar { .. }]);
        let quiet = (mi + 1..ri).all(|k| self.inst(rb, k).write(Reg::S(126)).is_none());
        (from_sgpr && mb == rb && mi < ri && quiet).then(|| self.through(vec))
    }

    /// The view a base register (in 256-byte units) was made from.
    fn view_of(&self, v: Ssa) -> Result<View, String> {
        let no = |s: &str| format!("structure base: {s}");
        let v = self.through(v);
        let v = self.broadcast(v).map_or(v, |u| self.through(u));
        let (shr, _, _) = self.def_inst(v).ok_or_else(|| no("not an instruction"))?;
        if shr.name() != "s_lshr_b64" || self.src_const(shr, 1) != Some(8) {
            return Err(no(&format!("made by {}", shr.name())));
        }
        let Some(Operand::Scalar { code: pair, .. }) = ops(shr).first().copied() else {
            return Err(no("shift of no SGPR pair"));
        };
        let lo = self.through(shr.read(Reg::S(pair)).ok_or_else(|| no("no low dword"))?);
        let hi = shr
            .read(Reg::S(pair + 1))
            .ok_or_else(|| no("no high dword"))?;
        let (and, _, _) = self.def_inst(self.through(hi)).ok_or_else(|| no("high dword"))?;
        // Masked to the address's 16 bits, or the view's dword as it is (the
        // native query masks it: the view's high bits are no address).
        let hi_src = if and.name() == "s_and_b32" && self.src_const(and, 1) == Some(0xffff) {
            self.src_val(and, 0).ok_or_else(|| no("high dword source"))?
        } else if and.name().starts_with("s_load_dword") {
            hi
        } else {
            return Err(no("high dword is not masked to 16 bits"));
        };
        let (load, ..) = self.def_inst(lo).ok_or_else(|| no("view not loaded"))?;
        let (hload, ..) = self
            .def_inst(self.through(hi_src))
            .ok_or_else(|| no("view not loaded"))?;
        let Fields::Smem {
            data: Some(Operand::Scalar { code: first, dwords }),
            base: Operand::Scalar { code: table, .. },
            offset,
            ..
        } = &load.fields
        else {
            return Err(no("view is not an SMEM load"));
        };
        if !load.name().starts_with("s_load_dword")
            || *dwords < 2
            || load.machine.offset != hload.machine.offset
            || Self::reg_written(load, lo) != Some(Reg::S(*first))
        {
            return Err(no("view dwords do not come from one load"));
        }
        Ok(View {
            registers: *first,
            table: *table,
            offset: *offset,
        })
    }

    /// Symbolic low dword of an address value.
    fn eval(&self, v: Ssa, ctx: &Eval, depth: u32) -> Option<Lin> {
        if depth > 24 {
            return None;
        }
        let v = self.through(v);
        if let Some(r) = ctx.memo.borrow().get(&v) {
            return r.clone();
        }
        // A cycle through phis evaluates to nothing.
        ctx.memo.borrow_mut().insert(v, None);
        let r = self.eval_new(v, ctx, depth);
        ctx.memo.borrow_mut().insert(v, r.clone());
        r
    }

    fn eval_new(&self, v: Ssa, ctx: &Eval, depth: u32) -> Option<Lin> {
        if let Some(&r) = ctx.roots.get(&v) {
            return Some(Lin::atom(Atom::Ptr(r)));
        }
        // A write of the then side leaves the else lanes' old value.
        let then = ctx.then.borrow().clone();
        if let (Some(t), Some(&Def::Inst(b, i))) = (then, self.defs.get(&v))
            && t.contains(b, i)
        {
            let inst = self.inst(b, i);
            if let Some(Reg::V(n)) = Self::reg_written(inst, v) {
                return self.eval(inst.read(Reg::V(n))?, ctx, depth + 1);
            }
        }
        if let Some(c) = self.konst(v) {
            return Some(Lin::konst(c));
        }
        if let Some(a) = self.else_arg(v) {
            return self.eval(a, ctx, depth + 1);
        }
        // A merge of paths that all give the same address.
        if let Some(&Def::Phi(b, i)) = self.defs.get(&v) {
            let mut args = self.p.blocks[b].phis[i].args.iter().filter(|&&a| a != v);
            let first = self.eval(*args.next()?, ctx, depth + 1)?;
            return args
                .all(|&a| self.eval(a, ctx, depth + 1).as_ref() == Some(&first))
                .then_some(first);
        }
        let (inst, _, _) = self.def_inst(v)?;
        let name = inst.name();
        let sub = |k: usize| -> Option<Lin> {
            match self.src(inst, k)? {
                Src::C(c) => Some(Lin::konst(c)),
                Src::V(x) => self.eval(x, ctx, depth + 1),
            }
        };
        if is_flat_load(name) {
            let Fields::Flat {
                dst: Some(Operand::Vector { reg: d, .. }),
                addr: Some(Operand::Vector { reg: a, .. }),
                offset,
                ..
            } = &inst.fields
            else {
                return None;
            };
            let Some(Reg::V(w)) = Self::reg_written(inst, v) else {
                return None;
            };
            let lin = self.eval(inst.read(Reg::V(*a))?, ctx, depth + 1)?;
            let off = lin.c.wrapping_add(i32::from(*offset) as u32) as i32 + 4 * i32::from(w - d);
            return (lin.atoms == [Atom::Node(Role::Instance), Atom::Tlas])
                .then(|| Lin::atom(Atom::Loaded(off)));
        }
        if name.starts_with("s_load_dword") {
            // A dword of an instance node, read into SGPRs.
            let Fields::Smem {
                data: Some(Operand::Scalar { code: d, .. }),
                base: Operand::Scalar { code: b, .. },
                offset,
                soffset,
                ..
            } = &inst.fields
            else {
                return None;
            };
            if !matches!(soffset, Operand::Scalar { code: crate::gfx10::NULL, .. } | Operand::Const(128)) {
                return None;
            }
            let Some(Reg::S(w)) = Self::reg_written(inst, v) else {
                return None;
            };
            let lin = self.eval(inst.read(Reg::S(*b))?, ctx, depth + 1)?;
            let off = lin.c.wrapping_add(*offset as u32) as i32 + 4 * i32::from(w - d);
            return (lin.atoms == [Atom::Node(Role::Instance), Atom::Tlas])
                .then(|| Lin::atom(Atom::Loaded(off)));
        }
        if !plain(inst) {
            return None;
        }
        match name {
            "v_readfirstlane_b32" => self.eval(self.src_val(inst, 0)?, ctx, depth + 1),
            "s_lshr_b32" => {
                let (x, n) = (sub(0)?, self.src_const(inst, 1)?);
                match (n, x.atoms.as_slice(), x.c) {
                    (3, &[Atom::Ptr(r)], 0) => Some(Lin::atom(Atom::Shr3(r))),
                    _ => None,
                }
            }
            "s_lshl_b64" => {
                let Fields::Sop {
                    dst: Some(Operand::Scalar { code: d, .. }),
                    src,
                    ..
                } = &inst.fields
                else {
                    return None;
                };
                let Some(Operand::Scalar { code: s, .. }) = src.first().copied() else {
                    return None;
                };
                if Self::reg_written(inst, v) != Some(Reg::S(*d)) {
                    return None;
                }
                let n = self.src_const(inst, 1)?;
                if n == 8
                    && let Some(vs) = self.views_of(inst.read(Reg::S(s))?, 0)
                {
                    ctx.saw(&vs);
                    return Some(Lin::atom(Atom::Tlas));
                }
                let lo = self.eval(inst.read(Reg::S(s))?, ctx, depth + 1)?;
                let hi = self.eval(inst.read(Reg::S(s + 1))?, ctx, depth + 1)?;
                if hi != Lin::konst(0) {
                    return None;
                }
                match (n, lo.atoms.as_slice(), lo.c) {
                    (6, &[Atom::Shr3(r)], 0) => Some(Lin::atom(Atom::Node(r))),
                    (8, &[Atom::Loaded(o)], 0) => Some(Lin::atom(Atom::LoadedShl8(o))),
                    _ => None,
                }
            }
            "s_add_u32" => {
                let Fields::Sop {
                    dst: Some(Operand::Scalar { code: d, .. }),
                    ..
                } = &inst.fields
                else {
                    return None;
                };
                if Self::reg_written(inst, v) != Some(Reg::S(*d)) {
                    return None;
                }
                Some(sub(0)?.add(&sub(1)?))
            }
            "v_lshrrev_b32" => {
                let (n, x) = (self.src_const(inst, 0)?, sub(1)?);
                match (n, x.atoms.as_slice(), x.c) {
                    (3, &[Atom::Ptr(r)], 0) => Some(Lin::atom(Atom::Shr3(r))),
                    _ => None,
                }
            }
            "v_and_b32" => {
                let (a, b) = (sub(0)?, sub(1)?);
                match (a.atoms.as_slice(), a.c, b.atoms.as_slice(), b.c) {
                    (&[], 7, &[Atom::Ptr(r)], 0) | (&[Atom::Ptr(r)], 0, &[], 7) => {
                        Some(Lin::atom(Atom::Low3(r)))
                    }
                    _ => None,
                }
            }
            "v_lshl_add_u32" => {
                let (a, sh, c) = (sub(0)?, self.src_const(inst, 1)?, sub(2)?);
                match (a.atoms.as_slice(), a.c, sh, c.atoms.as_slice()) {
                    (&[Atom::Low3(r)], 0, 2, &[]) => Some(Lin {
                        atoms: vec![Atom::Slot4(r)],
                        c: c.c,
                    }),
                    _ => None,
                }
            }
            "v_cndmask_b32" => {
                let (a, b) = (sub(0)?, sub(1)?);
                let slot = |l: &Lin| l.atoms.iter().any(|x| matches!(x, Atom::Slot4(_)));
                if a == b {
                    Some(a)
                } else if !a.atoms.is_empty()
                    && b.atoms == a.atoms
                    && b.c == a.c.wrapping_add(48)
                    && self.src_val(inst, 2).is_some_and(|s| self.is_instance_select(s, ctx, depth))
                {
                    // The node's +48 dwords for an instance, the node for the rest.
                    Some(b)
                } else if a.atoms.is_empty() && slot(&b) && a.c == b.c {
                    Some(b)
                } else if b.atoms.is_empty() && slot(&a) && a.c == b.c {
                    Some(a)
                } else {
                    None
                }
            }
            "v_lshlrev_b64" => {
                let Fields::Valu(f) = &inst.fields else {
                    return None;
                };
                let (Some(Operand::Vector { reg: d, .. }), Some(Operand::Vector { reg: s, .. })) =
                    (f.dst, f.src.get(1).copied())
                else {
                    return None;
                };
                if Self::reg_written(inst, v) != Some(Reg::V(d)) {
                    return None;
                }
                // The structure base back from a view's `base >> 8` pair.
                if self.src_const(inst, 0) == Some(8)
                    && let Some(vs) = self.views_of(inst.read(Reg::V(s))?, 0)
                {
                    ctx.saw(&vs);
                    return Some(Lin::atom(Atom::Tlas));
                }
                let lo = self.eval(inst.read(Reg::V(s))?, ctx, depth + 1)?;
                let hi = self.eval(inst.read(Reg::V(s + 1))?, ctx, depth + 1)?;
                if hi != Lin::konst(0) {
                    return None;
                }
                match (self.src_const(inst, 0)?, lo.atoms.as_slice(), lo.c) {
                    (6, &[Atom::Shr3(r)], 0) => Some(Lin::atom(Atom::Node(r))),
                    (8, &[Atom::Loaded(o)], 0) => Some(Lin::atom(Atom::LoadedShl8(o))),
                    _ => None,
                }
            }
            "v_add_co_u32" => {
                let Fields::Valu(f) = &inst.fields else {
                    return None;
                };
                let Some(Operand::Vector { reg: d, .. }) = f.dst else {
                    return None;
                };
                if Self::reg_written(inst, v) != Some(Reg::V(d)) {
                    return None;
                }
                Some(sub(0)?.add(&sub(1)?))
            }
            "v_or_b32" | "s_or_b32" => {
                let (a, b) = (sub(0)?, sub(1)?);
                // OR is a sum when the constant is below the other's alignment.
                let room = |l: &Lin| -> Option<u32> {
                    let mut align = u32::MAX;
                    for x in &l.atoms {
                        align = align.min(match x {
                            Atom::Node(_) => 64,
                            Atom::Tlas | Atom::LoadedShl8(_) => 256,
                            _ => return None,
                        });
                    }
                    (l.c.is_multiple_of(align) && !l.atoms.is_empty()).then_some(align)
                };
                let fits = |k: &Lin, l: &Lin| k.atoms.is_empty() && room(l).is_some_and(|r| k.c < r);
                if fits(&a, &b) || fits(&b, &a) {
                    Some(a.add(&b))
                } else {
                    None
                }
            }
            "s_and_b32" => {
                let m = self.src_const(inst, 1)?;
                if m == 7 {
                    let x = sub(0)?;
                    return match (x.atoms.as_slice(), x.c) {
                        (&[Atom::Ptr(r)], 0) => Some(Lin::atom(Atom::Low3(r))),
                        _ => None,
                    };
                }
                let x = self.src_val(inst, 0)?;
                let (load, ..) = self.def_inst(self.through(x))?;
                let first = ctx.view.registers;
                if m == 0xffff_ff00 && Self::reg_written(load, self.through(x)) == Some(Reg::S(first)) {
                    ctx.saw(&[ctx.view]);
                    Some(Lin::atom(Atom::Tlas))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Whether a lane mask is "the node is an instance": `s_cselect_b32 m,
    /// exec_lo, 0` after `s_cmp_eq_u32 (pointer & 7), 6`.
    fn is_instance_select(&self, sel: Ssa, ctx: &Eval, depth: u32) -> bool {
        let Some(cs) = self.def_of(sel) else {
            return false;
        };
        if cs.name() != "s_cselect_b32"
            || !matches!(ops(cs), [Operand::Scalar { code: 126, .. }, Operand::Const(128)])
        {
            return false;
        }
        let cmp = cs.read(Reg::Scc).and_then(|c| self.def_of(c));
        let Some(cmp) = cmp.filter(|c| c.name() == "s_cmp_eq_u32" && self.src_const(c, 1) == Some(6)) else {
            return false;
        };
        self.src_val(cmp, 0)
            .and_then(|x| self.eval(x, ctx, depth + 1))
            .is_some_and(|l| l == Lin::atom(Atom::Low3(Role::Instance)))
    }

    /// How a value is made, for a reason: its instruction and its operands'.
    fn explain(&self, v: Ssa, depth: u32) -> String {
        let v = self.through(v);
        match self.defs.get(&v) {
            Some(&Def::Inst(b, i)) => {
                let inst = self.inst(b, i);
                let mut s = format!("{}@{:#x}", inst.name(), inst.machine.offset);
                if depth > 0 {
                    let args: Vec<String> = eff_reads(inst)
                        .iter()
                        .filter(|(r, _)| !matches!(r, Reg::S(126 | 127)))
                        .map(|&(_, x)| self.explain(x, depth - 1))
                        .collect();
                    s += &format!("({})", args.join(", "));
                }
                s
            }
            Some(&Def::Phi(b, i)) => {
                let blk = &self.p.blocks[b];
                let mut s = format!("phi@{:#x}", blk.offset);
                if depth > 0 {
                    let args: Vec<String> = blk.phis[i]
                        .args
                        .iter()
                        .zip(&blk.preds)
                        .map(|(&a, &q)| {
                            format!("{:#x}:{}", self.p.blocks[q].offset, self.explain(a, depth - 1))
                        })
                        .collect();
                    s += &format!("{{{}}}", args.join(" | "));
                }
                s
            }
            None => "input".into(),
        }
    }

    /// The field a global load reads, from the address it builds.
    fn field_of(&self, inst: &Inst, ctx: &Eval) -> Result<Field, String> {
        let at = inst.machine.offset;
        let bad = |why: &str| format!("load at {at:#x}: {why}");
        let Fields::Flat {
            dst: Some(Operand::Vector { dwords, .. }),
            addr: Some(Operand::Vector { reg, .. }),
            offset,
            ..
        } = &inst.fields
        else {
            return Err(bad("not a global load with a VGPR address"));
        };
        if *dwords == 3 {
            return self
                .vertex_load(inst, *reg, ctx)
                .ok_or_else(|| bad("loads three dwords not of a vertex"));
        }
        if *dwords != 1 && *dwords != 4 {
            return Err(bad("loads more than a dword"));
        }
        ctx.memo.borrow_mut().clear();
        *ctx.then.borrow_mut() = self
            .loc
            .get(&at)
            .and_then(|&(b, i)| self.then_of(b, i))
            .map(Rc::new);
        let lin = inst
            .read(Reg::V(*reg))
            .and_then(|v| self.eval(v, ctx, 0))
            .ok_or_else(|| {
                let a = inst.read(Reg::V(*reg));
                bad(&format!(
                    "the address built from a node pointer is not understood: {}",
                    a.map(|a| self.explain(a, 5)).unwrap_or_default()
                ))
            })?;
        let c = lin.c.wrapping_add(i32::from(*offset) as u32) as i32;
        use Atom::*;
        if *dwords == 4 {
            return match (lin.atoms.as_slice(), c) {
                ([Node(Role::Instance), Tlas], 0 | 16 | 32) => Ok(Field::ObjectToWorld((c / 16) as u8)),
                _ => Err(bad(&format!("four dwords at {:?} + {c}", lin.atoms))),
            };
        }
        Ok(match lin.atoms.as_slice() {
            [Node(Role::Instance), Tlas] => match c {
                48 => Field::InstanceId,
                52 => Field::Contribution,
                60 => Field::BlasBase,
                0x70 => Field::InstanceIndex,
                _ => Field::Other(c),
            },
            [Node(Role::Leaf), LoadedShl8(60)] if c == 48 => Field::Geometry,
            [Node(Role::Leaf), LoadedShl8(60)] if c == 60 => Field::Selector,
            [LoadedShl8(60)] if c == 60 => Field::BlasScale,
            [Node(Role::Leaf), LoadedShl8(60)] => Field::Other(c),
            [Node(Role::Leaf), Slot4(Role::Leaf), LoadedShl8(60)] if c == 52 => Field::Primitive,
            _ => return Err(bad(&format!("address {:?} + {c}", lin.atoms))),
        })
    }

    /// A three-dword load of a triangle node's vertex: its address the
    /// node's (`v_add_co_u32` of it and `12 * x`, `v_mul_u32_u24`).
    fn vertex_load(&self, inst: &Inst, reg: u8, ctx: &Eval) -> Option<Field> {
        let add = self.def_of(inst.read(Reg::V(reg))?)?;
        if add.name() != "v_add_co_u32" {
            return None;
        }
        let node = |k: usize| {
            let lin = self.eval(self.src_val(add, k)?, ctx, 0)?;
            (lin.c == 0 && lin.atoms == [Atom::Node(Role::Leaf), Atom::LoadedShl8(60)]).then_some(())
        };
        let twelve = |k: usize| {
            let m = self.def_of(self.src_val(add, k)?)?;
            let by = (self.src_const(m, 0) == Some(12)) || (self.src_const(m, 1) == Some(12));
            (m.name() == "v_mul_u32_u24" && by).then_some(())
        };
        ((node(0).is_some() && twelve(1).is_some()) || (node(1).is_some() && twelve(0).is_some()))
            .then_some(Field::Vertex)
    }

    /// Loads in `insts` whose address derives from a root, with their
    /// fields; blocks' phis take part in the dataflow.
    fn classify_loads(
        &self,
        insts: &[(usize, usize)],
        blocks: &[usize],
        ctx: &Eval,
    ) -> Result<Vec<(usize, Field)>, String> {
        let mut taint: HashSet<Ssa> = HashSet::new();
        // Why a value is derived: the value it comes from.
        let mut why: HashMap<Ssa, Ssa> = HashMap::new();
        let derived = |t: &HashSet<Ssa>, v: &Ssa| ctx.roots.contains_key(v) || ctx.seeds.contains(v) || t.contains(v);
        loop {
            let mut changed = false;
            for &b in blocks {
                for ph in &self.p.blocks[b].phis {
                    // An else block's lanes hold only the value from before the
                    // then side.
                    let args: Vec<Ssa> = match self.else_arg(ph.value) {
                        Some(a) => vec![a],
                        None => ph.args.clone(),
                    };
                    if !taint.contains(&ph.value)
                        && let Some(a) = args.iter().find(|a| derived(&taint, a))
                    {
                        taint.insert(ph.value);
                        why.insert(ph.value, *a);
                        changed = true;
                    }
                }
            }
            for &(b, i) in insts {
                let inst = self.inst(b, i);
                // A load's result is data, a compare's is a lane mask: neither
                // is an address.
                let name = inst.name();
                if is_mem_read(name) || name.starts_with("v_cmp") || name.starts_with("s_cmp") {
                    continue;
                }
                // The low bits of a pointer (the node kind) are no address.
                if matches!(name, "v_and_b32" | "s_and_b32")
                    && (0..2).any(|k| self.src_const(inst, k).is_some_and(|c| c < 8))
                {
                    continue;
                }
                let exec = |r: &Reg| matches!(r, Reg::S(126 | 127));
                // A wave's instance pointer in an SGPR, copied or selected into
                // a VGPR, is the value a hit commits; the nodes it reaches are
                // read by loads, which are classified by their address.
                let commit = matches!(name, "v_mov_b32" | "v_cndmask_b32");
                let data = |r: &Reg, v: &Ssa| matches!(r, Reg::S(_)) && commit && ctx.roots.contains_key(v);
                if let Some((_, from)) = eff_reads(inst)
                    .iter()
                    .find(|(r, v)| !exec(r) && !data(r, v) && derived(&taint, v))
                {
                    for (_, w) in inst.writes.iter().filter(|w| !exec(&w.0)) {
                        if taint.insert(*w) {
                            why.insert(*w, *from);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let mut out = Vec::new();
        for &(b, i) in insts {
            let inst = self.inst(b, i);
            let name = inst.name();
            let addr_regs: Vec<u8> = match &inst.fields {
                Fields::Flat {
                    addr: Some(Operand::Vector { reg, dwords }),
                    ..
                } => (*reg..*reg + *dwords).collect(),
                Fields::Buffer {
                    addr: Operand::Vector { reg, dwords },
                    ..
                } if name.contains("_load") => (*reg..*reg + *dwords).collect(),
                Fields::Ds {
                    addr: Some(Operand::Vector { reg, dwords }),
                    ..
                } if is_mem_read(name) => (*reg..*reg + *dwords).collect(),
                _ => continue,
            };
            let from_ptr = addr_regs
                .iter()
                .any(|r| inst.read(Reg::V(*r)).is_some_and(|v| derived(&taint, &v)));
            if !from_ptr {
                continue;
            }
            if !is_flat_load(name) {
                let mut chain = Vec::new();
                let start = addr_regs
                    .iter()
                    .filter_map(|r| inst.read(Reg::V(*r)))
                    .find(|v| derived(&taint, v));
                let mut cur = start;
                while let Some(v) = cur {
                    chain.push(match self.defs.get(&v) {
                        Some(Def::Inst(b, i)) => format!("{:#x}", self.inst(*b, *i).machine.offset),
                        Some(Def::Phi(b, _)) => format!("phi@{:#x}", self.p.blocks[*b].offset),
                        None => "?".into(),
                    });
                    cur = why.get(&v).copied();
                    if chain.len() > 40 {
                        break;
                    }
                }
                return Err(format!(
                    "{name} at {:#x} has an address derived from a node pointer (via {})",
                    inst.machine.offset,
                    chain.join(" < ")
                ));
            }
            let f = self.field_of(inst, ctx)?;
            if let Field::Other(c) = f {
                let what = if c == 60 {
                    " (the vertex selector of a triangle node: the title fetches vertex positions from the BVH)"
                } else {
                    ""
                };
                return Err(format!(
                    "load at {:#x} reads node offset {c}{what}",
                    inst.machine.offset
                ));
            }
            out.push((inst.machine.offset, f));
        }
        out.sort();
        Ok(out)
    }
}

/// What the address evaluation knows.
struct Eval {
    roots: HashMap<Ssa, Role>,
    /// Further values made from a root outside the instructions looked at:
    /// where derivation from a node pointer starts, beside the roots.
    seeds: HashSet<Ssa>,
    view: View,
    /// Every structure view a base the evaluation met comes from.
    views: RefCell<Vec<View>>,
    memo: RefCell<HashMap<Ssa, Option<Lin>>>,
    /// For the load being evaluated: the then side of the else block it is
    /// in.
    then: RefCell<Option<Rc<Then>>>,
}

impl Eval {
    fn new(roots: HashMap<Ssa, Role>, view: View) -> Eval {
        Eval {
            roots,
            seeds: HashSet::new(),
            view,
            views: RefCell::default(),
            memo: RefCell::default(),
            then: RefCell::default(),
        }
    }

    fn saw(&self, vs: &[View]) {
        let mut all = self.views.borrow_mut();
        for v in vs {
            if !all.contains(v) {
                all.push(*v);
            }
        }
    }
}

/// (block, index) of every instruction of the blocks, in block order.
fn insts_of(p: &Program, blocks: &BTreeSet<usize>) -> Vec<(usize, usize)> {
    blocks
        .iter()
        .flat_map(|&b| (0..p.blocks[b].insts.len()).map(move |i| (b, i)))
        .collect()
}

fn find_inst<'a>(
    cx: &Cx<'a>,
    list: &[(usize, usize)],
    f: impl Fn(&'a Inst) -> bool,
) -> Vec<&'a Inst> {
    list.iter()
        .map(|&(b, i)| cx.inst(b, i))
        .filter(|i| f(i))
        .collect()
}

fn analyse(cx: &Cx, l: &Loop, all: &[Loop]) -> Result<Trace, String> {
    let p = cx.p;
    let blk = |b: usize| -> &Block { &p.blocks[b] };
    if l.tests.len() != 1 {
        return Err(format!("{} node tests", l.tests.len()));
    }
    if l.entries.len() != 1 {
        return Err(format!("{} entries", l.entries.len()));
    }
    if l.exits.len() != 1 {
        return Err(format!("{} exits", l.exits.len()));
    }
    let entry = l.entries[0];
    let exit = *l.exits.iter().next().unwrap();
    let body_insts = insts_of(p, &l.body);

    // The node test.
    let (tb, ti) = l.tests[0];
    let test = cx.inst(tb, ti);
    if test.name() != "image_bvh64_intersect_ray" {
        return Err(format!("node test is {}", test.name()));
    }
    let Fields::Image {
        data: Operand::Vector { reg: result, .. },
        addr,
        rsrc: Operand::Scalar { code: rs, .. },
        r128: true,
        ..
    } = &test.fields
    else {
        return Err("node test form".into());
    };
    let (result, rs) = (*result, *rs);
    let a: Vec<u8> = addr
        .iter()
        .map(|o| match o {
            Operand::Vector { reg, dwords: 1 } => Some(*reg),
            _ => None,
        })
        .collect::<Option<_>>()
        .filter(|v: &Vec<u8>| v.len() == 12)
        .ok_or("node test address is not twelve VGPRs")?;
    for (k, want) in [0, 0x8000_0000, u32::MAX, 0x8900_03ff].into_iter().enumerate() {
        let v = test
            .read(Reg::S(rs + k as u8))
            .ok_or("descriptor not read")?;
        if cx.konst(v) != Some(want) {
            return Err(format!("descriptor dword {k} is not {want:#x}"));
        }
    }

    // Node pointer: `(base >> 3) + pointer`, as a 64-bit add of the base
    // shifted by 5.
    let lo = test.read(Reg::V(a[0])).ok_or("pointer not read")?;
    let (add, ..) = cx
        .def_inst(cx.through(lo))
        .filter(|d| d.0.name() == "v_add_co_u32")
        .ok_or("the node pointer is not a 64-bit add")?;
    if a[1] != a[0] + 1 {
        return Err("node pointer registers not adjacent".into());
    }
    let mut base = None;
    let mut pointer = None;
    for k in 0..2 {
        let (Some(op), Some(v)) = (ops(add).get(k), cx.src_val(add, k)) else {
            return Err("node pointer add operands".into());
        };
        let Some(Reg::V(r)) = reg_of(op) else {
            return Err("node pointer add operand not a VGPR".into());
        };
        match cx.def_of(v) {
            Some(s) if s.name() == "v_lshlrev_b64" => {
                if cx.src_const(s, 0) != Some(5) {
                    return Err("base shifted by other than 5".into());
                }
                let Some(Operand::Vector { reg: br, .. }) = ops(s).get(1).copied() else {
                    return Err("base shift operand".into());
                };
                base = Some((br, s.read(Reg::V(br)).ok_or("base not read")?));
            }
            _ => pointer = Some((r, v)),
        }
    }
    let ((base_reg, base_val), (pointer, ptr_val)) = base.zip(pointer).ok_or("no base/pointer pair")?;

    // The ray's structure: the entry value of the base register.
    let header = blk(l.header);
    let entry_k = header.preds.iter().position(|&q| q == entry).unwrap();
    let phi = |reg: u8| {
        header
            .phis
            .iter()
            .find(|ph| ph.reg == Reg::V(reg))
            .ok_or_else(|| format!("v{reg} is not carried around the loop"))
    };
    let _ = base_val;
    let view = cx.view_of(phi(base_reg)?.args[entry_k])?;
    let ctx0 = Eval::new(HashMap::new(), view);
    // The first node pointer is the structure's root, loaded from base + 48.
    {
        let first = cx.through(phi(pointer)?.args[entry_k]);
        let (ld, ..) = cx
            .def_inst(first)
            .filter(|d| is_flat_load(d.0.name()))
            .ok_or("the first node pointer is not loaded")?;
        let Fields::Flat {
            addr: Some(Operand::Vector { reg, .. }),
            offset,
            ..
        } = &ld.fields
        else {
            return Err("root load form".into());
        };
        let lin = ld
            .read(Reg::V(*reg))
            .and_then(|v| cx.eval(v, &ctx0, 0))
            .ok_or("root load address not understood")?;
        if lin.atoms != [Atom::Tlas] || lin.c.wrapping_add(i32::from(*offset) as u32) != 48 {
            return Err(format!("root load address {:?} + {}", lin.atoms, lin.c));
        }
    }

    // Kind register.
    let kinds = find_inst(cx, &body_insts, |i| {
        i.name() == "v_and_b32"
            && plain(i)
            && matches!(ops(i), [Operand::Const(135), Operand::Vector { reg, .. }] if *reg == pointer)
            && i.read(Reg::V(pointer)).is_some_and(|v| cx.same(v, ptr_val))
    });
    let kind = match kinds.as_slice() {
        [k] => match &k.fields {
            Fields::Valu(f) => match f.dst {
                Some(Operand::Vector { reg, .. }) => reg,
                _ => return Err("kind destination".into()),
            },
            _ => unreachable!(),
        },
        k => return Err(format!("{} kind registers (pointer & 7)", k.len())),
    };

    // Candidate pointers: where the node pointer is selected by kind == 6.
    let (mut leaf, mut instance) = (None, None);
    for i in find_inst(cx, &body_insts, |i| i.name() == "v_cndmask_b32" && plain(i)) {
        let Fields::Valu(f) = &i.fields else { continue };
        let Some(Operand::Vector { reg: d, .. }) = f.dst else {
            continue;
        };
        let reads_ptr = |k: usize| {
            matches!(f.src.get(k), Some(Operand::Vector { reg, .. }) if *reg == pointer)
                && cx.src_val(i, k).is_some_and(|v| cx.same(v, ptr_val))
        };
        let side = match (reads_ptr(0), reads_ptr(1)) {
            (false, true) => Role::Instance,
            (true, false) => Role::Leaf,
            _ => continue,
        };
        let sel = f
            .src
            .get(2)
            .and_then(reg_of)
            .and_then(|r| i.read(r))
            .and_then(|v| cx.def_of(v));
        let is6 = sel.is_some_and(|c| {
            c.name() == "v_cmp_eq_u32"
                && matches!(ops(c), [Operand::Const(134), Operand::Vector { reg, .. }] if *reg == kind)
        });
        if !is6 {
            continue;
        }
        let slot = if side == Role::Leaf { &mut leaf } else { &mut instance };
        if slot.replace(d).is_some_and(|o| o != d) {
            return Err(format!("two candidate registers for {side:?}"));
        }
    }
    let (leaf, instance) = leaf
        .zip(instance)
        .ok_or("no candidate pointer selected by kind == 6")?;

    // The +48 dword and the instance mask.
    let (mask, node48) = find_mask(cx, l, &body_insts)?;
    let loaded_x4 = find_inst(cx, &body_insts, |i| {
        i.name() == "global_load_dwordx4"
            && matches!(&i.fields, Fields::Flat { dst: Some(Operand::Vector { reg, .. }), .. } if *reg == node48)
    });
    if loaded_x4.len() != 1 {
        return Err(format!("v{node48} is not loaded by one dwordx4"));
    }

    // Candidate region.
    let cmpx = find_inst(cx, &body_insts, |i| {
        i.name() == "v_cmpx_gt_u32"
            && matches!(ops(i), [Operand::Const(132), Operand::Vector { reg, .. }] if *reg == kind)
    });
    let [cmpx] = cmpx.as_slice() else {
        return Err(format!("{} region openers (kind < 4)", cmpx.len()));
    };
    let (rb, ri) = body_insts
        .iter()
        .copied()
        .find(|&(b, i)| std::ptr::eq(cx.inst(b, i), *cmpx))
        .unwrap();
    let save = ri
        .checked_sub(1)
        .map(|k| cx.inst(rb, k))
        .filter(|s| matches!(s.name(), "s_mov_b32" | "s_mov_b64"))
        .ok_or("no exec save before the region opener")?;
    let Some(Fields::Sop {
        dst: Some(Operand::Scalar { code: saved, .. }),
        ..
    }) = Some(&save.fields)
    else {
        return Err("exec save form".into());
    };
    let Exit::Branch { taken: join, not_taken } = blk(rb).exit else {
        return Err("region opener is not followed by a branch".into());
    };
    let join_first = blk(join)
        .insts
        .first()
        .filter(|j| {
            matches!(j.name(), "s_mov_b32" | "s_mov_b64")
                && matches!(&j.fields, Fields::Sop { dst: Some(Operand::Scalar { code: 126, .. }), src, .. }
                    if matches!(src.as_slice(), [Operand::Scalar { code, .. }] if code == saved))
        })
        .ok_or("the region does not end at an exec restore")?;
    if !l.body.contains(&join) {
        return Err("region join is outside the loop".into());
    }
    let mut region_blocks: BTreeSet<usize> = BTreeSet::new();
    let mut work = vec![not_taken];
    while let Some(b) = work.pop() {
        if b == join || !region_blocks.insert(b) {
            continue;
        }
        for s in blk(b).exit.successors() {
            if s != join && !l.body.contains(&s) {
                return Err(format!(
                    "the region leaves the loop (branch to {:#x})",
                    blk(s).offset
                ));
            }
            work.push(s);
        }
    }
    if region_blocks.contains(&rb) || region_blocks.contains(&join) {
        return Err("the region loops back to its start".into());
    }
    for &b in &region_blocks {
        for s in blk(b).exit.successors() {
            if s != join && !region_blocks.contains(&s) {
                return Err(format!("a branch from the region to {:#x}", blk(s).offset));
            }
        }
        for q in &blk(b).preds {
            if !region_blocks.contains(q) && *q != rb {
                return Err(format!(
                    "the region is entered from {:#x}, not only from its start",
                    blk(*q).offset
                ));
            }
        }
    }
    let mut region_insts: Vec<(usize, usize)> = (ri - 1..blk(rb).insts.len()).map(|i| (rb, i)).collect();
    region_insts.extend(insts_of(p, &region_blocks));
    let region_set: HashSet<(usize, usize)> = region_insts.iter().copied().collect();
    let region = save.machine.offset..join_first.machine.offset + 4 * join_first.machine.words.len();
    for &(b, i) in &region_insts {
        let inst = cx.inst(b, i);
        if is_write_effect(inst.name()) {
            return Err(format!(
                "the region has {} at {:#x}",
                inst.name(),
                inst.machine.offset
            ));
        }
    }
    let in_region = |v: Ssa| match cx.defs.get(&v) {
        Some(Def::Inst(b, i)) => region_set.contains(&(*b, *i)),
        Some(Def::Phi(b, _)) => region_blocks.contains(b),
        None => false,
    };

    // Region inputs: VGPRs read whose value comes from outside.
    let mut inputs: BTreeMap<u8, Ssa> = BTreeMap::new();
    {
        let mut seen = HashSet::new();
        let mut work: Vec<(Reg, Ssa)> = Vec::new();
        for &(b, i) in &region_insts {
            work.extend(eff_reads(cx.inst(b, i)));
        }
        while let Some((r, v)) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let (Reg::V(n), false) = (r, in_region(v)) {
                inputs.entry(n).or_insert(v);
            }
            if let Some(&Def::Phi(b, i)) = cx.defs.get(&v)
                && region_blocks.contains(&b)
            {
                let ph = &blk(b).phis[i];
                work.extend(ph.args.iter().map(|a| (ph.reg, *a)));
            }
        }
    }

    // Test results as the region sees them.
    let res: Vec<Ssa> = (0..4)
        .map(|k| {
            test.write(Reg::V(result + k))
                .ok_or("result not written")
        })
        .collect::<Result<_, _>>()?;

    // The accept compare: `v_cmp_eq_u32 flag, -1, accept` whose flag selects
    // between two VGPRs; other compares against -1 gate the title's code.
    let flag_of = |i: &Inst| match &i.fields {
        Fields::Valu(f) => match f.dst {
            Some(Operand::Scalar { code, .. }) if code != 126 => Some(code),
            _ => None,
        },
        _ => None,
    };
    let selects = |code: u8, flag: Ssa| {
        region_insts.iter().any(|&(b, i)| {
            let m = cx.inst(b, i);
            m.name() == "v_cndmask_b32"
                && m.read(Reg::S(code)) == Some(flag)
                && matches!(ops(m), [Operand::Vector { .. }, Operand::Vector { .. }, _])
        })
    };
    let accepts = find_inst(cx, &region_insts, |i| {
        i.name() == "v_cmp_eq_u32"
            && matches!(ops(i), [Operand::Const(193), Operand::Vector { .. }])
            && flag_of(i).is_some_and(|c| i.write(Reg::S(c)).is_some_and(|f| selects(c, f)))
    });
    let (accept, accept_flag) = match accepts.as_slice() {
        [] => (None, None),
        [cmp] => {
            let Some(Operand::Vector { reg: acc, .. }) = ops(cmp).get(1).copied() else {
                unreachable!()
            };
            let code = flag_of(cmp).unwrap();
            let flag = cmp.write(Reg::S(code)).ok_or("accept compare writes no flag")?;
            (Some(acc), Some((code, flag)))
        }
        c => {
            let at: Vec<String> = c.iter().map(|i| format!("{:#x}", i.machine.offset)).collect();
            return Err(format!("{} accept compares at {}", c.len(), at.join(", ")));
        }
    };

    // The commit: a `v_cndmask_b32 d, a, b, flag` of the region with one
    // source `c` the committed register's old value, `d` itself or a register
    // the region moves `d` back into, and the other source the candidate
    // value. The merges on the accept flag must all be of this form; of the
    // others (the title's own state) only those that merge a candidate value
    // are committed values.
    let mut committed: Vec<(u8, Value)> = Vec::new();
    for &(b, i) in &region_insts {
        let m = cx.inst(b, i);
        if m.name() != "v_cndmask_b32" {
            continue;
        }
        let strict = accept_flag.is_some_and(|(code, flag)| m.read(Reg::S(code)) == Some(flag));
        // With an accept compare only its merges commit; the others are the
        // title's own state.
        if accept_flag.is_some() && !strict {
            continue;
        }
        let at = m.machine.offset;
        let Fields::Valu(f) = &m.fields else { continue };
        let (Some(Operand::Vector { reg: d, .. }), [Operand::Vector { reg: r0, .. }, Operand::Vector { reg: r1, .. }, _]) =
            (f.dst, f.src.as_slice())
        else {
            // A select between two constants is the traversal state, not a
            // committed value.
            let consts = matches!(f.src.as_slice(), [Operand::Const(_) | Operand::Literal(_), Operand::Const(_) | Operand::Literal(_), _]);
            if strict && !consts {
                return Err(format!("merge at {at:#x} has an unexpected form"));
            }
            continue;
        };
        let (r0, r1) = (*r0, *r1);
        let merged = m.write(Reg::V(d)).ok_or("merge writes nothing")?;
        let back = |c: u8| {
            region_insts.iter().any(|&(b2, i2)| {
                let x = cx.inst(b2, i2);
                x.name() == "v_mov_b32"
                    && matches!(&x.fields, Fields::Valu(g) if g.dst == Some(Operand::Vector { reg: c, dwords: 1 }))
                    && ops(x).first().and_then(reg_of) == Some(Reg::V(d))
                    && x.read(Reg::V(d)).is_some_and(|v| carries(cx, v, merged))
            })
        };
        let value_of = |cand: u8| {
            if cand == leaf {
                Some(Value::Leaf)
            } else if cand == instance {
                Some(Value::Instance)
            } else {
                classify(cx, m.read(Reg::V(cand))?, &res)
            }
        };
        // The accept merges take the old value from the first source.
        let orders: &[(u8, u8)] = if strict { &[(r0, r1)] } else { &[(r0, r1), (r1, r0)] };
        let mut found = None;
        for &(c, cand) in orders {
            if !(back(c) || (!strict && c == d)) {
                continue;
            }
            match value_of(cand) {
                Some(w) => {
                    found = Some((c, w));
                    break;
                }
                None if strict => {
                    return Err(format!("merge at {at:#x}: v{cand} is not a known candidate value"));
                }
                None => {}
            }
        }
        let Some((c, what)) = found else {
            if strict {
                return Err(format!("merge at {at:#x}: v{r0} does not take v{d} back"));
            }
            continue;
        };
        if let Some(&(_, w)) = committed.iter().find(|x| x.0 == c) {
            if w != what {
                return Err(format!("v{c} is committed as {w:?} and {what:?}"));
            }
            continue;
        }
        committed.push((c, what));
    }
    if accept.is_some() && committed.is_empty() {
        return Err("accept compare without merges".into());
    }
    // The ray flags register: the cull test reads `bfe_i32(flags, 2, 2)` and
    // the opaque test `(node48 & 1) | bfe_u32(flags, 4, 2)`. Without the
    // opaque test the compiler took every triangle as opaque.
    let culls = find_inst(cx, &region_insts, |i| {
        i.name() == "v_bfe_i32"
            && plain(i)
            && matches!(ops(i), [Operand::Vector { .. }, Operand::Const(130), Operand::Const(130)])
    });
    let flags = match culls.as_slice() {
        [c] => match ops(c).first() {
            Some(Operand::Vector { reg, .. }) => *reg,
            _ => unreachable!(),
        },
        c => return Err(format!("{} cull tests (bfe_i32(flags, 2, 2))", c.len())),
    };
    let opaque = find_inst(cx, &region_insts, |i| {
        i.name() == "v_cmpx_ne_u32" && matches!(ops(i), [Operand::Const(129), Operand::Vector { .. }])
    });
    let mut opacity = None;
    let opaque_test = match opaque.as_slice() {
        [] => false,
        [o] => {
            let t = cx.src_val(o, 1).and_then(|v| cx.def_of(v));
            let x = t
                .filter(|t| t.name() == "v_and_or_b32" && plain(t))
                .ok_or("opaque test is not (node48 & 1) | flags")?;
            let from48 = matches!(ops(x), [Operand::Vector { reg, .. }, Operand::Const(129), _] if *reg == node48);
            let bfe = cx.src_val(x, 2).and_then(|v| cx.def_of(v));
            match bfe {
                Some(b) if from48 && b.name() == "v_bfe_u32" && cx.src_const(b, 1) == Some(4) && cx.src_const(b, 2) == Some(2) => {
                    match ops(b).first() {
                        Some(Operand::Vector { reg, .. }) if *reg == flags => {
                            if let Some(v) = cx.src_val(b, 0) {
                                let mut found = Vec::new();
                                opacity_bits(cx, &l.body, v, &mut HashSet::new(), &mut found);
                                if !found.is_empty() && found.iter().all(|f| *f == found[0]) {
                                    opacity = found[0];
                                }
                            }
                            true
                        }
                        _ => return Err("the opaque and cull tests read different flags registers".into()),
                    }
                }
                _ => return Err("opaque test is not (node48 & 1) | bfe(flags, 4, 2)".into()),
            }
        }
        o => return Err(format!("{} opaque tests", o.len())),
    };

    // The ray's minimum distance: the register the candidate distance is
    // compared with (`t < tmin` rejects); the cull and range tests that use a
    // constant 0 have none.
    let mut tmin: Option<u8> = None;
    // The range test (`t >= extent`) is in the block of the tmin test.
    let range_block = region_insts.iter().find_map(|&(b, i)| {
        let m = cx.inst(b, i);
        let t = cx.src_val(m, 0)?;
        (m.name() == "v_cmp_ge_f32"
            && plain(m)
            && matches!(ops(m).get(1), Some(Operand::Vector { reg, .. }) if *reg == a[2])
            && classify(cx, t, &res) == Some(Value::T))
        .then_some(b)
    });
    for &(b, i) in &region_insts {
        if Some(b) != range_block {
            continue;
        }
        let m = cx.inst(b, i);
        let (t_at, x_at) = match m.name() {
            "v_cmp_lt_f32" => (0, 1),
            "v_cmp_gt_f32" => (1, 0),
            _ => continue,
        };
        if !plain(m) {
            continue;
        }
        let (Some(Operand::Vector { reg: xr, .. }), Some(tv)) = (ops(m).get(x_at).copied(), cx.src_val(m, t_at)) else {
            continue;
        };
        if classify(cx, tv, &res) != Some(Value::T) {
            continue;
        }
        let xv = m.read(Reg::V(xr)).unwrap();
        if cx.defs.get(&cx.through(xv)).is_some_and(|d| l.body.contains(&d.block())) {
            return Err(format!("the minimum distance v{xr} changes in the loop"));
        }
        if tmin.replace(xr).is_some_and(|o| o != xr) {
            return Err("two minimum distance registers".into());
        }
    }

    // Loads in the region.
    let mut roots: HashMap<Ssa, Role> = HashMap::new();
    for &(b, i) in &region_insts {
        for (r, v) in eff_reads(cx.inst(b, i)) {
            if in_region(v) {
                continue;
            }
            match r {
                Reg::V(n) if n == leaf => {
                    roots.insert(v, Role::Leaf);
                }
                Reg::V(n) if n == instance => {
                    roots.insert(v, Role::Instance);
                }
                _ => {}
            }
        }
    }
    let ctx = Eval::new(roots, view);
    let region_loads = cx.classify_loads(&region_insts, &region_blocks.iter().copied().collect::<Vec<_>>(), &ctx)?;

    // After the loop.
    let others: HashSet<usize> = all
        .iter()
        .filter(|o| o.header != l.header)
        .flat_map(|o| o.body.iter().copied().chain(o.entries.iter().copied()))
        .collect();
    let mut after: BTreeSet<usize> = BTreeSet::new();
    let mut work = vec![exit];
    while let Some(b) = work.pop() {
        if l.body.contains(&b) || others.contains(&b) || !after.insert(b) {
            continue;
        }
        work.extend(blk(b).exit.successors());
    }
    let after_insts = insts_of(p, &after);
    let from_body = |v: Ssa| {
        let mut seen = HashSet::new();
        let mut work = vec![v];
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            match cx.defs.get(&v) {
                Some(d) if l.body.contains(&d.block()) => return true,
                Some(&Def::Phi(b, i)) if after.contains(&b) => match cx.else_arg(v) {
                    Some(a) => work.push(a),
                    None => work.extend(&blk(b).phis[i].args),
                },
                _ => {}
            }
        }
        false
    };
    // Without merges the accepted lanes write the committed registers
    // outright: the carried registers that receive a candidate value and
    // that the code after the loop reads.
    let mut live0: BTreeSet<u8> = BTreeSet::new();
    for &(b, i) in &after_insts {
        for (r, v) in eff_reads(cx.inst(b, i)) {
            if let Reg::V(n) = r
                && from_body(v)
            {
                live0.insert(n);
            }
        }
    }
    if !committed.contains(&(a[2], Value::T)) {
        let mut direct: Vec<(u8, Value)> = Vec::new();
        for &(b, i) in &region_insts {
            let m = cx.inst(b, i);
            for &(r, w) in &m.writes {
                let Reg::V(c) = r else { continue };
                if !header.phis.iter().any(|ph| ph.reg == r) || !(c == a[2] || live0.contains(&c)) {
                    continue;
                }
                let value = if m.name() == "v_mov_b32" && plain(m) {
                    match ops(m).first() {
                        Some(Operand::Vector { reg, .. }) if *reg == leaf => Some(Value::Leaf),
                        Some(Operand::Vector { reg, .. }) if *reg == instance => Some(Value::Instance),
                        Some(Operand::Vector { reg, .. }) => {
                            m.read(Reg::V(*reg)).and_then(|v| classify(cx, v, &res))
                        }
                        _ => None,
                    }
                } else {
                    classify(cx, w, &res)
                };
                let Some(value) = value else { continue };
                if direct.iter().any(|d| d.0 == c) {
                    return Err(format!("v{c} is written twice by the region"));
                }
                direct.push((c, value));
            }
        }
        for d in direct {
            if !committed.iter().any(|x| x.0 == d.0) {
                committed.push(d);
            }
        }
    }
    if !committed.contains(&(a[2], Value::T)) {
        return Err(format!(
            "the region does not commit the hit distance to the extent register v{}",
            a[2]
        ));
    }

    let mut live_out: BTreeSet<u8> = BTreeSet::new();
    let mut flag_regs: BTreeSet<u8> = BTreeSet::new();
    let mut post_roots: HashMap<Ssa, Role> = HashMap::new();
    let committed_leaf = committed.iter().find(|c| c.1 == Value::Leaf).map(|c| c.0);
    let committed_inst = committed.iter().find(|c| c.1 == Value::Instance).map(|c| c.0);
    for &(b, i) in &after_insts {
        for (r, v) in eff_reads(cx.inst(b, i)) {
            let Reg::V(n) = r else { continue };
            if !from_body(v) {
                continue;
            }
            live_out.insert(n);
            if Some(n) == committed_leaf {
                post_roots.insert(v, Role::Leaf);
            }
            if Some(n) == committed_inst {
                post_roots.insert(v, Role::Instance);
            }
            let give_up = cx.def_of(v).is_some_and(|d| {
                d.name() == "v_cndmask_b32"
                    && cx.src_const(d, 0) == Some(0)
                    && cx.src_const(d, 1) == Some(u32::MAX)
            });
            if give_up {
                flag_regs.insert(n);
            }
        }
    }
    let abort_flag = match flag_regs.len() {
        0 => None,
        1 => flag_regs.iter().next().copied(),
        _ => return Err(format!("several iteration limit flags: {flag_regs:?}")),
    };
    let ctx = Eval::new(post_roots, view);
    let after_loads = cx.classify_loads(&after_insts, &after.iter().copied().collect::<Vec<_>>(), &ctx)?;
    let after_views = ctx.views.borrow().clone();

    // Region outputs: written in the region, read outside it (in the loop
    // after the region, or after the loop).
    let mut outputs: BTreeSet<u8> = BTreeSet::new();
    for &(b, i) in &region_insts {
        for &(r, w) in &cx.inst(b, i).writes {
            if let Reg::V(n) = r {
                let used = |list: &[(usize, usize)]| {
                    list.iter().any(|&(b2, i2)| {
                        !region_set.contains(&(b2, i2))
                            && eff_reads(cx.inst(b2, i2)).iter().any(|&(_, v)| v == w)
                    })
                };
                let phi_used = p.blocks.iter().any(|bl| bl.phis.iter().any(|ph| ph.args.contains(&w)));
                if used(&body_insts) || used(&after_insts) || phi_used {
                    outputs.insert(n);
                }
            }
        }
    }

    // Region inputs must be named things, values carried around the loop or
    // values from before it.
    let mut named: HashSet<u8> = (0..4).map(|k| result + k).collect();
    named.extend([kind, node48, flags, pointer, leaf, instance]);
    named.extend(tmin);
    named.extend(committed.iter().map(|c| c.0));
    named.extend(a.iter().copied());
    let mut trackers = Vec::new();
    let mut invariants = Vec::new();
    for (&n, &v) in &inputs {
        if named.contains(&n) {
            continue;
        }
        match cx.defs.get(&v) {
            Some(&Def::Phi(b, _)) if b == l.header => trackers.push(n),
            Some(d) if !l.body.contains(&d.block()) => invariants.push(n),
            None => invariants.push(n),
            _ => {
                return Err(format!(
                    "the region reads v{n}, which is neither a named value nor carried around the loop"
                ));
            }
        }
    }

    Ok(Trace {
        form: Nodes::Bits64,
        entry: blk(entry).insts.last().map_or(blk(entry).offset, |i| i.machine.offset),
        header: blk(l.header).offset,
        entry_from: blk(entry).offset,
        exit: blk(exit).offset,
        test: test.machine.offset,
        top_test: None,
        result,
        extent: a[2],
        origin: [a[3], a[4], a[5]],
        direction: [a[6], a[7], a[8]],
        view,
        mask,
        pointer,
        kind,
        node48,
        flags,
        opaque_test,
        opacity,
        tmin,
        region,
        accept,
        committed,
        leaf,
        instance: Reg::V(instance),
        region_loads,
        after_loads,
        after_views,
        region_inputs: inputs.keys().copied().collect(),
        trackers,
        invariants,
        region_outputs: outputs.into_iter().collect(),
        live_out: live_out.into_iter().collect(),
        abort_flag,
        first_hit: false,
        ray_flags: None,
    })
}

/// The instance mask test and the register of the +48 dword it tests.
///
/// The +48 dword (first of the node's dwordx4) holds the instance ID in its
/// low 24 bits and the mask in its top byte. The test is one of
/// `v_and_b32 (mask << 24), node48`, with the shifted mask a literal or the
/// loop invariant `s_lshl_b32 / v_lshlrev_b32 (r, 24)`, or `node48 >> n` for
/// n >= 24 (the compiler drops the bits of a constant mask that are clear
/// from the top).
fn find_mask(cx: &Cx, l: &Loop, body_insts: &[(usize, usize)]) -> Result<(Mask, u8), String> {
    let mut x4: HashSet<Ssa> = HashSet::new();
    for &(b, i) in body_insts {
        let inst = cx.inst(b, i);
        if let Fields::Flat {
            dst: Some(Operand::Vector { reg, .. }),
            ..
        } = &inst.fields
            && inst.name() == "global_load_dwordx4"
            && let Some(w) = inst.write(Reg::V(*reg))
        {
            x4.insert(w);
        }
    }
    let mut found: Vec<(Mask, u8)> = Vec::new();
    for &(b, i) in body_insts {
        let inst = cx.inst(b, i);
        if !plain(inst) {
            continue;
        }
        let n48 = |k: usize| {
            let Operand::Vector { reg, .. } = *ops(inst).get(k)? else {
                return None;
            };
            let v = inst.read(Reg::V(reg))?;
            // The load is conditional: the value is a merge with the old one.
            x4.iter().any(|&w| carries(cx, v, w)).then_some(reg)
        };
        match inst.name() {
            "v_and_b32" => {
                let Some(reg) = n48(1) else { continue };
                let top = |c: u32| (c & 0xff_ffff == 0 && c != 0).then_some(Mask::Const((c >> 24) as u8));
                let mask = match cx.src(inst, 0) {
                    Some(Src::C(c)) => top(c),
                    Some(Src::V(v)) => match cx.konst(v) {
                        Some(c) => top(c),
                        None => {
                            let Some(d) = cx.def_of(v) else { continue };
                            let (r, sh) = match d.name() {
                                "s_lshl_b32" => (0, 1),
                                "v_lshlrev_b32" => (1, 0),
                                _ => continue,
                            };
                            if cx.src_const(d, sh) != Some(24) {
                                continue;
                            }
                            let Some(r) = ops(d).get(r).and_then(reg_of) else {
                                continue;
                            };
                            let Some(rv) = d.read(r) else { continue };
                            let inside = cx
                                .defs
                                .get(&cx.through(rv))
                                .is_some_and(|x| l.body.contains(&x.block()));
                            if inside {
                                return Err(format!("the mask register {r:?} changes in the loop"));
                            }
                            Some(Mask::Reg(r))
                        }
                    },
                    None => None,
                };
                if let Some(m) = mask {
                    found.push((m, reg));
                }
            }
            "v_lshrrev_b32" => {
                if let (Some(reg), Some(n @ 24..=31)) = (n48(1), cx.src_const(inst, 0)) {
                    // The shifted value is only tested: against zero or
                    // with the other half of the instance test.
                    let tested = inst.writes.iter().all(|&(_, w)| {
                        body_insts.iter().all(|&(b2, i2)| {
                            let u = cx.inst(b2, i2);
                            !eff_reads(u).iter().any(|&(_, v)| v == w)
                                || matches!(
                                    u.name(),
                                    "v_and_b32" | "v_cmp_ne_u32" | "v_cmp_eq_u32" | "v_cmp_lt_u32" | "v_cmp_gt_u32"
                                )
                        })
                    });
                    // An `and` with 1, or with a select of 0 and 1, keeps bit n
                    // alone (`(node48 >> 30) & 1`): the mask is that bit.
                    let one = |v: Ssa| {
                        cx.konst(v) == Some(1)
                            || cx.def_of(v).is_some_and(|d| {
                                d.name() == "v_cndmask_b32"
                                    && cx.src_const(d, 0) == Some(0)
                                    && cx.src_const(d, 1) == Some(1)
                            })
                    };
                    let single = inst.writes.iter().all(|&(_, w)| {
                        body_insts.iter().all(|&(b2, i2)| {
                            let u = cx.inst(b2, i2);
                            let reads: Vec<Ssa> = eff_reads(u).iter().map(|&(_, v)| v).collect();
                            !reads.contains(&w)
                                || (u.name() == "v_and_b32"
                                    && (0..2).any(|k| cx.src_val(u, k).is_some_and(|v| v != w && one(v))))
                        })
                    });
                    if tested {
                        let bits = if single { 1u32 << (n - 24) } else { 0xffu32 << (n - 24) };
                        found.push((Mask::Const(bits as u8), reg));
                    }
                }
            }
            // `node48 > 2^n - 1`: the same as `node48 >> n != 0`.
            "v_cmp_lt_u32" | "v_cmp_gt_u32" => {
                let (v, c) = if inst.name() == "v_cmp_lt_u32" { (1, 0) } else { (0, 1) };
                if let (Some(reg), Some(c)) = (n48(v), cx.src_const(inst, c))
                    && let Some(n @ 24..=31) = (c.wrapping_add(1) != 0 && c.wrapping_add(1).is_power_of_two())
                        .then(|| c.wrapping_add(1).trailing_zeros())
                {
                    found.push((Mask::Const((0xffu32 << (n - 24)) as u8), reg));
                }
            }
            _ => {}
        }
    }
    match found.as_slice() {
        [m] => Ok(*m),
        [] => Err("no instance mask test".into()),
        m => Err(format!("{} instance mask tests", m.len())),
    }
}

/// The opacity bits (2 bits) the instance step writes into the flags value
/// `v` (`v_bfi_b32 flags, 60, (x & 3 | C) << 2, old`: bits 4-5 are C's bits
/// 2-3), through merges; constants written before the loop are left out,
/// anything else is `None`.
fn opacity_bits(cx: &Cx, body: &BTreeSet<usize>, v: Ssa, seen: &mut HashSet<Ssa>, out: &mut Vec<Option<u8>>) {
    let v = cx.through(v);
    if !seen.insert(v) || out.len() > 16 {
        return;
    }
    match cx.defs.get(&v) {
        Some(&Def::Phi(b, i)) => {
            for &a in &cx.p.blocks[b].phis[i].args {
                opacity_bits(cx, body, a, seen, out);
            }
            return;
        }
        // What the loop starts with: a triangle is tested after an instance.
        Some(d) if !body.contains(&d.block()) => return,
        None => return,
        _ => {}
    }
    if cx.konst(v).is_some() {
        return;
    }
    // Through inserts of other bits (`v_bfi_b32` with a mask that leaves
    // bits 4-5 alone takes them from its third operand).
    let mut at = v;
    let mut bits = None;
    for _ in 0..8 {
        let Some(bfi) = cx.def_of(at).filter(|d| d.name() == "v_bfi_b32") else { break };
        let Some(mask) = cx.src_const(bfi, 0) else { break };
        if mask & 0x30 == 0 {
            let Some(old) = cx.src_val(bfi, 2) else { break };
            at = old;
            continue;
        }
        if mask & 0x30 != 0x30 {
            break;
        }
        bits = (|| {
            let shl = cx.def_of(cx.src_val(bfi, 1)?).filter(|d| d.name() == "v_lshlrev_b32" && cx.src_const(d, 0) == Some(2))?;
            let ao = cx.def_of(cx.src_val(shl, 1)?).filter(|d| d.name() == "v_and_or_b32" && cx.src_const(d, 1) == Some(3))?;
            cx.src_const(ao, 2).map(|c| ((c >> 2) & 3) as u8)
        })();
        break;
    }
    out.push(bits);
}

/// Whether `v` is `target`, or a merge of values one of which carries it.
fn carries(cx: &Cx, v: Ssa, target: Ssa) -> bool {
    let mut seen = HashSet::new();
    let mut work = vec![v];
    while let Some(v) = work.pop() {
        if cx.same(v, target) {
            return true;
        }
        if seen.insert(v)
            && let Some(&Def::Phi(b, i)) = cx.defs.get(&v)
        {
            work.extend(&cx.p.blocks[b].phis[i].args);
        }
    }
    false
}

/// What a candidate value computed in the region is, from the test results.
fn classify(cx: &Cx, v: Ssa, res: &[Ssa]) -> Option<Value> {
    let inst = cx.def_of(v)?;
    // In an else block the test's result is what it was before the then side.
    let same = |a: Ssa, b: Ssa| cx.same(a, b) || cx.else_arg(cx.through(a)).is_some_and(|x| cx.same(x, b));
    match inst.name() {
        "v_mul_legacy_f32" | "v_mul_f32" if plain(inst) => {
            let (a, b) = (cx.src_val(inst, 0)?, cx.src_val(inst, 1)?);
            for (r, n) in [(a, b), (b, a)] {
                let Some(rcp) = cx.def_of(r) else { continue };
                if rcp.name() != "v_rcp_f32" || !cx.src_val(rcp, 0).is_some_and(|x| same(x, res[1])) {
                    continue;
                }
                return [(0, Value::T), (2, Value::BaryI), (3, Value::BaryJ)]
                    .into_iter()
                    .find(|&(k, _)| same(n, res[k]))
                    .map(|x| x.1);
            }
            None
        }
        "v_xor_b32" if plain(inst) => (0..2).find_map(|k| {
            let c = cx.def_of(cx.src_val(inst, k)?)?;
            let (x, y) = (cx.src_const(c, 0)?, cx.src_const(c, 1)?);
            (c.name() == "v_cndmask_b32" && matches!((x, y), (0xff, 0xfe) | (0xfe, 0xff)))
                .then_some(Value::Facing)
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Container, FourCC, gfx10, ir, native_programs};

    fn dir() -> std::path::PathBuf {
        std::env::var_os("VICTORY_SHADER_SAVE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/shader-save21")
            })
    }

    /// The decoded code and IR of a saved compute program.
    fn load(file: &str) -> Option<(Vec<Instruction>, Program)> {
        let bytes = std::fs::read(dir().join(file)).ok()?;
        let container = Container::parse(&bytes).ok()?;
        let part = container
            .part(FourCC::DXIL)
            .or(container.part(FourCC::ACCC))?;
        let native = native_programs(part.data).ok()?.into_iter().next()?;
        let insts = gfx10::decode(&native.code).ok()?;
        let p = ir::build(&native.code, native.wave64, native.vgprs).ok()?;
        Some((insts, p))
    }

    /// The 32-bit form (`image_bvh_intersect_ray`, two nested loops, one
    /// pointer for the wave): `RTDistantShadowTrace32`'s first traversal.
    #[test]
    fn a1b20bc4_first_loop() {
        let Some((insts, p)) = load("a1b20bc47e3c9597.compute.cdxil") else {
            eprintln!("no saved a1b20bc47e3c9597 (VICTORY_SHADER_SAVE): skipped");
            return;
        };
        let all = loops(&insts, &p);
        assert_eq!(all.len(), 4);
        let t = all[0].as_ref().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(t.form, Nodes::Bits32);
        assert_eq!((t.header, t.entry_from, t.exit, t.entry), (0x908, 0x8c0, 0x1720, 0x904));
        assert_eq!((t.test, t.top_test, t.result), (0x1050, Some(0x96c), 48));
        assert_eq!(t.extent, 27);
        assert_eq!(t.origin, [12, 17, 18]);
        assert_eq!(t.direction, [14, 15, 16]);
        assert_eq!(
            t.view,
            View {
                registers: 80,
                table: 84,
                offset: 0x60
            }
        );
        assert_eq!(t.mask, Mask::Const(0xa0));
        assert_eq!((t.pointer, t.kind, t.node48, t.flags), (43, 52, 28, 40));
        assert_eq!(t.tmin, Some(22));
        assert!(t.opaque_test);
        assert_eq!(t.region, 0x1278..0x1554);
        assert_eq!(t.accept, None);
        let mut c = t.committed.clone();
        c.sort();
        let mut want = vec![(27, Value::T), (24, Value::Leaf), (25, Value::Instance)];
        want.sort();
        assert_eq!(c, want);
        assert_eq!((t.leaf, t.instance), (29, Reg::S(92)));
        use Field::*;
        assert_eq!(
            t.region_loads,
            [
                (0x134c, Contribution),
                (0x1384, BlasBase),
                (0x13b4, Geometry),
                (0x144c, InstanceId)
            ]
        );
        assert_eq!(
            t.after_loads,
            [(0x1778, Contribution), (0x1798, BlasBase), (0x17c4, Geometry)]
        );
        assert_eq!(t.after_views, [t.view]);
        assert_eq!(t.region_inputs, [12, 17, 18, 22, 24, 25, 27, 28, 29, 40, 43, 48, 49, 52]);
        assert!(t.trackers.is_empty() && t.invariants.is_empty());
        assert_eq!(t.live_out, [24, 25]);
        assert_eq!(t.abort_flag, None);
        assert!(t.first_hit);
        assert_eq!(t.ray_flags, Some(0));
        // The second traversal asks for no instance and uses another view; the
        // third has no nop before its header.
        let t = all[1].as_ref().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((t.header, t.entry, t.exit), (0x19a0, 0x199c, 0x27a8));
        assert_eq!(t.view.offset, 0x20);
        let mut c = t.committed.clone();
        c.sort();
        assert_eq!(c, [(21, Value::T), (25, Value::Leaf)]);
        assert_eq!(t.instance, Reg::S(93));
        assert!(t.after_loads.is_empty());
        let t = all[2].as_ref().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((t.header, t.entry), (0x2d18, 0x2d14));
    }

    #[test]
    fn f22a76fc_first_loop() {
        let Some((insts, p)) = load("f22a76fcb967ee59.compute.cdxil") else {
            eprintln!("no saved f22a76fcb967ee59 (VICTORY_SHADER_SAVE): skipped");
            return;
        };
        let all = loops(&insts, &p);
        assert_eq!(all.len(), 5);
        let t = all[0].as_ref().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((t.header, t.entry_from, t.exit), (0x8b0, 0x7bc, 0x1210));
        assert_eq!((t.test, t.result), (0xb1c, 48));
        assert_eq!(t.extent, 28);
        assert_eq!(t.origin, [33, 35, 41]);
        assert_eq!(t.direction, [26, 32, 36]);
        assert_eq!(
            t.view,
            View {
                registers: 20,
                table: 28,
                offset: 0x20
            }
        );
        assert_eq!(t.mask, Mask::Const(0xda));
        assert_eq!((t.pointer, t.kind, t.node48, t.flags), (47, 52, 37, 34));
        assert_eq!(t.region, 0xe1c..0x10dc);
        assert_eq!(t.accept, Some(59));
        let mut c = t.committed.clone();
        c.sort();
        let mut want = vec![
            (28, Value::T),
            (29, Value::Facing),
            (30, Value::Leaf),
            (31, Value::Instance),
            (17, Value::BaryI),
            (27, Value::BaryJ),
        ];
        want.sort();
        assert_eq!(c, want);
        assert_eq!((t.leaf, t.instance), (20, Reg::V(22)));
        use Field::*;
        assert_eq!(
            t.region_loads,
            [
                (0xf1c, Contribution),
                (0xf48, BlasBase),
                (0xf78, Geometry),
                (0x1014, InstanceId)
            ]
        );
        assert_eq!(
            t.after_loads,
            [
                (0x12ac, Contribution),
                (0x12d8, BlasBase),
                (0x1308, Geometry),
                (0x1354, BlasBase),
                (0x1384, Geometry),
                (0x13d0, InstanceIndex),
                (0x1404, BlasBase),
                (0x1444, Primitive)
            ]
        );
        assert_eq!(t.abort_flag, Some(45));
        for r in [17, 21, 25, 27, 28, 29, 30, 31, 45] {
            assert!(t.live_out.contains(&r), "v{r} live out: {:?}", t.live_out);
        }
        eprintln!("{t:#x?}");
    }

    /// The recognised loop of a saved program with this header offset.
    fn trace_at(file: &str, header: usize) -> Option<Trace> {
        let Some((insts, p)) = load(file) else {
            eprintln!("no saved {file} (VICTORY_SHADER_SAVE): skipped");
            return None;
        };
        let t = loops(&insts, &p)
            .into_iter()
            .find_map(|r| match r {
                Ok(t) if t.header == header => Some(t),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no recognised loop at {header:#x}"));
        Some(t)
    }

    /// The code after the loop is shared with another traversal (two views),
    /// an else block's reads skip the writes of its then side, and the
    /// structure base comes back from a view's `base >> 8` pair.
    #[test]
    fn f22a76fc_shared_tail() {
        let Some(t) = trace_at("f22a76fcb967ee59.compute.cdxil", 0x1738) else {
            return;
        };
        assert_eq!((t.entry_from, t.exit), (0x1620, 0x21b0));
        assert_eq!((t.test, t.result, t.extent), (0x1994, 55, 37));
        assert_eq!(t.mask, Mask::Const(0xda));
        assert_eq!((t.pointer, t.kind, t.node48, t.flags), (54, 59, 38, 48));
        assert!(t.opaque_test);
        assert_eq!(t.region, 0x1c9c..0x207c);
        assert_eq!(t.accept, Some(68));
        let mut c = t.committed.clone();
        c.sort();
        let mut want = vec![
            (34, Value::BaryJ),
            (33, Value::BaryI),
            (36, Value::Instance),
            (35, Value::Leaf),
            (30, Value::Facing),
            (37, Value::T),
        ];
        want.sort();
        assert_eq!(c, want);
        use Field::*;
        assert_eq!(
            t.region_loads,
            [
                (0x1d9c, Contribution),
                (0x1dc8, BlasBase),
                (0x1df8, Geometry),
                (0x1e94, InstanceId),
                (0x1f14, BlasBase),
                (0x1f60, Primitive),
                (0x1fdc, InstanceId)
            ]
        );
        assert_eq!(
            t.after_loads,
            [
                (0x2d10, Contribution),
                (0x2d3c, BlasBase),
                (0x2d70, Geometry),
                (0x2db8, BlasBase),
                (0x2dec, Geometry),
                (0x2e38, InstanceIndex),
                (0x2e6c, BlasBase),
                (0x2eac, Primitive)
            ]
        );
        let own = View {
            registers: 24,
            table: 28,
            offset: 0x60,
        };
        let other = View {
            registers: 20,
            table: 28,
            offset: 0x20,
        };
        assert_eq!(t.view, own);
        assert_eq!(t.after_views, [own, other]);
    }

    /// No title code: the region culls and commits at once, the instance
    /// mask is `node48 >> 30`, and no opaque test is left.
    #[test]
    fn f607780a_direct_commit() {
        let Some(t) = trace_at("f607780aa8e502d0.compute.cdxil", 0x438) else {
            return;
        };
        assert_eq!((t.test, t.result, t.extent), (0x688, 35, 14));
        assert_eq!(t.origin, [16, 47, 17]);
        assert_eq!(t.direction, [19, 21, 5]);
        assert_eq!(t.mask, Mask::Const(0xc0));
        assert_eq!((t.pointer, t.kind, t.node48, t.flags), (31, 39, 22, 15));
        assert!(!t.opaque_test);
        assert_eq!(t.tmin, None);
        assert_eq!(t.region, 0x990..0xa0c);
        assert_eq!(t.accept, None);
        let mut c = t.committed.clone();
        c.sort();
        assert_eq!(c, [(7, Value::Leaf), (14, Value::T)]);
        assert_eq!((t.leaf, t.instance), (9, Reg::V(13)));
        assert!(t.region_loads.is_empty() && t.after_loads.is_empty());
    }

    /// The ray's minimum distance is a register, the mask is `node48 >> 31`.
    #[test]
    fn s0873f80d_tmin() {
        let Some(t) = trace_at("0873f80dd84a3c5c.compute.cdxil", 0x6e0) else {
            return;
        };
        assert_eq!((t.test, t.result, t.extent), (0x930, 39, 18));
        assert_eq!(t.mask, Mask::Const(0x80));
        assert_eq!(t.tmin, Some(7));
        assert!(!t.opaque_test);
        assert_eq!(t.region, 0xc38..0xcb4);
        let mut c = t.committed.clone();
        c.sort();
        assert_eq!(c, [(15, Value::Leaf), (18, Value::T)]);
    }

    /// The opaque test is there but the title's code commits through a
    /// compare of its own (no accept register); the mask is `node48 > 0xffffff`.
    #[test]
    fn f22a76fc_compare_commit() {
        let Some(t) = trace_at("f22a76fcb967ee59.compute.cdxil", 0x2ff0) else {
            return;
        };
        assert_eq!((t.test, t.result, t.extent), (0x329c, 53, 16));
        assert_eq!(t.mask, Mask::Const(0xff));
        assert!(t.opaque_test);
        assert_eq!((t.pointer, t.kind, t.node48, t.flags), (48, 57, 39, 37));
        assert_eq!(t.region, 0x35cc..0x36d4);
        assert_eq!(t.accept, None);
        let mut c = t.committed.clone();
        c.sort();
        assert_eq!(c, [(16, Value::T), (31, Value::Leaf)]);
        assert_eq!(t.abort_flag, Some(49));
    }

    /// Wave64: the exec save is `s_mov_b64 sX, exec`.
    #[test]
    fn f76abe01_wave64() {
        let Some(t) = trace_at("f76abe011ea678b3.compute.cdxil", 0x868) else {
            return;
        };
        assert_eq!((t.test, t.result, t.extent), (0xad0, 49, 25));
        assert_eq!(t.mask, Mask::Const(0xda));
        assert_eq!(t.region, 0xddc..0x11bc);
        assert_eq!(t.accept, Some(62));
        assert_eq!(t.view, View { registers: 0, table: 44, offset: 0x20 });
        assert_eq!(t.after_views, [t.view]);
        assert_eq!(t.after_loads.len(), 8);
    }

    /// A register mask: `s_lshl_b32 s3, s52, 24` then `v_and_b32 v52, s3, node48`.
    #[test]
    fn s6d7fe774_register_mask() {
        let Some((_, p)) = load("6d7fe7745ab9c6d8.compute.cdxil") else {
            eprintln!("no saved 6d7fe7745ab9c6d8 (VICTORY_SHADER_SAVE): skipped");
            return;
        };
        let cx = Cx::new(&p);
        let all = find_loops(&p);
        let l = all
            .iter()
            .find(|l| p.blocks[l.header].offset == 0xb88)
            .unwrap();
        let (mask, node48) = find_mask(&cx, l, &insts_of(&p, &l.body)).unwrap();
        assert_eq!((mask, node48), (Mask::Reg(Reg::S(52)), 44));
    }

    /// `VICTORY_SHADER_SAVE`: the recipe of every loop of every saved
    /// program with `image_bvh64` or `image_bvh`.
    #[test]
    #[ignore]
    fn scan_saved() {
        let mut names: Vec<_> = std::fs::read_dir(dir())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().into_string().unwrap())
            .filter(|n| n.ends_with(".cdxil"))
            .collect();
        names.sort();
        let verbose = std::env::var_os("VICTORY_WALKER_VERBOSE").is_some();
        let (mut ok, mut bad) = (0, 0);
        let (mut ok32, mut bad32) = (0, 0);
        for n in names {
            let Some((insts, p)) = load(&n) else { continue };
            if !insts
                .iter()
                .any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
            {
                continue;
            }
            let wide = insts
                .iter()
                .any(|i| i.name() == Some("image_bvh_intersect_ray"));
            for r in loops(&insts, &p) {
                match r {
                    Ok(t) => {
                        if t.form == Nodes::Bits32 {
                            ok32 += 1;
                        } else {
                            ok += 1;
                        }
                        println!("{n} OK {:?} header {:#x} region {:#x?} accept {:?} committed {:?}", t.form, t.header, t.region, t.accept, t.committed);
                        if verbose {
                            println!("{t:#x?}");
                        }
                    }
                    Err(e) => {
                        if wide {
                            bad32 += 1;
                        } else {
                            bad += 1;
                        }
                        println!("{n} NO {e}");
                    }
                }
            }
        }
        println!("loops ok {ok} rejected {bad}");
        println!("32-bit programs' loops ok {ok32} rejected {bad32}");
    }

    /// `VICTORY_WALKER_LIST=program:from:to` (hex offsets): a listing.
    #[test]
    #[ignore]
    fn list_saved() {
        let Ok(spec) = std::env::var("VICTORY_WALKER_LIST") else {
            return;
        };
        let f: Vec<&str> = spec.split(':').collect();
        let file = std::fs::read_dir(dir())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().into_string().unwrap())
            .find(|n| n.starts_with(f[0]) && n.ends_with(".cdxil"))
            .unwrap();
        let (insts, p) = load(&file).unwrap();
        let from = usize::from_str_radix(f[1], 16).unwrap();
        let to = usize::from_str_radix(f[2], 16).unwrap();
        for i in insts.iter().filter(|i| (from..to).contains(&i.offset)) {
            println!("{:#06x}  {}", i.offset, i.text(p.wave64));
        }
        for l in loops(&insts, &p) {
            match l {
                Ok(t) => println!("OK {:#x}", t.header),
                Err(e) => println!("NO {e}"),
            }
        }
    }
}
