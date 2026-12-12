//! A traversal loop the walker recipe understands ([`crate::walker`]),
//! replaced by a native ray query.
//!
//! The loop's entry jumps to new code at the end of the program instead:
//! `v_rq_trace` over the structure the loop starts at, then a `Proceed()`
//! loop that runs a copy of the title's candidate region for each
//! non-opaque triangle (opaque ones the host commits by itself), with the
//! registers the region reads set from the candidate as the console's node
//! test would leave them, and its node reads replaced by the query's
//! values. The region's accept flag commits the candidate. After the query
//! the committed registers get the committed hit, and the code jumps to the
//! loop's exit. Node reads after the loop (through the committed pointers,
//! which become 8 where something is hit, else 0) read the committed hit.
//!
//! Where no native structure stands for the console's, nothing is hit.
//! Anything the recipe does not account for leaves the program as it is.

use std::collections::BTreeSet;

use super::patch::asm::*;
use super::patch::{Branch, Label, Patch, Seq, Target};
use crate::emit::RqValue;
use crate::gfx10::pseudo::{self, GET_FACING, GET_HIT_POINTER, GET_IF_HIT};
use crate::gfx10::{Encoding, Instruction, Operand};
use crate::ir::{Program, Reg};
use crate::walker::{Field, Mask, Nodes, Trace, Value};

/// The stand-in of a committed or candidate node pointer: not null, a
/// triangle node, the first triangle in it.
const POINTER: i32 = 8;

/// The stand-in node's selector byte for triangle 0 (bits 1:0 the vertex
/// barycentric I weighs, 3:2 the one J weighs): vertices 0, 1, 2 are the
/// input triangle's.
const SELECTOR: i32 = 1 | 2 << 2;

/// Where the stand-in node lies: [`POINTER`]'s node past a bottom level base
/// of 0 (`(pointer >> 3) << 6`).
pub(crate) const NODE_AT: u32 = (POINTER as u32 >> 3) << 6;

/// The rewritten program and the VGPRs it takes, and per loop of the
/// walker's whether it was rewritten or why not.
pub(crate) fn rewrite(
    list: &[Instruction],
    code_len: usize,
    p: &Program,
    wave64: bool,
    container: u64,
) -> (Option<(Vec<Instruction>, u16)>, Vec<Result<usize, String>>) {
    let traces = crate::walker::loops(list, p);
    if wave64 {
        let why = "a wave64 program".to_string();
        return (None, traces.iter().map(|_| Err(why.clone())).collect());
    }
    let mut used = BTreeSet::new();
    for b in &p.blocks {
        for i in &b.insts {
            used.extend(i.reads.iter().chain(&i.writes).map(|r| r.0));
        }
    }
    let free = |s: u8| !used.contains(&Reg::S(s));
    // Four SGPRs in a row for the structure's view, loaded again where the
    // query starts (the loop's own may be gone by then), and one more.
    let Some(quad) = (40..100u8)
        .rev()
        .step_by(4)
        .map(|s| s & !3)
        .find(|&s| (s..s + 4).all(free))
    else {
        let why = "no SGPRs to spare".to_string();
        return (None, traces.iter().map(|_| Err(why.clone())).collect());
    };
    let Some(spare) = (40..106u8)
        .rev()
        .find(|&s| free(s) && !(quad..quad + 4).contains(&s))
    else {
        let why = "no SGPR to spare".to_string();
        return (None, traces.iter().map(|_| Err(why.clone())).collect());
    };
    // A VGPR the program never names, else one more than it has, for a
    // region that commits without an accept flag.
    let vspare = (0..u8::try_from(p.vgprs.min(255)).unwrap_or(255))
        .rev()
        .find(|&v| !used.contains(&Reg::V(v)))
        .or_else(|| u8::try_from(p.vgprs).ok());
    let mut vgprs = vspare.map_or(p.vgprs, |v| p.vgprs.max(u16::from(v) + 1));
    // Parity's registers come after every other.
    let parity = (super::parity() && crate::emit::rt_count::enabled())
        .then(|| u8::try_from(vgprs).ok())
        .flatten();
    let mut patch = Patch::new();
    let mut report: Vec<Result<usize, String>> = Vec::new();
    let mut query = 0u8;
    // Loops whose code after them is one (its node reads shared): one query
    // for all of them, each lane having come from one; all or none.
    let mut groups: Vec<Vec<Trace>> = Vec::new();
    for t in traces {
        match t {
            Ok(t) if super::loop_filter().is_some_and(|l| !l.contains(&t.header)) => {
                report.push(Err(format!(
                    "loop at {:#x}: left out (VICTORY_RT_NATIVE_LOOPS)",
                    t.header
                )));
            }
            Ok(t) => match groups.iter_mut().find(|g| {
                g.iter().any(|o| {
                    o.after_loads
                        .iter()
                        .any(|a| t.after_loads.iter().any(|b| a.0 == b.0))
                })
            }) {
                Some(g) => g.push(t),
                None => groups.push(vec![t]),
            },
            Err(e) => report.push(Err(e)),
        }
    }
    // One query object for every loop where the loops come one after the
    // other in the code, each group's node reads after it before the next
    // one starts: the host's ray queries are dear, and a query is done
    // with once its committed hit is read.
    groups.sort_by_key(|g| g.iter().map(|t| t.header).min());
    let span = |g: &[Trace]| {
        let start = g
            .iter()
            .map(|t| t.header.min(t.entry_from))
            .min()
            .unwrap_or(0);
        let end = g
            .iter()
            .flat_map(|t| t.after_loads.iter().map(|a| a.0).chain([t.exit]))
            .max()
            .unwrap_or(0);
        start..end
    };
    let sequential = groups
        .windows(2)
        .all(|w| span(&w[0]).end < span(&w[1]).start);
    if groups.len() > 1 {
        eprintln!(
            "RT-NATIVE-TRACE {} groups of loops, {}",
            groups.len(),
            if sequential {
                "one query"
            } else {
                "a query each"
            }
        );
        if std::env::var_os("VICTORY_TRACES").is_some() {
            for g in &groups {
                let r = span(g);
                let h: Vec<String> = g.iter().map(|t| format!("{:#x}", t.header)).collect();
                eprintln!("RT-NATIVE-TRACE group {} spans {:#x}..{:#x}", h.join(" "), r.start, r.end);
            }
        }
    }
    let colors = match sequential || !super::share_query() {
        true => vec![None; groups.len()],
        false => share(p, &groups).into_iter().map(Some).collect(),
    };
    if std::env::var_os("VICTORY_TRACES").is_some() && colors.iter().any(Option::is_some) {
        eprintln!("RT-NATIVE-TRACE queries shared: {colors:?}");
    }
    for (group, color) in groups.into_iter().zip(colors) {
        let fail = |report: &mut Vec<Result<usize, String>>, why: String| {
            report.extend(group.iter().map(|t| {
                Err(match why.starts_with("loop at ") {
                    true if group.len() == 1 => why.clone(),
                    _ => format!("loop at {:#x}: {why}", t.header),
                })
            }));
        };
        if query == pseudo::QUERIES {
            fail(&mut report, "too many queries".into());
            continue;
        }
        if group.iter().any(|t| t.after_views.len() > group.len()) {
            fail(
                &mut report,
                "the code after the loop is shared with a traversal not understood".into(),
            );
            continue;
        }
        let mut one = patch.clone();
        let mut needed = 0u16;
        let done = group.iter().enumerate().try_for_each(|(k, t)| {
            let q = match color {
                Some(c) => c,
                None if sequential => 0,
                None => query,
            };
            let slot = crate::emit::rt_count::parity_slot(container, t.header);
            if parity.is_some() {
                eprintln!(
                    "RT-NATIVE-TRACE {container:016x} loop {:#x}: parity slot {slot}",
                    t.header
                );
            }
            let parity = parity.map(|b| (b, slot));
            needed = needed.max(
                one_loop(
                    &mut one,
                    list,
                    p,
                    t,
                    q,
                    (spare, vspare, quad),
                    k == 0,
                    parity,
                )
                .map_err(|e| format!("loop at {:#x}: {e}", t.header))?,
            );
            Ok::<(), String>(())
        });
        match done.and_then(|()| one.apply(list, code_len).map_err(|e| e.to_string())) {
            Ok(_) => {
                patch = one;
                vgprs = vgprs.max(parity.map_or(0, u16::from) + needed);
                query += u8::from(!sequential || query == 0);
                report.extend(group.iter().map(|t| Ok(t.header)));
            }
            Err(e) => fail(&mut report, e),
        }
    }
    if query == 0 {
        return (None, report);
    }
    (patch.apply(list, code_len).ok().map(|l| (l, vgprs)), report)
}

/// A query per group of loops, the same for groups whose queries are never
/// live at once: a group's query is live in every block from which one of
/// its node reads after the loops is reached without passing one of its
/// loops' headers. Two groups conflict where one's headers or node reads
/// lie where the other's query is live.
fn share(p: &Program, groups: &[Vec<Trace>]) -> Vec<u8> {
    use std::collections::HashSet;
    let heads = |g: &[Trace]| -> HashSet<usize> {
        let at: HashSet<usize> = g.iter().map(|t| t.header).collect();
        (0..p.blocks.len())
            .filter(|&b| at.contains(&p.blocks[b].offset))
            .collect()
    };
    let uses = |g: &[Trace]| -> HashSet<usize> {
        let at: HashSet<usize> = g
            .iter()
            .flat_map(|t| t.after_loads.iter().map(|a| a.0))
            .collect();
        (0..p.blocks.len())
            .filter(|&b| p.blocks[b].insts.iter().any(|i| at.contains(&i.machine.offset)))
            .collect()
    };
    // A lane whose EXEC bit is off where a header is passed again keeps the
    // query it had, so a header does not end the query's life: live is
    // every block after a header from which a node read is reached.
    let reach = |from: HashSet<usize>, next: &dyn Fn(usize) -> Vec<usize>| {
        let mut seen = from;
        let mut todo: Vec<usize> = seen.iter().copied().collect();
        while let Some(b) = todo.pop() {
            for q in next(b) {
                if seen.insert(q) {
                    todo.push(q);
                }
            }
        }
        seen
    };
    let live = |g: &[Trace]| -> HashSet<usize> {
        let back = reach(uses(g), &|b| p.blocks[b].preds.clone());
        let fwd = reach(heads(g), &|b| p.blocks[b].exit.successors());
        back.intersection(&fwd).copied().collect()
    };
    let info: Vec<_> = groups
        .iter()
        .map(|g| {
            let mut mark = heads(g);
            mark.extend(uses(g));
            let l = live(g);
            if std::env::var_os("VICTORY_TRACES").is_some() {
                eprintln!(
                    "RT-NATIVE-TRACE group {:#x}: {} header blocks, {} with node reads, query live in {}",
                    g[0].header,
                    heads(g).len(),
                    uses(g).len(),
                    l.len()
                );
            }
            (l, mark)
        })
        .collect();
    let clash = |a: usize, b: usize| {
        !info[a].0.is_disjoint(&info[b].1) || !info[b].0.is_disjoint(&info[a].1)
    };
    let mut colors: Vec<u8> = Vec::new();
    for g in 0..groups.len() {
        let c = (0..pseudo::QUERIES)
            .find(|&c| (0..g).all(|o| colors[o] != c || !clash(o, g)))
            .unwrap_or(pseudo::QUERIES - 1);
        colors.push(c);
    }
    colors
}

fn branch_kind(name: &str) -> Option<Branch> {
    Some(match name {
        "s_branch" => Branch::Always,
        "s_cbranch_scc0" => Branch::Scc0,
        "s_cbranch_scc1" => Branch::Scc1,
        "s_cbranch_vccz" => Branch::Vccz,
        "s_cbranch_vccnz" => Branch::Vccnz,
        "s_cbranch_execz" => Branch::Execz,
        "s_cbranch_execnz" => Branch::Execnz,
        _ => return None,
    })
}

fn target_of(i: &Instruction) -> usize {
    (i.offset as i64 + 4 + 4 * i64::from(i.words[0] as u16 as i16)) as usize
}

fn end_of(i: &Instruction) -> usize {
    i.offset + 4 * i.words.len()
}

/// The query's value that stands for a node field: its instructions into
/// VGPR `dst`.
fn field_value(
    field: Field,
    candidate: bool,
    query: u8,
    dst: u8,
) -> Result<Vec<Instruction>, String> {
    use RqValue::*;
    let pick = |c: RqValue, k: RqValue| if candidate { c } else { k };
    let get = |what| pseudo::rq_get(0, query, what, dst);
    Ok(match field {
        Field::InstanceId => vec![get(pick(CandidateInstanceId, CommittedInstanceId))],
        Field::Contribution => vec![get(pick(
            CandidateInstanceContributionToHitGroupIndex,
            CommittedInstanceContributionToHitGroupIndex,
        ))],
        Field::InstanceIndex => vec![get(pick(CandidateInstanceIndex, CommittedInstanceIndex))],
        Field::Primitive => vec![get(pick(CandidatePrimitiveIndex, CommittedPrimitiveIndex))],
        Field::Geometry => vec![
            get(pick(CandidateGeometryIndex, CommittedGeometryIndex)),
            v_lshlrev_b32(vgpr(dst), imm(8), vgpr(dst)),
        ],
        // Only ever an address of a node read that is replaced too.
        Field::BlasBase => vec![v_mov_b32(vgpr(dst), imm(0))],
        // The stand-in node holds the hit triangle's vertices as triangle 0
        // in input order: I weighs vertex 1, J vertex 2.
        Field::Selector => vec![v_mov_b32(vgpr(dst), imm(SELECTOR))],
        // Positions as they are: no scale.
        Field::BlasScale => vec![v_mov_b32(vgpr(dst), imm(0))],
        Field::Vertex | Field::ObjectToWorld(_) => return Err("a read of several dwords in place".into()),
        Field::Other(at) => return Err(format!("a node read at +{at:#x}")),
    })
}

/// The destination and address VGPRs of a vertex read (`global_load_dwordx3`).
fn vertex_operands(i: &Instruction) -> Result<(u8, u8), String> {
    match i.name() {
        Some("global_load_dwordx3") if i.words[0] & 0xfff == 0 => {
            Ok(((i.words[1] >> 24) as u8, i.words[1] as u8))
        }
        _ => Err(format!("a vertex read at {:#x} that is not three dwords", i.offset)),
    }
}

/// The destination VGPR of a node read.
fn load_dst(i: &Instruction) -> Result<u8, String> {
    match i.name() {
        Some("global_load_dword") => Ok((i.words[1] >> 24) as u8),
        _ => Err(format!(
            "a node read at {:#x} that is not one dword",
            i.offset
        )),
    }
}

/// Node reads replaced where they are, in `patch`, or in `copy` (the
/// region's copy) for the candidate's.
fn replacement(i: &Instruction, field: Field, candidate: bool, query: u8) -> Result<Seq, String> {
    let dst = load_dst(i)?;
    let mut seq = Seq::new();
    for x in field_value(field, candidate, query, dst)? {
        seq.inst(x);
    }
    Ok(seq)
}

/// The culling ray flag the loop applies: its instance step multiplies the
/// instance's cull direction (from `TRIANGLE_CULL_DISABLE` and
/// `FRONT_COUNTERCLOCKWISE`) by a constant, the query's cull flags folded
/// in: 1 back faces, -1 front faces, 0 none (`v_mul_i32_i24 vX, K, vX`).
fn cull_flags(list: &[Instruction], ranges: &[std::ops::Range<usize>]) -> Result<u32, String> {
    use crate::gfx10::Fields;
    let mut seen = BTreeSet::new();
    for i in list
        .iter()
        .filter(|i| ranges.iter().any(|r| r.contains(&i.offset)))
    {
        if i.name() != Some("v_mul_i32_i24") {
            continue;
        }
        let Fields::Valu(f) = i.fields(false) else {
            continue;
        };
        if let (
            Some(Operand::Vector { reg: d, .. }),
            [Operand::Const(k), Operand::Vector { reg: b, .. }],
        ) = (f.dst, f.src.as_slice())
            && d == *b
        {
            match k {
                128 => seen.insert(0u32),
                129 => seen.insert(0x10),
                193 => seen.insert(0x20),
                _ => continue,
            };
        }
    }
    match seen.len() {
        0 => Ok(0),
        1 => Ok(*seen.first().expect("one")),
        _ => Err("more than one cull factor in the loop".into()),
    }
}

/// The byte ranges of the loop's blocks, if only its preheader enters it.
fn body(p: &Program, t: &Trace) -> Result<Vec<std::ops::Range<usize>>, String> {
    let n = p.blocks.len();
    let headers: Vec<usize> = (0..n).filter(|&b| p.blocks[b].offset == t.header).collect();
    let mut fwd = vec![false; n];
    let mut work = headers.clone();
    while let Some(b) = work.pop() {
        if !std::mem::replace(&mut fwd[b], true) {
            work.extend(p.blocks[b].exit.successors());
        }
    }
    let mut inside = vec![false; n];
    let mut work = headers.clone();
    while let Some(b) = work.pop() {
        if fwd[b] && !std::mem::replace(&mut inside[b], true) {
            work.extend(p.blocks[b].preds.iter().copied());
        }
    }
    // Blocks only the loop reaches go with it (the 32-bit form leaves
    // through blocks of its own that jump to the exit).
    loop {
        let more: Vec<usize> = (0..n)
            .filter(|&b| {
                !inside[b]
                    && p.blocks[b].offset != t.exit
                    && !p.blocks[b].preds.is_empty()
                    && p.blocks[b].preds.iter().all(|&q| inside[q])
            })
            .collect();
        if more.is_empty() {
            break;
        }
        for b in more {
            inside[b] = true;
        }
    }
    let mut out = Vec::new();
    for b in (0..n).filter(|&b| inside[b]) {
        let block = &p.blocks[b];
        if block.offset == t.exit {
            return Err("the exit is in the loop".into());
        }
        if let Some(&q) = block
            .preds
            .iter()
            .find(|&&q| !inside[q] && p.blocks[q].offset != t.entry_from)
        {
            return Err(format!(
                "the loop is entered from {:#x}",
                p.blocks[q].offset
            ));
        }
        // To the next block: nops between blocks may be in none.
        let next = p
            .blocks
            .iter()
            .map(|b| b.offset)
            .filter(|&o| o > block.offset)
            .min()
            .unwrap_or(usize::MAX);
        out.push(block.offset..next);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn one_loop(
    patch: &mut Patch,
    list: &[Instruction],
    p: &Program,
    t: &Trace,
    query: u8,
    (spare, vspare, quad): (u8, Option<u8>, u8),
    after: bool,
    parity: Option<(u8, u16)>,
) -> Result<u16, String> {
    let at = |off: usize| {
        list.iter()
            .position(|i| i.offset == off)
            .ok_or_else(|| format!("no instruction at {off:#x}"))
    };
    // The 32-bit form (a wave's pointer in an SGPR, the search ending at
    // the first accepted candidate, an entry that falls through) is not
    // handled yet.
    // The 32-bit form: a wave's instance pointer in an SGPR, the search
    // ending at the first accepted candidate, an entry that falls through.
    let bits32 = t.form == Nodes::Bits32;
    if bits32 && parity.is_some() {
        return Err("parity of a 32-bit node test traversal".into());
    }
    let instance = match t.instance {
        Reg::V(v) => Some(v),
        Reg::S(_) if bits32 => None,
        _ => return Err("an instance pointer outside a VGPR".into()),
    };
    // The region reads nothing but what is set here.
    let mut known: BTreeSet<u8> = t.committed.iter().map(|c| c.0).collect();
    known.extend(&t.trackers);
    known.extend(&t.invariants);
    known.extend([t.leaf, t.flags, t.node48, t.pointer, t.kind]);
    known.extend(instance);
    // The query does not change the ray's minimum distance.
    known.extend(t.tmin);
    // The ray in the candidate's instance's space, where the region reads
    // it (the loop keeps it in the ray's registers); the world's again
    // after the query.
    let ray_read: Vec<(u8, RqValue, RqValue)> = (0..3u8)
        .flat_map(|c| {
            [
                (
                    t.origin[c as usize],
                    RqValue::CandidateObjectRayOrigin(c),
                    RqValue::WorldRayOrigin(c),
                ),
                (
                    t.direction[c as usize],
                    RqValue::CandidateObjectRayDirection(c),
                    RqValue::WorldRayDirection(c),
                ),
            ]
        })
        .filter(|(r, _, _)| t.region_inputs.contains(r))
        .collect();
    known.extend(ray_read.iter().map(|r| r.0));
    known.extend(t.result..t.result + 4);
    if let Some(r) = t.region_inputs.iter().find(|r| !known.contains(r)) {
        return Err(format!("the region reads v{r}, not accounted for"));
    }
    // Registers read after the loop need nothing: the committed ones get
    // the committed hit; the candidate's and the traversal's own (stack,
    // node pointers, the ray in a structure's space) end with nothing a
    // query has after it; what the title's candidate code writes is as the
    // console leaves it, that code running for the same candidates
    // (non-opaque ones closer than the committed hit) in another order.
    let mask = match t.mask {
        _ if super::mask_all() => imm(0xff),
        Mask::Const(m) => imm(i32::from(m)),
        // The register's low byte (the loop shifts it up to test it), as it
        // stands where the query starts: it does not change in the loop.
        Mask::Reg(Reg::S(s)) => sgpr(s),
        Mask::Reg(Reg::V(r)) => vgpr(r),
        Mask::Reg(_) => return Err("an instance mask in a register".into()),
    };
    // The loop's entry: the preheader's jump into the header.
    let block = p
        .blocks
        .iter()
        .find(|b| b.offset == t.entry_from)
        .ok_or("no preheader block")?;
    let entry = if bits32 {
        let i = &list[at(t.entry)?];
        if i.words.len() != 1
            || i.name().and_then(branch_kind).is_some()
            || i.encoding == Encoding::Pseudo
            || end_of(i) != t.header
        {
            return Err("an entry that is not one plain word before the header".into());
        }
        i
    } else {
        let entry = &block.insts.last().ok_or("an empty preheader")?.machine;
        if entry.name() != Some("s_branch") || target_of(entry) != t.header {
            return Err("the preheader does not jump to the header".into());
        }
        entry
    };
    // The 32-bit entry falls through: its instruction moves to the native
    // code (an `s_nop` needs no copy).
    let moved = (bits32 && entry.name() != Some("s_nop")).then(|| entry.clone());
    let name = |s: &str| -> Label { format!("q{query}_{:x}_{s}", t.header).into() };

    let v = vgpr;
    // Parity (`VICTORY_RT_NATIVE_PARITY`): the console's loop stays and
    // drives what follows; at its exit the native query runs from the
    // registers the loop started with and is checked against it, and the
    // loop's results are put back. `init` keeps what the region reads that
    // the loop changes, `kept` what the loop leaves for after it.
    let mut init: Vec<u8> = t.committed.iter().map(|c| c.0).collect();
    init.extend(&t.trackers);
    // The ray too: the loop leaves it in the space of the last instance.
    init.extend(
        t.origin
            .iter()
            .chain(&t.direction)
            .chain([&t.extent])
            .chain(&t.tmin),
    );
    init.sort_unstable();
    init.dedup();
    let mut kept = init.clone();
    kept.extend(&t.live_out);
    kept.sort_unstable();
    kept.dedup();
    let regs = |base: u8, k: usize| -> Result<u8, String> {
        u8::try_from(usize::from(base) + k).map_err(|_| "no VGPRs for parity".to_string())
    };
    let mut code = Seq::new();
    // Reads of the hit triangle's vertices, after the native code.
    let mut vertices = Seq::new();
    let mut needed = 0u16;
    let mut exit_to = t.exit;
    if let Some((base, _)) = parity {
        needed = (init.len() + kept.len()) as u16;
        regs(base, init.len() + kept.len())?;
        let mut save = Seq::new();
        save.branch(Branch::Always, Target::Label(name("save")));
        patch.replace(entry.offset, save);
        code.label(name("save"))
            .inst(s_load_dwordx4(quad, t.view.table, t.view.offset as u32));
        for (k, &r) in init.iter().enumerate() {
            code.inst(v_mov_b32(v(regs(base, k)?), v(r)));
        }
        code.branch(Branch::Always, Target::Offset(t.header));
        // The exit's first instruction moves to the check's code.
        let first = &list[at(t.exit)?];
        if first.words.len() != 1
            || first.name().and_then(branch_kind).is_some()
            || first.encoding == Encoding::Pseudo
        {
            return Err("an exit that does not start with a plain instruction".into());
        }
        let inside = body(p, t)?;
        let exit_block = p
            .blocks
            .iter()
            .find(|b| b.offset == t.exit)
            .ok_or("no exit block")?;
        if exit_block.preds.iter().any(|&q| {
            let o = p.blocks[q].offset;
            !inside.iter().any(|r| r.contains(&o))
        }) {
            return Err("the exit is reached from outside the loop".into());
        }
        let mut hook = Seq::new();
        hook.branch(Branch::Always, Target::Label(name("parity")));
        patch.replace(t.exit, hook);
        exit_to = end_of(first);
        code.label(name("parity")).inst(first.clone());
        for (k, &r) in kept.iter().enumerate() {
            code.inst(v_mov_b32(v(regs(base, init.len() + k)?), v(r)));
        }
        for (k, &r) in init.iter().enumerate() {
            code.inst(v_mov_b32(v(r), v(regs(base, k)?)));
        }
    } else {
        // In the program: the entry jumps to the native code, and the loop
        // goes (nothing else reaches it).
        let mut jump = Seq::new();
        jump.branch(Branch::Always, Target::Label(name("trace")));
        patch.replace(entry.offset, jump);
        for range in body(p, t)? {
            patch.remove(range);
        }
    }
    // The node reads after the loop, once for loops that share them.
    for &(off, field) in t.after_loads.iter().filter(|_| after && parity.is_none()) {
        let i = &list[at(off)?];
        if matches!(field, Field::Vertex | Field::ObjectToWorld(_)) {
            // A jump to the reads that stand for it, and back: a read of the
            // hit triangle's vertex at the load's offset in the stand-in
            // node, or a row of the committed instance's object-to-world.
            let label = name(&format!("read_{off:x}"));
            let mut jump = Seq::new();
            jump.branch(Branch::Always, Target::Label(label.clone()));
            patch.replace(off, jump);
            vertices.label(label);
            match field {
                Field::ObjectToWorld(row) => {
                    if i.name() != Some("global_load_dwordx4") || i.words[0] & 0xfff != 0 {
                        return Err(format!("an instance row read at {off:#x} that is not four dwords"));
                    }
                    let dst = (i.words[1] >> 24) as u8;
                    for col in 0..4u8 {
                        let what = RqValue::CommittedObjectToWorld3x4 { row, col };
                        vertices.inst(pseudo::rq_get(0, query, what, dst + col));
                    }
                }
                _ => {
                    let (dst, addr) = vertex_operands(i)?;
                    vertices.inst(pseudo::rq_vertex(0, query, dst, addr, quad));
                }
            }
            vertices.branch(Branch::Always, Target::Offset(end_of(i)));
            continue;
        }
        let seq = replacement(i, field, false, query)?;
        let size: usize = 4 * field_value(field, false, query, 0)?
            .iter()
            .map(|x| x.words.len())
            .sum::<usize>();
        if size > 4 * i.words.len() {
            let next = list.get(at(off)? + 1).ok_or("a node read at the end")?;
            if next.name() != Some("s_waitcnt") {
                return Err(format!("no room for the node read at {off:#x}"));
            }
            patch.remove(next.offset..end_of(next));
        }
        patch.replace(off, seq);
    }

    // The native code.
    let s = sgpr(spare);
    let one = Operand::Literal(1.0f32.to_bits());
    code.label(name("trace"));
    if let Some(i) = &moved {
        code.inst(i.clone());
    }
    if parity.is_none() {
        code.inst(s_load_dwordx4(quad, t.view.table, t.view.offset as u32));
    }
    // `VICTORY_RT_NATIVE_SKEW` (parity only): a deliberately wrong native
    // ray, to see that the check notices one.
    if parity.is_some() {
        match super::skew() {
            Some("tmax") => {
                code.inst(v_mul_f32(v(t.extent), Operand::Literal(0.5f32.to_bits()), v(t.extent)));
            }
            Some("origin") => {
                code.inst(v_add_f32(v(t.origin[0]), Operand::Literal(1.0f32.to_bits()), v(t.origin[0])));
            }
            _ => {}
        }
    }
    let ray = (
        t.origin.map(v),
        t.direction.map(v),
        // `VICTORY_RT_NATIVE_TMIN=<f>`: a loop without a minimum distance
        // (the console's accepts t >= 0) takes that one.
        t.tmin.map_or_else(
            || super::tmin_floor().map_or(imm(0), |f| Operand::Literal(f.to_bits())),
            v,
        ),
        v(t.extent),
    );
    // Without the title's opacity test every triangle is opaque.
    let cull = match super::cull_mode() {
        Some("none") => 0,
        Some("swap") => match cull_flags(list, &body(p, t)?)? {
            0x10 => 0x20,
            0x20 => 0x10,
            c => c,
        },
        _ => cull_flags(list, &body(p, t)?)?,
    };
    if std::env::var_os("VICTORY_TRACES").is_some() {
        eprintln!(
            "loop {:#x}: cull flags {cull:#x} origin {:?} dir {:?} extent v{} tmin {:?} mask {:?} opaque_test {} first_hit {} ray_flags {:?} committed {:?}",
            t.header, t.origin, t.direction, t.extent, t.tmin, t.mask, t.opaque_test, t.first_hit, t.ray_flags, t.committed
        );
    }
    // The 32-bit form stops at the first accepted candidate.
    // A query whose code after it reads only whether something was hit (no
    // distance, barycentrics or facing of the committed hit, no node field)
    // stops at the first hit, as the console's loop that leaves at its first
    // commit (larp's ACCEPT_FIRST_HIT_AND_END_SEARCH sites): the same hits.
    let hit_only = t.after_loads.is_empty()
        && t.committed.iter().all(|&(r, what)| {
            matches!(what, Value::Leaf | Value::Instance) || !t.live_out.contains(&r)
        });
    // `VICTORY_RT_NATIVE_FIRST=0`: no query stops at its first hit unless
    // the walker says so (to compare).
    let hit_only = hit_only && std::env::var("VICTORY_RT_NATIVE_FIRST").as_deref() != Ok("0");
    let first_hit = if t.first_hit || hit_only { 4 } else { 0 };
    if std::env::var_os("VICTORY_TRACES").is_some() {
        eprintln!(
            "loop {:#x}: hit only {hit_only}, opacity {:?}, live out {:?}, {} node reads after",
            t.header, t.opacity, t.live_out, t.after_loads.len()
        );
    }
    // Opacity as the loop decides it: without a test every triangle is
    // opaque; with one whose instance flags the loop sets to a constant
    // (larp's sites: 'the opacity bits are the constant 2'), that constant:
    // force non-opaque sends every triangle to the region, as on the console.
    let opacity = match (t.opaque_test, t.opacity) {
        _ if super::all_opaque() => 1,
        (false, _) => 1,
        (true, Some(1)) => 1,
        (true, Some(2)) => 2,
        _ => 0,
    };
    // The console's loop knows no procedural node (it walks boxes,
    // instances and triangles): neither does the query, whose candidate
    // code takes every candidate as a triangle (larp's sites skip them too;
    // a box candidate committed as a triangle hit is one at t = 0).
    const SKIP_PROCEDURAL: u32 = 0x200;
    let flags = imm(opacity
        | (super::extra_ray_flags() | cull | first_hit | t.ray_flags.unwrap_or(0) | SKIP_PROCEDURAL) as i32);
    code.inst(match parity {
        Some((_, slot)) => pseudo::rq_trace_noted(0, query, spare, quad, ray, flags, mask, slot),
        None => pseudo::rq_trace(
            0, query, spare, quad, ray.0, ray.1, ray.2, ray.3, flags, mask,
        ),
    });
    code.inst(s_cmp_eq_u32(s, imm(0)))
        .branch(Branch::Scc1, Target::Label(name("none")))
        .inst(s_mov_b32(s, EXEC_LO))
        .label(name("proceed"))
        .inst(pseudo::rq_proceed(0, query, t.kind))
        .inst(v_cmpx_ne_u32(imm(0), v(t.kind)))
        .branch(Branch::Execz, Target::Label(name("done")));
    // The candidate as the node test leaves it: distance over a
    // denominator of 1, barycentrics, a triangle (not the first kind), a
    // non-opaque node, no instance flags but the facing one.
    code.inst(v_mov_b32(v(t.kind), imm(1)))
        .inst(pseudo::rq_get(
            0,
            query,
            RqValue::CandidateTriangleRayT,
            t.result,
        ))
        .inst(v_mov_b32(v(t.result + 1), one))
        .inst(pseudo::rq_get(
            0,
            query,
            RqValue::CandidateTriangleBarycentrics(0),
            t.result + 2,
        ))
        .inst(pseudo::rq_get(
            0,
            query,
            RqValue::CandidateTriangleBarycentrics(1),
            t.result + 3,
        ))
        .inst(pseudo::rq_get_as(
            0,
            query,
            RqValue::CandidateTriangleFrontFace,
            GET_FACING,
            t.flags,
            None,
        ))
        .inst(v_and_b32(v(t.flags), imm(1), v(t.flags)))
        .inst(v_lshlrev_b32(v(t.flags), imm(1), v(t.flags)))
        .inst(v_mov_b32(v(t.node48), imm(0)))
        .inst(v_mov_b32(v(t.leaf), imm(POINTER)));
    match (instance, t.instance) {
        (Some(r), _) => code.inst(v_mov_b32(v(r), imm(POINTER))),
        (None, Reg::S(r)) => code.inst(s_mov_b32(sgpr(r), imm(POINTER))),
        _ => unreachable!(),
    };
    for &(r, object, _) in &ray_read {
        code.inst(pseudo::rq_get(0, query, object, r));
    }
    if bits32 {
        // Its flags register holds the instance's flag bits, not a facing.
        code.inst(v_mov_b32(v(t.flags), imm(0)));
    }
    // The region, its branches to labels, its node reads replaced.
    // Without an accept flag the region commits by writing the distance:
    // a candidate is accepted where the committed distance changed.
    let accepted = match t.accept {
        Some(a) => a,
        None => {
            let d = t
                .committed
                .iter()
                .find(|c| c.1 == Value::T)
                .ok_or("a region without an accept flag or a committed distance")?
                .0;
            let x = vspare.ok_or("a region without an accept flag, and no VGPR to spare")?;
            code.inst(v_mov_b32(v(x), v(d)));
            x
        }
    };
    let first = at(t.region.start)?;
    let last = list[first..]
        .iter()
        .position(|i| i.offset >= t.region.end)
        .map_or(list.len(), |k| first + k);
    let region = &list[first..last];
    let targets: BTreeSet<usize> = region
        .iter()
        .filter(|i| i.name().and_then(branch_kind).is_some())
        .map(target_of)
        .collect();
    let end = region.last().map_or(t.region.start, end_of);
    if let Some(&out) = targets.iter().find(|&&x| x < t.region.start || x > end) {
        return Err(format!("the region branches out to {out:#x}"));
    }
    let label_at = |off: usize| name(&format!("r{off:x}"));
    for i in region {
        if targets.contains(&i.offset) {
            code.label(label_at(i.offset));
        }
        if let Some(&(_, field)) = t.region_loads.iter().find(|l| l.0 == i.offset) {
            for x in field_value(field, true, query, load_dst(i)?)? {
                code.inst(x);
            }
            continue;
        }
        match i.name().and_then(branch_kind) {
            Some(kind) => {
                code.branch(kind, Target::Label(label_at(target_of(i))));
            }
            None if i
                .name()
                .is_some_and(|n| n.starts_with("global_") || n.starts_with("flat_")) =>
            {
                return Err(format!("a memory access at {:#x} in the region", i.offset));
            }
            None if i.encoding == Encoding::Pseudo => {
                return Err("a pseudo-instruction in the region".into());
            }
            None => {
                code.inst(i.clone());
            }
        }
    }
    if targets.contains(&end) {
        code.label(label_at(end));
    }
    if t.accept.is_none() {
        let d = t
            .committed
            .iter()
            .find(|c| c.1 == Value::T)
            .expect("found above")
            .0;
        code.inst(v_xor_b32(v(accepted), v(d), v(accepted)));
    }
    code.inst(pseudo::rq_commit(0, query, v(accepted)))
        .branch(Branch::Always, Target::Label(name("proceed")))
        .label(name("done"))
        .inst(s_mov_b32(EXEC_LO, s));
    for &(r, _, world) in &ray_read {
        code.inst(pseudo::rq_get(0, query, world, r));
    }
    if let Some((base, slot)) = parity {
        let hit = t
            .committed
            .iter()
            .find(|c| c.1 == Value::Leaf)
            .ok_or("no committed leaf to check")?
            .0;
        let dist = t
            .committed
            .iter()
            .find(|c| c.1 == Value::T)
            .ok_or("no committed distance to check")?
            .0;
        let saved = |r: u8| -> Result<u8, String> {
            let k = kept.iter().position(|&x| x == r).expect("kept");
            regs(base, init.len() + k)
        };
        code.inst(pseudo::rq_check(
            0,
            query,
            slot | if first_hit != 0 { pseudo::CHECK_HIT_ONLY } else { 0 },
            v(saved(hit)?),
            v(saved(dist)?),
        ));
        code.label(name("none"));
        for (k, &r) in kept.iter().enumerate() {
            code.inst(v_mov_b32(v(r), v(regs(base, init.len() + k)?)));
        }
        code.branch(Branch::Always, Target::Offset(exit_to));
        patch.append(code);
        return Ok(needed);
    }

    for &(r, what) in &t.committed {
        let get = match what {
            Value::T => {
                pseudo::rq_get_as(0, query, RqValue::CommittedRayT, GET_IF_HIT, r, Some(v(r)))
            }
            Value::Facing => pseudo::rq_get_as(
                0,
                query,
                RqValue::CommittedTriangleFrontFace,
                GET_FACING | GET_IF_HIT,
                r,
                Some(v(r)),
            ),
            Value::Leaf | Value::Instance => {
                pseudo::rq_get_as(0, query, RqValue::CommittedStatus, GET_HIT_POINTER, r, None)
            }
            Value::BaryI | Value::BaryJ => pseudo::rq_get_as(
                0,
                query,
                RqValue::CommittedTriangleBarycentrics(u8::from(what == Value::BaryJ)),
                GET_IF_HIT,
                r,
                Some(v(r)),
            ),
        };
        code.inst(get);
    }
    if let Some(r) = t.abort_flag {
        code.inst(v_mov_b32(v(r), imm(0)));
    }
    code.branch(Branch::Always, Target::Offset(t.exit))
        .label(name("none"));
    for &(r, what) in &t.committed {
        if matches!(what, Value::Leaf | Value::Instance) {
            code.inst(v_mov_b32(v(r), imm(0)));
        }
    }
    if let Some(r) = t.abort_flag {
        code.inst(v_mov_b32(v(r), imm(0)));
    }
    code.branch(Branch::Always, Target::Offset(t.exit));
    code.extend(vertices);
    patch.append(code);
    Ok(needed)
}

#[cfg(test)]
mod tests {
    use crate::{Container, FourCC, native_programs};

    /// `VICTORY_SHADER_SAVE`: the saved program `VICTORY_LOOPS` rewritten,
    /// its code listed and its IR built.
    #[test]
    #[ignore]
    fn rewrite_saved() {
        let dir = std::env::var("VICTORY_SHADER_SAVE").unwrap();
        let hash = std::env::var("VICTORY_LOOPS").unwrap();
        let bytes = std::fs::read(format!("{dir}/{hash}.compute.cdxil")).unwrap();
        let container = Container::parse(&bytes).unwrap();
        let part = container
            .part(FourCC::DXIL)
            .or(container.part(FourCC::ACCC))
            .unwrap();
        let native = native_programs(part.data)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        if std::env::var_os("VICTORY_TRACES").is_some() {
            let code = native.patched_code();
            let list = crate::gfx10::decode(&code).unwrap();
            let p = crate::ir::build(&code, native.wave64, native.vgprs).unwrap();
            for t in crate::walker::loops(&list, &p) {
                match t {
                    Ok(t) => println!(
                        "loop {:#x} entry {:#x}: view {:?} mask {:?} origin {:?} dir {:?} ext {} tmin {:?} opaque_test {} flags {} committed {:?} accept {:?} after_views {:?}",
                        t.header,
                        t.entry_from,
                        t.view,
                        t.mask,
                        t.origin,
                        t.direction,
                        t.extent,
                        t.tmin,
                        t.opaque_test,
                        t.flags,
                        t.committed,
                        t.accept,
                        (
                            &t.after_views,
                            &t.region_inputs,
                            &t.invariants,
                            &t.trackers,
                            t.leaf,
                            t.kind,
                            t.flags,
                            t.node48,
                            t.pointer,
                            t.result
                        )
                    ),
                    Err(e) => println!("{e}"),
                }
            }
        }
        let (list, vgprs) = super::super::rewrite(&native, 0).expect("rewritten");
        if std::env::var_os("VICTORY_LIST").is_some() {
            for i in &list {
                println!("{:#06x}: {}", i.offset, i.text(native.wave64));
            }
        }
        crate::ir::build_list(list, native.code.len(), native.wave64, vgprs).unwrap();
    }
}
