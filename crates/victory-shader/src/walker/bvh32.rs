//! The 32-bit traversal (`image_bvh_intersect_ray`), read in `a1b20bc4`.
//!
//! The wave walks the structure with one node pointer in an SGPR (the lanes
//! the node concerns are a mask), a stack in the lanes of a VGPR and in LDS,
//! and one lane mask per stack entry. Two nested loops, the outer one at the
//! top level:
//!
//! - The top level test's descriptor is `{base >> 8, 1 << 31, -1,
//!   0x890003ff}`, the base a loop carried SGPR that starts as the structure
//!   view's (`s_load_dwordx4` of the user data, base = the low 48 bits). The
//!   first pointer is the dword at +48 of the structure.
//! - An instance node (kind 6) is read into SGPRs with `s_load_dwordx4` at
//!   +48 (mask, flags and contribution, bottom level root, bottom level base
//!   in 256-byte units), the mask tested against a literal; the bottom level
//!   loop starts with the descriptor `{base, 1 << 31, -1, 0x890003ff}` and
//!   that root.
//! - The bottom level test's result is turned into a distance in the
//!   candidate region, which opens on `pointer & 7 != 7` and ends at the
//!   restore of the exec mask it saved. A candidate is accepted by moves into
//!   the committed registers: the distance (the extent register), the
//!   triangle pointer (a VGPR copy of the bottom level pointer) and the
//!   instance pointer (the top level SGPR). The accepting lane's status
//!   register is set to 0 (3 otherwise); the inner loop goes on for lanes
//!   with status 3 and the outer loop drops the lanes with status 0: the
//!   search ends at the first accepted candidate.
//! - Node fields: the instance's, from the top level base plus `(pointer >>
//!   3) << 6`; the triangle's, from the bottom level base plus that.

use super::*;
use crate::gfx10::Encoding;

/// The operands of a node test: its first result VGPR, the descriptor's
/// SGPRs and the eleven VGPRs (pointer, extent, origin, direction, inverse
/// direction).
struct Test<'a> {
    inst: &'a Inst,
    result: u8,
    rs: u8,
    a: [u8; 11],
}

fn parse<'a>(cx: &Cx<'a>, (b, i): (usize, usize)) -> Result<Test<'a>, String> {
    let inst = cx.inst(b, i);
    if inst.name() != "image_bvh_intersect_ray" {
        return Err(format!("node test is {}", inst.name()));
    }
    let Fields::Image {
        data: Operand::Vector { reg: result, .. },
        addr,
        rsrc: Operand::Scalar { code: rs, .. },
        r128: true,
        ..
    } = &inst.fields
    else {
        return Err("node test form".into());
    };
    let a: [u8; 11] = addr
        .iter()
        .map(|o| match o {
            Operand::Vector { reg, dwords: 1 } => Some(*reg),
            _ => None,
        })
        .collect::<Option<Vec<u8>>>()
        .and_then(|v| v.try_into().ok())
        .ok_or("node test address is not eleven VGPRs")?;
    for (k, want) in [(1, 0x8000_0000), (2, u32::MAX), (3, 0x8900_03ff)] {
        let v = inst.read(Reg::S(rs + k)).ok_or("descriptor not read")?;
        if cx.konst(v) != Some(want) {
            return Err(format!("descriptor dword {k} is not {want:#x}"));
        }
    }
    Ok(Test {
        inst,
        result: *result,
        rs: *rs,
        a,
    })
}

/// The one block every way out of the loop reaches, through blocks that
/// only jump.
fn funnel(cx: &Cx, l: &Loop) -> Result<usize, String> {
    let p = cx.p;
    let mut ends: BTreeSet<usize> = BTreeSet::new();
    for &e in &l.exits {
        let mut b = e;
        for _ in 0..4 {
            let blk = &p.blocks[b];
            let bare = blk.phis.is_empty()
                && blk
                    .insts
                    .iter()
                    .all(|i| matches!(i.name(), "s_branch" | "s_nop"));
            match blk.exit {
                Exit::Jump(n) if bare && !l.body.contains(&n) => b = n,
                _ => break,
            }
        }
        ends.insert(b);
    }
    match ends.len() {
        1 => Ok(ends.into_iter().next().unwrap()),
        n => Err(format!("{n} exits")),
    }
}

/// The constant a value holds, through the ops that make a flags word.
fn const_of(cx: &Cx, v: Ssa, depth: u32) -> Option<u32> {
    if depth > 8 {
        return None;
    }
    let v = cx.through(v);
    if let Some(c) = cx.konst(v) {
        return Some(c);
    }
    let (inst, ..) = cx.def_inst(v)?;
    match inst.name() {
        "v_readfirstlane_b32" => const_of(cx, cx.src_val(inst, 0)?, depth + 1),
        "v_bfi_b32" if plain(inst) => {
            let c = |k: usize| match cx.src(inst, k)? {
                Src::C(c) => Some(c),
                Src::V(x) => const_of(cx, x, depth + 1),
            };
            let m = c(0)?;
            Some((m & c(1)?) | (!m & c(2)?))
        }
        _ => None,
    }
}

pub(super) fn analyse(
    cx: &Cx,
    insts: &[Instruction],
    outer: &Loop,
    inner: &Loop,
    all: &[Loop],
) -> Result<Trace, String> {
    let p = cx.p;
    let blk = |b: usize| -> &Block { &p.blocks[b] };
    if outer.tests.len() != 2 || inner.tests.len() != 1 {
        return Err(format!(
            "{} and {} node tests",
            outer.tests.len(),
            inner.tests.len()
        ));
    }
    let top_at = match outer
        .tests
        .iter()
        .filter(|t| !inner.body.contains(&t.0))
        .collect::<Vec<_>>()[..]
    {
        [t] => *t,
        _ => return Err("not one top level node test".into()),
    };
    if outer.entries.len() != 1 {
        return Err(format!("{} entries", outer.entries.len()));
    }
    if inner.entries.len() != 1
        || !outer.body.contains(&inner.entries[0])
        || inner.body.contains(&inner.entries[0])
    {
        return Err("the bottom level loop is not entered once from the top level loop".into());
    }
    let entry = outer.entries[0];
    let exit = funnel(cx, outer)?;
    if outer.body.contains(&exit) {
        return Err("the exit is in the loop".into());
    }
    // The preheader falls into the header, through nops (which the IR drops)
    // or from its last instruction; the one just before the header is the
    // recipe's to replace.
    let entry_at = {
        let pre = blk(entry);
        let h = blk(outer.header).offset;
        let at = insts
            .iter()
            .find(|i| i.offset + 4 * i.words.len() == h)
            .ok_or("no instruction before the header")?;
        let last = pre.insts.last().ok_or("an empty preheader")?;
        let from = last.machine.offset + 4 * last.machine.words.len();
        let nops = insts.iter().filter(|i| (from..h).contains(&i.offset));
        let plain_last = at.offset == last.machine.offset
            && at.encoding != Encoding::Pseudo
            && !matches!(at.name(), Some(n) if n.starts_with("s_cbranch") || n == "s_branch");
        if !matches!(pre.exit, Exit::Jump(b) if b == outer.header)
            || from > h
            || at.words.len() != 1
            || nops
                .clone()
                .any(|i| i.name() != Some("s_nop") || i.words.len() != 1)
            || nops.count() != (h - from) / 4
            || !(at.name() == Some("s_nop") || plain_last)
        {
            return Err("the preheader does not fall into the header through a nop or one plain instruction".into());
        }
        at.offset
    };
    let body_insts = insts_of(p, &outer.body);
    let inner_insts = insts_of(p, &inner.body);
    let top = parse(cx, top_at)?;
    let low = parse(cx, inner.tests[0])?;
    let (result, a) = (low.result, top.a);
    if low.a[1] != a[1] {
        return Err("the two node tests have different extents".into());
    }
    if low.a[0] == a[0] {
        return Err("the two node tests have the same pointer register".into());
    }

    // The top level: its base, pointer, and the structure's view.
    let header = blk(outer.header);
    let entry_k = header.preds.iter().position(|&q| q == entry).unwrap();
    let phi_of = |v: Ssa, h: usize| {
        let b = blk(h);
        b.phis.iter().find(|ph| ph.value == v)
    };
    let ptr_val = cx.through(top.inst.read(Reg::V(a[0])).ok_or("pointer not read")?);
    let ptr_phi = phi_of(ptr_val, outer.header)
        .ok_or("the top level pointer is not carried around the loop")?;
    let Reg::S(ptr_s) = ptr_phi.reg else {
        return Err("the top level pointer is not an SGPR".into());
    };
    let base_val = cx.through(top.inst.read(Reg::S(top.rs)).ok_or("base not read")?);
    let base_phi = phi_of(base_val, outer.header)
        .ok_or("the top level base is not carried around the loop")?;
    let view = cx.view_of(base_phi.args[entry_k])?;
    if cx.views_of(base_val, 0) != Some(vec![view]) {
        return Err("the top level base is not the structure view's all around the loop".into());
    }
    {
        let first = cx.through(ptr_phi.args[entry_k]);
        let (ld, ..) = cx
            .def_inst(first)
            .filter(|d| d.0.name() == "s_load_dword")
            .ok_or("the first node pointer is not loaded")?;
        let Fields::Smem {
            base: Operand::Scalar { code: b, .. },
            offset,
            ..
        } = &ld.fields
        else {
            return Err("root load form".into());
        };
        let ctx0 = Eval::new(HashMap::new(), view);
        let lin = ld
            .read(Reg::S(*b))
            .and_then(|v| cx.eval(v, &ctx0, 0))
            .ok_or("root load address not understood")?;
        if lin.atoms != [Atom::Tlas] || lin.c.wrapping_add(*offset as u32) != 48 {
            return Err(format!("root load address {:?} + {}", lin.atoms, lin.c));
        }
    }
    let ctx_top = Eval::new(HashMap::from([(ptr_val, Role::Instance)]), view);

    // The bottom level: the instance's base and root.
    let low_base = low
        .inst
        .read(Reg::S(low.rs))
        .ok_or("bottom level base not read")?;
    if cx.eval(low_base, &ctx_top, 0) != Some(Lin::atom(Atom::Loaded(60))) {
        return Err(format!(
            "the bottom level base is not the instance's +60: {}",
            cx.explain(low_base, 4)
        ));
    }
    let low_ptr = cx.through(
        low.inst
            .read(Reg::V(low.a[0]))
            .ok_or("bottom level pointer not read")?,
    );
    let low_phi = phi_of(low_ptr, inner.header)
        .ok_or("the bottom level pointer is not carried around the loop")?;
    let Reg::V(pointer) = low_phi.reg else {
        return Err("the bottom level pointer is not a VGPR".into());
    };
    {
        let k = blk(inner.header)
            .preds
            .iter()
            .position(|&q| q == inner.entries[0])
            .unwrap();
        let root = cx
            .def_of(low_phi.args[k])
            .filter(|d| {
                d.name() == "s_cselect_b32"
                    && matches!(ops(d), [Operand::Scalar { .. }, Operand::Const(193)])
            })
            .and_then(|sel| cx.src_val(sel, 0))
            .and_then(|x| cx.def_of(x))
            .filter(|d| d.name() == "s_and_b32" && cx.src_const(d, 1) == Some(0x3fff_ffff))
            .and_then(|d| cx.src_val(d, 0));
        if root.and_then(|r| cx.eval(r, &ctx_top, 0)) != Some(Lin::atom(Atom::Loaded(56))) {
            return Err("the bottom level root is not the instance's +56".into());
        }
    }

    // The instance mask: a literal, or a loop invariant register shifted up
    // by 24, against the +48 dword.
    let mut masks: Vec<Mask> = Vec::new();
    for &(b, i) in body_insts.iter().filter(|x| !inner.body.contains(&x.0)) {
        let inst = cx.inst(b, i);
        if inst.name() != "s_and_b32" {
            continue;
        }
        for (n48, m) in [(0, 1), (1, 0)] {
            let Some(x) = cx.src_val(inst, n48) else {
                continue;
            };
            if cx.eval(x, &ctx_top, 0) != Some(Lin::atom(Atom::Loaded(48))) {
                continue;
            }
            match cx.src(inst, m) {
                Some(Src::C(c)) if c & 0xff_ffff == 0 && c != 0 => {
                    masks.push(Mask::Const((c >> 24) as u8))
                }
                Some(Src::V(w)) => {
                    let Some(d) = cx
                        .def_of(w)
                        .filter(|d| d.name() == "s_lshl_b32" && cx.src_const(d, 1) == Some(24))
                    else {
                        continue;
                    };
                    let Some(r) = ops(d).first().and_then(reg_of) else {
                        continue;
                    };
                    let rv = d.read(r).ok_or("the mask register is not read")?;
                    if cx
                        .defs
                        .get(&cx.through(rv))
                        .is_some_and(|x| outer.body.contains(&x.block()))
                    {
                        return Err(format!("the mask register {r:?} changes in the loop"));
                    }
                    masks.push(Mask::Reg(r));
                }
                _ => {}
            }
        }
    }
    let mask = match masks[..] {
        [m] => m,
        // No test of the instance's mask byte: every instance is walked.
        [] => Mask::Const(0xff),
        _ => return Err(format!("{} instance mask tests", masks.len())),
    };

    // Kind register.
    let kinds = find_inst(cx, &inner_insts, |i| {
        i.name() == "v_and_b32"
            && plain(i)
            && matches!(ops(i), [Operand::Const(135), Operand::Vector { reg, .. }] if *reg == pointer)
            && i.read(Reg::V(pointer)).is_some_and(|v| cx.same(v, low_ptr))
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

    // Candidate region: from the exec save before `kind != 7` to the restore.
    let cmpx = find_inst(cx, &inner_insts, |i| {
        i.name() == "v_cmpx_ne_u32"
            && matches!(ops(i), [Operand::Const(135), Operand::Vector { reg, .. }] if *reg == kind)
    });
    let [cmpx] = cmpx.as_slice() else {
        return Err(format!("{} region openers (kind != 7)", cmpx.len()));
    };
    let (rb, ri) = inner_insts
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
    let Exit::Branch {
        taken: join,
        not_taken,
    } = blk(rb).exit
    else {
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
    if !inner.body.contains(&join) {
        return Err("region join is outside the loop".into());
    }
    let mut region_blocks: BTreeSet<usize> = BTreeSet::new();
    let mut work = vec![not_taken];
    while let Some(b) = work.pop() {
        if b == join || !region_blocks.insert(b) {
            continue;
        }
        for s in blk(b).exit.successors() {
            if s != join && !inner.body.contains(&s) {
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
    let mut region_insts: Vec<(usize, usize)> =
        (ri - 1..blk(rb).insts.len()).map(|i| (rb, i)).collect();
    region_insts.extend(insts_of(p, &region_blocks));
    let region_set: HashSet<(usize, usize)> = region_insts.iter().copied().collect();
    let region =
        save.machine.offset..join_first.machine.offset + 4 * join_first.machine.words.len();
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

    // Region inputs: registers read whose value comes from outside.
    let mut inputs: BTreeMap<u8, Ssa> = BTreeMap::new();
    let mut sgpr_inputs: BTreeMap<u8, Ssa> = BTreeMap::new();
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
            match (r, in_region(v)) {
                (Reg::V(n), false) => {
                    inputs.entry(n).or_insert(v);
                }
                (Reg::S(n), false) if !matches!(n, 126 | 127) => {
                    sgpr_inputs.entry(n).or_insert(v);
                }
                _ => {}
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
            low.inst
                .write(Reg::V(result + k))
                .ok_or("result not written")
        })
        .collect::<Result<_, _>>()?;

    // The accept compare: `v_cmp_eq_u32 flag, -1, accept` whose flag selects.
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
            m.name() == "v_cndmask_b32" && m.read(Reg::S(code)) == Some(flag)
        })
    };
    let accepts = find_inst(cx, &region_insts, |i| {
        i.name() == "v_cmp_eq_u32"
            && matches!(ops(i), [Operand::Const(193), Operand::Vector { .. }])
            && flag_of(i).is_some_and(|c| i.write(Reg::S(c)).is_some_and(|f| selects(c, f)))
    });
    let [cmp] = accepts.as_slice() else {
        return Err(format!("{} accept compares", accepts.len()));
    };
    let code = flag_of(cmp).unwrap();
    let flag = cmp
        .write(Reg::S(code))
        .ok_or("accept compare writes no flag")?;

    // The merges on the accept flag: the committed registers (old value, new
    // value) and the status (3 or 0).
    let outer_ptr = ptr_val;
    let mut committed: Vec<(u8, Value)> = Vec::new();
    let mut leaf: Option<u8> = None;
    let mut instance: Option<Reg> = None;
    let mut status: Option<u8> = None;
    for &(b, i) in &region_insts {
        let m = cx.inst(b, i);
        if m.name() != "v_cndmask_b32" || m.read(Reg::S(code)) != Some(flag) {
            continue;
        }
        let at = m.machine.offset;
        let Fields::Valu(f) = &m.fields else { continue };
        let Some(Operand::Vector { reg: d, .. }) = f.dst else {
            return Err(format!("merge at {at:#x}: no VGPR destination"));
        };
        let merged = m.write(Reg::V(d)).ok_or("merge writes nothing")?;
        let src = f.src.as_slice();
        let [s0, s1, _] = src else {
            return Err(format!("merge at {at:#x} has an unexpected form"));
        };
        let konst = |o: &Operand| match *o {
            Operand::Const(c) => const_bits(c),
            Operand::Literal(l) => Some(l),
            _ => None,
        };
        if let (Some(x), Some(y)) = (konst(s0), konst(s1)) {
            if (x, y) != (3, 0) || status.replace(d).is_some_and(|o| o != d) {
                return Err(format!(
                    "merge at {at:#x}: constants {x}, {y} are not the status"
                ));
            }
            continue;
        }
        let Operand::Vector { reg: c, .. } = *s0 else {
            return Err(format!("merge at {at:#x}: the old value is not a VGPR"));
        };
        let cand = reg_of(s1).ok_or_else(|| format!("merge at {at:#x}: candidate operand"))?;
        let cv = m.read(cand).ok_or("candidate not read")?;
        let back = region_insts.iter().any(|&(b2, i2)| {
            let x = cx.inst(b2, i2);
            x.name() == "v_mov_b32"
                && matches!(&x.fields, Fields::Valu(g) if g.dst == Some(Operand::Vector { reg: c, dwords: 1 }))
                && ops(x).first().and_then(reg_of) == Some(Reg::V(d))
                && x.read(Reg::V(d)).is_some_and(|v| carries(cx, v, merged))
        });
        if !back {
            return Err(format!("merge at {at:#x}: v{c} does not take v{d} back"));
        }
        let what = if cx.same(cv, low_ptr) {
            let Reg::V(n) = cand else {
                return Err(format!("merge at {at:#x}: the leaf pointer is not a VGPR"));
            };
            if leaf.replace(n).is_some_and(|o| o != n) {
                return Err("two leaf pointer registers".into());
            }
            Value::Leaf
        } else if cx.same(cv, outer_ptr) {
            if instance.replace(cand).is_some_and(|o| o != cand) {
                return Err("two instance pointer registers".into());
            }
            Value::Instance
        } else {
            classify(cx, cv, &res).ok_or_else(|| {
                format!(
                    "merge at {at:#x}: {cand:?} is not a known candidate value: {}",
                    cx.explain(cv, 4)
                )
            })?
        };
        if let Some(&(_, w)) = committed.iter().find(|x| x.0 == c) {
            if w != what {
                return Err(format!("v{c} is committed as {w:?} and {what:?}"));
            }
            continue;
        }
        committed.push((c, what));
    }
    // The instance pointer is the top level one, when it is committed at all
    // (a traversal that wants no instance does not).
    if instance.is_some_and(|r| r != Reg::S(ptr_s)) {
        return Err("the candidate instance is not the top level pointer".into());
    }
    let leaf = leaf.ok_or("no leaf pointer is committed")?;
    let status = status.ok_or("no status merge (3 or 0)")?;
    if !committed.contains(&(a[1], Value::T))
        || !committed.iter().any(|c| c.1 == Value::Leaf)
        || committed
            .iter()
            .any(|c| !matches!(c.1, Value::T | Value::Leaf | Value::Instance | Value::BaryI | Value::BaryJ | Value::Facing))
    {
        return Err(format!(
            "committed registers {committed:?} are not the distance (v{}), leaf and instance",
            a[1]
        ));
    }

    // The search ends at the first accepted candidate: the status the region
    // leaves is only ever 3 (go on) or 0 (accepted), the bottom level loop
    // goes on for lanes with status 3 and the top level loop drops the lanes
    // with status 0. (The iteration limit sets 0 too.)
    let leaves = blk(join)
        .phis
        .iter()
        .find(|ph| ph.reg == Reg::V(status))
        .ok_or("the region does not merge the status")?;
    for &v in &leaves.args {
        status_only(cx, v, status, (code, flag), &mut HashSet::new())
            .map_err(|e| format!("status v{status} at the region's end: {e}"))?;
    }
    let outer_only: Vec<(usize, usize)> = body_insts
        .iter()
        .copied()
        .filter(|x| !inner.body.contains(&x.0))
        .collect();
    for (insts, name, c) in [
        (&inner_insts, "v_cmp_ne_u32", 131),
        (&outer_only, "v_cmp_eq_u32", 128),
    ] {
        let tests = find_inst(cx, insts, |i| {
            i.name() == name
                && matches!(ops(i), [Operand::Const(k), Operand::Vector { reg, .. }] if *k == c && *reg == status)
        });
        if tests.is_empty() {
            return Err(format!(
                "the loops do not end a lane at status v{status} = 0"
            ));
        }
    }

    // The flags VGPR: the cull test reads `bfe_i32(flags, 2, 2)` and the
    // opaque test `(node48 & 1) | bfe_u32(flags, 4, 2)`.
    let culls = find_inst(cx, &region_insts, |i| {
        i.name() == "v_bfe_i32"
            && plain(i)
            && matches!(
                ops(i),
                [
                    Operand::Vector { .. },
                    Operand::Const(130),
                    Operand::Const(130)
                ]
            )
    });
    let flags = match culls.as_slice() {
        [c] => match ops(c).first() {
            Some(Operand::Vector { reg, .. }) => *reg,
            _ => unreachable!(),
        },
        c => return Err(format!("{} cull tests (bfe_i32(flags, 2, 2))", c.len())),
    };
    let opaque = find_inst(cx, &region_insts, |i| {
        i.name() == "v_cmpx_ne_u32"
            && matches!(ops(i), [Operand::Const(129), Operand::Vector { .. }])
    });
    let [o] = opaque.as_slice() else {
        return Err(format!("{} opaque tests", opaque.len()));
    };
    let x = cx
        .src_val(o, 1)
        .and_then(|v| cx.def_of(v))
        .filter(|t| t.name() == "v_and_or_b32" && plain(t))
        .ok_or("opaque test is not (node48 & 1) | flags")?;
    let (node48, n48_val) = match ops(x) {
        [Operand::Vector { reg, .. }, Operand::Const(129), _] => {
            (*reg, x.read(Reg::V(*reg)).ok_or("node48 not read")?)
        }
        _ => return Err("opaque test does not read node48 & 1".into()),
    };
    match cx.src_val(x, 2).and_then(|v| cx.def_of(v)) {
        Some(b)
            if b.name() == "v_bfe_u32"
                && cx.src_const(b, 1) == Some(4)
                && cx.src_const(b, 2) == Some(2) =>
        {
            if !matches!(ops(b).first(), Some(Operand::Vector { reg, .. }) if *reg == flags) {
                return Err("the opaque and cull tests read different flags registers".into());
            }
        }
        _ => return Err("opaque test is not (node48 & 1) | bfe(flags, 4, 2)".into()),
    }
    // node48 is a triangle node's +48 dword.
    {
        let ctx = Eval::new(
            HashMap::from([(low_ptr, Role::Leaf), (ptr_val, Role::Instance)]),
            view,
        );
        let mut loads: Vec<&Inst> = Vec::new();
        for &(b, i) in &inner_insts {
            let inst = cx.inst(b, i);
            if is_flat_load(inst.name())
                && let Some(w) = inst.write(Reg::V(node48))
                && carries(cx, n48_val, w)
            {
                loads.push(inst);
            }
        }
        let [ld] = loads.as_slice() else {
            return Err(format!("v{node48} is not loaded by one global load"));
        };
        if cx.field_of(ld, &ctx)? != Field::Geometry {
            return Err(format!("v{node48} is not a triangle node's +48"));
        }
    }
    // The flags register holds the instance's flags for the ray's: the ray
    // flags the loop starts with must be none.
    let ray_flags = {
        let fv = *inputs
            .get(&flags)
            .ok_or("the region does not read the flags")?;
        let bfi = |v: Ssa, m: &dyn Fn(&[Operand]) -> bool| {
            cx.def_of(v)
                .filter(|d| d.name() == "v_bfi_b32" && plain(d) && m(ops(d)))
        };
        let reg_val = |i: &Inst, k: usize| ops(i).get(k).and_then(reg_of).and_then(|r| i.read(r));
        let f0 = bfi(fv, &|o| {
            matches!(
                o,
                [
                    Operand::Literal(0xffff_ff80),
                    Operand::Scalar { .. },
                    Operand::Vector { .. }
                ]
            )
        })
        .ok_or("the flags are not built as (contribution << 7) | flags")?;
        let f1 = reg_val(f0, 2)
            .and_then(|v| {
                bfi(v, &|o| {
                    matches!(
                        o,
                        [
                            Operand::Const(188),
                            Operand::Vector { .. },
                            Operand::Vector { .. }
                        ]
                    )
                })
            })
            .ok_or("the flags are not built with the instance's cull and opaque bits")?;
        let f2 = reg_val(f1, 2)
            .and_then(|v| {
                bfi(v, &|o| {
                    matches!(
                        o,
                        [
                            Operand::Const(130),
                            Operand::Scalar { .. },
                            Operand::Scalar { .. }
                        ]
                    )
                })
            })
            .ok_or("the flags are not built from the ray's")?;
        let rf = reg_val(f2, 2).ok_or("ray flags not read")?;
        let at_entry = match cx.defs.get(&cx.through(rf)) {
            Some(&Def::Phi(b, i)) if b == outer.header => blk(b).phis[i].args[entry_k],
            _ => rf,
        };
        const_of(cx, at_entry, 0).ok_or("the ray flags at the loop's start are not a constant")?
    };
    if ray_flags != 0 {
        return Err(format!("the ray flags are {ray_flags:#x}, not none"));
    }

    // The range tests: `t < extent` and `t >= tmin`.
    let t_of = |v: Ssa| classify(cx, v, &res) == Some(Value::T);
    let mut tmin: Option<u8> = None;
    let mut range = 0;
    for &(b, i) in &region_insts {
        let m = cx.inst(b, i);
        if !plain(m) {
            continue;
        }
        let (Some(Operand::Vector { reg: xr, .. }), Some(tv)) =
            (ops(m).get(1).copied(), cx.src_val(m, 0))
        else {
            continue;
        };
        if !t_of(tv) {
            continue;
        }
        match m.name() {
            "v_cmp_lt_f32" if xr == a[1] => range += 1,
            "v_cmp_ge_f32" => {
                let xv = m.read(Reg::V(xr)).unwrap();
                if cx
                    .defs
                    .get(&cx.through(xv))
                    .is_some_and(|d| outer.body.contains(&d.block()))
                {
                    return Err(format!("the minimum distance v{xr} changes in the loop"));
                }
                if tmin.replace(xr).is_some_and(|o| o != xr) {
                    return Err("two minimum distance registers".into());
                }
            }
            _ => {}
        }
    }
    if range != 1 {
        return Err(format!("{range} range tests (t < extent)"));
    }

    // Loads in the region.
    let mut roots: HashMap<Ssa, Role> = HashMap::new();
    for &(b, i) in &region_insts {
        for (r, v) in eff_reads(cx.inst(b, i)) {
            if in_region(v) {
                continue;
            }
            // The pointers are copies of the loops' own: evaluation looks
            // through copies, taint starts at the reads.
            match r {
                Reg::V(n) if n == leaf => {
                    roots.insert(v, Role::Leaf);
                    roots.insert(cx.through(v), Role::Leaf);
                }
                Reg::S(n) if n == ptr_s => {
                    roots.insert(v, Role::Instance);
                    roots.insert(cx.through(v), Role::Instance);
                }
                _ => {}
            }
        }
    }
    let mut ctx = Eval::new(roots, view);
    // The instance node's address is made outside the region, from the
    // pointer: what the region reads of it starts the derivation.
    ctx.seeds = sgpr_inputs
        .values()
        .copied()
        .filter(|&v| {
            cx.defs
                .get(&v)
                .is_some_and(|d| outer.body.contains(&d.block()))
                && from_root(cx, v, &ctx, 0)
        })
        .collect();
    let region_loads = cx.classify_loads(
        &region_insts,
        &region_blocks.iter().copied().collect::<Vec<_>>(),
        &ctx,
    )?;
    // SGPRs the region reads that the loop sets: the instance's pointer and
    // what the node reads' addresses are made of.
    for (&n, &v) in &sgpr_inputs {
        let local = cx
            .defs
            .get(&v)
            .is_some_and(|d| outer.body.contains(&d.block()));
        if local && !from_root(cx, v, &ctx, 0) {
            return Err(format!(
                "the region reads s{n}, set in the loop: {}",
                cx.explain(v, 3)
            ));
        }
    }

    // After the loop.
    let others: HashSet<usize> = all
        .iter()
        .filter(|o| o.header != outer.header && !inside_of(o, outer))
        .flat_map(|o| o.body.iter().copied().chain(o.entries.iter().copied()))
        .collect();
    let mut after: BTreeSet<usize> = BTreeSet::new();
    let mut work = vec![exit];
    while let Some(b) = work.pop() {
        if outer.body.contains(&b) || others.contains(&b) || !after.insert(b) {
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
                Some(d) if outer.body.contains(&d.block()) => return true,
                Some(&Def::Phi(b, i)) if after.contains(&b) => match cx.else_arg(v) {
                    Some(a) => work.push(a),
                    None => work.extend(&blk(b).phis[i].args),
                },
                _ => {}
            }
        }
        false
    };
    let mut live_out: BTreeSet<u8> = BTreeSet::new();
    let mut post_roots: HashMap<Ssa, Role> = HashMap::new();
    let committed_leaf = committed.iter().find(|c| c.1 == Value::Leaf).map(|c| c.0);
    let committed_inst = committed
        .iter()
        .find(|c| c.1 == Value::Instance)
        .map(|c| c.0);
    for &(b, i) in &after_insts {
        for (r, v) in eff_reads(cx.inst(b, i)) {
            if !from_body(v) {
                continue;
            }
            match r {
                Reg::V(n) => {
                    live_out.insert(n);
                    if Some(n) == committed_leaf {
                        post_roots.insert(v, Role::Leaf);
                    }
                    if Some(n) == committed_inst {
                        post_roots.insert(v, Role::Instance);
                    }
                }
                Reg::S(126 | 127) | Reg::Scc => {}
                Reg::S(n) => {
                    return Err(format!(
                        "s{n} is read after the loop at {:#x}, set in it",
                        cx.inst(b, i).machine.offset
                    ));
                }
            }
        }
    }
    let ctx = Eval::new(post_roots, view);
    let after_loads = cx.classify_loads(
        &after_insts,
        &after.iter().copied().collect::<Vec<_>>(),
        &ctx,
    )?;
    let after_views = ctx.views.borrow().clone();

    // Region outputs: written in the region, read outside it.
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
                let phi_used = p
                    .blocks
                    .iter()
                    .any(|bl| bl.phis.iter().any(|ph| ph.args.contains(&w)));
                if used(&body_insts) || used(&after_insts) || phi_used {
                    outputs.insert(n);
                }
            }
        }
    }

    // Region inputs must be named things, values carried around the loops
    // or values from before them.
    let mut named: HashSet<u8> = (0..4).map(|k| result + k).collect();
    named.extend([kind, node48, flags, pointer, leaf, status]);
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
            Some(&Def::Phi(b, _)) if b == inner.header || b == outer.header => trackers.push(n),
            Some(d) if !outer.body.contains(&d.block()) => invariants.push(n),
            None => invariants.push(n),
            _ => {
                return Err(format!(
                    "the region reads v{n}, which is neither a named value nor carried around the loop"
                ));
            }
        }
    }

    Ok(Trace {
        form: Nodes::Bits32,
        entry: entry_at,
        header: blk(outer.header).offset,
        entry_from: blk(entry).offset,
        exit: blk(exit).offset,
        test: low.inst.machine.offset,
        top_test: Some(top.inst.machine.offset),
        result,
        extent: a[1],
        origin: [a[2], a[3], a[4]],
        direction: [a[5], a[6], a[7]],
        view,
        mask,
        pointer,
        kind,
        node48,
        flags,
        opaque_test: true,
        tmin,
        region,
        accept: None,
        committed,
        leaf,
        instance: Reg::S(ptr_s),
        region_loads,
        after_loads,
        after_views,
        region_inputs: inputs.keys().copied().collect(),
        trackers,
        invariants,
        region_outputs: outputs.into_iter().collect(),
        live_out: live_out.into_iter().collect(),
        abort_flag: None,
        first_hit: true,
        opacity: None,
        ray_flags: Some(ray_flags),
    })
}

fn inside_of(o: &Loop, l: &Loop) -> bool {
    o.header != l.header && o.body.is_subset(&l.body)
}

/// Whether a status value is only ever 3 or 0: set by `v_mov` of one, by
/// the accept merge of the two, or kept (or cleared) by the iteration limit.
fn status_only(
    cx: &Cx,
    v: Ssa,
    status: u8,
    accept: (u8, Ssa),
    seen: &mut HashSet<Ssa>,
) -> Result<(), String> {
    let v = cx.through(v);
    if !seen.insert(v) {
        return Ok(());
    }
    if let Some(&Def::Phi(b, i)) = cx.defs.get(&v) {
        for &a in &cx.p.blocks[b].phis[i].args {
            status_only(cx, a, status, accept, seen)?;
        }
        return Ok(());
    }
    let (inst, ..) = cx.def_inst(v).ok_or("a value from outside the loops")?;
    let at = inst.machine.offset;
    let konst = |k: usize| match ops(inst).get(k) {
        Some(Operand::Const(c)) => const_bits(*c),
        Some(Operand::Literal(l)) => Some(*l),
        _ => None,
    };
    match inst.name() {
        "v_mov_b32" if matches!(konst(0), Some(0 | 3)) => Ok(()),
        "v_cndmask_b32"
            if (konst(0), konst(1)) == (Some(3), Some(0))
                && inst.read(Reg::S(accept.0)) == Some(accept.1) =>
        {
            Ok(())
        }
        "v_cndmask_b32"
            if konst(0) == Some(0)
                && matches!(ops(inst).get(1), Some(Operand::Vector { reg, .. }) if *reg == status) =>
        {
            status_only(
                cx,
                inst.read(Reg::V(status)).ok_or("limit reads no status")?,
                status,
                accept,
                seen,
            )
        }
        n => Err(format!("{n} at {at:#x} sets it")),
    }
}

/// Whether a value is a node pointer root or made from one.
fn from_root(cx: &Cx, v: Ssa, ctx: &Eval, depth: u32) -> bool {
    if depth > 12 {
        return false;
    }
    let v = cx.through(v);
    if ctx.roots.contains_key(&v) {
        return true;
    }
    match cx.defs.get(&v) {
        Some(&Def::Phi(b, i)) => cx.p.blocks[b].phis[i]
            .args
            .iter()
            .any(|&a| a != v && from_root(cx, a, ctx, depth + 1)),
        Some(&Def::Inst(b, i)) => eff_reads(cx.inst(b, i))
            .iter()
            .any(|&(_, x)| from_root(cx, x, ctx, depth + 1)),
        None => false,
    }
}
