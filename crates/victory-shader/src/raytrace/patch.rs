//! Edits to a decoded GFX10 program: replace an instruction by a sequence,
//! remove a range, add a block at the end. Branches inside the new code
//! name their targets (a label, or an offset of the original program) and
//! are encoded where the code lands, as hardware reads them: 16-bit dword
//! offsets relative to the instruction after the branch.
//!
//! A replacement sits where the instruction was and may take the room of
//! the instructions removed behind it, up to the next one kept; it is an
//! error if it needs more. Code added at the end starts at the end of the
//! program (past any data after it) and has offsets there:
//! [`crate::ir::build_list`] takes it as it is.

use std::collections::HashMap;
use std::ops::Range;

use crate::ShaderError;
use crate::gfx10::{Encoding, Instruction, Operand};

pub(crate) type Label = std::borrow::Cow<'static, str>;

/// Where a branch goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Target {
    Label(Label),
    /// A byte offset of the original program.
    Offset(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Branch {
    Always,
    Scc0,
    Scc1,
    Vccz,
    Vccnz,
    Execz,
    Execnz,
}

impl Branch {
    /// The SOPP opcode.
    fn opcode(self) -> u32 {
        match self {
            Branch::Always => 2,
            Branch::Scc0 => 4,
            Branch::Scc1 => 5,
            Branch::Vccz => 6,
            Branch::Vccnz => 7,
            Branch::Execz => 8,
            Branch::Execnz => 9,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Item {
    Inst(Instruction),
    Label(Label),
    Branch(Branch, Target),
}

/// New code: instructions, labels and branches in order.
#[derive(Debug, Clone, Default)]
pub(crate) struct Seq(Vec<Item>);

impl Seq {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn inst(&mut self, i: Instruction) -> &mut Self {
        self.0.push(Item::Inst(i));
        self
    }

    pub(crate) fn label(&mut self, name: Label) -> &mut Self {
        self.0.push(Item::Label(name));
        self
    }

    pub(crate) fn branch(&mut self, kind: Branch, target: Target) -> &mut Self {
        self.0.push(Item::Branch(kind, target));
        self
    }

    /// `other`'s code after this.
    pub(crate) fn extend(&mut self, other: Seq) -> &mut Self {
        self.0.extend(other.0);
        self
    }

    /// Bytes the code takes.
    fn size(&self) -> usize {
        self.0
            .iter()
            .map(|item| match item {
                Item::Inst(i) => 4 * i.words.len(),
                Item::Label(_) => 0,
                Item::Branch(..) => 4,
            })
            .sum()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct Patch {
    replace: Vec<(usize, Seq)>,
    remove: Vec<Range<usize>>,
    append: Seq,
}

fn isa(offset: usize, reason: &'static str) -> ShaderError {
    ShaderError::Isa { offset, reason }
}

impl Patch {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Puts `code` in place of the instruction at byte `offset`.
    pub(crate) fn replace(&mut self, offset: usize, code: Seq) -> &mut Self {
        self.replace.push((offset, code));
        self
    }

    /// Drops the instructions at bytes `range`.
    pub(crate) fn remove(&mut self, range: Range<usize>) -> &mut Self {
        self.remove.push(range);
        self
    }

    /// Adds `code` after the program; branches reach it by its labels.
    pub(crate) fn append(&mut self, code: Seq) -> &mut Self {
        self.append.0.extend(code.0);
        self
    }

    /// `list` of a program of `code_len` bytes with the edits, sorted by
    /// offset.
    pub(crate) fn apply(
        &self,
        list: &[Instruction],
        code_len: usize,
    ) -> Result<Vec<Instruction>, ShaderError> {
        let removed = |offset: usize| self.remove.iter().any(|r| r.contains(&offset));
        let end = list
            .last()
            .map_or(code_len, |i| code_len.max(i.offset + 4 * i.words.len()));
        let tail = end.next_multiple_of(4);
        for (at, _) in &self.replace {
            if !list.iter().any(|i| i.offset == *at) {
                return Err(isa(*at, "a replaced instruction is not in the program"));
            }
            if removed(*at) {
                return Err(isa(*at, "a replaced instruction is also removed"));
            }
        }
        // Where each piece of new code starts, and the room it has.
        let mut pieces: Vec<(usize, &Seq, usize)> = Vec::new();
        for (n, inst) in list.iter().enumerate() {
            let Some((_, code)) = self.replace.iter().find(|r| r.0 == inst.offset) else {
                continue;
            };
            let limit = list[n + 1..]
                .iter()
                .find(|i| !removed(i.offset))
                .map_or(tail, |i| i.offset);
            pieces.push((inst.offset, code, limit));
        }
        let replaced = pieces.len();
        pieces.push((tail, &self.append, usize::MAX));
        let mut labels: HashMap<Label, usize> = HashMap::new();
        for &(base, code, limit) in &pieces {
            if base + code.size() > limit {
                return Err(isa(base, "a replacement does not fit where the code was"));
            }
            let mut at = base;
            for item in &code.0 {
                match item {
                    Item::Label(name) => {
                        if labels.insert(name.clone(), at).is_some() {
                            return Err(isa(base, "a label is defined twice"));
                        }
                    }
                    Item::Inst(i) => at += 4 * i.words.len(),
                    Item::Branch(..) => at += 4,
                }
            }
        }
        let mut out = Vec::with_capacity(list.len());
        for inst in list {
            if removed(inst.offset) {
                continue;
            }
            match pieces[..replaced].iter().find(|p| p.0 == inst.offset) {
                Some(&(base, code, _)) => emit(base, code, &labels, &mut out)?,
                None => out.push(inst.clone()),
            }
        }
        emit(tail, &self.append, &labels, &mut out)?;
        Ok(out)
    }
}

/// The instructions of `code` at `base`, branches resolved.
fn emit(
    base: usize,
    code: &Seq,
    labels: &HashMap<Label, usize>,
    out: &mut Vec<Instruction>,
) -> Result<(), ShaderError> {
    let mut at = base;
    for item in &code.0 {
        match item {
            Item::Label(_) => {}
            Item::Inst(i) => {
                let mut i = i.clone();
                i.offset = at;
                at += 4 * i.words.len();
                out.push(i);
            }
            Item::Branch(kind, target) => {
                let to = match target {
                    Target::Offset(o) => *o,
                    Target::Label(name) => *labels
                        .get(name)
                        .ok_or(isa(at, "a branch to a label that is not defined"))?,
                };
                let delta = (to as i64 - (at as i64 + 4)) / 4;
                let delta = i16::try_from(delta).map_err(|_| isa(at, "a branch out of range"))?;
                let word = 0xBF80_0000 | kind.opcode() << 16 | u32::from(delta as u16);
                out.push(Instruction::new(
                    at,
                    Encoding::Sopp,
                    kind.opcode() as u16,
                    vec![word],
                ));
                at += 4;
            }
        }
    }
    Ok(())
}

/// Assemblers for what a rewrite needs. Operands are registers, inline
/// constants and literals; lane masks are wave32's.
pub(crate) mod asm {
    use super::*;

    pub(crate) const EXEC_LO: Operand = Operand::Scalar {
        code: 126,
        dwords: 1,
    };

    pub(crate) fn sgpr(n: u8) -> Operand {
        Operand::Scalar { code: n, dwords: 1 }
    }

    pub(crate) fn vgpr(n: u8) -> Operand {
        Operand::Vector { reg: n, dwords: 1 }
    }

    /// `x` as an inline constant (-16 to 64) or else a literal.
    pub(crate) fn imm(x: i32) -> Operand {
        match x {
            0..=64 => Operand::Const(128 + x as u8),
            -16..=-1 => Operand::Const(192 + (-x) as u8),
            _ => Operand::Literal(x as u32),
        }
    }

    /// The 9-bit source field of an operand, and its literal.
    fn field(op: Operand) -> (u32, Option<u32>) {
        match op {
            Operand::Scalar { code, .. } => (u32::from(code), None),
            Operand::Vector { reg, .. } => (256 + u32::from(reg), None),
            Operand::Const(c) => (u32::from(c), None),
            Operand::Literal(x) => (255, Some(x)),
            Operand::Attr { .. } => panic!("no attribute operand here"),
        }
    }

    fn scalar_field(op: Operand) -> (u32, Option<u32>) {
        let (f, lit) = field(op);
        assert!(f < 256, "a scalar operand, not a VGPR");
        (f, lit)
    }

    fn sreg(op: Operand) -> u32 {
        match op {
            Operand::Scalar { code, .. } => u32::from(code),
            _ => panic!("a scalar register"),
        }
    }

    fn vreg(op: Operand) -> u32 {
        match op {
            Operand::Vector { reg, .. } => u32::from(reg),
            _ => panic!("a vector register"),
        }
    }

    fn make(encoding: Encoding, opcode: u32, word: u32, literal: Option<u32>) -> Instruction {
        let mut words = vec![word];
        words.extend(literal);
        Instruction::new(0, encoding, opcode as u16, words)
    }

    fn sop1(opcode: u32, dst: Operand, src: Operand) -> Instruction {
        let (src, lit) = scalar_field(src);
        make(
            Encoding::Sop1,
            opcode,
            0xBE80_0000 | sreg(dst) << 16 | opcode << 8 | src,
            lit,
        )
    }

    fn sopc(opcode: u32, a: Operand, b: Operand) -> Instruction {
        let ((a, la), (b, lb)) = (scalar_field(a), scalar_field(b));
        assert!(la.is_none() || lb.is_none(), "one literal at most");
        make(
            Encoding::Sopc,
            opcode,
            0xBF00_0000 | opcode << 16 | b << 8 | a,
            la.or(lb),
        )
    }

    fn vop2(opcode: u32, dst: Operand, src0: Operand, src1: Operand) -> Instruction {
        let (src0, lit) = field(src0);
        make(
            Encoding::Vop2,
            opcode,
            opcode << 25 | vreg(dst) << 17 | vreg(src1) << 9 | src0,
            lit,
        )
    }

    /// `s_load_dwordx4 s[dst:dst+3], s[base:base+1], offset` (no soffset).
    pub(crate) fn s_load_dwordx4(dst: u8, base: u8, offset: u32) -> Instruction {
        let word = 0xF408_0000 | u32::from(dst) << 6 | u32::from(base >> 1);
        Instruction::new(
            0,
            Encoding::Smem,
            2,
            vec![word, 0xFA00_0000 | (offset & 0x1F_FFFF)],
        )
    }

    pub(crate) fn s_mov_b32(dst: Operand, src: Operand) -> Instruction {
        sop1(0x03, dst, src)
    }

    #[allow(dead_code)]
    pub(crate) fn s_and_saveexec_b32(dst: Operand, src: Operand) -> Instruction {
        sop1(0x3C, dst, src)
    }

    pub(crate) fn s_cmp_eq_u32(a: Operand, b: Operand) -> Instruction {
        sopc(0x06, a, b)
    }

    #[allow(dead_code)]
    pub(crate) fn s_cmp_lg_u32(a: Operand, b: Operand) -> Instruction {
        sopc(0x07, a, b)
    }

    /// `v_cmpx_ne_u32 exec_lo, src0, vsrc1` (VOPC, the 32-bit form).
    pub(crate) fn v_cmpx_ne_u32(src0: Operand, src1: Operand) -> Instruction {
        let (src0, lit) = field(src0);
        make(
            Encoding::Vopc,
            0xD5,
            0x7C00_0000 | 0xD5 << 17 | vreg(src1) << 9 | src0,
            lit,
        )
    }

    pub(crate) fn v_mov_b32(dst: Operand, src: Operand) -> Instruction {
        let (src, lit) = field(src);
        make(
            Encoding::Vop1,
            0x01,
            0x7E00_0000 | vreg(dst) << 17 | 0x01 << 9 | src,
            lit,
        )
    }

    /// `v_lshlrev_b32 dst, src0, vsrc1`: `src1 << src0`.
    pub(crate) fn v_lshlrev_b32(dst: Operand, src0: Operand, src1: Operand) -> Instruction {
        vop2(0x1A, dst, src0, src1)
    }

    pub(crate) fn v_and_b32(dst: Operand, src0: Operand, src1: Operand) -> Instruction {
        vop2(0x1B, dst, src0, src1)
    }

    pub(crate) fn v_xor_b32(dst: Operand, src0: Operand, src1: Operand) -> Instruction {
        vop2(0x1D, dst, src0, src1)
    }

    pub(crate) fn v_add_f32(dst: Operand, src0: Operand, src1: Operand) -> Instruction {
        vop2(0x03, dst, src0, src1)
    }

    pub(crate) fn v_mul_f32(dst: Operand, src0: Operand, src1: Operand) -> Instruction {
        vop2(0x08, dst, src0, src1)
    }
}

#[cfg(test)]
mod tests {
    use super::asm::*;
    use super::*;
    use crate::gfx10::{self, Fields, Valu};

    fn words(list: &[Instruction]) -> Vec<u8> {
        list.iter()
            .flat_map(|i| i.words.iter().flat_map(|w| w.to_le_bytes()))
            .collect()
    }

    fn s_end() -> Instruction {
        Instruction::new(0, Encoding::Sopp, 1, vec![0xBF81_0000])
    }

    fn s_nop() -> Instruction {
        Instruction::new(0, Encoding::Sopp, 0, vec![0xBF80_0000])
    }

    /// `i` as the decoder reads it back from its words.
    fn round_trip(i: &Instruction) -> (&'static str, Fields, String) {
        let list = gfx10::decode(&words(&[i.clone(), s_end()])).unwrap();
        assert_eq!(list[0].words, i.words);
        (
            list[0].name().unwrap(),
            list[0].fields(false),
            list[0].text(false),
        )
    }

    fn sop(dst: Option<Operand>, src: Vec<Operand>) -> Fields {
        Fields::Sop {
            dst,
            src,
            imm: None,
        }
    }

    fn scalar(code: u8) -> Operand {
        Operand::Scalar { code, dwords: 1 }
    }

    fn vector(reg: u8) -> Operand {
        Operand::Vector { reg, dwords: 1 }
    }

    #[test]
    fn scalar_instructions_decode_back() {
        let (name, fields, text) = round_trip(&s_mov_b32(sgpr(7), imm(5)));
        assert_eq!(name, "s_mov_b32");
        assert_eq!(fields, sop(Some(scalar(7)), vec![Operand::Const(133)]));
        assert_eq!(text, "s_mov_b32 s7, 5");
        let (_, fields, _) = round_trip(&s_mov_b32(sgpr(9), imm(-3)));
        assert_eq!(fields, sop(Some(scalar(9)), vec![Operand::Const(195)]));
        let (name, fields, _) = round_trip(&s_mov_b32(sgpr(2), imm(0x1234_5678)));
        assert_eq!(name, "s_mov_b32");
        assert_eq!(
            fields,
            sop(Some(scalar(2)), vec![Operand::Literal(0x1234_5678)])
        );
        let (name, fields, _) = round_trip(&s_and_saveexec_b32(sgpr(10), EXEC_LO));
        assert_eq!(name, "s_and_saveexec_b32");
        assert_eq!(fields, sop(Some(scalar(10)), vec![EXEC_LO]));
        let (name, fields, _) = round_trip(&s_cmp_eq_u32(sgpr(4), imm(0)));
        assert_eq!(name, "s_cmp_eq_u32");
        assert_eq!(fields, sop(None, vec![scalar(4), Operand::Const(128)]));
        let (name, fields, _) = round_trip(&s_cmp_lg_u32(imm(0x40), sgpr(11)));
        assert_eq!(name, "s_cmp_lg_u32");
        assert_eq!(fields, sop(None, vec![Operand::Const(192), scalar(11)]));
        let (_, fields, _) = round_trip(&s_cmp_lg_u32(imm(0x4000), sgpr(11)));
        assert_eq!(
            fields,
            sop(None, vec![Operand::Literal(0x4000), scalar(11)])
        );
    }

    #[test]
    fn vector_instructions_decode_back() {
        let valu = |dst, src: Vec<Operand>| {
            Fields::Valu(Valu {
                dst: Some(dst),
                src,
                ..Valu::default()
            })
        };
        let (name, fields, text) = round_trip(&v_cmpx_ne_u32(imm(0), vgpr(6)));
        assert_eq!(name, "v_cmpx_ne_u32");
        assert_eq!(fields, valu(EXEC_LO, vec![Operand::Const(128), vector(6)]));
        assert_eq!(text, "v_cmpx_ne_u32 exec_lo, 0, v6");
        let (name, fields, _) = round_trip(&v_mov_b32(vgpr(3), sgpr(12)));
        assert_eq!(name, "v_mov_b32");
        assert_eq!(fields, valu(vector(3), vec![scalar(12)]));
        let (_, fields, _) = round_trip(&v_mov_b32(vgpr(200), imm(0x3F80_0000)));
        assert_eq!(
            fields,
            valu(vector(200), vec![Operand::Literal(0x3F80_0000)])
        );
        let (name, fields, _) = round_trip(&v_lshlrev_b32(vgpr(1), imm(2), vgpr(0)));
        assert_eq!(name, "v_lshlrev_b32");
        assert_eq!(
            fields,
            valu(vector(1), vec![Operand::Const(130), vector(0)])
        );
        let (name, fields, _) = round_trip(&v_and_b32(vgpr(5), imm(0xFFFF), vgpr(4)));
        assert_eq!(name, "v_and_b32");
        assert_eq!(
            fields,
            valu(vector(5), vec![Operand::Literal(0xFFFF), vector(4)])
        );
    }

    #[test]
    fn branches_resolve_labels_and_offsets() {
        // 0 s_nop, 4 s_nop, 8 s_endpgm.
        let program = words(&[s_nop(), s_nop(), s_end()]);
        let list = gfx10::decode(&program).unwrap();
        let mut head = Seq::new();
        head.inst(s_mov_b32(sgpr(1), imm(0)))
            .branch(Branch::Execz, Target::Label("loop".into()));
        let mut block = Seq::new();
        block
            .label("loop".into())
            .inst(s_mov_b32(sgpr(0), imm(1)))
            .branch(Branch::Scc1, Target::Label("loop".into()))
            .branch(Branch::Scc0, Target::Label("loop".into()))
            .branch(Branch::Always, Target::Offset(8));
        let mut patch = Patch::new();
        patch.replace(0, head).remove(4..8).append(block);
        let out = patch.apply(&list, program.len()).unwrap();
        let listing: Vec<(usize, &str)> =
            out.iter().map(|i| (i.offset, i.name().unwrap())).collect();
        assert_eq!(
            listing,
            [
                (0, "s_mov_b32"),
                (4, "s_cbranch_execz"),
                (8, "s_endpgm"),
                (12, "s_mov_b32"),
                (16, "s_cbranch_scc1"),
                (20, "s_cbranch_scc0"),
                (24, "s_branch"),
            ]
        );
        // As hardware reads the words at their offsets.
        let mut image = vec![0u8; 28];
        for i in &out {
            for (k, w) in i.words.iter().enumerate() {
                image[i.offset + 4 * k..][..4].copy_from_slice(&w.to_le_bytes());
            }
        }
        let decoded = gfx10::decode(&image).unwrap();
        let text: Vec<String> = decoded.iter().map(|i| i.text(false)).collect();
        assert_eq!(
            text,
            [
                "s_mov_b32 s1, 0",
                "s_cbranch_execz label_000C",
                "s_endpgm",
                "s_mov_b32 s0, 1",
                "s_cbranch_scc1 label_000C",
                "s_cbranch_scc0 label_000C",
                "s_branch label_0008",
            ]
        );
        for (a, b) in decoded.iter().zip(&out) {
            assert_eq!((a.offset, &a.words), (b.offset, &b.words));
        }
    }

    #[test]
    fn a_replacement_that_does_not_fit_is_refused() {
        let program = words(&[s_nop(), s_nop(), s_end()]);
        let list = gfx10::decode(&program).unwrap();
        let mut two = Seq::new();
        two.inst(s_mov_b32(sgpr(1), imm(0))).inst(s_nop());
        let mut patch = Patch::new();
        patch.replace(0, two.clone());
        assert!(patch.apply(&list, program.len()).is_err());
        let mut patch = Patch::new();
        patch.replace(0, two).remove(4..8);
        assert!(patch.apply(&list, program.len()).is_ok());
    }

    #[test]
    fn undefined_and_distant_targets_are_refused() {
        let program = words(&[s_nop(), s_end()]);
        let list = gfx10::decode(&program).unwrap();
        let mut code = Seq::new();
        code.branch(Branch::Always, Target::Label("nowhere".into()));
        let mut patch = Patch::new();
        patch.append(code);
        assert!(patch.apply(&list, program.len()).is_err());
        let mut code = Seq::new();
        code.branch(Branch::Always, Target::Offset(0x40000));
        let mut patch = Patch::new();
        patch.append(code);
        assert!(patch.apply(&list, program.len()).is_err());
    }

    #[test]
    fn a_scalar_load_reads_back() {
        let (name, _, text) = round_trip(&s_load_dwordx4(44, 8, 0x80));
        assert_eq!(name, "s_load_dwordx4");
        assert_eq!(text, "s_load_dwordx4 s[44:47], s[8:9], 0x000080");
    }
}
