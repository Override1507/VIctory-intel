//! Pseudo-instructions: operations of the translator that no hardware
//! encoding carries. The decoder never makes one; a rewrite of a program
//! ([`crate::raytrace`]) puts them in place of code it replaces, and they
//! read EXEC like any VALU instruction.
//!
//! `words[0]` is `opcode << 24 | query << 16 | what`; `words[1]` the
//! destination, then the sources in order, each one word `tag << 24 |
//! dwords << 8 | code` ([`Operand::Literal`]: the tag's word, then the
//! value).

use super::{Encoding, Fields, Instruction, Operand, Valu};
use crate::emit::RqValue;

pub(super) const TRACE: u16 = 0;
pub(super) const PROCEED: u16 = 1;
pub(super) const GET: u16 = 2;
pub(super) const COMMIT: u16 = 3;
pub(super) const ABORT: u16 = 4;
pub(super) const CHECK: u16 = 5;
pub(super) const VERTEX: u16 = 6;

/// Opcode names, sorted by opcode.
pub(super) const NAMES: &[(u16, &str)] = &[
    (TRACE, "v_rq_trace"),
    (PROCEED, "v_rq_proceed"),
    (GET, "v_rq_get"),
    (COMMIT, "v_rq_commit"),
    (ABORT, "v_rq_abort"),
    (CHECK, "v_rq_check"),
    (VERTEX, "v_rq_vertex"),
];

const NONE: u32 = 0;
const SCALAR: u32 = 1;
const VECTOR: u32 = 2;
const CONST: u32 = 3;
const LITERAL: u32 = 4;

fn put(words: &mut Vec<u32>, op: Option<Operand>) {
    let word =
        |tag: u32, dwords: u8, code: u8| tag << 24 | u32::from(dwords) << 8 | u32::from(code);
    match op {
        None => words.push(NONE << 24),
        Some(Operand::Scalar { code, dwords }) => words.push(word(SCALAR, dwords, code)),
        Some(Operand::Vector { reg, dwords }) => words.push(word(VECTOR, dwords, reg)),
        Some(Operand::Const(c)) => words.push(word(CONST, 1, c)),
        Some(Operand::Literal(x)) => words.extend([LITERAL << 24, x]),
        Some(Operand::Attr { .. }) => panic!("a pseudo-instruction takes no attribute operand"),
    }
}

fn take(words: &[u32]) -> (Option<Operand>, &[u32]) {
    let (&w, rest) = words.split_first().unwrap_or((&0, &[]));
    let (dwords, code) = ((w >> 8) as u8, w as u8);
    match w >> 24 {
        SCALAR => (Some(Operand::Scalar { code, dwords }), rest),
        VECTOR => (Some(Operand::Vector { reg: code, dwords }), rest),
        CONST => (Some(Operand::Const(code)), rest),
        LITERAL => (
            Some(Operand::Literal(rest.first().copied().unwrap_or(0))),
            rest.get(1..).unwrap_or(&[]),
        ),
        _ => (None, rest),
    }
}

fn make(
    offset: usize,
    opcode: u16,
    query: u8,
    what: u16,
    dst: Option<Operand>,
    src: &[Operand],
) -> Instruction {
    let mut words = vec![u32::from(opcode) << 24 | u32::from(query) << 16 | u32::from(what)];
    put(&mut words, dst);
    for &s in src {
        put(&mut words, Some(s));
    }
    Instruction::new(offset, Encoding::Pseudo, opcode, words)
}

/// `v_rq_trace`: starts the query `query` over the structure whose
/// four-dword view is `s[view..view + 4]` (its address is `s[view] |
/// (s[view + 1] & 0xffff) << 32`), and sets SGPR `found` to 1 if a native
/// structure stands for it and the ray was traced, else 0.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rq_trace(
    offset: usize,
    query: u8,
    found: u8,
    view: u8,
    origin: [Operand; 3],
    dir: [Operand; 3],
    tmin: Operand,
    tmax: Operand,
    flags: Operand,
    mask: Operand,
) -> Instruction {
    let src = [
        Operand::Scalar {
            code: view,
            dwords: 4,
        },
        origin[0],
        origin[1],
        origin[2],
        dir[0],
        dir[1],
        dir[2],
        tmin,
        tmax,
        flags,
        mask,
    ];
    let found = Operand::Scalar {
        code: found,
        dwords: 1,
    };
    make(offset, TRACE, query, 0, Some(found), &src)
}

/// [`rq_trace`] that also notes, for parity slot `slot`, the address of the
/// structure it found ([`crate::emit::rt_count`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn rq_trace_noted(
    offset: usize,
    query: u8,
    found: u8,
    view: u8,
    ray: ([Operand; 3], [Operand; 3], Operand, Operand),
    flags: Operand,
    mask: Operand,
    slot: u16,
) -> Instruction {
    let mut i = rq_trace(
        offset, query, found, view, ray.0, ray.1, ray.2, ray.3, flags, mask,
    );
    i.words[0] |= u32::from(slot + 1);
    i
}

/// `v_rq_proceed`: VGPR `dst` is 1 if `Proceed()` returned true, else 0.
pub(crate) fn rq_proceed(offset: usize, query: u8, dst: u8) -> Instruction {
    let dst = Operand::Vector {
        reg: dst,
        dwords: 1,
    };
    make(offset, PROCEED, query, 0, Some(dst), &[])
}

/// `v_rq_get`: VGPR `dst` is the 32 bits of the query's `what` (floats
/// bit-cast, a boolean 0 or 1).
pub(crate) fn rq_get(offset: usize, query: u8, what: RqValue, dst: u8) -> Instruction {
    let dst = Operand::Vector {
        reg: dst,
        dwords: 1,
    };
    make(offset, GET, query, what.code(), Some(dst), &[])
}

/// [`rq_get`] made into a value the console code expects: `mode` is a sum
/// of the `GET_*` bits (kept in the high half of the query byte: a program
/// has at most [`QUERIES`] queries), `fallback` the operand [`GET_IF_HIT`]
/// keeps.
pub(crate) fn rq_get_as(
    offset: usize,
    query: u8,
    what: RqValue,
    mode: u8,
    dst: u8,
    fallback: Option<Operand>,
) -> Instruction {
    let dst = Operand::Vector {
        reg: dst,
        dwords: 1,
    };
    let src: Vec<Operand> = fallback.into_iter().collect();
    make(offset, GET, query | mode << 4, what.code(), Some(dst), &src)
}

/// [`rq_get_as`]: a boolean as 1.0 or -1.0.
pub(crate) const GET_SIGN: u8 = 1;
/// [`rq_get_as`]: a boolean (front face) as the console's 0xfe, else 0xff.
pub(crate) const GET_FACING: u8 = 2;
/// [`rq_get_as`]: the value where a triangle hit is committed, else the
/// fallback operand.
pub(crate) const GET_IF_HIT: u8 = 4;
/// [`rq_get_as`]: 8 where a triangle hit is committed, else 0 (a node
/// pointer that is not null).
pub(crate) const GET_HIT_POINTER: u8 = 8;
/// Queries a program may have.
pub(crate) const QUERIES: u8 = 16;
/// [`rq_check`]'s slot bit: the query stops at its first hit, so only
/// whether both hit is compared.
pub(crate) const CHECK_HIT_ONLY: u16 = 0x8000;

/// `v_rq_commit`: `CommitNonOpaqueTriangleHit()` in the lanes where `src`
/// is not 0.
pub(crate) fn rq_commit(offset: usize, query: u8, src: Operand) -> Instruction {
    make(offset, COMMIT, query, 0, None, &[src])
}

/// `v_rq_vertex`: VGPRs `dst..dst + 3` are the three dwords at the byte
/// VGPR `addr` names of the stand-in node of the query's committed hit
/// (`addr` less the node's place, `crate::raytrace::recipe::NODE_AT`): the
/// hit triangle's vertices in input order at bytes 0-35, as the host keeps
/// them in its positions' pool; the structure is found again by its view
/// `s[view..view + 4]`.
pub(crate) fn rq_vertex(offset: usize, query: u8, dst: u8, addr: u8, view: u8) -> Instruction {
    let dst = Operand::Vector { reg: dst, dwords: 3 };
    let src = [Operand::Vector { reg: addr, dwords: 1 }, Operand::Scalar { code: view, dwords: 4 }];
    make(offset, VERTEX, query, 0, Some(dst), &src)
}

/// `v_rq_abort`: `Abort()`.
pub(crate) fn rq_abort(offset: usize, query: u8) -> Instruction {
    make(offset, ABORT, query, 0, None, &[])
}

/// `v_rq_check`: counts, in parity slot `slot`, how the query's committed
/// hit agrees with the console's: `hit` nonzero where the console hit,
/// `dist` its distance ([`crate::emit::rt_count`]).
pub(crate) fn rq_check(
    offset: usize,
    query: u8,
    slot: u16,
    hit: Operand,
    dist: Operand,
) -> Instruction {
    make(offset, CHECK, query, slot, None, &[hit, dist])
}

impl Instruction {
    /// The query index and the `what` code of a pseudo-instruction.
    pub(crate) fn pseudo_immediates(&self) -> Option<(u8, u16)> {
        (self.encoding == Encoding::Pseudo).then(|| {
            let w = self.words[0];
            ((w >> 16) as u8, w as u16)
        })
    }

    pub(super) fn pseudo_fields(&self) -> Fields {
        let (dst, mut rest) = take(self.words.get(1..).unwrap_or(&[]));
        let mut src = Vec::new();
        while !rest.is_empty() {
            let (op, tail) = take(rest);
            src.extend(op);
            rest = tail;
        }
        Fields::Valu(Valu {
            dst,
            src,
            ..Valu::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(code: u8) -> Operand {
        Operand::Scalar { code, dwords: 1 }
    }

    fn v(reg: u8) -> Operand {
        Operand::Vector { reg, dwords: 1 }
    }

    #[test]
    fn operands_come_back_and_the_text_reads() {
        let trace = rq_trace(
            8,
            2,
            20,
            4,
            [v(1), v(2), v(3)],
            [v(4), v(5), Operand::Const(242)],
            Operand::Const(128),
            Operand::Literal(0x4120_0000),
            Operand::Literal(0x13),
            s(30),
        );
        assert_eq!(trace.encoding, Encoding::Pseudo);
        assert_eq!(trace.name(), Some("v_rq_trace"));
        assert_eq!(trace.pseudo_immediates(), Some((2, 0)));
        let Fields::Valu(f) = trace.fields(false) else {
            panic!("not a VALU field set");
        };
        assert_eq!(f.dst, Some(s(20)));
        assert_eq!(
            f.src,
            [
                Operand::Scalar { code: 4, dwords: 4 },
                v(1),
                v(2),
                v(3),
                v(4),
                v(5),
                Operand::Const(242),
                Operand::Const(128),
                Operand::Literal(0x4120_0000),
                Operand::Literal(0x13),
                s(30),
            ]
        );
        assert_eq!(
            trace.text(false),
            "v_rq_trace s20, q2, s[4:7], v1, v2, v3, v4, v5, 1.0, 0, lit(0x41200000), lit(0x00000013), s30"
        );

        let proceed = rq_proceed(0, 0, 9);
        assert_eq!(proceed.name(), Some("v_rq_proceed"));
        assert_eq!(proceed.text(false), "v_rq_proceed v9, q0");
        let get = rq_get(4, 1, RqValue::CommittedRayT, 7);
        assert_eq!(get.name(), Some("v_rq_get"));
        assert_eq!(get.text(false), "v_rq_get v7, q1, committed_t[0,0]");
        let (query, what) = get.pseudo_immediates().unwrap();
        assert_eq!(
            (query, RqValue::from_code(what)),
            (1, Some(RqValue::CommittedRayT))
        );
        let commit = rq_commit(8, 3, v(6));
        assert_eq!(commit.name(), Some("v_rq_commit"));
        assert_eq!(commit.text(false), "v_rq_commit q3, v6");
        let Fields::Valu(f) = commit.fields(false) else {
            panic!("not a VALU field set");
        };
        assert_eq!((f.dst, f.src), (None, vec![v(6)]));
        let abort = rq_abort(12, 0);
        assert_eq!(abort.name(), Some("v_rq_abort"));
        assert_eq!(abort.text(false), "v_rq_abort q0");
        assert_eq!(abort.offset, 12);
    }

    #[test]
    fn every_value_has_a_code_that_comes_back() {
        use RqValue::*;
        for what in [
            CommittedStatus,
            CandidateType,
            CandidateObjectToWorld3x4 { row: 2, col: 3 },
            CommittedWorldToObject3x4 { row: 1, col: 0 },
            CandidateProceduralPrimitiveNonOpaque,
            CandidateTriangleBarycentrics(1),
            CommittedTriangleFrontFace,
            WorldRayOrigin(2),
            CommittedObjectRayDirection(1),
            CommittedInstanceContributionToHitGroupIndex,
        ] {
            assert_eq!(RqValue::from_code(what.code()), Some(what));
        }
        assert_eq!(RqValue::from_code(0xFF00), None);
    }
}
