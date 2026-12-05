//! Native ray queries from `v_rq_*` pseudo-instructions: a compute program
//! patched the way a rewrite of a traversal loop is, translated and checked
//! by the DXIL validator.

use super::{lower, validator};
use crate::dxbc::{Container, FourCC};
use crate::gfx10::{self, Encoding, Instruction, Operand, pseudo};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::raytrace::patch::asm::*;
use crate::raytrace::patch::{Branch, Patch, Seq, Target};
use crate::{ir, resource, structure};

use super::RqValue;

/// The directory's heap slot in these tests.
const DIRECTORY: u32 = 5;

/// A wave32 compute program, patched. It loads a structure's view and the
/// output buffer's descriptor from the table in `s4` (entries 0 and 1, 32
/// bytes each), traces one ray and walks its candidates as the compiler's
/// loop does, commits each, and stores the committed status and distance at
/// `v0 * 8`; where no native structure is found it stores a marker.
fn program() -> (NativeProgram, Vec<Instruction>) {
    let words: Vec<u32> = [
        &[
            0xBE85_0380u32, // s_mov_b32 s5, 0
            0xF408_0202,
            0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0
            0xF408_0302,
            0xFA00_0020, // s_load_dwordx4 s[12:15], s[4:5], 0x20
            0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
        ][..],
        &[0xBF80_0000; 64], // s_nop: the room of the traversal
        &[0xBF81_0000],     // s_endpgm
    ]
    .concat();
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 20,
        layout: vec![RootParam {
            root: RootType::Table,
            table_offset_dwords: 0,
            sgprs: 1,
            base_register: 0,
            user_data: 4,
            slot: 1,
        }],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 8,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 8 << 1,
            threads: [32, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let list = gfx10::decode(&native.code).expect("decode");
    let start = 24;
    assert_eq!(list[4].offset, start);

    let literal = |x: f32| Operand::Literal(x.to_bits());
    let end = Instruction::new(0, Encoding::Sopp, 1, vec![0xBF81_0000]);
    // buffer_store_dwordx2 v[13:14], v15, s[12:15], 0 offen
    let store = Instruction::new(0, Encoding::Mubuf, 0x1D, vec![0xE074_1000, 0x8003_0D0F]);
    let mut body = Seq::new();
    body.inst(v_mov_b32(vgpr(1), literal(0.5)))
        .inst(v_mov_b32(vgpr(2), literal(0.25)))
        .inst(v_mov_b32(vgpr(3), Operand::Const(243)))
        .inst(v_lshlrev_b32(vgpr(15), imm(3), vgpr(0)))
        .inst(pseudo::rq_trace(
            0,
            0,
            20,
            8,
            [vgpr(1), vgpr(2), vgpr(3)],
            [
                Operand::Const(128),
                Operand::Const(128),
                Operand::Const(242),
            ],
            Operand::Const(128),
            literal(100.0),
            Operand::Const(128),
            imm(0xFF),
        ))
        .inst(s_cmp_eq_u32(sgpr(20), imm(0)))
        .branch(Branch::Scc1, Target::Label("fallback"))
        .inst(s_mov_b32(sgpr(22), EXEC_LO))
        .label("loop")
        .inst(pseudo::rq_proceed(0, 0, 10))
        .inst(v_cmpx_ne_u32(imm(0), vgpr(10)))
        .branch(Branch::Execz, Target::Label("done"))
        .inst(pseudo::rq_get(0, 0, RqValue::CandidateType, 11))
        .inst(pseudo::rq_get(0, 0, RqValue::CandidateTriangleRayT, 12))
        .inst(v_and_b32(vgpr(16), imm(0x7FFF_FFFF), vgpr(12)))
        .inst(pseudo::rq_commit(0, 0, vgpr(10)))
        .branch(Branch::Always, Target::Label("loop"))
        .label("done")
        .inst(s_mov_b32(EXEC_LO, sgpr(22)))
        .inst(pseudo::rq_get(0, 0, RqValue::CommittedStatus, 13))
        .inst(pseudo::rq_get(0, 0, RqValue::CommittedRayT, 14))
        .inst(store.clone());
    let mut fallback = Seq::new();
    fallback
        .label("fallback")
        .inst(v_mov_b32(vgpr(13), imm(0xDEAD)))
        .inst(v_mov_b32(vgpr(14), imm(0)))
        .inst(store)
        .inst(end);
    let mut patch = Patch::new();
    patch
        .replace(start, body)
        .remove(start + 4..start + 4 * 64)
        .append(fallback);
    let patched = patch.apply(&list, native.code.len()).expect("patch");
    (native, patched)
}

fn translate(native: &NativeProgram, list: Vec<Instruction>) -> Vec<u8> {
    let p = ir::build_list(list, native.code.len(), native.wave64, native.vgprs).expect("IR");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resources");
    let io = crate::io::raise(&p, native).expect("IO");
    let l = lower::lower(&lower::Parts {
        native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    })
    .expect("lower");
    l.dxil
}

fn validate(dxil: &[u8]) {
    let mut v = validator::Validator::load(validator::Validator::default_path().as_deref())
        .expect("the DXIL validator loaded");
    v.validate(&mut dxil.to_vec()).expect("DXIL validation");
}

/// Whether the container declares ray tracing Tier 1.1 (`SFI0` bit 20).
fn tier_1_1(container: &[u8]) -> bool {
    let c = Container::parse(container).expect("a container");
    let sfi0: [u8; 8] = c.part(FourCC::SFI0).expect("SFI0").data.try_into().unwrap();
    u64::from_le_bytes(sfi0) & 0x10_0000 != 0
}

#[test]
fn a_patched_traversal_translates_and_validates() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    super::set_native_tlas_directory(DIRECTORY);
    let (native, list) = program();
    let found = translate(&native, list);
    super::set_native_tlas_directory(0);
    validate(&found);
    assert!(tier_1_1(&found), "no Tier 1.1 feature");
    // The directory's search and the trace are code only a directory brings.
    let (native, list) = program();
    let without = translate(&native, list);
    validate(&without);
    assert!(
        found.len() > without.len(),
        "{} bytes with a directory, {} without",
        found.len(),
        without.len()
    );
}

#[test]
fn without_a_directory_the_structure_is_never_found() {
    let _one = super::valu_tests::ONE_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    super::set_native_tlas_directory(0);
    let (native, list) = program();
    validate(&translate(&native, list));
}
