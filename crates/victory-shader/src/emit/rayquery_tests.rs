//! Inline ray query operations: a compute shader that traces a ray,
//! commits the triangle candidates and stores the committed hit, checked
//! by the DXIL validator.

use super::bitcode::{Attr, Cast, Term, opt, pred};
use super::rayquery::RqValue;
use super::shader::Shader;
use super::validator::Validator;
use crate::dxbc::{Container, FourCC};

/// `while (q.Proceed()) { if (q.CandidateType() == 0) q.CommitNonOpaqueTriangleHit(); }`
/// over the acceleration structure at heap index 5, then the committed hit
/// into a raw buffer at heap index 6.
fn ray_query_shader() -> Shader {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    let entry = s.entry;
    let q = s.rq_allocate(0);
    let five = s.m.i32(5);
    let tlas = s.rtas_from_heap(entry, five, false);
    let (flags, mask) = (s.m.i32(0), s.m.i32(0xff));
    let k = |s: &mut Shader, v: f32| s.m.f32(v.to_bits());
    let origin = [k(&mut s, 0.5), k(&mut s, 0.25), k(&mut s, -1.0)];
    let dir = [k(&mut s, 0.0), k(&mut s, 0.0), k(&mut s, 1.0)];
    let (tmin, tmax) = (k(&mut s, 0.0), k(&mut s, 100.0));
    s.rq_trace(entry, q, tlas, flags, mask, origin, tmin, dir, tmax);
    let head = s.m.new_block();
    let body = s.m.new_block();
    let commit = s.m.new_block();
    let done = s.m.new_block();
    s.m.terminate(entry, Term::Br(head));
    let more = s.rq_proceed(head, q);
    s.m.terminate(head, Term::CondBr(more, body, done));
    let kind = s.rq_get(body, q, RqValue::CandidateType);
    let zero = s.m.i32(0);
    let triangle = s.m.cmp(body, pred::EQ, kind, zero);
    s.m.terminate(body, Term::CondBr(triangle, commit, head));
    s.rq_commit_triangle(commit, q);
    s.m.terminate(commit, Term::Br(head));

    let i32t = s.t.i32;
    let status = s.rq_get(done, q, RqValue::CommittedStatus);
    let t = s.rq_get(done, q, RqValue::CommittedRayT);
    let t = s.m.cast(done, Cast::Bitcast, t, i32t);
    let id = s.rq_get(done, q, RqValue::CommittedInstanceId);
    let primitive = s.rq_get(done, q, RqValue::CommittedPrimitiveIndex);
    let geometry = s.rq_get(done, q, RqValue::CommittedGeometryIndex);
    let contribution = s.rq_get(
        done,
        q,
        RqValue::CommittedInstanceContributionToHitGroupIndex,
    );
    let u = s.rq_get(done, q, RqValue::CommittedTriangleBarycentrics(0));
    let u = s.m.cast(done, Cast::Bitcast, u, i32t);
    let v = s.rq_get(done, q, RqValue::CommittedTriangleBarycentrics(1));
    let v = s.m.cast(done, Cast::Bitcast, v, i32t);
    let six = s.m.i32(6);
    let out = s.heap_handle_at(done, six, false, false, (11 | 0x1000, 0), true);
    let (undef, lane, align) = (s.m.undef(i32t), s.m.i8(1), s.m.i32(4));
    let results = [status, t, id, primitive, geometry, contribution, u, v];
    for (n, value) in results.into_iter().enumerate() {
        let at = s.m.i32(4 * n as u32);
        s.op(
            done,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            s.t.void,
            140,
            &[out, at, undef, value, undef, undef, undef, lane, align],
        );
    }
    s.m.terminate(done, Term::Ret);
    s
}

#[test]
fn ray_query_loop_validates() {
    let mut v = Validator::load(Validator::default_path().as_deref()).expect("the DXIL validator");
    let mut container = ray_query_shader().finish();
    v.validate(&mut container).unwrap();
}

#[test]
fn ray_query_declares_tier_1_1() {
    let container = ray_query_shader().finish();
    let c = Container::parse(&container).unwrap();
    let sfi0: [u8; 8] = c.part(FourCC::SFI0).unwrap().data.try_into().unwrap();
    assert_ne!(
        u64::from_le_bytes(sfi0) & 0x10_0000,
        0,
        "no Tier 1.1 feature"
    );
}

#[test]
fn the_optimiser_keeps_the_ray_query_calls() {
    let mut s = ray_query_shader();
    s.m.optimise(opt::ALL);
    assert!(s.m.usage().ray_queries);
    for name in [
        "allocateRayQuery",
        "rayQuery_TraceRayInline",
        "rayQuery_Proceed.i1",
        "rayQuery_CommitNonOpaqueTriangleHit",
    ] {
        assert_eq!(s.m.test_calls(&format!("dx.op.{name}")), 1, "{name}");
    }
}
