//! DXR 1.1 inline ray queries (`RayQuery<>`) as DXIL operations: allocate a
//! query, trace a ray into it, step through candidate hits and read the
//! committed one. A shader that emits any of them declares
//! `RaytracingTier1_1`.

use super::bitcode::{Attr, V};
use super::shader::{Shader, flags};

/// `ResourceKind::RTAccelerationStructure` in the annotation of a handle.
const RT_ACCELERATION_STRUCTURE: u32 = 16;

/// A value a ray query holds: one `dx.op.rayQuery_State*` read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RqValue {
    /// 0 none, 1 triangle, 2 procedural.
    CommittedStatus,
    /// 0 triangle, 1 procedural.
    CandidateType,
    CandidateObjectToWorld3x4 {
        row: u8,
        col: u8,
    },
    CandidateWorldToObject3x4 {
        row: u8,
        col: u8,
    },
    CommittedObjectToWorld3x4 {
        row: u8,
        col: u8,
    },
    CommittedWorldToObject3x4 {
        row: u8,
        col: u8,
    },
    CandidateProceduralPrimitiveNonOpaque,
    CandidateTriangleFrontFace,
    CommittedTriangleFrontFace,
    CandidateTriangleBarycentrics(u8),
    CommittedTriangleBarycentrics(u8),
    RayFlags,
    WorldRayOrigin(u8),
    WorldRayDirection(u8),
    RayTMin,
    CandidateTriangleRayT,
    CommittedRayT,
    CandidateInstanceIndex,
    CandidateInstanceId,
    CandidateGeometryIndex,
    CandidatePrimitiveIndex,
    CandidateObjectRayOrigin(u8),
    CandidateObjectRayDirection(u8),
    CommittedInstanceIndex,
    CommittedInstanceId,
    CommittedGeometryIndex,
    CommittedPrimitiveIndex,
    CommittedObjectRayOrigin(u8),
    CommittedObjectRayDirection(u8),
    CandidateInstanceContributionToHitGroupIndex,
    CommittedInstanceContributionToHitGroupIndex,
}

/// The operands of a state read after the query.
enum Shape {
    Scalar,
    Vector(u8),
    Matrix(u8, u8),
}

/// The type of a state read's result.
#[derive(Clone, Copy)]
enum Ret {
    I32,
    F32,
    I1,
}

impl RqValue {
    /// The opcode, result type and operands of the read.
    fn describe(self) -> (u32, Ret, Shape) {
        use Ret::{F32, I1, I32};
        use RqValue::*;
        use Shape::Scalar;
        match self {
            CommittedStatus => (184, I32, Scalar),
            CandidateType => (185, I32, Scalar),
            CandidateObjectToWorld3x4 { row, col } => (186, F32, Shape::Matrix(row, col)),
            CandidateWorldToObject3x4 { row, col } => (187, F32, Shape::Matrix(row, col)),
            CommittedObjectToWorld3x4 { row, col } => (188, F32, Shape::Matrix(row, col)),
            CommittedWorldToObject3x4 { row, col } => (189, F32, Shape::Matrix(row, col)),
            CandidateProceduralPrimitiveNonOpaque => (190, I1, Scalar),
            CandidateTriangleFrontFace => (191, I1, Scalar),
            CommittedTriangleFrontFace => (192, I1, Scalar),
            CandidateTriangleBarycentrics(c) => (193, F32, Shape::Vector(c)),
            CommittedTriangleBarycentrics(c) => (194, F32, Shape::Vector(c)),
            RayFlags => (195, I32, Scalar),
            WorldRayOrigin(c) => (196, F32, Shape::Vector(c)),
            WorldRayDirection(c) => (197, F32, Shape::Vector(c)),
            RayTMin => (198, F32, Scalar),
            CandidateTriangleRayT => (199, F32, Scalar),
            CommittedRayT => (200, F32, Scalar),
            CandidateInstanceIndex => (201, I32, Scalar),
            CandidateInstanceId => (202, I32, Scalar),
            CandidateGeometryIndex => (203, I32, Scalar),
            CandidatePrimitiveIndex => (204, I32, Scalar),
            CandidateObjectRayOrigin(c) => (205, F32, Shape::Vector(c)),
            CandidateObjectRayDirection(c) => (206, F32, Shape::Vector(c)),
            CommittedInstanceIndex => (207, I32, Scalar),
            CommittedInstanceId => (208, I32, Scalar),
            CommittedGeometryIndex => (209, I32, Scalar),
            CommittedPrimitiveIndex => (210, I32, Scalar),
            CommittedObjectRayOrigin(c) => (211, F32, Shape::Vector(c)),
            CommittedObjectRayDirection(c) => (212, F32, Shape::Vector(c)),
            CandidateInstanceContributionToHitGroupIndex => (214, I32, Scalar),
            CommittedInstanceContributionToHitGroupIndex => (215, I32, Scalar),
        }
    }
}

/// The values a ray query reads, by name and constructor from two indices
/// (component, or row and column; 0 for a scalar). The position is the
/// value's code ([`RqValue::code`]).
const KINDS: &[(&str, fn(u8, u8) -> RqValue)] = &[
    ("committed_status", |_, _| RqValue::CommittedStatus),
    ("candidate_type", |_, _| RqValue::CandidateType),
    ("candidate_object_to_world", |row, col| {
        RqValue::CandidateObjectToWorld3x4 { row, col }
    }),
    ("candidate_world_to_object", |row, col| {
        RqValue::CandidateWorldToObject3x4 { row, col }
    }),
    ("committed_object_to_world", |row, col| {
        RqValue::CommittedObjectToWorld3x4 { row, col }
    }),
    ("committed_world_to_object", |row, col| {
        RqValue::CommittedWorldToObject3x4 { row, col }
    }),
    ("candidate_procedural_non_opaque", |_, _| {
        RqValue::CandidateProceduralPrimitiveNonOpaque
    }),
    ("candidate_triangle_front_face", |_, _| {
        RqValue::CandidateTriangleFrontFace
    }),
    ("committed_triangle_front_face", |_, _| {
        RqValue::CommittedTriangleFrontFace
    }),
    ("candidate_barycentrics", |c, _| {
        RqValue::CandidateTriangleBarycentrics(c)
    }),
    ("committed_barycentrics", |c, _| {
        RqValue::CommittedTriangleBarycentrics(c)
    }),
    ("ray_flags", |_, _| RqValue::RayFlags),
    ("world_ray_origin", |c, _| RqValue::WorldRayOrigin(c)),
    ("world_ray_direction", |c, _| RqValue::WorldRayDirection(c)),
    ("ray_tmin", |_, _| RqValue::RayTMin),
    ("candidate_triangle_t", |_, _| {
        RqValue::CandidateTriangleRayT
    }),
    ("committed_t", |_, _| RqValue::CommittedRayT),
    ("candidate_instance_index", |_, _| {
        RqValue::CandidateInstanceIndex
    }),
    ("candidate_instance_id", |_, _| RqValue::CandidateInstanceId),
    ("candidate_geometry_index", |_, _| {
        RqValue::CandidateGeometryIndex
    }),
    ("candidate_primitive_index", |_, _| {
        RqValue::CandidatePrimitiveIndex
    }),
    ("candidate_object_ray_origin", |c, _| {
        RqValue::CandidateObjectRayOrigin(c)
    }),
    ("candidate_object_ray_direction", |c, _| {
        RqValue::CandidateObjectRayDirection(c)
    }),
    ("committed_instance_index", |_, _| {
        RqValue::CommittedInstanceIndex
    }),
    ("committed_instance_id", |_, _| RqValue::CommittedInstanceId),
    ("committed_geometry_index", |_, _| {
        RqValue::CommittedGeometryIndex
    }),
    ("committed_primitive_index", |_, _| {
        RqValue::CommittedPrimitiveIndex
    }),
    ("committed_object_ray_origin", |c, _| {
        RqValue::CommittedObjectRayOrigin(c)
    }),
    ("committed_object_ray_direction", |c, _| {
        RqValue::CommittedObjectRayDirection(c)
    }),
    ("candidate_hit_group_contribution", |_, _| {
        RqValue::CandidateInstanceContributionToHitGroupIndex
    }),
    ("committed_hit_group_contribution", |_, _| {
        RqValue::CommittedInstanceContributionToHitGroupIndex
    }),
];

impl RqValue {
    /// The value as 16 bits: its kind, then the two indices in 4 bits each.
    pub(crate) fn code(self) -> u16 {
        for (kind, (_, make)) in KINDS.iter().enumerate() {
            for a in 0..4 {
                for b in 0..4 {
                    if make(a, b) == self {
                        return (kind as u16) << 8 | u16::from(a) << 4 | u16::from(b);
                    }
                }
            }
        }
        unreachable!("every value is in KINDS")
    }

    /// The value of a [`Self::code`].
    pub(crate) fn from_code(code: u16) -> Option<Self> {
        let (_, make) = KINDS.get(usize::from(code >> 8))?;
        Some(make((code >> 4 & 15) as u8, (code & 15) as u8))
    }

    /// The name of the code's value with its indices, for listings.
    pub(crate) fn code_name(code: u16) -> String {
        match KINDS.get(usize::from(code >> 8)) {
            Some((name, _)) => format!("{name}[{},{}]", code >> 4 & 15, code & 15),
            None => format!("rq_value_{code:#06x}"),
        }
    }
}

impl Shader {
    /// A new ray query object (`RayQuery<flags>`), in the entry block so it
    /// dominates every use; `const_flags` are the template's `RAY_FLAG`s.
    pub(crate) fn rq_allocate(&mut self, const_flags: u32) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let const_flags = self.m.i32(const_flags);
        self.op(
            self.entry,
            "allocateRayQuery",
            Attr::NoUnwind,
            self.t.i32,
            178,
            &[const_flags],
        )
    }

    /// `TraceRayInline`: starts the query `q` over the acceleration
    /// structure `tlas`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rq_trace(
        &mut self,
        block: usize,
        q: V,
        tlas: V,
        flags: V,
        mask: V,
        origin: [V; 3],
        tmin: V,
        dir: [V; 3],
        tmax: V,
    ) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let args = [
            q, tlas, flags, mask, origin[0], origin[1], origin[2], tmin, dir[0], dir[1], dir[2],
            tmax,
        ];
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_TraceRayInline",
            Attr::NoUnwind,
            void,
            179,
            &args,
        );
    }

    /// `Proceed`: advances to the next candidate; false once the traversal
    /// is over.
    pub(crate) fn rq_proceed(&mut self, block: usize, q: V) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let i1 = self.t.i1;
        self.op(block, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[q])
    }

    /// `Abort`.
    pub(crate) fn rq_abort(&mut self, block: usize, q: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(block, "rayQuery_Abort", Attr::NoUnwind, void, 181, &[q]);
    }

    /// `CommitNonOpaqueTriangleHit`.
    pub(crate) fn rq_commit_triangle(&mut self, block: usize, q: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_CommitNonOpaqueTriangleHit",
            Attr::NoUnwind,
            void,
            182,
            &[q],
        );
    }

    /// `CommitProceduralPrimitiveHit` at distance `t`.
    pub(crate) fn rq_commit_procedural(&mut self, block: usize, q: V, t: V) {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let void = self.t.void;
        self.op(
            block,
            "rayQuery_CommitProceduralPrimitiveHit",
            Attr::NoUnwind,
            void,
            183,
            &[q, t],
        );
    }

    /// A value of the query `q`: an `i32` for status, type, flags, indices
    /// and ids, an `f32` for distances, barycentrics, vectors and matrices,
    /// an `i1` for the face and opacity tests.
    pub(crate) fn rq_get(&mut self, block: usize, q: V, what: RqValue) -> V {
        self.flags |= flags::RAYTRACING_TIER_1_1;
        let (opcode, result, shape) = what.describe();
        let (ret, overload) = match result {
            Ret::I1 => (self.t.i1, "i1"),
            Ret::F32 => (self.t.f32, "f32"),
            Ret::I32 => (self.t.i32, "i32"),
        };
        match shape {
            Shape::Scalar => self.op(
                block,
                &format!("rayQuery_StateScalar.{overload}"),
                Attr::ReadOnly,
                ret,
                opcode,
                &[q],
            ),
            Shape::Vector(component) => {
                let component = self.m.i8(component);
                self.op(
                    block,
                    "rayQuery_StateVector.f32",
                    Attr::ReadOnly,
                    ret,
                    opcode,
                    &[q, component],
                )
            }
            Shape::Matrix(row, col) => {
                let (row, col) = (self.m.i32(u32::from(row)), self.m.i8(col));
                self.op(
                    block,
                    "rayQuery_StateMatrix.f32",
                    Attr::ReadOnly,
                    ret,
                    opcode,
                    &[q, row, col],
                )
            }
        }
    }

    /// A `RaytracingAccelerationStructure` handle: descriptor `index` of the
    /// resource heap.
    pub(crate) fn rtas_from_heap(&mut self, block: usize, index: V, nonuniform: bool) -> V {
        self.heap_handle_at(
            block,
            index,
            false,
            nonuniform,
            (RT_ACCELERATION_STRUCTURE, 0),
            true,
        )
    }
}
