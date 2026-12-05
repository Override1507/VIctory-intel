//! The console's ray-tracing structure descriptions, as the title hands
//! them to the structure builder (`XboxBvhBuilder.dll`).
//!
//! `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` is not
//! public. Read from the title's calls (real dumps are the tests below), an
//! element of the batch is 80 bytes: a standard
//! `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes), then
//! what `BuildRaytracingAccelerationStructure` takes as its second and
//! third arguments (the count and the array of post-build requests) and
//! 16 bytes that were zero in every dump:
//!
//! | offset | size | field                                                   |
//! |-------:|-----:|---------------------------------------------------------|
//! |      0 |    8 | destination (title address)                             |
//! |      8 |    4 | type: 0 top level, 1 bottom level                       |
//! |     12 |    4 | flags (`D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`) |
//! |     16 |    4 | descriptions: geometries, or instances                  |
//! |     20 |    4 | layout: 0 array, 1 array of pointers                    |
//! |     24 |    8 | geometry descriptions (title address, CPU readable)     |
//! |     32 |    8 | source for an update, else 0                            |
//! |     40 |    8 | scratch (title address)                                 |
//! |     48 |    4 | post-build requests (1 in every dump)                   |
//! |     56 |    8 | their array, 16 bytes each (title address, info type)   |
//! |     64 |   16 | zero                                                    |
//!
//! Geometry and instance descriptions are the public layouts, unchanged.
//! Everything is pure: bytes in, fields out.

/// An element of a batch.
pub const BATCHED_BYTES: usize = 80;
/// A `D3D12_RAYTRACING_GEOMETRY_DESC`.
pub const GEOMETRY_BYTES: usize = 56;
/// A `D3D12_RAYTRACING_INSTANCE_DESC`.
pub const INSTANCE_BYTES: usize = 64;

pub const TOP_LEVEL: u32 = 0;
pub const BOTTOM_LEVEL: u32 = 1;

pub const ALLOW_UPDATE: u32 = 0x1;
pub const ALLOW_COMPACTION: u32 = 0x2;
pub const PREFER_FAST_TRACE: u32 = 0x4;
pub const PREFER_FAST_BUILD: u32 = 0x8;
pub const MINIMIZE_MEMORY: u32 = 0x10;
pub const PERFORM_UPDATE: u32 = 0x20;

pub const GEOMETRY_TRIANGLES: u32 = 0;
pub const GEOMETRY_AABBS: u32 = 1;
pub const GEOMETRY_OPAQUE: u32 = 0x1;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// One structure to build, from an element of a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Batched {
    pub dest: u64,
    pub kind: u32,
    pub flags: u32,
    /// Geometries of a bottom level structure, instances of a top level one.
    pub count: u32,
    pub layout: u32,
    pub descs: u64,
    pub source: u64,
    pub scratch: u64,
    pub postbuilds: u32,
    pub postbuild: u64,
    /// The 16 bytes at the end, as two words.
    pub tail: [u64; 2],
}

impl Batched {
    /// The element in the first [`BATCHED_BYTES`] of `b`.
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < BATCHED_BYTES {
            return None;
        }
        Some(Self {
            dest: u64_at(b, 0),
            kind: u32_at(b, 8),
            flags: u32_at(b, 12),
            count: u32_at(b, 16),
            layout: u32_at(b, 20),
            descs: u64_at(b, 24),
            source: u64_at(b, 32),
            scratch: u64_at(b, 40),
            postbuilds: u32_at(b, 48),
            postbuild: u64_at(b, 56),
            tail: [u64_at(b, 64), u64_at(b, 72)],
        })
    }

    pub fn bottom(&self) -> bool {
        self.kind == BOTTOM_LEVEL
    }

    pub fn update(&self) -> bool {
        self.flags & PERFORM_UPDATE != 0
    }

    /// The tail is zero, as in every dump so far.
    pub fn plain_tail(&self) -> bool {
        self.tail == [0, 0]
    }
}

/// The elements of a batch of `count` in `b`, in order (fewer if `b` ends).
pub fn batch(b: &[u8], count: usize) -> impl Iterator<Item = Batched> + '_ {
    b.chunks_exact(BATCHED_BYTES)
        .take(count)
        .filter_map(Batched::parse)
}

/// One geometry of a bottom level structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub flags: u32,
    pub shape: Shape,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Triangles(Triangles),
    Boxes(Boxes),
}

/// `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC`; addresses are the title's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Triangles {
    /// A 3x4 matrix of floats, or 0.
    pub transform: u64,
    /// `DXGI_FORMAT`: 0 (none, the vertices are the triangles), R16_UINT (57)
    /// or R32_UINT (42).
    pub index_format: u32,
    pub vertex_format: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub indices: u64,
    pub vertices: u64,
    pub stride: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_AABBS_DESC`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Boxes {
    pub count: u64,
    pub start: u64,
    pub stride: u64,
}

impl Geometry {
    /// The description in the first [`GEOMETRY_BYTES`] of `b`.
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < GEOMETRY_BYTES {
            return None;
        }
        let shape = match u32_at(b, 0) {
            GEOMETRY_TRIANGLES => Shape::Triangles(Triangles {
                transform: u64_at(b, 8),
                index_format: u32_at(b, 16),
                vertex_format: u32_at(b, 20),
                index_count: u32_at(b, 24),
                vertex_count: u32_at(b, 28),
                indices: u64_at(b, 32),
                vertices: u64_at(b, 40),
                stride: u64_at(b, 48),
            }),
            GEOMETRY_AABBS => Shape::Boxes(Boxes {
                count: u64_at(b, 8),
                start: u64_at(b, 16),
                stride: u64_at(b, 24),
            }),
            _ => return None,
        };
        Some(Self {
            flags: u32_at(b, 4),
            shape,
        })
    }
}

impl Triangles {
    /// Bytes of one index; `None` for a format that is not one. The console
    /// names 16-bit indices R16_TYPELESS (53) as often as R16_UINT (57), and
    /// 32-bit ones R32_TYPELESS (39) or R32_UINT (42).
    pub fn index_bytes(&self) -> Option<u64> {
        match self.index_format {
            0 => Some(0),
            53 | 57 => Some(2),
            39 | 42 => Some(4),
            _ => None,
        }
    }

    /// The index format a PC build takes: R16_UINT, R32_UINT, or 0.
    pub fn index_format_uint(&self) -> Option<u32> {
        match self.index_bytes()? {
            0 => Some(0),
            2 => Some(57),
            _ => Some(42),
        }
    }

    /// Bytes of the smallest component of the position format: what the
    /// vertex buffer's address and stride are multiples of.
    pub fn component_bytes(&self) -> Option<u64> {
        match self.vertex_format {
            6 | 16 | 24 => Some(4),
            10 | 11 | 13 | 34 | 35 | 37 => Some(2),
            49 | 51 => Some(1),
            _ => None,
        }
    }

    /// Bytes of one position in `vertex_format`; `None` for one a
    /// ray-tracing build does not take.
    pub fn position_bytes(&self) -> Option<u64> {
        position_bytes(self.vertex_format)
    }

    /// Bytes the index buffer holds.
    pub fn index_extent(&self) -> Option<u64> {
        Some(self.index_bytes()? * u64::from(self.index_count))
    }

    /// Bytes from the first vertex to the end of the last one's position.
    pub fn vertex_extent(&self) -> Option<u64> {
        let last = u64::from(self.vertex_count.checked_sub(1)?);
        Some(last * self.stride + self.position_bytes()?)
    }

    /// Triangles the geometry holds.
    pub fn triangles(&self) -> u64 {
        match self.index_format {
            0 => u64::from(self.vertex_count) / 3,
            _ => u64::from(self.index_count) / 3,
        }
    }
}

/// The node vertices (of five) that make triangle 0-3 of a console triangle
/// node, by the triangle's own vertex numbers 0-2.
pub const TRIANGLE_VERTICES: [[u32; 3]; 4] = [[0, 1, 2], [1, 3, 2], [2, 3, 4], [2, 4, 0]];

/// Triangle `k` (0-3) of a console triangle node whose id dword is `id`, as
/// the three node vertices of the input triangle in its own order (first,
/// second, third), and whether the id byte was not one a builder writes (then
/// the order is the node's). Byte `k` of `id` holds, in bits 1:0, the
/// triangle's own vertex that the barycentric weight I belongs to (the input
/// triangle's second vertex) and in bits 3:2 J's (its third); the one left
/// is the input's first. The extraction shader of `victory-gpu` does the same.
pub fn leaf_order(id: u32, k: u32) -> ([u32; 3], bool) {
    let own = TRIANGLE_VERTICES[(k & 3) as usize];
    let byte = id >> (8 * (k & 3)) & 255;
    let (a, b) = (byte & 3, byte >> 2 & 3);
    if a >= 3 || b >= 3 || a == b {
        return ([own[0], own[1], own[2]], true);
    }
    let first = 3 - a - b;
    (
        [own[first as usize], own[a as usize], own[b as usize]],
        false,
    )
}

/// What a structure built from `geometries` depends on besides addresses:
/// two builds with the same signature have the same size, and the one can
/// update the other.
pub fn signature(geometries: &[Geometry]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut word = |w: u64| {
        h = (h ^ w).wrapping_mul(0x100_0000_01b3);
    };
    word(geometries.len() as u64);
    for g in geometries {
        word(u64::from(g.flags));
        match g.shape {
            Shape::Triangles(t) => {
                word(0);
                word(u64::from(t.index_format) << 32 | u64::from(t.vertex_format));
                word(u64::from(t.index_count) << 32 | u64::from(t.vertex_count));
                word(t.stride);
                word(u64::from(t.transform != 0));
            }
            Shape::Boxes(b) => {
                word(1);
                word(b.count);
                word(b.stride);
            }
        }
    }
    h
}

/// `bytes` rounded up to what a free block of that size is called: a
/// multiple of 256 (the alignment of a structure), and of an eighth to a
/// quarter of its power of two from 1 KiB up, so a structure that grows a
/// little keeps its block and a block never wastes more than a quarter.
pub fn block_bytes(bytes: u64) -> u64 {
    let s = bytes.max(256).next_multiple_of(256);
    if s < 1024 {
        return s;
    }
    s.next_multiple_of(1 << (63 - s.leading_zeros() - 2))
}

/// Bytes of a position in the `DXGI_FORMAT`s ray tracing takes (the formats
/// of `D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC`'s documentation, and the
/// 16-bit ones a skinned mesh packs to).
pub fn position_bytes(format: u32) -> Option<u64> {
    match format {
        // R32G32B32_FLOAT
        6 => Some(12),
        // R32G32_FLOAT, R16G16B16A16_FLOAT, R16G16B16A16_UNORM, R16G16B16A16_SNORM
        16 | 10 | 11 | 13 => Some(8),
        // R16G16_FLOAT, R16G16_UNORM, R16G16_SNORM, R10G10B10A2_UNORM
        34 | 35 | 37 | 24 => Some(4),
        // R8G8_UNORM, R8G8_SNORM
        49 | 51 => Some(2),
        _ => None,
    }
}

/// A top level structure's instance, `D3D12_RAYTRACING_INSTANCE_DESC`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    pub transform: [f32; 12],
    pub id: u32,
    pub mask: u32,
    pub hit_group: u32,
    pub flags: u32,
    /// A bottom level structure's address.
    pub structure: u64,
}

impl Instance {
    pub fn parse(b: &[u8]) -> Option<Self> {
        if b.len() < INSTANCE_BYTES {
            return None;
        }
        let mut transform = [0.0; 12];
        for (i, t) in transform.iter_mut().enumerate() {
            *t = f32::from_bits(u32_at(b, 4 * i));
        }
        let (a, c) = (u32_at(b, 48), u32_at(b, 52));
        Some(Self {
            transform,
            id: a & 0xff_ffff,
            mask: a >> 24,
            hit_group: c & 0xff_ffff,
            flags: c >> 24,
            structure: u64_at(b, 56),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dwords as bytes.
    fn bytes(dwords: &[u32]) -> Vec<u8> {
        dwords.iter().flat_map(|d| d.to_le_bytes()).collect()
    }

    /// The first three elements of the title's first batch (count 16): the
    /// third is cut after its first twelve dwords in the dump, and zeros here.
    fn first_batch() -> Vec<u8> {
        bytes(&[
            0xa833_1000,
            0xd,
            1,
            0xa,
            1,
            0,
            0x5d3f_4c40,
            0xd,
            0,
            0,
            0xf38e_0000,
            0xf,
            1,
            0,
            0x1dcd_6a60,
            0,
            0,
            0,
            0,
            0, //
            0xa833_2000,
            0xd,
            1,
            0xa,
            1,
            0,
            0x5d3f_4e70,
            0xd,
            0,
            0,
            0xf38e_4900,
            0xf,
            1,
            0,
            0x1dcd_6a70,
            0,
            0,
            0,
            0,
            0, //
            0xa833_8800,
            0xd,
            1,
            0xa,
            1,
            0,
            0x5d3f_5080,
            0xd,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ])
    }

    #[test]
    fn elements_are_eighty_bytes_apart() {
        let b = first_batch();
        let all: Vec<_> = batch(&b, 16).collect();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0].dest, 0xd_a833_1000);
        assert_eq!(all[1].dest, 0xd_a833_2000);
        assert_eq!(all[2].dest, 0xd_a833_8800);
    }

    #[test]
    fn the_standard_description_is_in_front() {
        let b = first_batch();
        let d = Batched::parse(&b).unwrap();
        assert!(d.bottom());
        assert!(!d.update());
        assert_eq!(d.flags, ALLOW_COMPACTION | PREFER_FAST_BUILD);
        assert_eq!((d.count, d.layout), (1, 0));
        assert_eq!(d.descs, 0xd_5d3f_4c40);
        assert_eq!(d.source, 0);
        assert_eq!(d.scratch, 0xf_f38e_0000);
    }

    #[test]
    fn post_build_requests_are_a_count_and_an_array() {
        let b = first_batch();
        let all: Vec<_> = batch(&b, 2).collect();
        assert_eq!((all[0].postbuilds, all[0].postbuild), (1, 0x1dcd_6a60));
        // One 16-byte request each, in order.
        assert_eq!(all[1].postbuild - all[0].postbuild, 16);
        assert!(all[0].plain_tail() && all[1].plain_tail());
    }

    #[test]
    fn results_and_scratch_lie_end_to_end() {
        let b = first_batch();
        let all: Vec<_> = batch(&b, 3).collect();
        // The destination of the next is where this one ends: sizes are the
        // gaps (4 KiB, then 26 KiB).
        assert_eq!(all[1].dest - all[0].dest, 0x1000);
        assert_eq!(all[2].dest - all[1].dest, 0x6800);
        assert_eq!(all[1].scratch - all[0].scratch, 0x4900);
    }

    #[test]
    fn a_short_buffer_gives_whole_elements_only() {
        let b = first_batch();
        assert_eq!(batch(&b[..150], 16).count(), 1);
        assert!(Batched::parse(&b[..79]).is_none());
    }

    fn triangles_desc() -> Vec<u8> {
        bytes(&[
            0, 1, // triangles, opaque
            0x1000, 0, // transform
            57, 6, // R16_UINT, R32G32B32_FLOAT
            300, 120, // indices, vertices
            0x2000, 0xd, // index buffer
            0x3000, 0xd, // vertex buffer
            16, 0, // stride
        ])
    }

    #[test]
    fn triangle_geometry() {
        let Shape::Triangles(t) = Geometry::parse(&triangles_desc()).unwrap().shape else {
            panic!("triangles");
        };
        assert_eq!(t.transform, 0x1000);
        assert_eq!((t.index_format, t.vertex_format), (57, 6));
        assert_eq!((t.index_count, t.vertex_count), (300, 120));
        assert_eq!(t.indices, 0xd_0000_2000);
        assert_eq!(t.vertices, 0xd_0000_3000);
        assert_eq!(t.stride, 16);
        assert_eq!(t.triangles(), 100);
        assert_eq!(t.index_extent(), Some(600));
        // 119 strides and a position.
        assert_eq!(t.vertex_extent(), Some(119 * 16 + 12));
    }

    #[test]
    fn geometry_without_indices_counts_vertices() {
        let mut b = triangles_desc();
        b[16..20].copy_from_slice(&0u32.to_le_bytes());
        let Shape::Triangles(t) = Geometry::parse(&b).unwrap().shape else {
            panic!("triangles");
        };
        assert_eq!(t.triangles(), 40);
        assert_eq!(t.index_extent(), Some(0));
    }

    #[test]
    fn box_geometry() {
        let b = bytes(&[1, 0, 5, 0, 0x4000, 0xd, 24, 0, 0, 0, 0, 0, 0, 0]);
        let g = Geometry::parse(&b).unwrap();
        assert_eq!(
            g.shape,
            Shape::Boxes(Boxes {
                count: 5,
                start: 0xd_0000_4000,
                stride: 24
            })
        );
    }

    #[test]
    fn typeless_indices_are_indices() {
        let mut b = triangles_desc();
        b[16..20].copy_from_slice(&53u32.to_le_bytes());
        let Shape::Triangles(t) = Geometry::parse(&b).unwrap().shape else {
            panic!("triangles");
        };
        assert_eq!(t.index_bytes(), Some(2));
        assert_eq!(t.index_format_uint(), Some(57));
        assert_eq!(t.index_extent(), Some(600));
        assert_eq!(t.component_bytes(), Some(4));
        b[16..20].copy_from_slice(&39u32.to_le_bytes());
        let Shape::Triangles(t) = Geometry::parse(&b).unwrap().shape else {
            panic!("triangles");
        };
        assert_eq!(
            (t.index_bytes(), t.index_format_uint()),
            (Some(4), Some(42))
        );
    }

    #[test]
    fn unknown_geometry_types_and_formats_are_refused() {
        let mut b = triangles_desc();
        b[0] = 7;
        assert!(Geometry::parse(&b).is_none());
        assert_eq!(position_bytes(0), None);
        assert_eq!(position_bytes(87), None);
    }

    #[test]
    fn instances_pack_ids_and_flags_into_words() {
        let mut d = vec![0u32; 16];
        d[0] = 1.0f32.to_bits();
        d[5] = 1.0f32.to_bits();
        d[10] = 1.0f32.to_bits();
        d[12] = 0xff00_0000 | 0x12_3456;
        d[13] = 0x04_00_0007;
        d[14] = 0xa833_1000;
        d[15] = 0xd;
        let i = Instance::parse(&bytes(&d)).unwrap();
        assert_eq!((i.id, i.mask), (0x12_3456, 0xff));
        assert_eq!((i.hit_group, i.flags), (7, 4));
        assert_eq!(i.structure, 0xd_a833_1000);
        assert_eq!(i.transform[5], 1.0);
    }

    #[test]
    fn signature_ignores_addresses_not_shape() {
        let a = Geometry::parse(&triangles_desc()).unwrap();
        let mut moved = triangles_desc();
        moved[40..44].copy_from_slice(&0x9000u32.to_le_bytes());
        let b = Geometry::parse(&moved).unwrap();
        assert_ne!(a, b);
        assert_eq!(signature(&[a]), signature(&[b]));
        let mut more = triangles_desc();
        more[28..32].copy_from_slice(&121u32.to_le_bytes());
        let c = Geometry::parse(&more).unwrap();
        assert_ne!(signature(&[a]), signature(&[c]));
        assert_ne!(signature(&[a]), signature(&[a, a]));
    }

    #[test]
    fn blocks_are_aligned_and_waste_a_quarter_at_most() {
        assert_eq!(block_bytes(1), 256);
        assert_eq!(block_bytes(257), 512);
        assert_eq!(block_bytes(1024), 1024);
        assert_eq!(block_bytes(1025), 1280);
        assert_eq!(block_bytes(5000), 5120);
        for bytes in (1..5_000_000u64).step_by(997) {
            let b = block_bytes(bytes);
            assert!(b >= bytes && b % 256 == 0, "{bytes}");
            assert!(b - bytes <= (bytes / 4).max(255), "{bytes} {b}");
            assert_eq!(block_bytes(b), b);
        }
    }

    #[test]
    fn leaf_vertices_follow_the_id_byte() {
        // I weighs own vertex 1 and J own vertex 2: the node's own order.
        assert_eq!(leaf_order(0b1001, 0), ([0, 1, 2], false));
        // Triangle 1 is [1, 3, 2]; I on own 2, J on own 0: first is own 1.
        assert_eq!(leaf_order(0b0010 << 8, 1), ([3, 2, 1], false));
        // Triangle 3 is [2, 4, 0]; byte 3 in the top byte.
        assert_eq!(leaf_order(0b0110 << 24, 3), ([2, 0, 4], false));
        // Bits not a builder writes: the node's order, flagged.
        assert_eq!(leaf_order(0, 2), ([2, 3, 4], true));
        assert_eq!(leaf_order(0b1111, 0), ([0, 1, 2], true));
    }
}
