//! The `v_rq_*` pseudo-instructions ([`crate::gfx10::pseudo`]) as DXR 1.1
//! inline ray queries, one query object per query index.
//!
//! `v_rq_trace` finds the native structure that stands for the console's
//! structure by address: a raw buffer in the resource heap at slot
//! [`native_tlas_directory`] lists up to [`NATIVE_TLAS_ENTRIES`] of them,
//! 16 bytes each (address low, address high, heap slot of the structure's
//! view, nonzero if valid). The search is a loop over scalar values, so
//! every lane of a wave takes the same entry. With no directory the
//! structure is never found and nothing is traced.
//!
//! Proceed, commit, abort and trace run only in the lanes the instruction's
//! guard (EXEC at that point) leaves on, as stores do: inside a branch of
//! the guard, never a select around the call.

use super::{Attr, Bin, Cast, Fields, Inst, Lower, Operand, Reg, Term, V, Why, flags, pred};
use crate::emit::RqValue;
use crate::emit::rt_count;
use crate::emit::shader::{
    NATIVE_POOL_SLOT, NATIVE_TLAS_ENTRIES, NATIVE_TLAS_TABLES, native_tlas_directory,
};

impl<'a> Lower<'a> {
    pub(super) fn ray_query(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let (query, what) = inst
            .machine
            .pseudo_immediates()
            .ok_or("a ray query instruction without its operands")?;
        let q = self.query(query % crate::gfx10::pseudo::QUERIES);
        let mode = query / crate::gfx10::pseudo::QUERIES;
        let guard = self.memory_guard(b, i)?;
        match inst.name() {
            "v_rq_trace" => self.rq_trace_inst(inst, q, guard),
            "v_rq_check" => {
                let hit = self.src(inst, 0)?;
                let dist = self.fsrc_unmodified(inst, 1)?;
                let at = self.begin_guarded(guard);
                let c = self.cur;
                let status = self.s.rq_get(c, q, RqValue::CommittedStatus);
                let t = self.s.rq_get(c, q, RqValue::CommittedRayT);
                let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
                let console = self.s.m.cmp(c, pred::NE, hit, zero);
                let native = self.s.m.cmp(c, pred::EQ, status, one);
                let yes = self.s.m.bool(true);
                let no_console = self.s.m.bin(c, Bin::Xor, console, yes);
                let no_native = self.s.m.bin(c, Bin::Xor, native, yes);
                let both = self.s.m.bin(c, Bin::And, console, native);
                let neither = self.s.m.bin(c, Bin::And, no_console, no_native);
                let only_console = self.s.m.bin(c, Bin::And, console, no_native);
                let only_native = self.s.m.bin(c, Bin::And, native, no_console);
                let diff = self.s.m.bin(c, Bin::Sub, t, dist);
                let fabs = self
                    .s
                    .op(c, "unary.f32", Attr::ReadNone, self.s.t.f32, 6, &[diff]);
                let big = self
                    .s
                    .op(c, "unary.f32", Attr::ReadNone, self.s.t.f32, 6, &[dist]);
                let tol = self.s.m.f32(1e-3f32.to_bits());
                let scaled = self.s.m.bin(c, Bin::Mul, big, tol);
                let bound = self.s.op(
                    c,
                    "binary.f32",
                    Attr::ReadNone,
                    self.s.t.f32,
                    35,
                    &[scaled, tol],
                );
                let (_, slot) = inst
                    .machine
                    .pseudo_immediates()
                    .expect("a pseudo-instruction");
                // A query stopping at its first hit: any two hits agree (each
                // path takes its first in its own order).
                let close = match slot & crate::gfx10::pseudo::CHECK_HIT_ONLY != 0 {
                    true => self.s.m.bool(true),
                    false => self.s.m.cmp(c, pred::OLE, fabs, bound),
                };
                let slot = slot & !crate::gfx10::pseudo::CHECK_HIT_ONLY;
                let far = self.s.m.bin(c, Bin::Xor, close, yes);
                let same_hit = self.s.m.bin(c, Bin::And, both, close);
                let far_hit = self.s.m.bin(c, Bin::And, both, far);
                let nearer = self.s.m.cmp(c, pred::OLT, t, dist);
                let far_nearer = self.s.m.bin(c, Bin::And, far_hit, nearer);
                let tiny = self.s.m.f32(rt_count::TINY.to_bits());
                let small = self.s.m.cmp(c, pred::OLT, t, tiny);
                let only_native_tiny = self.s.m.bin(c, Bin::And, only_native, small);
                let far_tiny = self.s.m.bin(c, Bin::And, far_nearer, small);
                for (what, cond) in [
                    (rt_count::SAME_MISS, neither),
                    (rt_count::SAME_HIT, same_hit),
                    (rt_count::FAR_HIT, far_hit),
                    (rt_count::ONLY_CONSOLE, only_console),
                    (rt_count::ONLY_NATIVE, only_native),
                    (rt_count::FAR_NATIVE_NEARER, far_nearer),
                    (rt_count::ONLY_NATIVE_TINY, only_native_tiny),
                    (rt_count::FAR_NATIVE_TINY, far_tiny),
                ] {
                    self.rt_count_at(rt_count::parity_word(slot, what), cond);
                }
                // One lane whose native hit is nearer and under TINY (or
                // where the console found none): its ray and both hits, once
                // until the host clears the flag ([`rt_count::SAMPLE_WORDS`]).
                if rt_count::enabled() {
                    let c = self.cur;
                    let near = self.s.m.bin(c, Bin::Or, far_tiny, only_native_tiny);
                    let lane = self.begin_guarded(Some(near));
                    let c = self.cur;
                    let storage = self.s.root_uav_handle(crate::emit::SLOT_FAULTS);
                    let i32t = self.s.t.i32;
                    let iu = self.s.m.undef(i32t);
                    let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
                    let flag = self.s.m.i32(4 * rt_count::sample_base());
                    let was = self.s.op(
                        c,
                        "atomicCompareExchange.i32",
                        Attr::NoUnwind,
                        i32t,
                        79,
                        &[storage, flag, iu, iu, zero, one],
                    );
                    let won = self.s.m.cmp(c, pred::EQ, was, zero);
                    let write = self.begin_guarded(Some(won));
                    let c = self.cur;
                    let bits = |l: &mut Self, x: V| l.query_bits(x);
                    let mut words: Vec<V> = vec![self.s.m.i32(u32::from(slot))];
                    for k in 0..3 {
                        let x = self.s.rq_get(c, q, RqValue::WorldRayOrigin(k));
                        words.push(bits(self, x));
                    }
                    for k in 0..3 {
                        let x = self.s.rq_get(c, q, RqValue::WorldRayDirection(k));
                        words.push(bits(self, x));
                    }
                    words.push(bits(self, dist));
                    words.push(bits(self, t));
                    for what in [
                        RqValue::CommittedInstanceIndex,
                        RqValue::CommittedInstanceId,
                        RqValue::CommittedGeometryIndex,
                        RqValue::CommittedPrimitiveIndex,
                    ] {
                        let x = self.s.rq_get(c, q, what);
                        words.push(bits(self, x));
                    }
                    for k in 0..3 {
                        let x = self.s.rq_get(c, q, RqValue::CommittedObjectRayOrigin(k));
                        words.push(bits(self, x));
                    }
                    for k in 0..3 {
                        let x = self.s.rq_get(c, q, RqValue::CommittedObjectRayDirection(k));
                        words.push(bits(self, x));
                    }
                    for k in 0..2 {
                        let x = self.s.rq_get(c, q, RqValue::CommittedTriangleBarycentrics(k));
                        words.push(bits(self, x));
                    }
                    let x = self.s.rq_get(c, q, RqValue::CommittedTriangleFrontFace);
                    words.push(bits(self, x));
                    words.push(hit);
                    let mask1 = self.s.m.i8(1);
                    let align = self.s.m.i32(4);
                    for (k, w) in words.into_iter().enumerate() {
                        let byte = self.s.m.i32(4 * (rt_count::sample_base() + 1 + k as u32));
                        self.s.op(
                            self.cur,
                            "rawBufferStore.i32",
                            Attr::NoUnwind,
                            self.s.t.void,
                            140,
                            &[storage, byte, iu, w, iu, iu, iu, mask1, align],
                        );
                    }
                    let _ = one;
                    self.end_guarded(write, &[]);
                    self.end_guarded(lane, &[]);
                }
                // The extra native hit's instance, lane by lane.
                if rt_count::enabled() {
                    let c = self.cur;
                    let extra = self.s.m.bin(c, Bin::Or, only_native, far_nearer);
                    let index = self.s.rq_get(c, q, RqValue::CommittedInstanceIndex);
                    let low = self.s.m.i32(rt_count::HIST_WORDS - 1);
                    let index = self.s.m.bin(c, Bin::And, index, low);
                    let lane = self.begin_guarded(Some(extra));
                    let c = self.cur;
                    let four = self.s.m.i32(4);
                    let first = self.s.m.i32(4 * rt_count::hist_base());
                    let byte = self.s.m.bin(c, Bin::Mul, index, four);
                    let byte = self.s.m.bin(c, Bin::Add, byte, first);
                    let storage = self.s.root_uav_handle(crate::emit::SLOT_FAULTS);
                    let i32t = self.s.t.i32;
                    let undef = self.s.m.undef(i32t);
                    let (add, one) = (self.s.m.i32(0), self.s.m.i32(1));
                    self.s.op(
                        c,
                        "atomicBinOp.i32",
                        Attr::NoUnwind,
                        i32t,
                        78,
                        &[storage, add, byte, undef, undef, one],
                    );
                    self.end_guarded(lane, &[]);
                }
                self.end_guarded(at, &[]);
                Ok(())
            }
            "v_rq_abort" => {
                let at = self.begin_guarded(guard);
                self.s.rq_abort(self.cur, q);
                self.end_guarded(at, &[]);
                Ok(())
            }
            "v_rq_commit" => {
                let src = *v.src.first().ok_or("a commit without its flag")?;
                let flag = self.operand(inst, &src)?;
                let zero = self.s.m.i32(0);
                let c = self.cur;
                let nonzero = self.s.m.cmp(c, pred::NE, flag, zero);
                let cond = match guard {
                    Some(g) => self.s.m.bin(c, Bin::And, nonzero, g),
                    None => nonzero,
                };
                let at = self.begin_guarded(Some(cond));
                self.s.rq_commit_triangle(self.cur, q);
                self.end_guarded(at, &[]);
                Ok(())
            }
            "v_rq_proceed" => {
                let at = self.begin_guarded(guard);
                let more = self.s.rq_proceed(self.cur, q);
                self.rt_count(rt_count::CANDIDATES, None, more);
                let i32t = self.s.t.i32;
                let more = self.s.m.cast(self.cur, Cast::ZExt, more, i32t);
                let zero = self.s.m.i32(0);
                let x = self.end_guarded(at, &[(more, zero)])[0];
                self.write_query_result(inst, x, guard)
            }
            "v_rq_get" => {
                use crate::gfx10::pseudo::{GET_FACING, GET_HIT_POINTER, GET_IF_HIT, GET_SIGN};
                let what = RqValue::from_code(what).ok_or("an unknown ray query value")?;
                let fallback = match v.src.first() {
                    Some(op) => Some(self.operand(inst, op)?),
                    None => None,
                };
                let at = self.begin_guarded(guard);
                let c = self.cur;
                let mut x = self.s.rq_get(c, q, what);
                if mode & GET_SIGN != 0 {
                    let one = self.s.m.f32(1.0f32.to_bits());
                    let minus = self.s.m.f32((-1.0f32).to_bits());
                    x = self.s.m.select(c, x, one, minus);
                }
                if mode & GET_FACING != 0 {
                    let (front, back) = (self.s.m.i32(0xfe), self.s.m.i32(0xff));
                    x = self.s.m.select(c, x, front, back);
                }
                let mut x = self.query_bits(x);
                if mode & (GET_IF_HIT | GET_HIT_POINTER) != 0 {
                    let status = self.s.rq_get(c, q, RqValue::CommittedStatus);
                    let one = self.s.m.i32(1);
                    let hit = self.s.m.cmp(c, pred::EQ, status, one);
                    if what == RqValue::CommittedRayT {
                        self.rt_count(rt_count::HITS, None, hit);
                    }
                    if mode & GET_HIT_POINTER != 0 {
                        let (eight, zero) = (self.s.m.i32(8), self.s.m.i32(0));
                        x = self.s.m.select(c, hit, eight, zero);
                    } else {
                        let keep = fallback.ok_or("a value kept without its fallback")?;
                        x = self.s.m.select(c, hit, x, keep);
                    }
                }
                let zero = self.s.m.i32(0);
                let x = self.end_guarded(at, &[(x, zero)])[0];
                self.write_query_result(inst, x, guard)
            }
            "v_rq_vertex" => self.rq_vertex_inst(inst, q, guard),
            _ => Err("an unknown ray query instruction"),
        }
    }

    /// With [`rt_count::enabled`]: adds the lanes where `cond` holds to
    /// counter `word`, or to `alt.1` where `alt.0` (wave-uniform) holds.
    /// [`Self::rt_count`] at absolute dword `word` of the faults buffer.
    fn rt_count_at(&mut self, word: u32, cond: V) {
        self.rt_count(word - rt_count::base(), None, cond);
    }

    fn rt_count(&mut self, word: u32, alt: Option<(V, u32)>, cond: V) {
        if !rt_count::enabled() {
            return;
        }
        let i32t = self.s.t.i32;
        let count = self
            .s
            .op(self.cur, "waveAllOp", Attr::NoUnwind, i32t, 135, &[cond]);
        let first = self.s.op(
            self.cur,
            "waveIsFirstLane",
            Attr::NoUnwind,
            self.s.t.i1,
            110,
            &[],
        );
        self.s.flags |= flags::WAVE_OPS;
        let lane = self.begin_guarded(Some(first));
        let storage = self.s.root_uav_handle(crate::emit::SLOT_FAULTS);
        let at = |l: &mut Self, w: u32| l.s.m.i32(4 * (rt_count::base() + w));
        let mut byte = at(self, word);
        if let Some((when, other)) = alt {
            let other = at(self, other);
            byte = self.s.m.select(self.cur, when, other, byte);
        }
        let add = self.s.m.i32(0);
        let undef = self.s.m.undef(i32t);
        self.s.op(
            self.cur,
            "atomicBinOp.i32",
            Attr::NoUnwind,
            i32t,
            78,
            &[storage, add, byte, undef, undef, count],
        );
        self.end_guarded(lane, &[]);
    }

    /// With [`rt_count::enabled`], where `found` is false: the view's
    /// first two words and the directory's first row's address low and
    /// valid word, into
    /// [`rt_count::SAMPLE`] (any lane's).
    fn rt_sample(&mut self, found: V, address: [V; 4]) {
        if !rt_count::enabled() {
            return;
        }
        let yes = self.s.m.bool(true);
        let missing = self.s.m.bin(self.cur, Bin::Xor, found, yes);
        let lane = self.begin_guarded(Some(missing));
        let storage = self.s.root_uav_handle(crate::emit::SLOT_FAULTS);
        let undef = self.s.m.undef(self.s.t.i32);
        let mask = self.s.m.i8(1);
        let align = self.s.m.i32(4);
        for (k, word) in address.into_iter().enumerate() {
            let byte = self
                .s
                .m
                .i32(4 * (rt_count::base() + rt_count::SAMPLE + k as u32));
            self.s.op(
                self.cur,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                self.s.t.void,
                140,
                &[storage, byte, undef, word, undef, undef, undef, mask, align],
            );
        }
        self.end_guarded(lane, &[]);
    }

    /// The DXIL query object of a query index, made in the entry block on
    /// first use.
    fn query(&mut self, index: u8) -> V {
        if let Some(&q) = self.queries.get(&index) {
            return q;
        }
        let q = self.s.rq_allocate(0);
        self.queries.insert(index, q);
        q
    }

    /// A query's value as the 32 bits a VGPR holds: floats bit-cast, a
    /// boolean 0 or 1.
    fn query_bits(&mut self, x: V) -> V {
        let i32t = self.s.t.i32;
        let ty = self.s.m.type_of(x);
        if ty == self.s.t.f32 {
            self.s.m.cast(self.cur, Cast::Bitcast, x, i32t)
        } else if ty == self.s.t.i1 {
            self.s.m.cast(self.cur, Cast::ZExt, x, i32t)
        } else {
            x
        }
    }

    fn write_query_result(&mut self, inst: &Inst, x: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        match v.dst {
            Some(Operand::Vector { reg, .. }) => self.write(inst, Reg::V(reg), x, guard),
            _ => return Err("a ray query result outside a VGPR"),
        }
        Ok(())
    }

    /// `v_rq_vertex`: three dwords of the committed hit's stand-in node at
    /// the byte VGPR `addr` names, from the positions' pool: the structure
    /// found again in the directory, its instance table gives the bottom
    /// level structure's range, whose header gives the geometry's first
    /// triangle. Zero where nothing is hit, nothing is found, or the bytes
    /// are past the triangle's vertices.
    fn rq_vertex_inst(&mut self, inst: &Inst, q: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Vector { reg: dst, .. }) = v.dst else {
            return Err("a vertex read without its destination");
        };
        let Some(Operand::Scalar { code: view, .. }) = v.src.get(1).copied() else {
            return Err("a vertex read without a structure view");
        };
        let directory = native_tlas_directory();
        let zero = self.s.m.i32(0);
        if directory == 0 {
            for k in 0..3 {
                self.write(inst, Reg::V(dst + k), zero, guard);
            }
            return Ok(());
        }
        let addr = self.src(inst, 0)?;
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(view + k)).ok_or("an unread structure view")?;
            l.i32_of(v)
        };
        let (low, high) = (word(self, 0)?, word(self, 1)?);
        let (found, entry, _) = self.find_structure(low, high, directory);
        let at = self.begin_guarded(guard);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let res = self.s.t.res_ret;
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let mask1 = self.s.m.i8(1);
        let load = |l: &mut Self, handle: V, byte: V| {
            let r = l.s.op(
                l.cur,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[handle, byte, iu, mask1, align],
            );
            let x = l.s.m.extract(l.cur, r, 0);
            l.s.m.cast(l.cur, Cast::Bitcast, x, i32t)
        };
        let tables = self.s.m.i32(NATIVE_TLAS_TABLES);
        let table_slot = self.s.m.bin(c, Bin::Add, entry[2], tables);
        let pool_slot = self.s.m.i32(directory + NATIVE_POOL_SLOT);
        let table = self.s.heap_handle_at(c, table_slot, false, false, (11, 0), true);
        let pool = self.s.heap_handle_at(c, pool_slot, false, false, (11, 0), true);
        let instance = self.s.rq_get(c, q, RqValue::CommittedInstanceIndex);
        let geometry = self.s.rq_get(c, q, RqValue::CommittedGeometryIndex);
        let primitive = self.s.rq_get(c, q, RqValue::CommittedPrimitiveIndex);
        let status = self.s.rq_get(c, q, RqValue::CommittedStatus);
        let four = self.s.m.i32(4);
        let byte = self.s.m.bin(c, Bin::Mul, instance, four);
        let range = load(self, table, byte);
        let gbyte = self.s.m.bin(c, Bin::Mul, geometry, four);
        let gat = self.s.m.bin(c, Bin::Add, range, gbyte);
        let first = load(self, pool, gat);
        let k36 = self.s.m.i32(36);
        let indexed = crate::raytrace::indexed();
        // With indexed places: the kind in bits 31:30, the offset below.
        let (first, kind) = if indexed {
            let mask = self.s.m.i32(0x3FFF_FFFF);
            let thirty = self.s.m.i32(30);
            (
                self.s.m.bin(c, Bin::And, first, mask),
                Some(self.s.m.bin(c, Bin::LShr, first, thirty)),
            )
        } else {
            (first, None)
        };
        let pbyte = self.s.m.bin(c, Bin::Mul, primitive, k36);
        let tri = self.s.m.bin(c, Bin::Add, range, first);
        let tri = self.s.m.bin(c, Bin::Add, tri, pbyte);
        // The indices' start and the vertices' (the dword before them).
        let places = kind.map(|kind| {
            let at = self.s.m.bin(c, Bin::Add, range, first);
            let before = self.s.m.bin(c, Bin::Sub, at, four);
            let verts = load(self, pool, before);
            let verts = self.s.m.bin(c, Bin::Add, range, verts);
            (kind, at, verts)
        });
        let one = self.s.m.i32(1);
        let none = self.s.m.i32(u32::MAX);
        let hit = self.s.m.cmp(c, pred::EQ, status, one);
        let ranged = self.s.m.cmp(c, pred::NE, range, none);
        let ok = self.s.m.bin(c, Bin::And, hit, ranged);
        let ok = self.s.m.bin(c, Bin::And, ok, found);
        let node = self.s.m.i32(crate::raytrace::NODE_AT);
        let off = self.s.m.bin(c, Bin::Sub, addr, node);
        let mut out = Vec::new();
        for k in 0..3u32 {
            let kb = self.s.m.i32(4 * k);
            let w = self.s.m.bin(c, Bin::Add, off, kb);
            let inside = self.s.m.cmp(c, pred::IULT, w, k36);
            let at = self.s.m.bin(c, Bin::Add, tri, w);
            // With indexed places one index load and one position load: the
            // corner's index (32-bit at 12 a triangle, or 16-bit at 6), then
            // the vertex's dword; a plain geometry's dword at `at`.
            let x = match places {
                None => load(self, pool, at),
                Some((kind, indices, verts)) => {
                    let twelve = self.s.m.i32(12);
                    let (zero_k, two, three, eight) =
                        (self.s.m.i32(0), self.s.m.i32(2), self.s.m.i32(3), self.s.m.i32(8));
                    let corner = self.s.m.bin(c, Bin::UDiv, w, twelve);
                    let comp = self.s.m.bin(c, Bin::URem, w, twelve);
                    let tri3 = self.s.m.bin(c, Bin::Mul, primitive, three);
                    let n = self.s.m.bin(c, Bin::Add, tri3, corner);
                    let is_half = self.s.m.cmp(c, pred::EQ, kind, two);
                    let wide = self.s.m.bin(c, Bin::Mul, n, four);
                    let narrow_byte = self.s.m.bin(c, Bin::Mul, n, two);
                    let low = self.s.m.bin(c, Bin::And, narrow_byte, two);
                    let aligned = self.s.m.bin(c, Bin::Sub, narrow_byte, low);
                    let ibyte = self.s.m.select(c, is_half, aligned, wide);
                    let iat = self.s.m.bin(c, Bin::Add, indices, ibyte);
                    let word = load(self, pool, iat);
                    let shift = self.s.m.bin(c, Bin::Mul, low, eight);
                    let narrow = self.s.m.bin(c, Bin::LShr, word, shift);
                    let ffff = self.s.m.i32(0xFFFF);
                    let narrow = self.s.m.bin(c, Bin::And, narrow, ffff);
                    let index = self.s.m.select(c, is_half, narrow, word);
                    let vbyte = self.s.m.bin(c, Bin::Mul, index, twelve);
                    let vat = self.s.m.bin(c, Bin::Add, verts, vbyte);
                    let vat = self.s.m.bin(c, Bin::Add, vat, comp);
                    let plain = self.s.m.cmp(c, pred::EQ, kind, zero_k);
                    let from = self.s.m.select(c, plain, at, vat);
                    load(self, pool, from)
                }
            };
            let good = self.s.m.bin(c, Bin::And, ok, inside);
            out.push(self.s.m.select(c, good, x, zero));
        }
        let merged = self.end_guarded(at, &[(out[0], zero), (out[1], zero), (out[2], zero)]);
        for (k, x) in merged.into_iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u8), x, guard);
        }
        Ok(())
    }

    /// `v_rq_trace`: the search of the directory, then the trace in the
    /// lanes that run when a structure is found; SGPR `found` is 1 or 0.
    fn rq_trace_inst(&mut self, inst: &Inst, q: V, guard: Option<V>) -> Result<(), Why> {
        let Fields::Valu(v) = &inst.fields else {
            unreachable!()
        };
        let Some(Operand::Scalar { code: found, .. }) = v.dst else {
            return Err("a trace without a found register");
        };
        let Some(Operand::Scalar { code: view, .. }) = v.src.first().copied() else {
            return Err("a trace without a structure view");
        };
        let directory = native_tlas_directory();
        let zero = self.s.m.i32(0);
        if directory == 0 {
            self.write(inst, Reg::S(found), zero, None);
            return Ok(());
        }
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst
                .read(Reg::S(view + k))
                .ok_or("an unread structure view")?;
            l.i32_of(v)
        };
        let (low, high) = (word(self, 0)?, word(self, 1)?);
        let raw = [low, high];
        let float = |l: &mut Self, k: usize| l.fsrc_unmodified(inst, k);
        let origin = [float(self, 1)?, float(self, 2)?, float(self, 3)?];
        let dir = [float(self, 4)?, float(self, 5)?, float(self, 6)?];
        let (tmin, tmax) = (float(self, 7)?, float(self, 8)?);
        let flags = self.src(inst, 9)?;
        let mask = self.src(inst, 10)?;
        let (hit, entry, entries) = self.find_structure(low, high, directory);
        let i32t = self.s.t.i32;
        let res = self.s.t.res_ret;
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);

        let c = self.cur;
        let sure = self.s.m.cast(c, Cast::ZExt, hit, i32t);
        self.write(inst, Reg::S(found), sure, None);

        let cond = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, hit, g),
            None => hit,
        };
        let all = self.begin_guarded(guard);
        let yes = self.s.m.bool(true);
        self.rt_count(rt_count::MISSING, Some((hit, rt_count::FOUND)), yes);
        if rt_count::enabled() {
            let zero = self.s.m.i32(0);
            let mask4 = self.s.m.i8(0xF);
            let r0 = self.s.op(
                self.cur,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                res,
                139,
                &[entries, zero, iu, mask4, align],
            );
            let w = |l: &mut Self, k: u32| {
                let x = l.s.m.extract(l.cur, r0, k);
                l.s.m.cast(l.cur, Cast::Bitcast, x, i32t)
            };
            let (w0, w3) = (w(self, 0), w(self, 3));
            self.rt_sample(hit, [raw[0], raw[1], w0, w3]);
            let (_, noted) = inst
                .machine
                .pseudo_immediates()
                .expect("a pseudo-instruction");
            if noted != 0 {
                let lane = self.begin_guarded(Some(hit));
                let storage = self.s.root_uav_handle(crate::emit::SLOT_FAULTS);
                let undef = self.s.m.undef(i32t);
                let mask1 = self.s.m.i8(1);
                for (k, word) in [low, high].into_iter().enumerate() {
                    let at = rt_count::parity_word(noted - 1, rt_count::FOUND_AT + k as u32);
                    let byte = self.s.m.i32(4 * at);
                    self.s.op(
                        self.cur,
                        "rawBufferStore.i32",
                        Attr::NoUnwind,
                        self.s.t.void,
                        140,
                        &[
                            storage, byte, undef, word, undef, undef, undef, mask1, align,
                        ],
                    );
                }
                self.end_guarded(lane, &[]);
            }
        }
        self.end_guarded(all, &[]);
        let at = self.begin_guarded(Some(cond));
        let (origin, dir, tmin, tmax, mask) = if crate::raytrace::valid_rays() {
            self.valid_ray(origin, dir, tmin, tmax, mask)
        } else {
            (origin, dir, tmin, tmax, mask)
        };
        let tlas = self.s.rtas_from_heap(self.cur, entry[2], false);
        self.s
            .rq_trace(self.cur, q, tlas, flags, mask, origin, tmin, dir, tmax);
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// A ray the console's loop finds something on (after larp's
    /// `emit_ray_valid`, larpcity/larp, GPL-3.0-or-later): every component a
    /// number and `max(tmin, 0) < tmax` (the loop takes `0 <= t < extent`).
    /// Any other is traced as a ray no instance takes (mask 0) with plain
    /// numbers; a negative or NaN tmin becomes +0.0.
    #[allow(clippy::type_complexity)]
    fn valid_ray(
        &mut self,
        origin: [V; 3],
        dir: [V; 3],
        tmin: V,
        tmax: V,
        mask: V,
    ) -> ([V; 3], [V; 3], V, V, V) {
        let c = self.cur;
        let zero = self.s.m.f32(0);
        let one = self.s.m.f32(1.0f32.to_bits());
        let positive = self.s.m.cmp(c, pred::OGT, tmin, zero);
        let tmin = self.s.m.select(c, positive, tmin, zero);
        let mut valid = self.s.m.cmp(c, pred::OLT, tmin, tmax);
        for &x in origin.iter().chain(&dir) {
            let ordered = self.s.m.cmp(c, pred::ORD, x, x);
            valid = self.s.m.bin(c, Bin::And, valid, ordered);
        }
        let origin = origin.map(|x| self.s.m.select(c, valid, x, zero));
        let dir = [
            self.s.m.select(c, valid, dir[0], zero),
            self.s.m.select(c, valid, dir[1], zero),
            self.s.m.select(c, valid, dir[2], one),
        ];
        let tmin = self.s.m.select(c, valid, tmin, zero);
        let tmax = self.s.m.select(c, valid, tmax, one);
        let none = self.s.m.i32(0);
        let mask = self.s.m.select(c, valid, mask, none);
        (origin, dir, tmin, tmax, mask)
    }

    /// The directory's search for the structure at the view address `low`,
    /// `high` (its low byte and high 16 bits are not address): whether it is
    /// there, its row, and the directory's handle; the code goes on in a new
    /// block.
    fn find_structure(&mut self, low: V, high: V, directory: u32) -> (V, [V; 4], V) {
        let zero = self.s.m.i32(0);
        let c = self.cur;
        // The view's low byte is not address: a structure is 256-aligned.
        let k16 = self.s.m.i32(0xFFFF);
        let high = self.s.m.bin(c, Bin::And, high, k16);
        let aligned = self.s.m.i32(0xFFFF_FF00);
        let low = self.s.m.bin(c, Bin::And, low, aligned);
        let slot = self.s.m.i32(directory);
        let entries = self.s.heap_handle_at(c, slot, false, false, (11, 0), true);
        let i32t = self.s.t.i32;
        let res = self.s.t.res_ret;
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let (head, done) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::Br(head));
        let n = self.s.m.phi(head, i32t);
        let four = self.s.m.i32(4);
        let byte = self.s.m.bin(head, Bin::Shl, n, four);
        let mask4 = self.s.m.i8(0xF);
        let r = self.s.op(
            head,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res,
            139,
            &[entries, byte, iu, mask4, align],
        );
        let mut entry = [zero; 4];
        for (k, e) in entry.iter_mut().enumerate() {
            let x = self.s.m.extract(head, r, k as u32);
            *e = self.s.m.cast(head, Cast::Bitcast, x, i32t);
        }
        let same_low = self.s.m.cmp(head, pred::EQ, entry[0], low);
        let same_high = self.s.m.cmp(head, pred::EQ, entry[1], high);
        let valid = self.s.m.cmp(head, pred::NE, entry[3], zero);
        let same = self.s.m.bin(head, Bin::And, same_low, same_high);
        let hit = self.s.m.bin(head, Bin::And, same, valid);
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(head, Bin::Add, n, one);
        let count = self.s.m.i32(NATIVE_TLAS_ENTRIES);
        let more = self.s.m.cmp(head, pred::IULT, next, count);
        let yes = self.s.m.bool(true);
        let miss = self.s.m.bin(head, Bin::Xor, hit, yes);
        let again = self.s.m.bin(head, Bin::And, more, miss);
        self.s.m.terminate(head, Term::CondBr(again, head, done));
        self.s.m.set_phi(n, vec![(zero, c), (next, head)]);
        self.cur = done;
        (hit, entry, entries)
    }
}
