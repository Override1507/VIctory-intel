//! A DXIL module and its LLVM 3.7 bitcode, written with unabbreviated
//! records only (the format DXIL fixes; codes from LLVM's `LLVMBitCodes.h`).
//!
//! Values are symbolic while the module is built ([`V`]) and numbered when
//! it is written: functions, then constants (all at module level), then the
//! instructions of `main` in block order.

use std::collections::HashMap;

pub mod census;
pub(crate) mod opt;
mod pairs;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) struct Ty(u32);

/// What the lowering made an instruction for, where it says so (counted by
/// [`census`], nothing else reads it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tag {
    /// The select that keeps a register's old value in lanes a guard masks.
    Guard,
    /// An index clamp the translation adds (the console has none).
    Clamp,
    /// The iteration counter and limit test the translation adds to a loop.
    Counter,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TypeDef {
    Void,
    Int(u32),
    Float,
    Double,
    /// Pointee and address space.
    Ptr(Ty, u32),
    Struct(Option<String>, Vec<Ty>),
    Array(u32, Ty),
    Func(Ty, Vec<Ty>),
}

/// A value: a global variable, a function, a module constant, or an
/// instruction result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(crate) enum V {
    Global(u32),
    Func(u32),
    Const(u32),
    Inst(u32),
}

/// A global variable declaration (thread-group shared memory).
struct Global {
    name: String,
    ty: Ty,
    /// Its pointer type.
    ptr: Ty,
    space: u32,
    /// An internal constant with this initialiser (a constant table).
    init: Option<u32>,
    written: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Const {
    Int(i64),
    Float(u32),
    Undef,
    Aggregate(Vec<u32>),
}

/// LLVM binary opcodes (the same codes serve the float forms).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bin {
    Add = 0,
    Sub = 1,
    Mul = 2,
    UDiv = 3,
    SDiv = 4,
    URem = 5,
    Shl = 7,
    LShr = 8,
    AShr = 9,
    And = 10,
    Or = 11,
    Xor = 12,
}

/// `atomicrmw` operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Rmw {
    Xchg = 0,
    Add = 1,
    Sub = 2,
    And = 3,
    Or = 5,
    Xor = 6,
    Max = 7,
    Min = 8,
    UMax = 9,
    UMin = 10,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Cast {
    Trunc = 0,
    ZExt = 1,
    SExt = 2,
    FpToUi = 3,
    FpToSi = 4,
    UiToFp = 5,
    SiToFp = 6,
    Bitcast = 11,
}

/// Compare predicates: floats 0-15, integers 32-41.
pub(crate) mod pred {
    pub(crate) const FALSE: u8 = 0;
    pub(crate) const OEQ: u8 = 1;
    pub(crate) const OGT: u8 = 2;
    pub(crate) const OGE: u8 = 3;
    pub(crate) const OLT: u8 = 4;
    pub(crate) const OLE: u8 = 5;
    // Not emitted: the AMD D3D12 driver treats it as UNE, so `v_cmp_lg`
    // lowers as OLT | OGT instead.
    #[allow(dead_code)]
    pub(crate) const ONE: u8 = 6;
    pub(crate) const ORD: u8 = 7;
    pub(crate) const UNO: u8 = 8;
    pub(crate) const UEQ: u8 = 9;
    pub(crate) const UGT: u8 = 10;
    pub(crate) const UGE: u8 = 11;
    pub(crate) const ULT: u8 = 12;
    pub(crate) const ULE: u8 = 13;
    pub(crate) const UNE: u8 = 14;
    pub(crate) const TRUE: u8 = 15;
    pub(crate) const EQ: u8 = 32;
    pub(crate) const NE: u8 = 33;
    pub(crate) const IUGT: u8 = 34;
    pub(crate) const IUGE: u8 = 35;
    pub(crate) const IULT: u8 = 36;
    pub(crate) const IULE: u8 = 37;
    pub(crate) const SGT: u8 = 38;
    pub(crate) const SGE: u8 = 39;
    pub(crate) const SLT: u8 = 40;
    pub(crate) const SLE: u8 = 41;
}

#[derive(Debug, Clone)]
enum Op {
    Bin(Bin, V, V),
    Cast(Cast, V),
    Cmp(u8, V, V),
    Select(V, V, V),
    Extract(V, u32),
    Call(u32, Vec<V>),
    /// Filled in later: (value, block).
    Phi(Vec<(V, usize)>),
    /// `getelementptr` over the pointee type, from a pointer.
    Gep(Ty, V, Vec<V>),
    Load(V),
    /// Pointer, value.
    Store(V, V),
    AtomicRmw(Rmw, V, V),
    /// Pointer, expected, new; returns `{i32, i1}`.
    CmpXchg(V, V, V),
}

#[derive(Debug, Clone)]
struct Inst {
    ty: Ty,
    op: Op,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Term {
    Br(usize),
    CondBr(V, usize, usize),
    Ret,
}

#[cfg(test)]
impl Module {
    /// The calls of the function `name` the blocks still hold.
    pub(crate) fn test_calls(&self, name: &str) -> usize {
        self.blocks
            .iter()
            .flat_map(|b| &b.body)
            .filter(|&&i| {
                matches!(&self.insts[i as usize].op,
                    Op::Call(f, _) if self.funcs[*f as usize].name == name)
            })
            .count()
    }
}

#[derive(Debug, Clone, Default)]
struct Block {
    phis: Vec<u32>,
    body: Vec<u32>,
    term: Option<Term>,
}

/// Function attributes of a `dx.op` declaration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Attr {
    ReadNone = 1,
    NoUnwind = 2,
    ReadOnly = 3,
    /// Barriers.
    NoDuplicate = 4,
}

struct Func {
    name: String,
    ty: Ty,
    attr: Option<Attr>,
    body: bool,
}

/// A metadata node operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Md(u32);

enum MdDef {
    Str(String),
    Value(Ty, V),
    Node(Vec<Option<Md>>),
}

#[derive(Default)]
pub(crate) struct Module {
    types: Vec<TypeDef>,
    type_ids: HashMap<TypeDef, u32>,
    consts: Vec<(Ty, Const)>,
    const_ids: HashMap<(Ty, Const), u32>,
    globals: Vec<Global>,
    funcs: Vec<Func>,
    func_ids: HashMap<String, u32>,
    insts: Vec<Inst>,
    blocks: Vec<Block>,
    shortcuts: Vec<(usize, usize, usize, V, usize)>,
    mds: Vec<MdDef>,
    named: Vec<(String, Vec<Md>)>,
    /// See [`Tag`]: by instruction.
    tags: HashMap<u32, Tag>,
    /// Loads from immutable runtime tables (e.g. `records` metadata) that are
    /// pure for the whole run of the shader.
    pure_loads: std::collections::HashSet<u32>,
}

impl Module {
    /// Reverse postorder from the entry, predecessors, immediate dominators
    /// (Cooper, Harvey and Kennedy; `usize::MAX` for unreachable blocks).
    fn analyze(&self) -> (Vec<usize>, Vec<Vec<usize>>, Vec<usize>) {
        let n = self.blocks.len();
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let rpo = post;
        let mut order = vec![usize::MAX; n];
        for (i, &b) in rpo.iter().enumerate() {
            order[b] = i;
        }
        let mut preds = vec![Vec::new(); n];
        for &b in &rpo {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for &b in rpo.iter().skip(1) {
                let mut new = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new = if new == usize::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while order[x] > order[y] {
                                x = idom[x];
                            }
                            while order[y] > order[x] {
                                y = idom[y];
                            }
                        }
                        x
                    };
                }
                if new != idom[b] {
                    idom[b] = new;
                    changed = true;
                }
            }
        }
        (rpo, preds, idom)
    }

    fn ty(&mut self, def: TypeDef) -> Ty {
        if let Some(&t) = self.type_ids.get(&def) {
            return Ty(t);
        }
        let t = self.types.len() as u32;
        self.types.push(def.clone());
        self.type_ids.insert(def, t);
        Ty(t)
    }

    pub fn void(&mut self) -> Ty {
        self.ty(TypeDef::Void)
    }
    pub(crate) fn int(&mut self, bits: u32) -> Ty {
        self.ty(TypeDef::Int(bits))
    }
    pub fn float(&mut self) -> Ty {
        self.ty(TypeDef::Float)
    }
    pub fn double(&mut self) -> Ty {
        self.ty(TypeDef::Double)
    }
    pub fn ptr(&mut self, to: Ty) -> Ty {
        self.ty(TypeDef::Ptr(to, 0))
    }
    pub(crate) fn ptr_in(&mut self, to: Ty, space: u32) -> Ty {
        self.ty(TypeDef::Ptr(to, space))
    }
    pub fn array(&mut self, n: u32, of: Ty) -> Ty {
        self.ty(TypeDef::Array(n, of))
    }
    pub(crate) fn named_struct(&mut self, name: &str, fields: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Struct(Some(name.into()), fields))
    }
    pub(crate) fn func_ty(&mut self, ret: Ty, params: Vec<Ty>) -> Ty {
        self.ty(TypeDef::Func(ret, params))
    }

    fn is_void(&self, t: Ty) -> bool {
        self.types[t.0 as usize] == TypeDef::Void
    }

    fn constant(&mut self, ty: Ty, c: Const) -> V {
        if let Some(&i) = self.const_ids.get(&(ty, c.clone())) {
            return V::Const(i);
        }
        let i = self.consts.len() as u32;
        self.consts.push((ty, c.clone()));
        self.const_ids.insert((ty, c), i);
        V::Const(i)
    }

    pub(crate) fn int_const(&mut self, ty: Ty, v: i64) -> V {
        self.constant(ty, Const::Int(v))
    }
    pub fn i32(&mut self, v: u32) -> V {
        let t = self.int(32);
        self.int_const(t, i64::from(v as i32))
    }
    pub fn i8(&mut self, v: u8) -> V {
        let t = self.int(8);
        self.int_const(t, i64::from(v as i8))
    }
    pub fn bool(&mut self, v: bool) -> V {
        let t = self.int(1);
        self.int_const(t, -i64::from(v))
    }
    pub fn f32(&mut self, bits: u32) -> V {
        let t = self.float();
        self.constant(t, Const::Float(bits))
    }
    pub(crate) fn undef(&mut self, ty: Ty) -> V {
        self.constant(ty, Const::Undef)
    }
    /// A constant struct or array of constants.
    pub(crate) fn aggregate(&mut self, ty: Ty, fields: &[V]) -> V {
        let ids = fields
            .iter()
            .map(|f| match f {
                V::Const(i) => *i,
                _ => panic!("aggregate of a non-constant"),
            })
            .collect();
        self.constant(ty, Const::Aggregate(ids))
    }

    /// The value of an integer constant; `None` for anything else.
    pub(crate) fn int_value(&self, v: V) -> Option<i64> {
        match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(x) => Some(x),
                _ => None,
            },
            _ => None,
        }
    }

    /// Gives constant `old` the content of `new` (both stay valid).
    pub(crate) fn replace_const(&mut self, old: V, new: V) {
        if let (V::Const(o), V::Const(n)) = (old, new) {
            self.consts[o as usize] = self.consts[n as usize].clone();
        }
    }

    /// A function declaration (or `main` with `body`), found by name.
    pub fn function(&mut self, name: &str, ty: Ty, attr: Option<Attr>, body: bool) -> V {
        if let Some(&i) = self.func_ids.get(name) {
            return V::Func(i);
        }
        let i = self.funcs.len() as u32;
        self.funcs.push(Func {
            name: name.into(),
            ty,
            attr,
            body,
        });
        self.func_ids.insert(name.into(), i);
        V::Func(i)
    }

    /// An external global of type `ty` in address space `space` (DXIL
    /// declares thread-group shared memory this way).
    pub fn global(&mut self, name: &str, ty: Ty, space: u32) -> V {
        let ptr = self.ptr_in(ty, space);
        self.globals.push(Global {
            name: name.into(),
            ty,
            ptr,
            space,
            init: None,
            written: false,
        });
        V::Global(self.globals.len() as u32 - 1)
    }

    pub(crate) fn variable(&mut self, name: &str, init: V) -> V {
        let g = self.constant_global(name, init);
        if let V::Global(n) = g {
            self.globals[n as usize].written = true;
        }
        g
    }

    /// An internal constant global initialised with the constant `init`.
    pub(crate) fn constant_global(&mut self, name: &str, init: V) -> V {
        let V::Const(i) = init else {
            panic!("a global initialised with a non-constant")
        };
        let ty = self.consts[i as usize].0;
        let g = self.global(name, ty, 0);
        if let V::Global(n) = g {
            self.globals[n as usize].init = Some(i);
        }
        g
    }

    /// Notes what instruction `v` is for (see [`Tag`]); only when modules
    /// are counted (or for [`Tag::Guard`] when dead-guard elimination is on).
    pub fn tag(&mut self, v: V, tag: Tag) {
        if let V::Inst(i) = v
            && (census::enabled() || (tag == Tag::Guard && super::elim_dead_guards()))
        {
            self.tags.insert(i, tag);
        }
    }

    pub fn mark_pure(&mut self, v: V) {
        if let V::Inst(i) = v {
            self.pure_loads.insert(i);
        }
    }

    pub fn new_block(&mut self) -> usize {
        self.blocks.push(Block::default());
        self.blocks.len() - 1
    }

    pub fn cursor(&self, block: usize) -> usize {
        self.blocks[block].body.len()
    }

    /// Guard instructions emitted into `block` from `start` to the current end
    /// with a branch taken when `cond` is false; when `cond` is true, those
    /// instructions are skipped and `yes` is selected instead of `no`.
    pub fn shortcut1(&mut self, block: usize, start: usize, cond: V, yes: V, no: V) -> V {
        let end = self.cursor(block);
        self.shortcuts.push((block, start, end, cond, 1));
        self.select(block, cond, yes, no)
    }

    pub fn shortcut4(
        &mut self,
        block: usize,
        start: usize,
        cond: V,
        yes: [V; 4],
        no: [V; 4],
    ) -> [V; 4] {
        let end = self.cursor(block);
        self.shortcuts.push((block, start, end, cond, 4));
        [0, 1, 2, 3].map(|n| self.select(block, cond, yes[n], no[n]))
    }

    /// Decompose `v` as `dyn_base + const_off` (mod 2^32) by peeling constant
    /// integer additions.
    pub(crate) fn decompose_add_const(&self, mut v: V) -> (Option<V>, u32) {
        let mut off = 0u32;
        for _ in 0..8 {
            match v {
                V::Const(i) => {
                    if let Const::Int(c) = self.consts[i as usize].1 {
                        return (None, off.wrapping_add(c as u32));
                    }
                    return (Some(v), off);
                }
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Bin(Bin::Add, a, V::Const(ci)) => {
                        if let Const::Int(c) = self.consts[ci as usize].1 {
                            off = off.wrapping_add(c as u32);
                            v = a;
                            continue;
                        }
                        return (Some(v), off);
                    }
                    Op::Bin(Bin::Add, V::Const(ci), b) => {
                        if let Const::Int(c) = self.consts[ci as usize].1 {
                            off = off.wrapping_add(c as u32);
                            v = b;
                            continue;
                        }
                        return (Some(v), off);
                    }
                    _ => return (Some(v), off),
                },
                _ => return (Some(v), off),
            }
        }
        (Some(v), off)
    }

    /// Decompose an element index `v` as `(base, delta, or_mask)` where `delta`
    /// is in `0..=3` and, whenever `(base & or_mask) == 0`, `v` equals
    /// `base.wrapping_add(delta)`. Recognizes both `Add(base, k)` and
    /// `Or(base, k)` for `k in 1..=3`.
    pub(crate) fn decompose_index_const(&self, v: V) -> (V, u32, u32) {
        let V::Inst(i) = v else {
            return (v, 0, 0);
        };
        let integer = |x: V| match x {
            V::Const(ci) => match self.consts[ci as usize].1 {
                Const::Int(val) => Some(val as u32),
                _ => None,
            },
            _ => None,
        };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                if let Some(k) = integer(b)
                    && (1..=3).contains(&k)
                {
                    return (a, k, 0);
                }
                if let Some(k) = integer(a)
                    && (1..=3).contains(&k)
                {
                    return (b, k, 0);
                }
            }
            Op::Bin(Bin::Or, a, b) => {
                if let Some(k) = integer(b)
                    && (1..=3).contains(&k)
                {
                    return (a, k, k);
                }
                if let Some(k) = integer(a)
                    && (1..=3).contains(&k)
                {
                    return (b, k, k);
                }
            }
            _ => {}
        }
        (v, 0, 0)
    }

    pub(crate) fn finish_shortcuts(&mut self) {
        for (head, start, end, cond, n_phis) in std::mem::take(&mut self.shortcuts).into_iter().rev()
        {
            let (slow, join) = (self.new_block(), self.new_block());
            let old = self.blocks[head].term;
            for &succ in successors(old).iter() {
                for &id in &self.blocks[succ].phis {
                    if let Op::Phi(incoming) = &mut self.insts[id as usize].op {
                        for (_, pred) in incoming.iter_mut() {
                            if *pred == head {
                                *pred = join;
                            }
                        }
                    }
                }
            }
            let mut rest = self.blocks[head].body.split_off(end);
            self.blocks[join].body = rest.split_off(n_phis);
            for &id in &rest {
                let Op::Select(_, fast, cold) = self.insts[id as usize].op else {
                    unreachable!()
                };
                self.insts[id as usize].op = Op::Phi(vec![(fast, head), (cold, slow)]);
            }
            self.blocks[join].phis = rest;
            self.blocks[join].term = old;
            self.blocks[slow].body = self.blocks[head].body.split_off(start);
            self.blocks[slow].term = Some(Term::Br(join));
            self.blocks[head].term = Some(Term::CondBr(cond, join, slow));
        }
    }

    /// Prove dispatch-uniformity without relying on the console or host
    /// wave size. Only literals and data from this shader's user buffer
    /// may enter the proof. A bounded walk rejects large expression trees.
    pub(crate) fn uniform_user_address(&self, v: V, user: Option<V>) -> bool {
        fn uniform(m: &Module, v: V, user: Option<V>, left: &mut usize) -> bool {
            if *left == 0 {
                return false;
            }
            *left -= 1;
            match v {
                V::Const(i) => matches!(m.consts[i as usize].1, Const::Int(_)),
                V::Inst(i) => match &m.insts[i as usize].op {
                    Op::Bin(
                        Bin::Add | Bin::Sub | Bin::Mul | Bin::And | Bin::Or | Bin::Xor,
                        a,
                        b,
                    )
                    | Op::Cmp(_, a, b) => uniform(m, *a, user, left) && uniform(m, *b, user, left),
                    Op::Cast(Cast::Trunc | Cast::ZExt | Cast::SExt | Cast::Bitcast, v) => {
                        uniform(m, *v, user, left)
                    }
                    Op::Select(c, a, b) => {
                        uniform(m, *c, user, left)
                            && uniform(m, *a, user, left)
                            && uniform(m, *b, user, left)
                    }
                    Op::Extract(V::Inst(source), _) => {
                        let Op::Call(func, args) = &m.insts[*source as usize].op else {
                            return false;
                        };
                        m.funcs[*func as usize].name == "dx.op.cbufferLoadLegacy.i32"
                            && matches!(args.as_slice(), [_, handle, V::Const(row)]
                                if user == Some(*handle) && matches!(m.consts[*row as usize].1, Const::Int(_)))
                    }
                    _ => false,
                },
                _ => false,
            }
        }
        uniform(self, v, user, &mut 32)
    }

    /// The count and residue of low bits fixed by this i32 expression.
    /// Unknown operations are left unconstrained.
    pub(crate) fn low_bits_of(&self, v: V, depth: u8) -> (u32, u32) {
        let integer = |v| match v {
            V::Const(i) => match self.consts[i as usize].1 {
                Const::Int(value) => Some(value as u32),
                _ => None,
            },
            _ => None,
        };
        if let Some(value) = integer(v) {
            return (32, value);
        }
        let V::Inst(i) = v else { return (0, 0) };
        if depth == 0 {
            return (0, 0);
        }
        let Op::Bin(op, a, b) = self.insts[i as usize].op else {
            return (0, 0);
        };
        let Some(k) = integer(b) else { return (0, 0) };
        let (bits, low) = self.low_bits_of(a, depth - 1);
        match op {
            Bin::And => (bits.max(k.trailing_zeros()), low & k),
            Bin::Or => (bits.max((!k).trailing_zeros()), low | k),
            Bin::Add => (bits, low.wrapping_add(k)),
            Bin::Sub => (bits, low.wrapping_sub(k)),
            Bin::Shl if k < 32 => ((bits + k).min(32), low << k),
            _ => (0, 0),
        }
    }

    pub(crate) fn type_of(&self, v: V) -> Ty {
        match v {
            V::Global(i) => self.globals[i as usize].ptr,
            V::Const(i) => self.consts[i as usize].0,
            V::Inst(i) => self.insts[i as usize].ty,
            V::Func(i) => {
                let t = self.funcs[i as usize].ty;
                *self
                    .type_ids
                    .get(&TypeDef::Ptr(t, 0))
                    .map(|t| Ty(*t))
                    .as_ref()
                    .expect("function pointer type")
            }
        }
    }

    fn push(&mut self, block: usize, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        // Terminators are kept apart, so a block can still grow at its end.
        self.blocks[block].body.push(i);
        V::Inst(i)
    }

    pub fn bin(&mut self, block: usize, op: Bin, a: V, b: V) -> V {
        let ty = self.type_of(a);
        self.push(block, ty, Op::Bin(op, a, b))
    }
    pub fn cast(&mut self, block: usize, op: Cast, v: V, to: Ty) -> V {
        self.push(block, to, Op::Cast(op, v))
    }
    pub fn cmp(&mut self, block: usize, pred: u8, a: V, b: V) -> V {
        let t = self.int(1);
        self.push(block, t, Op::Cmp(pred, a, b))
    }
    pub fn select(&mut self, block: usize, c: V, t: V, f: V) -> V {
        let ty = self.type_of(t);
        self.push(block, ty, Op::Select(c, t, f))
    }
    pub(crate) fn extract(&mut self, block: usize, agg: V, index: u32) -> V {
        let ty = match &self.types[self.type_of(agg).0 as usize] {
            TypeDef::Struct(_, f) => f[index as usize],
            TypeDef::Array(_, t) => *t,
            t => panic!("extractvalue from {t:?}"),
        };
        self.push(block, ty, Op::Extract(agg, index))
    }
    pub fn call(&mut self, block: usize, f: V, args: Vec<V>) -> V {
        let V::Func(i) = f else {
            panic!("call of a non-function")
        };
        let TypeDef::Func(ret, _) = self.types[self.funcs[i as usize].ty.0 as usize] else {
            unreachable!()
        };
        self.push(block, ret, Op::Call(i, args))
    }
    /// A phi at the top of `block`; incoming values come with [`Module::set_phi`].
    pub(crate) fn phi(&mut self, block: usize, ty: Ty) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst {
            ty,
            op: Op::Phi(Vec::new()),
        });
        self.blocks[block].phis.push(i);
        V::Inst(i)
    }
    /// The address of element `index` of the array `ptr` points to.
    pub fn element(&mut self, block: usize, ptr: V, index: V) -> V {
        let TypeDef::Ptr(arr, space) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("element of a non-pointer")
        };
        let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
            panic!("element of a non-array")
        };
        let ty = self.ptr_in(elem, space);
        let zero = self.i32(0);
        self.push(block, ty, Op::Gep(arr, ptr, vec![zero, index]))
    }
    pub fn load(&mut self, block: usize, ptr: V) -> V {
        let TypeDef::Ptr(ty, _) = self.types[self.type_of(ptr).0 as usize] else {
            panic!("load from a non-pointer")
        };
        self.push(block, ty, Op::Load(ptr))
    }
    pub fn store(&mut self, block: usize, ptr: V, value: V) {
        let void = self.void();
        self.push(block, void, Op::Store(ptr, value));
    }
    pub fn atomic(&mut self, block: usize, op: Rmw, ptr: V, value: V) -> V {
        let ty = self.type_of(value);
        self.push(block, ty, Op::AtomicRmw(op, ptr, value))
    }
    /// The old value of a compare-exchange.
    pub(crate) fn cmpxchg(&mut self, block: usize, ptr: V, expected: V, new: V) -> V {
        let (i32t, i1) = (self.type_of(new), self.int(1));
        let pair = self.ty(TypeDef::Struct(None, vec![i32t, i1]));
        let r = self.push(block, pair, Op::CmpXchg(ptr, expected, new));
        self.extract(block, r, 0)
    }

    pub(crate) fn set_phi(&mut self, phi: V, incoming: Vec<(V, usize)>) {
        let V::Inst(i) = phi else { panic!() };
        self.insts[i as usize].op = Op::Phi(incoming);
    }
    /// The one block `block` branches to, if it branches to one only.
    pub fn only_successor(&self, block: usize) -> Option<usize> {
        match self.blocks.get(block)?.term {
            Some(Term::Br(t)) => Some(t),
            _ => None,
        }
    }

    pub fn terminate(&mut self, block: usize, t: Term) {
        self.blocks[block].term = Some(t);
    }

    /// Remove instruction IDs in `ids` from `block`'s body, adjusting any
    /// recorded shortcuts on `block`.
    pub(crate) fn remove_insts(&mut self, block: usize, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
        let body = &mut self.blocks[block].body;
        let mut removed = Vec::with_capacity(ids.len());
        for &id in ids {
            if let Some(pos) = body.iter().position(|&x| x == id) {
                removed.push(pos);
            }
        }
        removed.sort_unstable_by(|a, b| b.cmp(a));
        removed.dedup();
        for at in removed {
            body.remove(at);
            for (b, start, end, _, _) in &mut self.shortcuts {
                if *b == block {
                    if at < *start {
                        *start -= 1;
                    }
                    if at < *end {
                        *end -= 1;
                    }
                }
            }
        }
    }

    /// Position of instruction `id` in `block`'s body.
    pub(crate) fn inst_pos(&self, block: usize, id: u32) -> Option<usize> {
        self.blocks[block].body.iter().position(|&x| x == id)
    }

    /// Split `block`'s body at `pos`, returning the removed tail instruction
    /// IDs and retargeting any recorded shortcuts at or after `pos` to `dest`
    /// (whose body starts empty, so shifted indices align when the tail is
    /// appended to `dest`).
    pub(crate) fn split_body_to(&mut self, block: usize, pos: usize, dest: usize) -> Vec<u32> {
        let tail = self.blocks[block].body.split_off(pos);
        for (b, start, end, _, _) in &mut self.shortcuts {
            if *b == block && *start >= pos {
                *b = dest;
                *start -= pos;
                *end -= pos;
            }
        }
        tail
    }

    /// Split `block`'s body at `pos` without modifying shortcuts; pair with
    /// [`Self::shift_shortcuts`] and [`Self::append_body`] when inserting in place.
    pub(crate) fn split_body_off(&mut self, block: usize, pos: usize) -> Vec<u32> {
        self.blocks[block].body.split_off(pos)
    }

    /// Shift shortcuts on `block` starting at or after `from` forward by `delta`.
    pub(crate) fn shift_shortcuts(&mut self, block: usize, from: usize, delta: usize) {
        for (b, start, end, _, _) in &mut self.shortcuts {
            if *b == block && *start >= from {
                *start += delta;
                *end += delta;
            }
        }
    }

    /// Append existing instruction IDs to `block`'s body.
    pub(crate) fn append_body(&mut self, block: usize, ids: Vec<u32>) {
        self.blocks[block].body.extend(ids);
    }

    /// Slice of instruction IDs currently in `block`'s body from `from` onward.
    pub(crate) fn body_slice(&self, block: usize, from: usize) -> Vec<u32> {
        self.blocks[block].body[from..].to_vec()
    }

    /// Replace every operand occurrence of a key in `map` with its mapped value.
    pub(crate) fn replace_uses(&mut self, map: &HashMap<V, V>) {
        if map.is_empty() {
            return;
        }
        let sub = |v: &mut V| {
            if let Some(&nv) = map.get(v) {
                *v = nv;
            }
        };
        for inst in &mut self.insts {
            match &mut inst.op {
                Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
                    sub(a);
                    sub(b);
                }
                Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => sub(a),
                Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
                    sub(a);
                    sub(b);
                    sub(c);
                }
                Op::Call(_, args) => {
                    for a in args {
                        sub(a);
                    }
                }
                Op::Phi(inc) => {
                    for (v, _) in inc {
                        sub(v);
                    }
                }
                Op::Gep(_, base, idx) => {
                    sub(base);
                    for a in idx {
                        sub(a);
                    }
                }
            }
        }
        for blk in &mut self.blocks {
            if let Some(Term::CondBr(c, _, _)) = &mut blk.term {
                sub(c);
            }
        }
        for (_, _, _, c, _) in &mut self.shortcuts {
            sub(c);
        }
    }

    /// Merge back-to-back `dx.op.barrier` calls in the same basic block when
    /// only pure non-memory instructions lie between them: `barrier(m1);
    /// pure...; barrier(m2)` has identical synchronization and memory-fence
    /// semantics to `barrier(m1 | m2); pure...`.
    pub(crate) fn merge_adjacent_barriers(&mut self) {
        let mut barrier_funcs = Vec::new();
        for (idx, f) in self.funcs.iter().enumerate() {
            if f.name == "dx.op.barrier" {
                barrier_funcs.push(idx as u32);
            }
        }
        if barrier_funcs.is_empty() {
            return;
        }
        let n_blocks = self.blocks.len();
        for b in 0..n_blocks {
            let mut last: Option<(u32, u32)> = None;
            let mut to_remove: Vec<usize> = Vec::new();
            let mut updates: Vec<(u32, u32)> = Vec::new();
            let body_len = self.blocks[b].body.len();
            for pos in 0..body_len {
                let id = self.blocks[b].body[pos];
                let inst = &self.insts[id as usize];
                match &inst.op {
                    Op::Call(func, args) if barrier_funcs.contains(func) && args.len() == 2 => {
                        let mode = match args[1] {
                            V::Const(ci) => match self.consts[ci as usize].1 {
                                Const::Int(v) => Some(v as u32),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(m) = mode {
                            if let Some((prev_id, prev_m)) = last {
                                let merged = prev_m | m;
                                if merged != prev_m {
                                    updates.push((prev_id, merged));
                                }
                                last = Some((prev_id, merged));
                                to_remove.push(pos);
                            } else {
                                last = Some((id, m));
                            }
                        } else {
                            last = None;
                        }
                    }
                    Op::Bin(..)
                    | Op::Cast(..)
                    | Op::Cmp(..)
                    | Op::Select(..)
                    | Op::Extract(..)
                    | Op::Gep(..) => {}
                    Op::Call(func, _)
                        if self.funcs[*func as usize].attr == Some(Attr::ReadNone) => {}
                    _ => {
                        last = None;
                    }
                }
            }
            for (id, merged_mode) in updates {
                let mc = self.i32(merged_mode);
                if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                    args[1] = mc;
                }
            }
            for pos in to_remove.into_iter().rev() {
                self.blocks[b].body.remove(pos);
            }
        }
    }

    /// Takes instruction `v` out of `block`'s body again (it is then not
    /// emitted); false when it is not there.
    pub(crate) fn unlink(&mut self, block: usize, v: V) -> bool {
        let V::Inst(i) = v else { return false };
        let body = &mut self.blocks[block].body;
        match body.iter().rposition(|&x| x == i) {
            Some(at) => {
                body.remove(at);
                for (b, start, end, _, _) in &mut self.shortcuts {
                    if *b == block {
                        if at < *start {
                            *start -= 1;
                        }
                        if at < *end {
                            *end -= 1;
                        }
                    }
                }
                true
            }
            None => false,
        }
    }

    /// Gives every loop header one back edge: where several blocks branch
    /// back to a header (an edge to a block not after them in reverse
    /// postorder), they branch to a new latch instead, which branches to
    /// the header; the header's phis take those blocks' values through
    /// phis of the latch. DXC's loops always have one latch, and
    /// dxil-spirv (vkd3d-proton, so every Proton run) asserts on a header
    /// with two back edges, and without asserts recursed without end in
    /// its dominator search (the compile's thread died in the stack
    /// overflow; three of the title's compute programs, faces missing).
    pub fn single_latches(&mut self) {
        let n = self.blocks.len();
        if n == 0 {
            return;
        }
        let succs = |m: &Self, b: usize| successors(m.blocks[b].term);
        // Reverse postorder from the entry, as `write` lays blocks out.
        let mut seen = vec![false; n];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(self, b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![usize::MAX; n];
        for (i, &b) in post.iter().enumerate() {
            pos[b] = i;
        }
        // Each header's back-edge sources, in layout order.
        let mut back: std::collections::BTreeMap<usize, Vec<usize>> = Default::default();
        for &b in &post {
            for &s in succs(self, b).iter() {
                if pos[s] <= pos[b] && !back.get(&s).is_some_and(|v| v.contains(&b)) {
                    back.entry(s).or_default().push(b);
                }
            }
        }
        for (header, sources) in back {
            if sources.len() < 2 {
                continue;
            }
            let latch = self.new_block();
            for &src in &sources {
                let swap = |t: usize| if t == header { latch } else { t };
                self.blocks[src].term = match self.blocks[src].term {
                    Some(Term::Br(t)) => Some(Term::Br(swap(t))),
                    Some(Term::CondBr(c, t, f)) => Some(Term::CondBr(c, swap(t), swap(f))),
                    other => other,
                };
            }
            for phi in self.blocks[header].phis.clone() {
                let ty = self.insts[phi as usize].ty;
                let Op::Phi(incoming) = self.insts[phi as usize].op.clone() else {
                    continue;
                };
                let (from_back, mut kept): (Vec<_>, Vec<_>) = incoming
                    .into_iter()
                    .partition(|&(_, b)| sources.contains(&b));
                if from_back.is_empty() {
                    continue;
                }
                let joined = self.phi(latch, ty);
                self.set_phi(joined, from_back);
                kept.push((joined, latch));
                self.insts[phi as usize].op = Op::Phi(kept);
            }
            self.blocks[latch].term = Some(Term::Br(header));
        }
    }

    pub(crate) fn md_str(&mut self, s: &str) -> Md {
        self.mds.push(MdDef::Str(s.into()));
        Md(self.mds.len() as u32 - 1)
    }
    pub(crate) fn md_value(&mut self, v: V) -> Md {
        let ty = self.type_of(v);
        self.mds.push(MdDef::Value(ty, v));
        Md(self.mds.len() as u32 - 1)
    }
    pub(crate) fn md_node(&mut self, ops: Vec<Option<Md>>) -> Md {
        self.mds.push(MdDef::Node(ops));
        Md(self.mds.len() as u32 - 1)
    }
    pub(crate) fn named_md(&mut self, name: &str, nodes: Vec<Md>) {
        self.named.push((name.into(), nodes));
    }

    /// The module as bitcode.
    /// Which instructions are written: every body instruction, the branch
    /// conditions, and whatever they read, transitively (a phi nothing reads
    /// is dropped). A worklist visits each instruction once, so a long chain
    /// of merges costs one pass, not one pass per merge.
    fn live(&self) -> Vec<bool> {
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for b in &self.blocks {
            for &i in &b.body {
                mark(&mut live, &mut work, V::Inst(i));
            }
            if let Some(Term::CondBr(c, ..)) = b.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        live
    }

    pub fn write(&self) -> Vec<u8> {
        let mut w = Writer::default();
        w.bytes(b"BC\xC0\xDE");
        w.enter(MODULE_BLOCK, 3);
        w.record(1, &[1]); // VERSION: relative value ids

        // Attribute groups 1-4 and one list per group.
        w.enter(PARAMATTR_GROUP_BLOCK, 3);
        for (id, kinds) in [
            (1, &[18u64, 20][..]),
            (2, &[18]),
            (3, &[18, 21]),
            (4, &[12, 18]),
        ] {
            let mut r = vec![id, 0xFFFF_FFFF];
            for &k in kinds {
                r.extend([0, k]);
            }
            w.record(3, &r);
        }
        w.exit();
        w.enter(PARAMATTR_BLOCK, 3);
        for id in 1..=4 {
            w.record(2, &[id]);
        }
        w.exit();

        w.enter(TYPE_BLOCK, 4);
        w.record(1, &[self.types.len() as u64]);
        for t in &self.types {
            match t {
                TypeDef::Void => w.record(2, &[]),
                TypeDef::Float => w.record(3, &[]),
                TypeDef::Double => w.record(4, &[]),
                TypeDef::Int(b) => w.record(7, &[u64::from(*b)]),
                TypeDef::Ptr(p, space) => w.record(8, &[u64::from(p.0), u64::from(*space)]),
                TypeDef::Array(n, e) => w.record(11, &[u64::from(*n), u64::from(e.0)]),
                TypeDef::Struct(name, fields) => {
                    let mut r = vec![0];
                    r.extend(fields.iter().map(|f| u64::from(f.0)));
                    match name {
                        Some(n) => {
                            w.record(19, &chars(n));
                            w.record(20, &r);
                        }
                        None => w.record(18, &r),
                    }
                }
                TypeDef::Func(ret, params) => {
                    let mut r = vec![0, u64::from(ret.0)];
                    r.extend(params.iter().map(|p| u64::from(p.0)));
                    w.record(21, &r);
                }
            }
        }
        w.exit();

        w.record(2, &chars("dxil-ms-dx"));
        w.record(
            3,
            &chars(
                "e-m:e-p:32:32-i1:32-i8:32-i16:32-i32:32-i64:64-f16:32-f32:32-f64:64-n8:16:32:64",
            ),
        );
        let first_const = (self.globals.len() + self.funcs.len()) as u64;
        for g in &self.globals {
            // [type, address space << 2 | explicit type | constant, init id
            // + 1, linkage (external 0, internal 3), log2 alignment + 1,
            // section]
            let (constant, init, linkage) = match g.init {
                Some(i) => (u64::from(!g.written), first_const + u64::from(i) + 1, 3),
                None => (0, 0, 0),
            };
            w.record(
                7,
                &[
                    u64::from(g.ty.0),
                    u64::from(g.space) << 2 | 2 | constant,
                    init,
                    linkage,
                    3,
                    0,
                ],
            );
        }
        for f in &self.funcs {
            // [type, cc, isproto, linkage, paramattr, align, section,
            // visibility, gc, unnamed_addr, prologue, dllstorage, comdat, prefix]
            let attr = f.attr.map_or(0, |a| a as u64);
            w.record(
                8,
                &[
                    u64::from(f.ty.0),
                    0,
                    u64::from(!f.body),
                    0,
                    attr,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ],
            );
        }

        // Value ids: globals, functions, constants, instructions.
        let globals = self.globals.len() as u32;
        let funcs = globals + self.funcs.len() as u32;
        let const_id = |i: u32| u64::from(funcs + i);
        w.enter(CONSTANTS_BLOCK, 4);
        let mut current = None;
        for (ty, c) in &self.consts {
            if current != Some(*ty) {
                w.record(1, &[u64::from(ty.0)]);
                current = Some(*ty);
            }
            match c {
                Const::Undef => w.record(3, &[]),
                Const::Int(v) => w.record(4, &[signed(*v)]),
                Const::Float(bits) => w.record(6, &[u64::from(*bits)]),
                Const::Aggregate(ids) => {
                    let r: Vec<u64> = ids.iter().map(|&i| const_id(i)).collect();
                    w.record(7, &r);
                }
            }
        }
        w.exit();

        // Phis nothing reads are left out (one register per phi makes many).
        let live = self.live();

        // Blocks are laid out in reverse postorder, so every block follows
        // its forward predecessors (drivers take a branch to an earlier
        // block for a loop's back edge).
        let succs = |b: usize| successors(self.blocks[b].term);
        let mut seen = vec![false; self.blocks.len()];
        let mut post = Vec::new();
        let mut stack = vec![(0usize, 0usize)];
        seen[0] = true;
        while let Some(top) = stack.last_mut() {
            let (b, k) = *top;
            top.1 += 1;
            match succs(b).get(k) {
                Some(&s) if !seen[s] => {
                    seen[s] = true;
                    stack.push((s, 0));
                }
                Some(_) => {}
                None => {
                    post.push(b);
                    stack.pop();
                }
            }
        }
        post.reverse();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in post.iter().enumerate() {
            pos[b] = n as u64;
        }
        // An empty latch (only a branch back to its loop header) is folded
        // into its one predecessor, so the exiting block is the latch as in
        // DXC's loops; the AMD driver hangs on divergent loops otherwise.
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for &b in &post {
            for &s in succs(b).iter() {
                preds[s].push(b);
            }
        }
        let mut fold = vec![None; self.blocks.len()];
        for &b in &post {
            let blk = &self.blocks[b];
            if let (Some(Term::Br(h)), true, [p]) = (
                blk.term,
                blk.phis.iter().all(|&i| !live[i as usize]) && blk.body.is_empty(),
                &preds[b][..],
            ) && pos[h] < pos[b]
                && !succs(*p).contains(&h)
            {
                fold[b] = Some((*p, h));
            }
        }
        let layout: Vec<usize> = post.into_iter().filter(|&b| fold[b].is_none()).collect();
        let mut pos = vec![u64::MAX; self.blocks.len()];
        for (n, &b) in layout.iter().enumerate() {
            pos[b] = n as u64;
        }
        // Branch targets and phi blocks through folded latches.
        let target = |t: usize| fold[t].map_or(pos[t], |(_, h)| pos[h]);
        let from = |b: usize| fold[b].map_or(pos[b], |(p, _)| pos[p]);

        // Instruction value ids, in layout order.
        let base = funcs + self.consts.len() as u32;
        let mut ids = vec![u32::MAX; self.insts.len()];
        let mut next = base;
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                if !self.is_void(self.insts[i as usize].ty) {
                    ids[i as usize] = next;
                    next += 1;
                }
            }
        }
        let abs = |v: V| -> u32 {
            match v {
                V::Global(i) => i,
                V::Func(i) => globals + i,
                V::Const(i) => funcs + i,
                V::Inst(i) => {
                    let id = ids[i as usize];
                    assert_ne!(id, u32::MAX, "use of a void value");
                    id
                }
            }
        };

        w.enter(METADATA_BLOCK, 3);
        for m in &self.mds {
            match m {
                MdDef::Str(s) => w.record(1, &chars(s)),
                MdDef::Value(ty, v) => w.record(2, &[u64::from(ty.0), u64::from(abs(*v))]),
                MdDef::Node(ops) => {
                    let r: Vec<u64> = ops
                        .iter()
                        .map(|o| o.map_or(0, |m| u64::from(m.0) + 1))
                        .collect();
                    w.record(3, &r);
                }
            }
        }
        for (name, nodes) in &self.named {
            w.record(4, &chars(name));
            let r: Vec<u64> = nodes.iter().map(|m| u64::from(m.0)).collect();
            w.record(10, &r);
        }
        w.exit();
        // The metadata kinds an LLVM 3.7 module declares, as DXC writes them.
        w.enter(METADATA_BLOCK, 3);
        for (id, kind) in [
            "dbg",
            "tbaa",
            "prof",
            "fpmath",
            "range",
            "tbaa.struct",
            "invariant.load",
            "alias.scope",
            "noalias",
            "nontemporal",
            "llvm.mem.parallel_loop_access",
            "nonnull",
            "dereferenceable",
            "dereferenceable_or_null",
        ]
        .into_iter()
        .enumerate()
        {
            let mut r = vec![id as u64];
            r.extend(chars(kind));
            w.record(6, &r);
        }
        w.exit();

        w.enter(VALUE_SYMTAB_BLOCK, 4);
        let names = self.globals.iter().map(|g| &g.name);
        for (i, name) in names.chain(self.funcs.iter().map(|f| &f.name)).enumerate() {
            let mut r = vec![i as u64];
            r.extend(chars(name));
            w.record(1, &r);
        }
        w.exit();

        w.enter(FUNCTION_BLOCK, 4);
        w.record(1, &[layout.len() as u64]);
        let mut inst_id = base;
        // The operands of variable-length records, reused across them.
        let mut r: Vec<u64> = Vec::new();
        for b in layout.iter().map(|&b| &self.blocks[b]) {
            for &i in b.phis.iter().filter(|&&i| live[i as usize]).chain(&b.body) {
                let inst = &self.insts[i as usize];
                let rel = |v: V| {
                    let a = abs(v);
                    if a >= inst_id {
                        // Which instruction, reading what (to find the lowering that
                        // put a use before its definition).
                        eprintln!(
                            "FORWARD-REF in {:?} reads {:?}",
                            inst.op,
                            match v {
                                V::Inst(k) =>
                                    self.insts.get(k as usize).map(|d| format!("{:?}", d.op)),
                                _ => None,
                            }
                        );
                    }
                    assert!(a < inst_id, "forward reference outside a phi");
                    u64::from(inst_id - a)
                };
                match &inst.op {
                    Op::Bin(op, a, b) => w.record(2, &[rel(*a), rel(*b), *op as u64]),
                    Op::Cast(op, v) => w.record(3, &[rel(*v), u64::from(inst.ty.0), *op as u64]),
                    Op::Cmp(p, a, b) => w.record(28, &[rel(*a), rel(*b), u64::from(*p)]),
                    Op::Select(c, t, f) => w.record(29, &[rel(*t), rel(*f), rel(*c)]),
                    Op::Extract(a, idx) => w.record(26, &[rel(*a), u64::from(*idx)]),
                    Op::Call(f, args) => {
                        r.clear();
                        r.extend([0, 1 << 15, u64::from(self.funcs[*f as usize].ty.0)]);
                        r.push(rel(V::Func(*f)));
                        r.extend(args.iter().map(|&a| rel(a)));
                        w.record(34, &r);
                    }
                    Op::Phi(incoming) => {
                        r.clear();
                        r.push(u64::from(inst.ty.0));
                        for &(v, b) in incoming {
                            r.push(signed(i64::from(inst_id) - i64::from(abs(v))));
                            r.push(from(b));
                        }
                        w.record(16, &r);
                    }
                    Op::Gep(ty, p, idx) => {
                        r.clear();
                        r.extend([0, u64::from(ty.0), rel(*p)]);
                        r.extend(idx.iter().map(|&i| rel(i)));
                        w.record(43, &r);
                    }
                    // Alignment 4 (log2 + 1), not volatile.
                    Op::Load(p) => w.record(20, &[rel(*p), u64::from(inst.ty.0), 3, 0]),
                    Op::Store(p, v) => w.record(44, &[rel(*p), rel(*v), 3, 0]),
                    // Sequentially consistent, across threads.
                    Op::AtomicRmw(op, p, v) => {
                        w.record(38, &[rel(*p), rel(*v), *op as u64, 0, 6, 1])
                    }
                    Op::CmpXchg(p, c, n) => {
                        w.record(46, &[rel(*p), rel(*c), rel(*n), 0, 6, 1, 6, 0]);
                    }
                }
                if !self.is_void(inst.ty) {
                    inst_id += 1;
                }
            }
            match b.term.expect("unterminated block") {
                Term::Ret => w.record(10, &[]),
                Term::Br(t) => w.record(11, &[target(t)]),
                Term::CondBr(c, t, f) => {
                    let a = abs(c);
                    assert!(a < inst_id);
                    w.record(11, &[target(t), target(f), u64::from(inst_id - a)]);
                }
            }
        }
        w.exit();
        w.exit();
        w.finish()
    }
}

const MODULE_BLOCK: u64 = 8;
const PARAMATTR_BLOCK: u64 = 9;
const PARAMATTR_GROUP_BLOCK: u64 = 10;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const VALUE_SYMTAB_BLOCK: u64 = 14;
const METADATA_BLOCK: u64 = 15;
const TYPE_BLOCK: u64 = 17;

/// Calls `f` with every value `op` reads, in operand order.
fn map_operands(op: &mut Op, mut f: impl FnMut(&mut V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(a);
            f(b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(a);
            f(b);
            f(c);
        }
        Op::Call(_, args) => args.iter_mut().for_each(f),
        Op::Phi(inc) => inc.iter_mut().for_each(|x| f(&mut x.0)),
        Op::Gep(_, p, idx) => {
            f(p);
            idx.iter_mut().for_each(f);
        }
    }
}

fn for_each_operand(op: &Op, mut f: impl FnMut(V)) {
    match op {
        Op::Bin(_, a, b) | Op::Cmp(_, a, b) | Op::Store(a, b) | Op::AtomicRmw(_, a, b) => {
            f(*a);
            f(*b);
        }
        Op::Cast(_, v) | Op::Extract(v, _) | Op::Load(v) => f(*v),
        Op::Select(a, b, c) | Op::CmpXchg(a, b, c) => {
            f(*a);
            f(*b);
            f(*c);
        }
        Op::Call(_, args) => args.iter().copied().for_each(f),
        Op::Phi(inc) => inc.iter().for_each(|x| f(x.0)),
        Op::Gep(_, p, idx) => {
            f(*p);
            idx.iter().copied().for_each(f);
        }
    }
}

/// A block's successors (at most two), without allocating.
struct Succs {
    to: [usize; 2],
    len: usize,
}

impl std::ops::Deref for Succs {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        &self.to[..self.len]
    }
}

fn successors(term: Option<Term>) -> Succs {
    match term {
        Some(Term::Br(t)) => Succs { to: [t, 0], len: 1 },
        Some(Term::CondBr(_, t, f)) => Succs { to: [t, f], len: 2 },
        _ => Succs { to: [0, 0], len: 0 },
    }
}

fn chars(s: &str) -> Vec<u64> {
    s.bytes().map(u64::from).collect()
}

/// LLVM's signed VBR operand: magnitude shifted left, sign in bit 0.
fn signed(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        (v.unsigned_abs() << 1) | 1
    }
}

/// The bitstream: little-endian 32-bit words filled from bit 0.
#[derive(Default)]
struct Writer {
    words: Vec<u32>,
    cur: u64,
    bits: u32,
    /// Per open block: abbreviation width, index of its length word.
    stack: Vec<(u32, usize)>,
}

impl Writer {
    fn width(&self) -> u32 {
        self.stack.last().map_or(2, |b| b.0)
    }

    fn emit(&mut self, v: u64, width: u32) {
        debug_assert!(width == 64 || v >> width == 0);
        self.cur |= v << self.bits;
        self.bits += width;
        while self.bits >= 32 {
            self.words.push(self.cur as u32);
            self.cur >>= 32;
            self.bits -= 32;
        }
    }

    fn vbr(&mut self, mut v: u64, width: u32) {
        let hi = 1u64 << (width - 1);
        while v >= hi {
            self.emit(v & (hi - 1) | hi, width);
            v >>= width - 1;
        }
        self.emit(v, width);
    }

    fn align(&mut self) {
        if self.bits > 0 {
            self.words.push(self.cur as u32);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.emit(u64::from(x), 8);
        }
    }

    fn enter(&mut self, id: u64, width: u32) {
        self.emit(1, self.width()); // ENTER_SUBBLOCK
        self.vbr(id, 8);
        self.vbr(u64::from(width), 4);
        self.align();
        self.words.push(0);
        self.stack.push((width, self.words.len()));
    }

    fn exit(&mut self) {
        self.emit(0, self.width()); // END_BLOCK
        self.align();
        let (_, start) = self.stack.pop().expect("open block");
        self.words[start - 1] = (self.words.len() - start) as u32;
    }

    /// An unabbreviated record.
    fn record(&mut self, code: u64, ops: &[u64]) {
        self.emit(3, self.width());
        self.vbr(code, 6);
        self.vbr(ops.len() as u64, 6);
        for &o in ops {
            self.vbr(o, 6);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }
}

/// A test's input values: from (the call's name, its arguments after the opcode) to the value.
#[cfg(test)]
pub(crate) type EvalInputs = Box<dyn Fn(&str, &[u64]) -> Option<u64>>;

#[cfg(test)]
thread_local! {
    /// Test only: what [`Module::eval_stores`] gives the input calls it meets, in this thread
    /// (each test runs in its own); none, an input call is an error.
    pub(crate) static EVAL_INPUTS: std::cell::RefCell<Option<EvalInputs>> =
        const { std::cell::RefCell::new(None) };
}

/// Test only: a small evaluator, so that unit tests on any host can check the values a lowered
/// program stores, not only that it lowers. It runs the module from its first block for one
/// lane that reads no inputs, and knows only the operations a straight-line export lowers to:
/// integer and float `add`/`sub`/`mul`, the bit operations, casts between integers and
/// bitcasts, compares, selects, phis, branches, and two `dx.op` calls: `legacyF16ToF32` (IEEE
/// widening of the low 16 bits: exact, denormals kept, a NaN stays a NaN with its payload) and
/// `storeOutput.*`, whose (element, column, bits) it returns in order. Anything else is an
/// error naming it, so a test never passes on an operation the evaluator does not model.
///
/// Inputs, where a test gives them ([`EVAL_INPUTS`]): `loadInput.*` and `attributeAtVertex.*`
/// return what the test's function says for (the call's name, its arguments after the opcode);
/// `tertiary.f32` (`fmad`) is `a * b + c` rounded once after each operation, which equals the
/// fused result only where the product is exact, so tests choose such values; `fptoui` of a
/// float in [0, 2^32) truncates toward zero, and is an error elsewhere (LLVM's poison);
/// `uitofp` rounds to the nearest float.
#[cfg(test)]
impl Module {
    pub(crate) fn block_count(&self) -> u32 {
        self.blocks.len() as u32
    }

    pub(crate) fn eval_stores(&self) -> Result<Vec<(u32, u8, u32)>, String> {
        let width = |ty: Ty| match self.types[ty.0 as usize] {
            TypeDef::Int(n) => Ok(n),
            TypeDef::Float => Ok(32),
            ref t => Err(format!("a value of type {t:?}")),
        };
        let float = |ty: Ty| matches!(self.types[ty.0 as usize], TypeDef::Float);
        let mask = |bits: u32, x: u64| {
            if bits >= 64 {
                x
            } else {
                x & ((1u64 << bits) - 1)
            }
        };
        let value = |vals: &HashMap<u32, u64>, v: V| -> Result<u64, String> {
            match v {
                V::Const(i) => {
                    let (ty, c) = &self.consts[i as usize];
                    match c {
                        Const::Int(x) => Ok(mask(width(*ty)?, *x as u64)),
                        Const::Float(bits) => Ok(u64::from(*bits)),
                        Const::Undef => Ok(0),
                        Const::Aggregate(_) => Err("an aggregate constant".into()),
                    }
                }
                V::Inst(i) => vals
                    .get(&i)
                    .copied()
                    .ok_or(format!("instruction {i} read before set")),
                other => Err(format!("{other:?} as a value")),
            }
        };
        let f = |x: u64| f32::from_bits(x as u32);
        let (mut vals, mut out) = (HashMap::new(), Vec::new());
        let (mut b, mut prev) = (0usize, usize::MAX);
        for _ in 0..100_000 {
            let block = &self.blocks[b];
            let mut phis = Vec::new();
            for &i in &block.phis {
                let Op::Phi(incoming) = &self.insts[i as usize].op else {
                    return Err("a phi that is none".into());
                };
                let (v, _) = incoming
                    .iter()
                    .find(|(_, from)| *from == prev)
                    .ok_or("a phi without the edge taken")?;
                phis.push((i, value(&vals, *v)?));
            }
            vals.extend(phis);
            for &i in &block.body {
                let inst = &self.insts[i as usize];
                let r = match &inst.op {
                    Op::Bin(op, a, c) => {
                        let (x, y) = (value(&vals, *a)?, value(&vals, *c)?);
                        let w = width(inst.ty)?;
                        if float(inst.ty) {
                            let r = match op {
                                Bin::Add => f(x) + f(y),
                                Bin::Sub => f(x) - f(y),
                                Bin::Mul => f(x) * f(y),
                                op => return Err(format!("float {op:?}")),
                            };
                            u64::from(r.to_bits())
                        } else {
                            let s = |x: u64| ((x << (64 - w)) as i64) >> (64 - w);
                            mask(
                                w,
                                match op {
                                    Bin::Add => x.wrapping_add(y),
                                    Bin::Sub => x.wrapping_sub(y),
                                    Bin::Mul => x.wrapping_mul(y),
                                    Bin::And => x & y,
                                    Bin::Or => x | y,
                                    Bin::Xor => x ^ y,
                                    Bin::Shl => x.checked_shl(y as u32).unwrap_or(0),
                                    Bin::LShr => x.checked_shr(y as u32).unwrap_or(0),
                                    Bin::AShr => (s(x) >> (y as u32).min(63)) as u64,
                                    op => return Err(format!("integer {op:?}")),
                                },
                            )
                        }
                    }
                    Op::Cast(op, v) => {
                        let x = value(&vals, *v)?;
                        let (from, to) = (width(self.type_of(*v))?, width(inst.ty)?);
                        match op {
                            Cast::Bitcast | Cast::ZExt => x,
                            Cast::Trunc => mask(to, x),
                            Cast::FpToUi if float(self.type_of(*v)) => {
                                let x = f(x);
                                if !(0.0..4_294_967_296.0).contains(&x) {
                                    return Err(format!("fptoui of {x}"));
                                }
                                mask(to, x.trunc() as u64)
                            }
                            // Rounded to nearest, ties to even, as LLVM's `uitofp`.
                            Cast::UiToFp if float(inst.ty) => {
                                u64::from((mask(from, x) as f32).to_bits())
                            }
                            Cast::SExt => {
                                mask(to, (((x << (64 - from)) as i64) >> (64 - from)) as u64)
                            }
                            op => return Err(format!("cast {op:?}")),
                        }
                    }
                    Op::Cmp(p, a, c) => {
                        let (x, y) = (value(&vals, *a)?, value(&vals, *c)?);
                        let w = width(self.type_of(*a))?;
                        let s = |x: u64| ((x << (64 - w)) as i64) >> (64 - w);
                        let r = if *p < 32 {
                            let (x, y) = (f(x), f(y));
                            let unordered = x.is_nan() || y.is_nan();
                            let ordered = |r: bool| !unordered && r;
                            let either = |r: bool| unordered || r;
                            match *p {
                                pred::FALSE => false,
                                pred::OEQ => ordered(x == y),
                                pred::OGT => ordered(x > y),
                                pred::OGE => ordered(x >= y),
                                pred::OLT => ordered(x < y),
                                pred::OLE => ordered(x <= y),
                                pred::ORD => !unordered,
                                pred::UNO => unordered,
                                pred::UEQ => either(x == y),
                                pred::UGT => either(x > y),
                                pred::UGE => either(x >= y),
                                pred::ULT => either(x < y),
                                pred::ULE => either(x <= y),
                                pred::UNE => either(x != y),
                                pred::TRUE => true,
                                p => return Err(format!("float compare {p}")),
                            }
                        } else {
                            match *p {
                                pred::EQ => x == y,
                                pred::NE => x != y,
                                pred::IUGT => x > y,
                                pred::IUGE => x >= y,
                                pred::IULT => x < y,
                                pred::IULE => x <= y,
                                pred::SGT => s(x) > s(y),
                                pred::SGE => s(x) >= s(y),
                                pred::SLT => s(x) < s(y),
                                pred::SLE => s(x) <= s(y),
                                p => return Err(format!("integer compare {p}")),
                            }
                        };
                        u64::from(r)
                    }
                    Op::Select(c, t, e) => {
                        let pick = if value(&vals, *c)? & 1 != 0 { t } else { e };
                        value(&vals, *pick)?
                    }
                    Op::Call(func, args) => {
                        let name = self.funcs[*func as usize].name.as_str();
                        let arg = |k: usize| -> Result<u64, String> {
                            value(&vals, *args.get(k).ok_or(format!("{name}: argument {k}"))?)
                        };
                        if name == "dx.op.legacyF16ToF32" {
                            let h = arg(1)? as u32 & 0xFFFF;
                            let (sign, exp, man) = (h >> 15 << 31, h >> 10 & 0x1F, h & 0x3FF);
                            let bits = match (exp, man) {
                                (0, 0) => sign,
                                // A denormal half is m * 2^-24: exact in f32 (a normal).
                                (0, m) => sign | (m as f32 * 2f32.powi(-24)).to_bits(),
                                (31, m) => sign | 0x7F80_0000 | m << 13,
                                (e, m) => sign | (e + 112) << 23 | m << 13,
                            };
                            u64::from(bits)
                        } else if name.starts_with("dx.op.storeOutput.") {
                            out.push((arg(1)? as u32, arg(3)? as u8, arg(4)? as u32));
                            0
                        } else if name == "dx.op.tertiary.f32" {
                            let (a, b, c) = (f(arg(1)?), f(arg(2)?), f(arg(3)?));
                            u64::from((a * b + c).to_bits())
                        } else if name.starts_with("dx.op.loadInput.")
                            || name.starts_with("dx.op.attributeAtVertex.")
                        {
                            let given = (1..args.len()).map(arg).collect::<Result<Vec<_>, _>>()?;
                            EVAL_INPUTS
                                .with(|i| i.borrow().as_ref().and_then(|i| i(name, &given)))
                                .ok_or(format!("{name}{given:?} without a test input"))?
                        } else {
                            return Err(format!("a call to {name}"));
                        }
                    }
                    other => return Err(format!("{other:?}")),
                };
                vals.insert(i, r);
            }
            prev = b;
            b = match block.term {
                Some(Term::Ret) => return Ok(out),
                Some(Term::Br(n)) => n,
                Some(Term::CondBr(c, t, e)) => {
                    if value(&vals, c)? & 1 != 0 {
                        t
                    } else {
                        e
                    }
                }
                None => return Err(format!("block {b} has no terminator")),
            };
        }
        Err("no return within 100,000 blocks".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_proven_user_buffer_can_supply_uniform_guest_addresses() {
        let mut m = Module::default();
        let b = m.new_block();
        let word = m.int(32);
        let row_ty = m.named_struct("dx.types.CBufRet.i32", vec![word; 4]);
        let ty = m.func_ty(row_ty, vec![word; 3]);
        let load = m.function(
            "dx.op.cbufferLoadLegacy.i32",
            ty,
            Some(Attr::ReadOnly),
            false,
        );
        let opcode = m.i32(59);
        let user = m.i32(1);
        let other = m.i32(2);
        let undef = m.undef(word);
        let known = m.call(b, load, vec![opcode, user, other]);
        let known = m.extract(b, known, 0);
        let untrusted = m.call(b, load, vec![opcode, other, user]);
        let untrusted = m.extract(b, untrusted, 0);
        let sum = m.bin(b, Bin::Add, known, opcode);
        let mixed = m.bin(b, Bin::Add, known, untrusted);
        for value in [known, sum, opcode] {
            assert!(m.uniform_user_address(value, Some(user)));
        }
        for value in [untrusted, mixed, undef] {
            assert!(!m.uniform_user_address(value, Some(user)));
        }
        assert!(!m.uniform_user_address(known, None));
    }

    #[test]
    fn guest_address_congruence_tracks_mask_shift_and_wrapping_offsets() {
        let mut m = Module::default();
        let b = m.new_block();
        let word = m.int(32);
        let dynamic = m.undef(word);
        assert_eq!(m.low_bits_of(dynamic, 8), (0, 0));
        let mask = m.i32(!63);
        let four = m.i32(4);
        let aligned = m.bin(b, Bin::And, dynamic, mask);
        let after = m.bin(b, Bin::Add, aligned, four);
        assert_eq!(m.low_bits_of(aligned, 8), (6, 0));
        assert_eq!(m.low_bits_of(after, 8), (6, 4));
        let shifted = m.bin(b, Bin::Shl, after, four);
        assert_eq!(m.low_bits_of(shifted, 8), (10, 64));
        let before = m.bin(b, Bin::Sub, aligned, four);
        let (bits, residue) = m.low_bits_of(before, 8);
        assert_eq!((bits, residue & 63), (6, 60));
    }

    #[test]
    fn vbr_and_blocks() {
        let mut w = Writer::default();
        w.vbr(5, 6);
        w.vbr(100, 6); // two chunks: 100 = 0b1100100 -> 0b100100 | 32, then 3
        assert_eq!(w.cur, 5 | (0b10_0100 << 6) | (3 << 12));
        let mut w = Writer::default();
        w.enter(8, 3);
        w.record(1, &[1]);
        w.exit();
        let bytes = w.finish();
        // header word, length word, one record word, end word.
        assert_eq!(bytes.len() % 4, 0);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1);
        assert_eq!(signed(-3), 7);
        assert_eq!(signed(2), 4);
    }

    /// A structured shader's shape: `stages` if/else diamonds in a row, each
    /// merge with one phi per register (as the lowering makes them), then a
    /// loop, and a tail that reads only the first `read` registers.
    fn synthetic(regs: usize, stages: usize, read: usize) -> Module {
        let mut m = Module::default();
        let i32t = m.int(32);
        let void = m.void();
        let fty = m.func_ty(i32t, vec![i32t, i32t]);
        let f = m.function("dx.op.synthetic", fty, Some(Attr::ReadNone), false);
        let main_ty = m.func_ty(void, vec![]);
        m.function("main", main_ty, None, true);
        let mut b = m.new_block();
        let mut cur: Vec<V> = (0..regs).map(|r| m.i32(r as u32)).collect();
        for s in 0..stages {
            let c = m.cmp(b, pred::EQ, cur[0], cur[s % regs]);
            let (t, e, j) = (m.new_block(), m.new_block(), m.new_block());
            m.terminate(b, Term::CondBr(c, t, e));
            let x = m.call(t, f, vec![cur[s % regs], cur[(s + 1) % regs]]);
            m.terminate(t, Term::Br(j));
            m.terminate(e, Term::Br(j));
            cur = (0..regs)
                .map(|r| {
                    let p = m.phi(j, i32t);
                    let tv = if r == s % regs { x } else { cur[r] };
                    m.set_phi(p, vec![(tv, t), (cur[r], e)]);
                    p
                })
                .collect();
            b = j;
        }
        // A loop: header phis fed back from an empty latch (which is folded).
        let (head, body, latch, exit) =
            (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        m.terminate(b, Term::Br(head));
        let phis: Vec<V> = (0..regs).map(|_| m.phi(head, i32t)).collect();
        let one = m.i32(1);
        let stepped: Vec<V> = phis
            .iter()
            .map(|&p| m.bin(body, Bin::Add, p, one))
            .collect();
        let c = m.cmp(body, pred::IULT, stepped[0], cur[0]);
        m.terminate(head, Term::Br(body));
        m.terminate(body, Term::CondBr(c, latch, exit));
        m.terminate(latch, Term::Br(head));
        for r in 0..regs {
            m.set_phi(phis[r], vec![(cur[r], b), (stepped[r], latch)]);
        }
        let mut acc = stepped[0];
        for &v in &stepped[1..read.max(1)] {
            acc = m.bin(exit, Bin::Add, acc, v);
        }
        let _ = m.call(exit, f, vec![acc, cur[0]]);
        m.terminate(exit, Term::Ret);
        m
    }

    /// FNV-1a, to pin a written module's exact bytes.
    fn fnv(bytes: &[u8]) -> u64 {
        bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        })
    }

    /// Liveness as `write` computed it before the worklist: whole passes over
    /// the instructions until one changes nothing.
    fn live_by_passes(m: &Module) -> Vec<bool> {
        let mut live = vec![false; m.insts.len()];
        for b in &m.blocks {
            for &i in &b.body {
                live[i as usize] = true;
            }
            if let Some(Term::CondBr(V::Inst(c), ..)) = b.term {
                live[c as usize] = true;
            }
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (i, inst) in m.insts.iter().enumerate() {
                if live[i] {
                    for_each_operand(&inst.op, |v| {
                        if let V::Inst(j) = v
                            && !live[j as usize]
                        {
                            live[j as usize] = true;
                            changed = true;
                        }
                    });
                }
            }
        }
        live
    }

    #[test]
    fn worklist_liveness_matches_passes() {
        for (regs, stages, read) in [(1, 0, 1), (1, 1, 1), (4, 3, 1), (8, 17, 3), (16, 40, 16)] {
            let m = synthetic(regs, stages, read);
            let live = m.live();
            assert_eq!(live, live_by_passes(&m), "{regs} regs x {stages} stages");
        }
    }

    #[test]
    fn unread_phis_are_dropped() {
        let mut m = Module::default();
        let i32t = m.int(32);
        let (entry, join) = (m.new_block(), m.new_block());
        let (a, b) = (m.i32(1), m.i32(2));
        m.terminate(entry, Term::Br(join));
        let read = m.phi(join, i32t);
        let unread = m.phi(join, i32t);
        // A cycle of phis that only feed each other stays dead.
        let cyc_a = m.phi(join, i32t);
        let cyc_b = m.phi(join, i32t);
        m.set_phi(read, vec![(a, entry)]);
        m.set_phi(unread, vec![(b, entry)]);
        m.set_phi(cyc_a, vec![(cyc_b, entry)]);
        m.set_phi(cyc_b, vec![(cyc_a, entry)]);
        let sum = m.bin(join, Bin::Add, read, b);
        m.terminate(join, Term::Ret);
        let ids = |v: V| match v {
            V::Inst(i) => i as usize,
            _ => unreachable!(),
        };
        let live = m.live();
        assert!(live[ids(read)] && live[ids(sum)]);
        assert!(!live[ids(unread)] && !live[ids(cyc_a)] && !live[ids(cyc_b)]);
        assert_eq!(live, live_by_passes(&m));
    }

    #[test]
    fn empty_latch_with_dead_phis_is_folded() {
        // Two identical loops except one has an unread phi in its empty latch;
        // both must fold the latch and emit identical bitcode.
        let build = |with_dead_phi: bool| {
            let mut m = Module::default();
            let i32t = m.int(32);
            let void = m.void();
            let fty = m.func_ty(void, vec![i32t]);
            let f = m.function("sink", fty, Some(Attr::NoUnwind), false);
            let main_ty = m.func_ty(void, vec![]);
            m.function("main", main_ty, None, true);
            let (entry, head, body, latch, exit) = (
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
                m.new_block(),
            );
            let (z, one, ten) = (m.i32(0), m.i32(1), m.i32(10));
            m.terminate(entry, Term::Br(head));
            let i = m.phi(head, i32t);
            m.terminate(head, Term::Br(body));
            let next = m.bin(body, Bin::Add, i, one);
            let cond = m.cmp(body, pred::IULT, next, ten);
            m.terminate(body, Term::CondBr(cond, latch, exit));
            if with_dead_phi {
                let dead = m.phi(latch, i32t);
                m.set_phi(dead, vec![(next, body)]);
            }
            m.terminate(latch, Term::Br(head));
            m.set_phi(i, vec![(z, entry), (next, latch)]);
            let _ = m.call(exit, f, vec![next]);
            m.terminate(exit, Term::Ret);
            m.write()
        };
        assert_eq!(build(false), build(true));
    }

    #[test]
    fn successors_of_each_terminator() {
        assert!(successors(None).is_empty());
        assert!(successors(Some(Term::Ret)).is_empty());
        assert_eq!(&*successors(Some(Term::Br(7))), &[7]);
        assert_eq!(&*successors(Some(Term::CondBr(V::Const(0), 3, 5))), &[3, 5]);
    }

    /// The written bytes are pinned to what the writer produced before the
    /// worklist and the reused record buffers.
    #[test]
    fn written_bytes_unchanged() {
        for ((regs, stages, read), len, hash) in [
            ((64, 64, 64), 38_916, 0x9586_730c_f953_4a45),
            ((128, 256, 32), 295_952, 0x89e5_de2d_64f0_8785),
        ] {
            let bytes = synthetic(regs, stages, read).write();
            assert_eq!((bytes.len(), fnv(&bytes)), (len, hash), "{regs}x{stages}");
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test --release -p victory-shader bitcode -- --ignored --nocapture"]
    fn bench_write() {
        for (regs, stages, read) in [(64, 64, 64), (128, 256, 32), (256, 512, 256)] {
            let m = synthetic(regs, stages, read);
            let bytes = m.write();
            let runs = 5;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                std::hint::black_box(m.write());
            }
            let per = t.elapsed() / runs;
            println!(
                "write {regs} regs x {stages} stages ({} insts): {per:?}, {} bytes, fnv {:#018x}",
                m.insts.len(),
                bytes.len(),
                fnv(&bytes)
            );
        }
    }
}
