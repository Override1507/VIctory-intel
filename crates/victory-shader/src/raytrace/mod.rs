//! The Xbox compiler's inline ray traversal, recognised in GFX10 code.
//!
//! The title's trace programs have no ray-tracing instruction for traversal:
//! the compiler lowers a ray query to a loop around `image_bvh_intersect_ray`
//! (`emit/intersect.rs` lowers the node test), with its own stack, the
//! instance transform and the candidate code. What this module does is find
//! those loops and say what they walk, so that a later step can replace a
//! whole loop by a host ray query (`local/hw-rt-m2.md` has the plan). It
//! recognises, and changes nothing.
//!
//! What a loop looks like (read in `RTDistantShadowTrace32`, `a1b20bc4`):
//!
//! - Every node test names a 4-dword descriptor `s[N:N+3]` that the program
//!   builds just before: dword 1 `0x80000000` (`s_brev_b32 s, 1`), dword 2
//!   `-1`, dword 3 `0x890003ff` (a structure, sorted boxes, barycentrics),
//!   dword 0 a base address in 256-byte units.
//! - **Top level:** that base is the low 48 bits of the 4-dword shader
//!   resource view the title bound for the structure, shifted right by 8:
//!   `s_load_dwordx4 s[S:S+3], [user data] + offset`, `s_mov_b32 B, S`,
//!   `s_and_b32 B+1, S+1, 0xffff`, `s_lshr_b64 B:B+1, B:B+1, 8`, then moved to
//!   the descriptor's dword 0. The view's address is the structure's console
//!   address, which is what a native structure is found by.
//! - **Bottom level:** the base comes from the instance node the program
//!   read with `s_load_dwordx4` (its BLAS base), with the same constants.
//!
//! A program is [`Traversal`]-shaped when every node test is one of the two
//! and the top level ones all read the same view.

pub(crate) mod patch;
mod recipe;
pub(crate) use recipe::NODE_AT;

use std::sync::OnceLock;

use crate::gfx10::{Encoding, Fields, Instruction, Operand};
use crate::native::NativeProgram;

/// The version of the rewrites [`rewrite`] makes: part of the shader cache
/// key of a container whose translation is rewritten ([`native_trace_for`]),
/// so bump it with any change to what they make.
pub const REVISION: &str = "rt-native-trace-17";

/// Which containers get native ray queries, from `VICTORY_RT_NATIVE_TRACE`.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Switch {
    All,
    Some(Vec<u64>),
}

impl Switch {
    /// `all`, or a comma-separated list of container hashes in hex (16
    /// digits; case and a `0x` prefix do not matter); empty entries and
    /// anything else are left out.
    fn parse(text: &str) -> Self {
        if text.trim().eq_ignore_ascii_case("all") {
            return Switch::All;
        }
        Switch::Some(
            text.split(',')
                .filter_map(|h| {
                    let h = h.trim();
                    let h = h.strip_prefix("0x").unwrap_or(h);
                    u64::from_str_radix(h, 16).ok()
                })
                .collect(),
        )
    }

    fn includes(&self, id: u64) -> bool {
        match self {
            Switch::All => true,
            Switch::Some(ids) => ids.contains(&id),
        }
    }
}

/// `VICTORY_RT_NATIVE_OPAQUE=1`: rewritten traces take every triangle as
/// opaque (no candidate code runs: alpha-tested geometry is solid), to
/// measure what the candidates cost.
pub fn all_opaque() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_OPAQUE").is_ok_and(|v| v == "1"))
}

/// `VICTORY_RT_NATIVE_LOOPS=<hex,..>`: only the loops with these header
/// offsets are rewritten (to find what one costs); unset, every loop.
pub fn loop_filter() -> Option<&'static [usize]> {
    static LOOPS: OnceLock<Option<Vec<usize>>> = OnceLock::new();
    LOOPS
        .get_or_init(|| {
            std::env::var("VICTORY_RT_NATIVE_LOOPS").ok().map(|v| {
                v.split(',')
                    .filter_map(|h| {
                        usize::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()
                    })
                    .collect()
            })
        })
        .as_deref()
}

/// `VICTORY_RT_NATIVE_PARITY=1` (with `VICTORY_RT_NATIVE_COUNT=1`, a
/// diagnostics build): rewritten programs keep the console's traversal for
/// what they do and run the native query beside it, counting where the two
/// agree ([`crate::emit::rt_count`]).
pub fn parity() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_PARITY").is_ok_and(|v| v == "1"))
}

/// `VICTORY_RT_NATIVE_MASK_ALL=1`: rewritten traces take every instance,
/// whatever the title's mask (to find what the mask leaves out).
pub fn mask_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_MASK_ALL").is_ok_and(|v| v == "1"))
}

/// `VICTORY_RT_NATIVE_RAYFLAGS=<hex>`: ray flags every rewritten trace
/// adds (to find which the console's loops apply, such as culling).
pub fn extra_ray_flags() -> u32 {
    static FLAGS: OnceLock<u32> = OnceLock::new();
    *FLAGS.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_RAYFLAGS")
            .ok()
            .and_then(|v| u32::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok())
            .unwrap_or(0)
    })
}

/// `VICTORY_RT_NATIVE_SHARE_QUERY=0`: every group of loops whose code does
/// not come before the next one's takes a query of its own, as before. By
/// default groups whose queries are never live at once share one: the
/// host's driver keeps a program with more than one query in memory and
/// copies the query in and out around every `Proceed()`.
pub fn share_query() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_SHARE_QUERY").as_deref() != Ok("0"))
}

/// The part of a rewritten container's cache key that the switches make.
pub fn revision() -> String {
    format!(
        "{REVISION}{}{}{}{}{}",
        if all_opaque() { "+opaque" } else { "" },
        if parity() { "+parity" } else { "" },
        if mask_all() { "+maskall" } else { "" },
        format_args!("+flags{:x}", extra_ray_flags()),
        loop_filter().map_or(String::new(), |l| format!("+loops{l:x?}")),
    ) + &cull_mode().map_or(String::new(), |c| format!("+cull-{c}"))
        + if std::env::var("VICTORY_RT_NATIVE_FIRST").as_deref() == Ok("0") { "+nofirst" } else { "" }
        + &skew().map_or(String::new(), |k| format!("+skew-{k}"))
        + &tmin_floor().map_or(String::new(), |f| format!("+tmin{:x}", f.to_bits()))
        + if valid_rays() { "" } else { "+anyray" }
        + if share_query() { "" } else { "+noshare" }
        + if indexed() { "+indexed2" } else { "" }
}

/// `VICTORY_RT_NATIVE_INDEXED=1`: the positions' pool may hold a geometry's
/// vertices once and its indices (the header dword's bits 31:30 say: 0 three
/// positions a triangle, 1 32-bit indices, 2 16-bit; the dword before the
/// indices the vertices' offset); `v_rq_vertex` reads either.
pub fn indexed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_INDEXED").as_deref() == Ok("1"))
}

/// Whether a rewritten trace checks its ray as the console's loop takes it
/// (numbers, `max(tmin, 0) < tmax`) and traces any other with mask 0;
/// `VICTORY_RT_NATIVE_VALID=0` traces every ray as it is.
pub fn valid_rays() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_VALID").as_deref() != Ok("0"))
}

/// `VICTORY_RT_NATIVE_TMIN=<f>`: rewritten traces of loops with no minimum
/// distance of their own take this one instead of 0 (to see whether native
/// hits at the ray's own surface are what the console's loops do not find).
pub fn tmin_floor() -> Option<f32> {
    static T: OnceLock<Option<f32>> = OnceLock::new();
    *T.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_TMIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|f| f.is_finite() && *f > 0.0)
    })
}

/// `VICTORY_RT_NATIVE_SKEW=tmax|origin` (with parity): the native query
/// runs a deliberately wrong ray (half the extent, or the origin moved one
/// unit along x), to see that parity notices.
pub fn skew() -> Option<&'static str> {
    static MODE: OnceLock<Option<String>> = OnceLock::new();
    MODE.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_SKEW")
            .ok()
            .filter(|m| m == "tmax" || m == "origin")
    })
    .as_deref()
}

/// `VICTORY_RT_NATIVE_CULL=none|swap`: rewritten traces cull no triangle,
/// or the other facing than the console loop's cull factor says (to find
/// which facing the factor names).
pub fn cull_mode() -> Option<&'static str> {
    static MODE: OnceLock<Option<String>> = OnceLock::new();
    MODE.get_or_init(|| std::env::var("VICTORY_RT_NATIVE_CULL").ok().filter(|m| m == "none" || m == "swap"))
        .as_deref()
}

/// Whether the container with this hash is translated with native ray
/// queries (`VICTORY_RT_NATIVE_TRACE`, read once).
pub fn native_trace_for(container: u64) -> bool {
    static SWITCH: OnceLock<Option<Switch>> = OnceLock::new();
    SWITCH
        .get_or_init(|| {
            // With the host's structures alone (`VICTORY_RT_NATIVE_ONLY=1`)
            // every program is, unless the switch says otherwise.
            std::env::var("VICTORY_RT_NATIVE_TRACE")
                .ok()
                .or_else(|| {
                    (std::env::var("VICTORY_RT_NATIVE_ONLY").as_deref() == Ok("1"))
                        .then(|| "all".to_string())
                })
                .map(|v| Switch::parse(&v))
        })
        .as_ref()
        .is_some_and(|s| s.includes(container))
}

/// The id of a container the switch names: the first 8 bytes of its BLAKE3
/// as a number (its 16 hex digits as the logs and saved shaders show them).
pub fn container_id(container: &[u8]) -> u64 {
    let digest = blake3::hash(container);
    u64::from_be_bytes(digest.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// Whether the switch rewrites `container` ([`native_trace_for`]) and one of
/// its programs holds a node test: only those translate otherwise, so
/// `all` keeps every other container's cache entry.
pub fn rewrites(container: &[u8]) -> bool {
    use std::collections::HashMap;
    use std::sync::Mutex;
    let id = container_id(container);
    if !native_trace_for(id) {
        return false;
    }
    static SEEN: Mutex<Option<HashMap<u64, bool>>> = Mutex::new(None);
    if let Some(&w) = SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).get(&id) {
        return w;
    }
    let walks = crate::Container::parse(container)
        .ok()
        .and_then(|c| {
            let part = c.part(crate::FourCC::DXIL).or(c.part(crate::FourCC::ACCC))?;
            crate::native_programs(part.data).ok()
        })
        .is_some_and(|programs| {
            programs.iter().any(|p| {
                crate::gfx10::decode(&p.code).is_ok_and(|insts| {
                    insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
                })
            })
        });
    SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(id, walks);
    walks
}

/// `native`'s code with its inline traversal replaced by ray query
/// pseudo-instructions, for the container with this hash; none to leave the
/// code as it is; with the VGPRs it takes. The loops the walker recipe understands are replaced
/// ([`recipe`]), the others stay; the log line says which.
pub(crate) fn rewrite(native: &NativeProgram, container: u64) -> Option<(Vec<Instruction>, u16)> {
    let code = native.patched_code();
    let list = crate::gfx10::decode(&code).ok()?;
    let p = crate::ir::build(&code, native.wave64, native.vgprs).ok()?;
    let (out, report) = recipe::rewrite(&list, code.len(), &p, native.wave64, container);
    let done: Vec<String> = report
        .iter()
        .filter_map(|r| r.as_ref().ok().map(|h| format!("{h:#x}")))
        .collect();
    let left: Vec<&str> = report
        .iter()
        .filter_map(|r| r.as_ref().err())
        .map(String::as_str)
        .collect();
    eprintln!(
        "RT-NATIVE-TRACE {container:016x}: loops replaced [{}]; left {}: {}",
        done.join(" "),
        left.len(),
        left.join("; ")
    );
    out
}

/// What a node test of the program walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Level {
    /// The structure the title bound: its view's registers and where they
    /// are loaded from.
    Top(View),
    /// A bottom level structure the instance node names.
    Bottom,
}

/// The shader resource view of a structure as the program loads it: the
/// first of its four SGPRs, and the byte offset in the user-data table
/// (whose pointer is the register `table`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct View {
    pub registers: u8,
    pub table: u8,
    pub offset: i32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Traversal {
    /// Byte offsets of the node tests, with what each walks.
    pub tests: Vec<(usize, Level)>,
}

impl Traversal {
    /// The views the top level tests read, each once, in order of first use.
    pub fn views(&self) -> Vec<View> {
        let mut views: Vec<View> = Vec::new();
        for (_, level) in &self.tests {
            if let Level::Top(v) = level
                && !views.contains(v)
            {
                views.push(*v);
            }
        }
        views
    }
}

/// The value of a scalar source that is a constant.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c) - 128),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(v) => Some(v),
        _ => None,
    }
}

/// What an instruction does to scalar registers: its name, the register
/// range it writes and its sources.
struct Write {
    name: &'static str,
    first: u8,
    dwords: u8,
    src: Vec<Operand>,
}

fn write(i: &Instruction, wave64: bool) -> Option<Write> {
    let name = i.name()?;
    match i.fields(wave64) {
        Fields::Sop {
            dst: Some(Operand::Scalar { code, dwords }),
            src,
            ..
        } => Some(Write {
            name,
            first: code,
            dwords,
            src,
        }),
        Fields::Smem {
            data: Some(Operand::Scalar { code, dwords }),
            base,
            offset,
            ..
        } if i.encoding == Encoding::Smem && name.starts_with("s_load_") => Some(Write {
            name,
            first: code,
            dwords,
            // The table pointer and the offset, as a constant.
            src: vec![base, Operand::Literal(offset as u32)],
        }),
        _ => None,
    }
}

/// The last instruction before index `at` that writes scalar register `reg`.
fn writer(insts: &[Instruction], at: usize, reg: u8, wave64: bool) -> Option<(usize, Write)> {
    (0..at).rev().take(6000).find_map(|i| {
        let w = write(&insts[i], wave64)?;
        (w.first <= reg && reg < w.first + w.dwords.max(1)).then_some((i, w))
    })
}

fn scalar(op: &Operand) -> Option<u8> {
    match *op {
        Operand::Scalar { code, .. } if code < 106 => Some(code),
        _ => None,
    }
}

/// Whether the last instruction before `at` that writes `reg` sets it to
/// the constant `want`.
fn sets(insts: &[Instruction], at: usize, reg: u8, want: u32, wave64: bool) -> bool {
    let Some((_, w)) = writer(insts, at, reg, wave64) else {
        return false;
    };
    match w.name {
        "s_mov_b32" => w.src.first().and_then(constant) == Some(want),
        "s_brev_b32" => w.src.first().and_then(constant).map(u32::reverse_bits) == Some(want),
        _ => false,
    }
}

/// The register a descriptor's dword 0 is moved from, if the other three
/// dwords are the constants of a structure descriptor.
fn base_register(insts: &[Instruction], at: usize, rsrc: u8, wave64: bool) -> Result<u8, String> {
    for (k, want) in [(1, 0x8000_0000), (2, u32::MAX), (3, 0x8900_03ff)] {
        if !sets(insts, at, rsrc + k, want, wave64) {
            return Err(format!("descriptor dword {k} of s{rsrc} is not {want:#x}"));
        }
    }
    let (_, w) = writer(insts, at, rsrc, wave64).ok_or("descriptor dword 0 not written")?;
    if w.name != "s_mov_b32" {
        return Err(format!("descriptor dword 0 is made by {}", w.name));
    }
    w.src
        .first()
        .and_then(scalar)
        .ok_or_else(|| "descriptor dword 0 is not a copy of an SGPR".into())
}

/// Where a base register comes from: the view of a top level structure,
/// or an instance node's word (bottom level).
fn origin(insts: &[Instruction], at: usize, mut reg: u8, wave64: bool) -> Result<Level, String> {
    let mut at = at;
    for _ in 0..6 {
        let (i, w) = writer(insts, at, reg, wave64).ok_or(format!("s{reg} is not written"))?;
        match w.name {
            "s_mov_b32" => {
                reg = w
                    .src
                    .first()
                    .and_then(scalar)
                    .ok_or("a base is moved from a constant")?;
                at = i;
            }
            "s_lshr_b64" => {
                if w.src.get(1).and_then(constant) != Some(8) {
                    return Err("a base is shifted by other than 8".into());
                }
                let pair = w.src.first().and_then(scalar).ok_or("shift of no SGPR")?;
                // The high dword is the view's second masked to 48 bits.
                let (lo, lw) = writer(insts, i, pair, wave64).ok_or("low dword not written")?;
                let (hi, hw) =
                    writer(insts, i, pair + 1, wave64).ok_or("high dword not written")?;
                // The low dword is a copy of the view's first, or the view
                // itself (the program masks the second in place).
                let (low, load) = if lw.name == "s_load_dwordx4" && lw.first == pair {
                    (pair, lw)
                } else {
                    let low = (lw.name == "s_mov_b32")
                        .then(|| lw.src.first().and_then(scalar))
                        .flatten()
                        .ok_or(format!("low dword made by {}", lw.name))?;
                    let (_, load) =
                        writer(insts, lo.min(hi), low, wave64).ok_or("view not written")?;
                    (low, load)
                };
                let high = (hw.name == "s_and_b32")
                    .then(|| hw.src.first().and_then(scalar))
                    .flatten()
                    .ok_or(format!("high dword made by {}", hw.name))?;
                if hw.src.get(1).and_then(constant) != Some(0xffff) || high != low + 1 {
                    return Err("high dword is not masked to 16 bits".into());
                }
                if load.name != "s_load_dwordx4" || load.first != low {
                    return Err(format!("view is made by {} s{}", load.name, load.first));
                }
                return Ok(Level::Top(View {
                    registers: low,
                    table: load
                        .src
                        .first()
                        .and_then(scalar)
                        .ok_or("table not an SGPR")?,
                    offset: load.src.get(1).and_then(constant).ok_or("no offset")? as i32,
                }));
            }
            n if n.starts_with("s_load_") => return Ok(Level::Bottom),
            n => return Err(format!("a base is made by {n}")),
        }
    }
    Err("a base is moved too often".into())
}

/// Every node test of the program, if each is a top or a bottom level one
/// of the compiler's inline traversal and the top level ones read one view;
/// else why not.
pub fn recognise(insts: &[Instruction], wave64: bool) -> Result<Traversal, String> {
    let mut tests = Vec::new();
    for (at, i) in insts.iter().enumerate() {
        if i.name() != Some("image_bvh_intersect_ray") {
            continue;
        }
        let Fields::Image {
            rsrc: Operand::Scalar { code, .. },
            r128: true,
            ..
        } = i.fields(wave64)
        else {
            return Err(format!(
                "the node test at {:#x} has no 128-bit SGPR descriptor",
                i.offset
            ));
        };
        let at_ = |why: String| format!("node test at {:#x}: {why}", i.offset);
        let base = base_register(insts, at, code, wave64).map_err(at_)?;
        let level = origin(insts, at, base, wave64)
            .map_err(|why| format!("node test at {:#x}: {why}", i.offset))?;
        tests.push((i.offset, level));
    }
    let traversal = Traversal { tests };
    let views = traversal.views();
    if views.is_empty() {
        return Err("no top level node test".into());
    }
    // One table of views, as the program has a single user-data pointer.
    if views.iter().any(|v| v.table != views[0].table) {
        return Err(format!("the views are in different tables: {views:x?}"));
    }
    let tests = traversal.tests;
    if !tests.iter().any(|(_, l)| *l == Level::Bottom) {
        return Err("no bottom level node test".into());
    }
    Ok(Traversal { tests })
}

/// [`recognise`], without the reason.
pub fn traversal(insts: &[Instruction], wave64: bool) -> Option<Traversal> {
    recognise(insts, wave64).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Container, FourCC, gfx10, native_programs};

    #[test]
    fn the_switch_names_containers() {
        let some = Switch::parse("00000000deadbeef, 0xFFFF0000FFFF0000,,zz");
        assert!(some.includes(0xdead_beef));
        assert!(some.includes(0xFFFF_0000_FFFF_0000));
        assert!(!some.includes(1));
        assert!(Switch::parse(" ALL ").includes(1));
        assert!(!Switch::parse("").includes(0));
    }

    #[test]
    fn a_container_is_named_by_the_hex_of_its_blake3() {
        let digest = blake3::hash(b"container");
        let id = container_id(b"container");
        assert_eq!(format!("{id:016x}"), digest.to_hex()[..16]);
    }

    /// The saved translation inputs of a run, where there are some: nothing
    /// from the game is kept in the repository.
    fn saved(hash: &str) -> Option<Vec<Instruction>> {
        let dir = std::env::var_os("VICTORY_SHADER_SAVE")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../local/shader-save21")
            });
        let bytes = std::fs::read(dir.join(format!("{hash}.compute.cdxil"))).ok()?;
        let container = Container::parse(&bytes).ok()?;
        let part = container
            .part(FourCC::DXIL)
            .or(container.part(FourCC::ACCC))?;
        let program = native_programs(part.data).ok()?.into_iter().next()?;
        gfx10::decode(&program.code).ok()
    }

    #[test]
    fn a_program_without_node_tests_is_not_a_traversal() {
        // s_endpgm
        let insts = gfx10::decode(&0xbf81_0000u32.to_le_bytes()).unwrap();
        assert_eq!(traversal(&insts, false), None);
    }

    #[test]
    fn the_distant_shadow_trace_walks_two_structures() {
        let Some(insts) = saved("a1b20bc47e3c9597") else {
            eprintln!("no saved a1b20bc47e3c9597 (VICTORY_SHADER_SAVE): skipped");
            return;
        };
        let t = recognise(&insts, false).expect("the compiler's traversal");
        let tops: Vec<_> = t
            .tests
            .iter()
            .filter(|(_, l)| matches!(l, Level::Top(_)))
            .collect();
        let bottoms = t.tests.iter().filter(|(_, l)| *l == Level::Bottom).count();
        // Two structures traced, in each of two halves of the program.
        assert_eq!(tops.len(), 4);
        assert_eq!(bottoms, 4);
        // Their views: four SGPRs each, loaded 0x60 and 0x20 bytes into the
        // user-data table.
        let views = t.views();
        assert_eq!(views.len(), 2);
        assert_eq!(views[0].offset, 0x60);
        assert_eq!(views[1].offset, 0x20);
        // The first test is where the listing has it (0x96c).
        assert_eq!(t.tests[0].0, 0x96c);
    }
}
