use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ir::{self, Reg, Value};
use crate::raytrace::*;
use crate::{Container, FourCC, gfx10, native_programs};

fn dir() -> std::path::PathBuf {
    std::path::PathBuf::from(std::env::var("VICTORY_SHADER_SAVE").unwrap())
}

#[test]
#[ignore]
fn scan_saved() {
    let mut names: Vec<_> = std::fs::read_dir(dir())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().into_string().unwrap())
        .filter(|n| n.ends_with(".cdxil"))
        .collect();
    names.sort();
    for n in names {
        let bytes = std::fs::read(dir().join(&n)).unwrap();
        let Ok(container) = Container::parse(&bytes) else {
            continue;
        };
        let Some(part) = container
            .part(FourCC::DXIL)
            .or(container.part(FourCC::ACCC))
        else {
            continue;
        };
        let Ok(programs) = native_programs(part.data) else {
            continue;
        };
        for p in programs {
            let Ok(insts) = gfx10::decode(&p.code) else {
                continue;
            };
            let tests = insts
                .iter()
                .filter(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
                .count();
            if tests == 0 {
                continue;
            }
            let r = recognise(&insts, false);
            let what = match r {
                Ok(t) => format!(
                    "ok views={:x?}",
                    t.views().iter().map(|v| v.offset).collect::<Vec<_>>()
                ),
                Err(e) => format!("no: {e}"),
            };
            println!("{n} {} B tests={tests} {what}", p.code.len());
        }
    }
}

/// `VICTORY_LOOPS=<hash>`: for each loop around a node test, its blocks'
/// offsets, entries, exits and the registers whose values defined in the
/// loop are read after it.
#[test]
#[ignore]
fn loops_of() {
    let hash = std::env::var("VICTORY_LOOPS").unwrap();
    let bytes = std::fs::read(dir().join(format!("{hash}.compute.cdxil"))).unwrap();
    let container = Container::parse(&bytes).unwrap();
    let part = container
        .part(FourCC::DXIL)
        .or(container.part(FourCC::ACCC))
        .unwrap();
    let native = native_programs(part.data)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let p = ir::build(&native.code, native.wave64, native.vgprs).unwrap();
    let n = p.blocks.len();
    // Strongly connected regions by back edges in reverse postorder.
    let order = ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; n];
    for (k, &b) in order.iter().enumerate() {
        rpo[b] = k;
    }
    let succ = |b: usize| p.blocks[b].exit.successors();
    let mut seen_headers = HashSet::new();
    for &h in &order {
        // Back edges into h.
        let latches: Vec<usize> = p.blocks[h]
            .preds
            .iter()
            .copied()
            .filter(|&q| rpo[q] != usize::MAX && rpo[q] >= rpo[h])
            .collect();
        if latches.is_empty() || !seen_headers.insert(h) {
            continue;
        }
        let mut body: BTreeSet<usize> = [h].into();
        let mut work = latches.clone();
        while let Some(b) = work.pop() {
            if body.insert(b) {
                work.extend(
                    p.blocks[b]
                        .preds
                        .iter()
                        .copied()
                        .filter(|&q| rpo[q] != usize::MAX),
                );
            }
        }
        let tests: Vec<usize> = body
            .iter()
            .flat_map(|&b| p.blocks[b].insts.iter())
            .filter(|i| i.name().starts_with("image_bvh"))
            .map(|i| i.machine.offset)
            .collect();
        if tests.is_empty() {
            continue;
        }
        let defined: HashMap<Value, Reg> = body
            .iter()
            .flat_map(|&b| {
                p.blocks[b].phis.iter().map(|ph| (ph.value, ph.reg)).chain(
                    p.blocks[b]
                        .insts
                        .iter()
                        .flat_map(|i| i.writes.iter().map(|w| (w.1, w.0))),
                )
            })
            .collect();
        let mut out: BTreeSet<String> = BTreeSet::new();
        for b in (0..n).filter(|b| !body.contains(b)) {
            for ph in &p.blocks[b].phis {
                for a in &ph.args {
                    if let Some(r) = defined.get(a) {
                        out.insert(format!("{r:?}"));
                    }
                }
            }
            for i in &p.blocks[b].insts {
                for (r, v) in &i.reads {
                    if defined.contains_key(v) {
                        out.insert(format!("{r:?}@{:x}", i.machine.offset));
                    }
                }
            }
        }
        let exits: BTreeSet<usize> = body
            .iter()
            .flat_map(|&b| succ(b))
            .filter(|s| !body.contains(s))
            .map(|s| p.blocks[s].offset)
            .collect();
        let entries: BTreeSet<usize> = p.blocks[h]
            .preds
            .iter()
            .filter(|q| !body.contains(q))
            .map(|&q| p.blocks[q].offset)
            .collect();
        let lo = body.iter().map(|&b| p.blocks[b].offset).min().unwrap();
        let hi = body.iter().map(|&b| p.blocks[b].offset).max().unwrap();
        println!(
            "loop header {:#x} blocks {} [{lo:#x}..={hi:#x}] tests {tests:x?} entries from {entries:x?} exits to {exits:x?}",
            p.blocks[h].offset,
            body.len()
        );
        println!(
            "  live out: {}",
            out.into_iter().collect::<Vec<_>>().join(" ")
        );
    }
}

/// `VICTORY_LOOPS=<hash>`: the program's code, one instruction a line.
#[test]
#[ignore]
fn listing() {
    let hash = std::env::var("VICTORY_LOOPS").unwrap();
    let bytes = std::fs::read(dir().join(format!("{hash}.compute.cdxil"))).unwrap();
    let container = Container::parse(&bytes).unwrap();
    let part = container
        .part(FourCC::DXIL)
        .or(container.part(FourCC::ACCC))
        .unwrap();
    let native = native_programs(part.data)
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    for i in crate::gfx10::decode(&native.code).unwrap() {
        println!("{:#06x}: {}", i.offset, i.text(native.wave64));
    }
}
