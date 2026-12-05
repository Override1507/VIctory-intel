//! The title's level-of-detail and culling settings, overridden at load
//! (`VICTORY_LOD_SCALE`, `VICTORY_SMALL_CULL`, `VICTORY_VEHICLE_LOD_BIAS`;
//! each off without it): fewer and cheaper draws for the submitting thread.
//!
//! The title reads them from its own settings (`settings.xml` in its storage,
//! `advancedGraphics`: `lodScale`, `smallCullThreshold`, `vehicleLodBias`),
//! and the same values can be set there with no code at all
//! (with the title closed). These switches do it without touching the
//! title's files, for A/B runs and launch scripts: the places in
//! `CSettingsManager::ApplySettings` (+0x22434a0, game_scarlett_master.exe
//! 1.0.2.1, the function `crate::resolution` changes the output size in)
//! that copy each value from the live settings into the global the engine
//! reads are made to store the value asked for instead. Each place is
//! compared byte for byte first and left alone, said so, if it differs.
//!
//! The places and globals are ToLIManl/VIctory-Hydra's (ecbd78be7, "Stage
//! 14"); the code here is ours. What they did there (RTX 3060, Ryzen 5 5600X,
//! 1080p at 0.667 scale; self-reported, one PC, with other changes in the
//! same step): world draws 4,069 -> 2,674 a frame at 0.35 / 2.5 / 0.5, and
//! 2,369 with the preset of 0.25 / 3.5 / 1.5 and lower shadows; the median
//! 17.4 -> 21.7 fps. trustno1-coder/VIctory-NVIDIA#446 measured the
//! settings file route (RTX 3060, `lodScale` 1.0 -> 0.6 and `grassLod` 0.8
//! -> 0.4 with three effects off): 5,945 draws / 172 ms -> 4,212 / 125 ms at
//! one spot.
//!
//! The title does not leave the scale there: something stores 1.0 into it
//! later (its LOD start-up, +0x1df5040, does; seen once, some 40 s into a
//! run), while the distance made of it stays. So [`apply_asked`] also keeps
//! the globals at what was asked for the rest of the run ([`hold`]).
//!
//! What the picture loses: `lodScale` sets the distance to which the
//! detailed models are drawn, `clamp(lodScale, 0, 1) * 950 + 50` metres
//! (our settings file holds 1.0, 1,000 m; 0.35 is 382 m), so lower-detail
//! models and their pop come nearer. `smallCullThreshold` (1.0 as the title
//! ships) culls small objects sooner the higher it is. `vehicleLodBias`
//! (0.0) picks lower vehicle models the higher it is.

#[cfg(windows)]
use crate::frame_rate::Patched;
use crate::resolution::Site;

/// The global the engine reads the world LOD scale from; written by
/// [`LOD_SCALE`], then turned into a distance (`clamp(s, 0, 1) * 950 + 50`
/// into +0x6b520b0) by the call that follows it (+0x5edebc0), from `xmm0`.
pub(crate) const LOD_SCALE_GLOBAL: usize = 0xa15e200;
/// The distance detailed models reach, in metres, made of it ([`LOD_SCALE`]).
pub(crate) const LOD_METRES_GLOBAL: usize = 0x6b520b0;
/// The small-object cull threshold's global ([`SMALL_CULL`]).
pub(crate) const SMALL_CULL_GLOBAL: usize = 0x684984c;
/// The vehicle LOD bias's global, stored by its setter +0x5eef340 (`vmovss
/// [+0x8fe0850], xmm0; ret`), which [`VEHICLE_LOD_BIAS`] calls.
pub(crate) const VEHICLE_LOD_BIAS_GLOBAL: usize = 0x8fe0850;
#[cfg(test)]
pub(crate) const VEHICLE_LOD_BIAS_SETTER: usize = 0x5eef340;

/// +0x224360a: `vmovss xmm0, [rsi+0xd4]` (the settings' `lodScale`) ;
/// `vmovss [+0xa15e200], xmm0`.
pub(crate) const LOD_SCALE: Site = Site {
    at: 0x224360a,
    what: "world LOD scale",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x86, 0xd4, 0x00, 0x00, 0x00, // vmovss xmm0, [rsi+0xd4]
        0xc5, 0xfa, 0x11, 0x05, 0xe6, 0xab, 0xf1, 0x07, // vmovss [rip+0x7f1abe6], xmm0
    ],
};

/// +0x2243651: `vmovss xmm0, [rsi+0x10c]` (`smallCullThreshold`) ;
/// `vmovss [+0x684984c], xmm0`.
pub(crate) const SMALL_CULL: Site = Site {
    at: 0x2243651,
    what: "small-object cull threshold",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x86, 0x0c, 0x01, 0x00, 0x00, // vmovss xmm0, [rsi+0x10c]
        0xc5, 0xfa, 0x11, 0x05, 0xeb, 0x61, 0x60, 0x04, // vmovss [rip+0x46061eb], xmm0
    ],
};

/// +0x2243720: `vmovss xmm0, [rsi+0x184]` (`vehicleLodBias`) ; `call
/// +0x5eef340`.
pub(crate) const VEHICLE_LOD_BIAS: Site = Site {
    at: 0x2243720,
    what: "vehicle LOD bias",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x86, 0x84, 0x01, 0x00, 0x00, // vmovss xmm0, [rsi+0x184]
        0xe8, 0x13, 0xbc, 0xca, 0x03, // call +0x5eef340
    ],
};

/// +0x1ce8bb0: `GetShadowMapResolution` tier-table lookup (`[1536, 1280, 2048, 4096]`).
pub(crate) const SHADOW_RES: Site = Site {
    at: 0x1ce8bb0,
    what: "shadow map resolution",
    bytes: &[
        0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0xbe, 0x00, 0x04, 0x00, 0x00, 0x83, 0xfa, 0x03,
        0x77, 0x0d, 0x89, 0xd0, 0x4c, 0x8d, 0x15, 0x2e, 0x64, 0x6f, 0x04, 0x41, 0x8b, 0x34, 0x82,
        0x48, 0x8b, 0x7c, 0x24, 0x60,
    ],
};

/// +0x5705b63: active shadow cascade count (`dword_1484DCE38 = 4`).
pub(crate) const SHADOW_CASCADE_COUNT: Site = Site {
    at: 0x5705b63,
    what: "shadow cascade count",
    bytes: &[0xc7, 0x05, 0xcb, 0x72, 0xdd, 0x02, 0x04, 0x00, 0x00, 0x00],
};

/// +0x5ad09fd: extended shadow distance (`[rsi+0x1c4]`).
pub(crate) const SHADOW_DIST_EXT: Site = Site {
    at: 0x5ad09fd,
    what: "extended shadow distance",
    bytes: &[0xc5, 0xfa, 0x10, 0x86, 0xc4, 0x01, 0x00, 0x00],
};

/// +0x5ad0a66: 4-cascade shadow distance scale (`[rsi+0xbc]`).
pub(crate) const SHADOW_DIST_CASCADES: Site = Site {
    at: 0x5ad0a66,
    what: "4-cascade shadow distance",
    bytes: &[0xc5, 0xfa, 0x10, 0x86, 0xbc, 0x00, 0x00, 0x00],
};

/// +0x22436f4: `shadowGrassShadows` (`[rsi+0x154]`) -> `+0x58cb810`.
pub(crate) const SHADOW_GRASS_CALL: Site = Site {
    at: 0x22436f4,
    what: "grass shadows quality",
    bytes: &[
        0x8b, 0x8e, 0x54, 0x01, 0x00, 0x00, 0xe8, 0x11, 0x81, 0x68, 0x03,
    ],
};

/// +0x5ad0a73: `shadowAlphaTintedShadows` & `shadowParticleShadows`.
pub(crate) const SHADOW_ALPHA_PARTICLE: Site = Site {
    at: 0x5ad0a73,
    what: "alpha-tinted & particle shadows",
    bytes: &[
        0x8a, 0x8e, 0x50, 0x01, 0x00, 0x00, 0xe8, 0xf2, 0x4e, 0x53, 0xfa, 0x88, 0x05, 0xa1, 0xc3,
        0xa0, 0x02, 0x45, 0x31, 0xc9, 0x8a, 0x86, 0x59, 0x01, 0x00, 0x00, 0x88, 0x05, 0xa1, 0xc3,
        0xa0, 0x02,
    ],
};

/// +0x1c9bea0: volumetric/reflection map resolution setter (128px / 7 mips when `setg al` NOP'd).
pub(crate) const VOLUMETRIC_RES: Site = Site {
    at: 0x1c9bea0,
    what: "volumetric/reflection map resolution",
    bytes: &[
        0x31, 0xc0, 0x85, 0xc9, 0xb9, 0x80, 0x00, 0x00, 0x00, 0xc6, 0x05, 0xc4, 0x8b, 0x8b, 0x06,
        0x01, 0x0f, 0x9f, 0xc0, 0xc4, 0xe2, 0x79, 0xf7, 0xc9, 0x89, 0x05, 0x82, 0x57, 0x8b, 0x06,
        0x83, 0xc0, 0x07, 0x89, 0x0d, 0x61, 0x57, 0x8b, 0x06, 0x89, 0x05, 0x5f, 0x57, 0x8b, 0x06,
        0xc3,
    ],
};

/// +0x22436c7: `volumetricsRaymarchQuality` (`[rsi+0x194]`).
pub(crate) const VOL_RAYMARCH_CALL: Site = Site {
    at: 0x22436c7,
    what: "volumetrics raymarch quality",
    bytes: &[
        0x8b, 0x8e, 0x94, 0x01, 0x00, 0x00, 0xc5, 0xf8, 0x77, 0xe8, 0xcb, 0x44, 0xc9, 0x03,
    ],
};

/// +0x22436d5: `volumetricsLightingQuality` (`[rsi+0x190]`).
pub(crate) const VOL_LIGHT_CALL: Site = Site {
    at: 0x22436d5,
    what: "volumetrics lighting quality",
    bytes: &[
        0x8b, 0x8e, 0x90, 0x01, 0x00, 0x00, 0xe8, 0xd0, 0x44, 0xc9, 0x03,
    ],
};

/// +0x22436e9: `treeTessellationEnabled` (`[rsi+0x17c]`).
pub(crate) const TREE_TESS_CALL: Site = Site {
    at: 0x22436e9,
    what: "tree tessellation",
    bytes: &[
        0x8a, 0x8e, 0x7c, 0x01, 0x00, 0x00, 0xe8, 0x8c, 0x82, 0xc7, 0x03,
    ],
};

/// +0x22436ff: `treeQuality` primary (`[rsi+0x178]`).
pub(crate) const TREE_QUAL_1_CALL: Site = Site {
    at: 0x22436ff,
    what: "tree quality (primary)",
    bytes: &[
        0x8b, 0x8e, 0x78, 0x01, 0x00, 0x00, 0xe8, 0x66, 0x41, 0xc7, 0x03,
    ],
};

/// +0x2243715: `treeQuality` secondary (`[rsi+0x178]`).
pub(crate) const TREE_QUAL_2_CALL: Site = Site {
    at: 0x2243715,
    what: "tree quality (secondary)",
    bytes: &[
        0x8b, 0x8e, 0x78, 0x01, 0x00, 0x00, 0xe8, 0x70, 0x82, 0xc7, 0x03,
    ],
};

/// +0x224370a: foliage distance tier (`[rsi+0x180]`).
pub(crate) const FOLIAGE_LOD_TIER: Site = Site {
    at: 0x224370a,
    what: "foliage distance tier",
    bytes: &[
        0x8b, 0x8e, 0x80, 0x01, 0x00, 0x00, 0xe8, 0xbb, 0x41, 0xc7, 0x03,
    ],
};

/// +0x2243738: `tessellation` & `deepsurfaceQuality` (`[rsi+0x80]`, `[rsi+0xb8]`).
pub(crate) const TESS_DEEPSURF_CALL: Site = Site {
    at: 0x2243738,
    what: "tessellation & deepsurface quality",
    bytes: &[
        0x8b, 0x8e, 0x80, 0x00, 0x00, 0x00, 0x8b, 0x96, 0xb8, 0x00, 0x00, 0x00, 0xe8, 0xb7, 0x42,
        0x3c, 0x00,
    ],
};

/// +0x2243767: subsystem iteration-count tier (`[rsi+0x60]`, `[rsi+0xd0]`) -> `+0x59d8fc0`.
pub(crate) const SUBSYSTEM_ITER_TIER: Site = Site {
    at: 0x2243767,
    what: "subsystem iteration-count tier",
    bytes: &[
        0x8b, 0x4e, 0x60, 0x8b, 0x96, 0xd0, 0x00, 0x00, 0x00, 0xe8, 0x4b, 0x58, 0x79, 0x03,
    ],
};

const WORLD_LOD_TABLE_RVA: usize = 0x7453e24;

/// +0x4fd06cb: squared world LOD0/LOD1/LOD2 distance multiplier.
pub(crate) const WORLD_LOD_DIST_SCALE: Site = Site {
    at: 0x4fd06cb,
    what: "world LOD distance scale",
    bytes: &[
        0xc5, 0xfa, 0x10, 0x0d, 0x51, 0x37, 0x48, 0x02, 0x48, 0x8b, 0x07, 0xc5, 0xf2, 0x59, 0xc9,
        0xc5, 0xf2, 0x59, 0xc8, 0xc5, 0xfa, 0x11, 0x08, 0xc5, 0xfa, 0x10, 0x0d, 0x3e, 0x37, 0x48,
        0x02, 0xc5, 0xf2, 0x59, 0xc9, 0xc5, 0xf2, 0x59, 0xc8, 0xc5, 0xfa, 0x11, 0x48, 0x04, 0xc5,
        0xfa, 0x10, 0x0d, 0x2d, 0x37, 0x48, 0x02, 0xc5, 0xf2, 0x59, 0xc9, 0xc5, 0xf2, 0x59, 0xc0,
        0xc5, 0xfa, 0x11, 0x40, 0x08,
    ],
};

/// `rel32` from the end of an instruction at image offset `next` to `to`.
fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`LOD_SCALE`] (16 bytes): `mov eax, scale ; mov
/// [+0xa15e200], eax ; vmovd xmm0, eax ; nop`, so the call after it is
/// handed the same value in `xmm0`.
pub(crate) fn lod_scale_code(scale: f32) -> Vec<u8> {
    let mut c = vec![0xb8];
    c.extend(scale.to_bits().to_le_bytes());
    c.extend([0x89, 0x05]);
    c.extend(rel(LOD_SCALE_GLOBAL, LOD_SCALE.at + c.len() + 4));
    c.extend([0xc5, 0xf9, 0x6e, 0xc0, 0x90]);
    c
}

/// `mov dword [rip+d], value` storing to `global` from an instruction at
/// `at`, padded with `nop` to `len` bytes.
fn store_code(at: usize, global: usize, value: f32, len: usize) -> Vec<u8> {
    let mut c = vec![0xc7, 0x05];
    // (The displacement counts from the end of the instruction, past its
    // four bytes of value.)
    c.extend(rel(global, at + c.len() + 8));
    c.extend(value.to_bits().to_le_bytes());
    c.resize(len, 0x90);
    c
}

/// What goes at [`SMALL_CULL`] (16 bytes): the threshold stored to its
/// global.
pub(crate) fn small_cull_code(threshold: f32) -> Vec<u8> {
    store_code(
        SMALL_CULL.at,
        SMALL_CULL_GLOBAL,
        threshold,
        SMALL_CULL.bytes.len(),
    )
}

/// What goes at [`VEHICLE_LOD_BIAS`] (13 bytes): the bias stored to the
/// global its setter writes, the setter not called.
pub(crate) fn vehicle_lod_bias_code(bias: f32) -> Vec<u8> {
    store_code(
        VEHICLE_LOD_BIAS.at,
        VEHICLE_LOD_BIAS_GLOBAL,
        bias,
        VEHICLE_LOD_BIAS.bytes.len(),
    )
}

/// A number in `range`; unset, empty, `0` or `off` is `None` (the title's
/// own value), as is anything else (said why).
fn asked(var: &str, range: std::ops::RangeInclusive<f32>) -> Option<f32> {
    let spec = std::env::var(var).ok()?;
    let value = parse(&spec, range.clone());
    if value.is_none() && !is_off(&spec) {
        eprintln!(
            "VIctory: {var}={spec}: expected {} to {}, or 0/off for the title's own",
            range.start(),
            range.end()
        );
    }
    value
}

fn is_off(spec: &str) -> bool {
    let s = spec.trim();
    s.is_empty() || s == "0" || s.eq_ignore_ascii_case("off")
}

pub(crate) fn parse(spec: &str, range: std::ops::RangeInclusive<f32>) -> Option<f32> {
    if is_off(spec) {
        return None;
    }
    spec.trim()
        .parse::<f32>()
        .ok()
        .filter(|v| v.is_finite() && *v != 0.0 && range.contains(v))
}

/// `VICTORY_LOD_SCALE=<s>`, 0.05 to 1.0 (Hydra's preset: 0.35, then 0.25).
pub(crate) fn asked_lod_scale() -> Option<f32> {
    asked("VICTORY_LOD_SCALE", 0.05..=1.0)
}

/// `VICTORY_SMALL_CULL=<t>`, 0.25 to 128 (the title's own 1.0; Hydra's
/// preset: 2.5, then 3.5).
pub(crate) fn asked_small_cull() -> Option<f32> {
    asked("VICTORY_SMALL_CULL", 0.25..=128.0)
}

/// `VICTORY_VEHICLE_LOD_BIAS=<b>`, -2 to 4 (the title's own 0.0; Hydra's
/// preset: 0.5, then 1.5).
pub(crate) fn asked_vehicle_lod_bias() -> Option<f32> {
    asked("VICTORY_VEHICLE_LOD_BIAS", -2.0..=4.0)
}

/// Keeps `held` (globals by their offsets, and their values) at those values:
/// looked at twice a second, put back if the title stored another, and said
/// the first times.
#[cfg(windows)]
fn hold(base: usize, held: Vec<(usize, f32)>) {
    let spawned = std::thread::Builder::new()
        .name("victory-lod".into())
        .spawn(move || {
            let mut said = 0;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(500));
                for &(offset, value) in &held {
                    let at = (base + offset) as *mut u32;
                    // SAFETY: an aligned global in the data of the title's
                    // image, which stays mapped; the title reads and writes
                    // it with plain 32-bit loads and stores as well.
                    let was = f32::from_bits(unsafe { at.read_volatile() });
                    if was == value {
                        continue;
                    }
                    // SAFETY: as above.
                    unsafe { at.write_volatile(value.to_bits()) };
                    if said < 16 {
                        said += 1;
                        tracing::info!(
                            global = format_args!("{offset:#x}"),
                            was,
                            now = value,
                            "detail: put back to what was asked"
                        );
                    }
                }
            }
        });
    if let Err(e) = spawned {
        tracing::warn!(error = %e, "detail: no thread to keep the values asked for");
    }
}

/// What a switch asks: the place, its code, its value for the log, and the
/// globals kept at their values.
#[cfg(windows)]
type Asked = (&'static Site, Vec<u8>, String, Vec<(usize, f32)>);

/// Applies what the switches ask for, and keeps it so ([`hold`]); a line
/// each in the log and on standard output.
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and no thread runs its
/// code yet.
#[cfg(windows)]
pub unsafe fn apply_asked(base: usize, size: usize) {
    let mut asked: Vec<Asked> = Vec::new();
    if let Some(s) = asked_lod_scale() {
        let metres = s.clamp(0.0, 1.0) * 950.0 + 50.0;
        asked.push((
            &LOD_SCALE,
            lod_scale_code(s),
            format!("{s} ({metres:.0} m)"),
            vec![(LOD_SCALE_GLOBAL, s), (LOD_METRES_GLOBAL, metres)],
        ));
    }
    if let Some(t) = asked_small_cull() {
        asked.push((
            &SMALL_CULL,
            small_cull_code(t),
            format!("{t}"),
            vec![(SMALL_CULL_GLOBAL, t)],
        ));
    }
    if let Some(b) = asked_vehicle_lod_bias() {
        asked.push((
            &VEHICLE_LOD_BIAS,
            vehicle_lod_bias_code(b),
            format!("{b}"),
            vec![(VEHICLE_LOD_BIAS_GLOBAL, b)],
        ));
    }
    if let Ok(spec) = std::env::var("VICTORY_LOW_SHADOWS") {
        let s = spec.trim().to_ascii_lowercase();
        let mut code = SHADOW_RES.bytes.to_vec();
        let label = match s.as_str() {
            "512" | "micro" => {
                code[7..12].copy_from_slice(&[0xbe, 0x00, 0x02, 0x00, 0x00]);
                code[12..19].copy_from_slice(&[0xba, 0x01, 0x00, 0x00, 0x00, 0xeb, 0x0b]);
                Some("512px")
            }
            "768" => {
                code[7..12].copy_from_slice(&[0xbe, 0x00, 0x03, 0x00, 0x00]);
                code[12..19].copy_from_slice(&[0xba, 0x01, 0x00, 0x00, 0x00, 0xeb, 0x0b]);
                Some("768px")
            }
            "2" | "1024" | "ultra" => {
                code[12..19].copy_from_slice(&[0xba, 0x01, 0x00, 0x00, 0x00, 0xeb, 0x0b]);
                Some("1024px")
            }
            "1" | "1280" | "low" => {
                code[12..19].copy_from_slice(&[0xba, 0x01, 0x00, 0x00, 0x00, 0x89, 0xd0]);
                Some("1280px")
            }
            "1536" | "med" => {
                code[12..19].copy_from_slice(&[0xba, 0x00, 0x00, 0x00, 0x00, 0x89, 0xd0]);
                Some("1536px")
            }
            "2048" | "high" => {
                code[12..19].copy_from_slice(&[0xba, 0x02, 0x00, 0x00, 0x00, 0x89, 0xd0]);
                Some("2048px")
            }
            _ => None,
        };
        if let Some(label) = label {
            asked.push((&SHADOW_RES, code, label.to_owned(), Vec::new()));
        }
    }
    if let Some(cascades) = std::env::var("VICTORY_SHADOW_CASCADES")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .filter(|&c| (1..=3).contains(&c))
    {
        let mut code = SHADOW_CASCADE_COUNT.bytes.to_vec();
        code[6..10].copy_from_slice(&cascades.to_le_bytes());
        asked.push((
            &SHADOW_CASCADE_COUNT,
            code,
            format!("{cascades}"),
            Vec::new(),
        ));
    }
    if std::env::var("VICTORY_SHADOW_DIST").ok().is_some_and(|s| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "low" | "min" | "off"
        )
    }) {
        let zero_xmm0 = vec![0xc5, 0xf8, 0x57, 0xc0, 0x90, 0x90, 0x90, 0x90];
        asked.push((
            &SHADOW_DIST_EXT,
            zero_xmm0.clone(),
            "min".into(),
            Vec::new(),
        ));
        asked.push((&SHADOW_DIST_CASCADES, zero_xmm0, "min".into(), Vec::new()));
    }
    let ecx_imm = |site: &Site, tier: u32| -> Vec<u8> {
        let mut c = site.bytes.to_vec();
        c[0] = 0xb9;
        c[1..5].copy_from_slice(&tier.to_le_bytes());
        c[5] = 0x90;
        c
    };
    if std::env::var("VICTORY_GRASS_SHADOWS")
        .ok()
        .is_some_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "low" | "false"
            )
        })
    {
        asked.push((
            &SHADOW_GRASS_CALL,
            ecx_imm(&SHADOW_GRASS_CALL, 0),
            "off".into(),
            Vec::new(),
        ));
    }
    if std::env::var("VICTORY_SHADOW_EXTRAS")
        .ok()
        .is_some_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false"
            )
        })
    {
        let mut code = SHADOW_ALPHA_PARTICLE.bytes.to_vec();
        code[0..6].copy_from_slice(&[0xb1, 0x00, 0x90, 0x90, 0x90, 0x90]);
        code[20..26].copy_from_slice(&[0xb0, 0x00, 0x90, 0x90, 0x90, 0x90]);
        asked.push((&SHADOW_ALPHA_PARTICLE, code, "off".into(), Vec::new()));
    }
    if std::env::var("VICTORY_LOW_VOLUMETRIC")
        .ok()
        .is_some_and(|s| {
            matches!(
                s.trim().to_ascii_lowercase().as_str(),
                "1" | "on" | "low" | "128"
            )
        })
    {
        let mut code = VOLUMETRIC_RES.bytes.to_vec();
        code[16..19].copy_from_slice(&[0x90, 0x90, 0x90]);
        asked.push((&VOLUMETRIC_RES, code, "128px/7mips".into(), Vec::new()));
    }
    if let Some(tier) = std::env::var("VICTORY_VOLUMETRIC_QUALITY")
        .ok()
        .and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
            "0" | "low" => Some(0u32),
            "1" | "med" => Some(1),
            "2" | "high" => Some(2),
            "3" | "ultra" => Some(3),
            _ => None,
        })
    {
        asked.push((
            &VOL_RAYMARCH_CALL,
            ecx_imm(&VOL_RAYMARCH_CALL, tier),
            format!("{tier}"),
            Vec::new(),
        ));
        asked.push((
            &VOL_LIGHT_CALL,
            ecx_imm(&VOL_LIGHT_CALL, tier),
            format!("{tier}"),
            Vec::new(),
        ));
    }
    if std::env::var("VICTORY_TREE_TESS").ok().is_some_and(|s| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false"
        )
    }) {
        let mut code = TREE_TESS_CALL.bytes.to_vec();
        code[0..6].copy_from_slice(&[0xb1, 0x00, 0x90, 0x90, 0x90, 0x90]);
        asked.push((&TREE_TESS_CALL, code, "off".into(), Vec::new()));
    }
    if let Some(tier) = std::env::var("VICTORY_TREE_QUALITY").ok().and_then(|s| {
        match s.trim().to_ascii_lowercase().as_str() {
            "0" | "low" => Some(0u32),
            "1" | "med" => Some(1),
            "2" | "high" => Some(2),
            "3" | "ultra" => Some(3),
            _ => None,
        }
    }) {
        asked.push((
            &TREE_QUAL_1_CALL,
            ecx_imm(&TREE_QUAL_1_CALL, tier),
            format!("{tier}"),
            Vec::new(),
        ));
        asked.push((
            &TREE_QUAL_2_CALL,
            ecx_imm(&TREE_QUAL_2_CALL, tier),
            format!("{tier}"),
            Vec::new(),
        ));
    }
    if std::env::var("VICTORY_FOLIAGE_TIER")
        .ok()
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "low" | "off"))
    {
        asked.push((
            &FOLIAGE_LOD_TIER,
            ecx_imm(&FOLIAGE_LOD_TIER, 0),
            "0".into(),
            Vec::new(),
        ));
    }
    if std::env::var("VICTORY_TESS_LOW").ok().is_some_and(|s| {
        matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "low" | "true"
        )
    }) {
        let mut code = TESS_DEEPSURF_CALL.bytes.to_vec();
        code[0..6].copy_from_slice(&[0xb9, 0x00, 0x00, 0x00, 0x00, 0x90]);
        code[6..12].copy_from_slice(&[0xba, 0x00, 0x00, 0x00, 0x00, 0x90]);
        asked.push((&TESS_DEEPSURF_CALL, code, "low".into(), Vec::new()));
    }
    if std::env::var("VICTORY_ITER_TIER")
        .ok()
        .is_some_and(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "low" | "off"))
    {
        let mut code = SUBSYSTEM_ITER_TIER.bytes.to_vec();
        code[0..9].copy_from_slice(&[0x31, 0xc9, 0x31, 0xd2, 0x90, 0x90, 0x90, 0x90, 0x90]);
        asked.push((&SUBSYSTEM_ITER_TIER, code, "0".into(), Vec::new()));
    }
    if let Some(scale) = std::env::var("VICTORY_WORLD_DIST_SCALE")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|s| s.is_finite() && (0.05..=1.0).contains(s))
    {
        let table_disp =
            (WORLD_LOD_TABLE_RVA as i64 - (WORLD_LOD_DIST_SCALE.at + 26) as i64) as i32;
        let scale_sq = scale * scale;
        let mut code = Vec::with_capacity(WORLD_LOD_DIST_SCALE.bytes.len());
        code.push(0xb8);
        code.extend_from_slice(&scale_sq.to_bits().to_le_bytes());
        code.extend_from_slice(&[0xc5, 0xf9, 0x6e, 0xc8]);
        code.extend_from_slice(&[0xc5, 0xfa, 0x59, 0xc1]);
        code.extend_from_slice(&[0xc5, 0xf8, 0xc6, 0xc0, 0x00]);
        code.extend_from_slice(&[0xc5, 0xf8, 0x10, 0x0d]);
        code.extend_from_slice(&table_disp.to_le_bytes());
        code.extend_from_slice(&[0xc5, 0xf0, 0x59, 0xc9]);
        code.extend_from_slice(&[0xc5, 0xf0, 0x59, 0xc8]);
        code.extend_from_slice(&[0x48, 0x8b, 0x07]);
        code.extend_from_slice(&[0xc5, 0xf8, 0x13, 0x08]);
        code.extend_from_slice(&[0xc4, 0xe3, 0x79, 0x17, 0x48, 0x08, 0x02]);
        code.resize(WORLD_LOD_DIST_SCALE.bytes.len(), 0x90);
        asked.push((
            &WORLD_LOD_DIST_SCALE,
            code,
            format!("{scale:.2}"),
            Vec::new(),
        ));
    }
    let mut held = Vec::new();
    for (site, code, value, globals) in asked {
        // SAFETY: the caller's promise.
        let done = unsafe { crate::resolution::write(base, size, site, &code) };
        let offset = format!("{:#x}", site.at);
        match done {
            Patched::Done => {
                tracing::info!(site = %offset, what = site.what, value, "detail: patched")
            }
            Patched::Differs => {
                tracing::warn!(site = %offset, what = site.what, "detail: not patched, the title's bytes there are not the ones expected (another build?)")
            }
            Patched::Failed(why) => {
                tracing::warn!(site = %offset, what = site.what, why, "detail: not patched")
            }
        }
        println!(
            "detail: {} ({value}) at title+{offset}: {done:?}",
            site.what
        );
        // (Only in the build whose code writes these globals.)
        if done == Patched::Done {
            held.extend(globals);
        }
    }
    if !held.is_empty() {
        hold(base, held);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the `rel32` ending at `end` of `code` placed at `at` points.
    fn target(at: usize, code: &[u8], end: usize) -> usize {
        (at as i64
            + end as i64
            + i64::from(i32::from_le_bytes(code[end - 4..end].try_into().unwrap())))
            as usize
    }

    #[test]
    fn the_places_are_the_titles_reads_of_its_settings() {
        // Each stores (or calls) where the module says.
        assert_eq!(target(LOD_SCALE.at, LOD_SCALE.bytes, 16), LOD_SCALE_GLOBAL);
        assert_eq!(
            target(SMALL_CULL.at, SMALL_CULL.bytes, 16),
            SMALL_CULL_GLOBAL
        );
        assert_eq!(
            target(VEHICLE_LOD_BIAS.at, VEHICLE_LOD_BIAS.bytes, 13),
            VEHICLE_LOD_BIAS_SETTER
        );
        // Inside ApplySettings, after the output size block `crate::resolution` changes.
        let output_end = crate::resolution::OUTPUT.at + crate::resolution::OUTPUT.bytes.len();
        assert!(
            [LOD_SCALE.at, SMALL_CULL.at, VEHICLE_LOD_BIAS.at]
                .iter()
                .all(|&at| at >= output_end)
        );
    }

    #[test]
    fn the_codes_store_the_value_where_the_title_did() {
        let lod = lod_scale_code(0.35);
        assert_eq!(lod.len(), LOD_SCALE.bytes.len());
        assert_eq!(lod[0], 0xb8);
        assert_eq!(
            f32::from_bits(u32::from_le_bytes(lod[1..5].try_into().unwrap())),
            0.35
        );
        assert_eq!(lod[5..7], [0x89, 0x05]);
        assert_eq!(target(LOD_SCALE.at, &lod, 11), LOD_SCALE_GLOBAL);
        assert_eq!(
            lod[11..],
            [0xc5, 0xf9, 0x6e, 0xc0, 0x90],
            "vmovd xmm0, eax ; nop"
        );

        for (site, global, code) in [
            (&SMALL_CULL, SMALL_CULL_GLOBAL, small_cull_code(2.5)),
            (
                &VEHICLE_LOD_BIAS,
                VEHICLE_LOD_BIAS_GLOBAL,
                vehicle_lod_bias_code(-0.5),
            ),
        ] {
            assert_eq!(code.len(), site.bytes.len());
            assert_eq!(code[..2], [0xc7, 0x05], "mov dword [rip+d], imm32");
            // The displacement counts from the end of the 10-byte instruction.
            let disp = i32::from_le_bytes(code[2..6].try_into().unwrap());
            assert_eq!((site.at as i64 + 10 + i64::from(disp)) as usize, global);
            assert!(code[10..].iter().all(|&b| b == 0x90));
        }
        assert_eq!(
            f32::from_bits(u32::from_le_bytes(
                small_cull_code(2.5)[6..10].try_into().unwrap()
            )),
            2.5
        );
        assert_eq!(
            f32::from_bits(u32::from_le_bytes(
                vehicle_lod_bias_code(-0.5)[6..10].try_into().unwrap()
            )),
            -0.5
        );
    }

    #[test]
    fn switches_parse() {
        assert_eq!(parse("0.35", 0.05..=1.0), Some(0.35));
        assert_eq!(parse(" 1 ", 0.05..=1.0), Some(1.0));
        assert_eq!(parse("0", 0.05..=1.0), None);
        assert_eq!(parse("off", 0.05..=1.0), None);
        assert_eq!(parse("", 0.05..=1.0), None);
        assert_eq!(parse("1.5", 0.05..=1.0), None);
        assert_eq!(parse("0.01", 0.05..=1.0), None);
        assert_eq!(parse("nan", 0.05..=1.0), None);
        assert_eq!(parse("-0.5", -2.0..=4.0), Some(-0.5));
        assert_eq!(parse("3.5", 0.25..=16.0), Some(3.5));
    }
}
