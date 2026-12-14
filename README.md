# VIctory xmem

[VIctory](https://github.com/Marvisak/VIctory) on Linux with an AMD card.
A patched RADV maps the title's memory straight into the GPU, the way the
console shares it, so nothing is copied back and forth every frame.

No game files in here. Bring your own dump.

## Intel Arc

Based on [lobomfz/VIctory-xmem](https://github.com/lobomfz/VIctory-xmem)
(see Credits). This repo gets VIctory running on Intel Arc (Xe2, the `xe` kernel driver and
Mesa's ANV). It runs and is playable, but slowly, and **help is wanted**,
especially from people who know ANV, the Intel compiler or the `xe` kernel
driver. `./run.sh` detects the Intel card and sets everything below itself.

### Status (2026-12-14)

Tested on one machine: Arc B580 12 GB, i5-12600KF, 32 GB RAM, CachyOS
(kernel 7.3), Hyprland, Mesa 26.3 with `patches/mesa.patch`. Series X
profile, ray tracing on, frame times over a 2-minute gameplay window:

| Setup | Median frame | Frames over 200 ms |
|-------|--------------|--------------------|
| 1920x1080 output, render 1280x720 | 96–101 ms (~10 fps) | 4–6% |
| Same, native hardware ray tracing (branch `intel-native-rt`, `VICTORY_RT_NATIVE_ONLY=1`) | 83–96 ms | 2–27% (varies run to run) |

The card is ~99% busy, mostly with the title's compute work.

### What's different on Intel

- **ANV, `patches/mesa.patch`:** title memory mapped into the GPU (`anv_um.c`,
  slab BOs with GPU copies for moves); joined robust storage-buffer loads
  (`ANV_SSBO_NO_WRAP`); one shared compute scratch BO (`ANV_VUM_SCRATCH_SHARE`,
  saves ~155 MB of VRAM); a BO tally by kind (`ANV_VUM_BO_TALLY=<s>`, off by
  default).
- **Translator:** wave64 programs on the 32-lane hardware, plus a set of
  Intel-tuned rewrites that are on by default on Intel:
  `VICTORY_WAVE_IDIOM_FIRST`, `EXACT_LANE_SPLITS`, `GUARD_RAW_TYPED`,
  `SRV_STRUCT_GUARD`, `SKIP_CBV_TABLE`, `COALESCE_STORES`, `MIN_LDS_MEETINGS`,
  `RAW_TYPED_SRV`, `FAST_PERM`, `ELIM_DEAD_GUARDS` and `BVH_OPT` (set any to 0
  to turn it off).
- **Memory:** no colour compression (`INTEL_DEBUG=noccs`; compressed images
  must stay in VRAM on Xe2, and with the card full the driver refused render
  targets), no title-memory paging (`VICTORY_PAGES=0`).
- **Output:** 2560x1440 with render scale 0.5 (a 1280x720 render).
  1440p at the title's own 2/3 scale ran 5–6 fps.

### Where help is wanted

1. **`xe` moves GPU-mapped system memory out while RAM is free.** The biggest
   source of long frames: the kernel's xe shrinker writes 1–2.5 GB of the
   game's system-memory (TT) buffers out to shmem and reads them back 1–2 s
   later, with 4–10 GB of RAM free. Frames over 500 ms cluster around these
   moves. Suspected cause: kswapd woken by high-order allocations on a
   fragmented system (`vm.compaction_proactiveness=0` here); untested.
2. **12 GB is tight.** The game uses ~10.5 GB of VRAM, ~1.4 GB of which is
   ANV's own (817 MB of live shader binaries, scratch, state pools). Native
   ray tracing sometimes loses the device to `execbuf` ENOMEM while loading,
   and when VRAM runs short the title's render targets are refused (broken
   lighting).
3. **Ray queries:** ANV spills every ray query when a shader uses more than
   one. Native RT shares one query to avoid that.
4. **Compiler spills:** `CS_ScreenProbes_ActivateRays` needs 64 KB of scratch
   per thread (a 74,600-instruction unrolled program, ~0.9 ms a frame);
   18 more compute programs need 32 KB.
5. **Testers** on other Arc cards (A-series, B570, Lunar Lake / Battlemage
   iGPUs).

Open an issue with your card, kernel, Mesa version and a log from
`local/run/`.

## Status (2026-11-27)

About 44 fps at 1080p (Series X profile, ray tracing off) on the one machine
tested: Ryzen 9 5950X, 32 GB, RX 9070 XT, Arch, Wine 11.22.

## Run

```sh
./setup.sh
echo 'GAME=/path/to/your/dump' > run.conf
./run.sh shaders
./run.sh play
```

`setup.sh` fetches and builds Mesa, vkd3d-proton, a wineserver for your Wine,
the Windows SDK and VIctory itself. It names any tool it misses.
Saves, caches and logs stay in `local/`.

The first `play` prepares every pipeline from your dump before the game opens:
several minutes and about 6 GiB of cache. If you interrupt it, run `play` again
and it resumes.

Settings go after the mode, or in `run.conf`:

| Setting | Effect |
|---------|--------|
| `CONSOLE=series-s` | Series S profile |
| `VICTORY_OUTPUT=2560x1440` | Render size |
| `VICTORY_FULLSCREEN=1` | Borderless full screen |
| `VICTORY_FULLSCREEN_RES=2560x1440` | Its size, if not the screen's |
| `VICTORY_BVH_BUILDER=0` | No ray tracing |
| `VICTORY_BVH_HARDWARE=0` | Ray tracing without the card's own node test |
| `VICTORY_PAGES=0` | Title memory stays where it starts, RAM or card |
| `VICTORY_FSR_4K=performance` | FSR 4 to 4K, after `./setup.sh fsr4` |
| `VICTORY_SKIP_BINK=1` | Skip the title's movies that play once (logos, intro); `all` skips the looping menu backgrounds too (they stay dark). Off by default |
| `MUTE=1` | No sound |

## Patches

`patches/` holds what changes in Mesa, vkd3d-proton and Wine
(`<name>.<submodule>.patch`: in a submodule of it). Edit under
`deps/<name>`, rebuild with `./setup.sh <name>`, save with
`tools/patch.sh <name>`.

## Credits

[VIctory](https://github.com/Marvisak/VIctory) by Marvisak and contributors,
through [avatarmanz](https://github.com/avatarmanz/VIctory-7900XTX),
[fxceless](https://github.com/fxceless/victory-fork),
[DexNom](https://github.com/DexNom/VIctory),
[Belobug](https://github.com/Belobug/VIctory-Belobug-AMD),
[FQY55kai](https://github.com/FQY55kai/ZJOU-VICTORY),
[myokex](https://github.com/myokex/victory-amd),
[triippywhale](https://github.com/triippywhale/VIctory-7900XTX),
[trustno1-coder](https://github.com/trustno1-coder/VIctory-NVIDIA),
[PastiiJay](https://github.com/PastiiJay/klbf-lab), Geckomacabre,
cxy0072019-sketch and [gassy](https://codeberg.org/erry/coasting/src/branch/sex) for being a larper

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
