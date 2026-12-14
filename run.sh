#!/bin/bash
source "$(dirname "$(readlink -f "$0")")/env.sh"
mode=$1; shift
case "$mode" in
  shaders|warm|play|translate|replay) ;;
  *) echo "usage: run.sh shaders|warm|play|translate|replay [VAR=value...] (translate: SHADERS=<dir of containers>; replay: CAPTURE=<folder> REPLAY_ARGS='...')"; exit 1;;
esac
if [ ! -d "${GAME:-}" ]; then echo "no game: write GAME=/path/to/your/dump in $root/run.conf"; exit 1; fi
if [ -z "${EXE:-}" ]; then
  if [ -f "$root/target/x86_64-pc-windows-msvc/release/victory.exe" ]; then
    exe="$root/target/x86_64-pc-windows-msvc/release/victory.exe"
  else
    exe="$root/target/x86_64-pc-windows-msvc/diag/victory.exe"
  fi
else
  exe="$EXE"
fi
if [ ! -f "$exe" ] || [ ! -f "$VK_DRIVER_FILES" ]; then echo "not built yet: run $root/setup.sh"; exit 1; fi
for dev in /sys/bus/pci/devices/*; do
  if [ "$(cat "$dev/vendor")" = 0x1002 ] && [[ $(cat "$dev/class") = 0x03* ]]; then
    echo on | sudo -n tee "$dev/power/control" >/dev/null 2>&1
  fi
done
for k in $(env | grep -o '^VICTORY_[A-Z0-9_]*'); do unset "$k"; done
export VICTORY_BVH_BUILDER=1 VICTORY_BVH_IN_PLACE=1
if [ "$GPU_VENDOR" = intel ]; then
  # Paged title memory (VICTORY_PAGES=1) is safe and places more of the
  # GPU-hot pages on the card, but runs level with whole pools (6.05 vs 5.92
  # fps, runs 137-140): moves never settle and about a third of the hot pages
  # are under the watch and stay put. VICTORY_PAGES=still: paged, no moves.
  export VICTORY_PAGES=0
  # Compressed images must stay in VRAM on Xe2, so with the card full the
  # driver refused the title's render targets (broken lighting) or execs
  # failed with ENOMEM. Uncompressed, they can fall back to system memory.
  # VICTORY_CCS=1 keeps compression.
  if [ "${VICTORY_CCS:-0}" != 1 ]; then
    export INTEL_DEBUG="${INTEL_DEBUG:+$INTEL_DEBUG,}noccs"
  fi
  # B580, RT on: 2560x1440 ran 5-6 fps (median 194-258 ms), 1920x1080 8.3
  # (118 ms), 1280x720 no better (8.8, 119 ms); render scale 0.5 adds ~10%.
fi
mkdir -p "$state/cache" "$state/data" "$state/run" "$state/mesa-cache" "$state/vkd3d-cache"
export WINEDLLOVERRIDES='mmdevapi=b;d3d12,d3d12core,dxgi=n;d3dcompiler_47=n,b;winemenubuilder.exe=d'
export VICTORY_GAME_DIR=$(win "$GAME") VICTORY_CACHE_DIR=$(win "$state/cache") VICTORY_DATA_DIR=$(win "$state/data")
export VICTORY_DXC=$(win "$root/deps/dxc") VICTORY_DXIL=$(win "$root/deps/dxc/dxil.dll")
if [ -f "$root/deps/fsr4/amd_fidelityfx_upscaler_dx12.dll" ]; then
  export VICTORY_FIDELITYFX_DIR=$(win "$root/deps/fsr4") FSR4_UPGRADE=1
fi
export DISABLE_LSFGVK=1
unset MLFG_UPGRADE FSR_FG_WATERMARK || true
export RADV_PERFTEST="${RADV_PERFTEST:+$RADV_PERFTEST,}nosam"
if [ "${MUTE:-0}" = 1 ]; then source "$root/tools/mute.sh"; mute; fi
# Re-apply user overrides from run.conf (so VICTORY_* settings in run.conf stick),
# then apply explicit CLI VAR=value arguments on top.
if [ -f "$root/run.conf" ]; then
  set -a
  source "$root/run.conf"
  set +a
fi
for kv in "$@"; do case "$kv" in *=*) export "$kv";; esac; done
# Intel output: 2560x1440 by the user's choice (2026-12-14), the monitor's own
# size, so Hyprland can scan the fullscreen window out directly; rendered at
# 1280x720 (scale 0.5) as the 1080p default did. After the overrides above, so
# VICTORY_OUTPUT=1920x1080 given on the command line keeps the title's 2/3.
if [ "$GPU_VENDOR" = intel ]; then
  export VICTORY_OUTPUT=${VICTORY_OUTPUT:-2560x1440}
  if [ "$VICTORY_OUTPUT" = 2560x1440 ]; then
    export VICTORY_RENDER_SCALE=${VICTORY_RENDER_SCALE:-0.5}
  fi
fi
# Intel: robust storage-buffer loads may be joined (ANV_SSBO_NO_WRAP, patches/mesa.patch; about
# 5 ms a frame, runs nwr-*); ANV_SSBO_NO_WRAP=0 turns it off. The compiled pipelines differ, so
# the pipeline caches follow it unless ANV_VUM_CACHE_ID is given.
if [ "$GPU_VENDOR" = intel ] && [ "${ANV_SSBO_NO_WRAP:-1}" != 0 ]; then
  export ANV_SSBO_NO_WRAP=1
  if [ "$ANV_VUM_CACHE_ID" = um-1 ]; then export ANV_VUM_CACHE_ID=um-1-nw; fi
fi
# Intel: one shared 64 KB-a-thread scratch BO for every compute scratch request up to that size
# (ANV_VUM_SCRATCH_SHARE, patches/mesa.patch): 160 MB instead of 315 MB in six buckets, no
# slowdown seen (ab-hs2 vs ab-hb2); ANV_VUM_SCRATCH_SHARE=0 turns it off.
if [ "$GPU_VENDOR" = intel ] && [ "${ANV_VUM_SCRATCH_SHARE:-65536}" != 0 ]; then
  export ANV_VUM_SCRATCH_SHARE=${ANV_VUM_SCRATCH_SHARE:-65536}
fi
# Intel: the structure builder's memory goes through the L1 cache except where the console
# code asks for coherence (VICTORY_BVH_OPT, lower.rs; builder ~4x faster, about 3-9 ms a frame
# at matched draws, runs bvh-*); VICTORY_BVH_OPT=0 turns it off (its own shader cache).
if [ "$GPU_VENDOR" = intel ] && [ "${VICTORY_BVH_OPT:-1}" != 0 ]; then
  export VICTORY_BVH_OPT=1
fi
# Intel: wave64 programs on the 32-lane host (emit/mod.rs, runs agy-*, idiom-*, visual-bundle):
# allocation-idiom programs go to local waves first (VICTORY_WAVE_IDIOM_FIRST; fdd56d97 4.5 -> 1.5
# ms), v_readlane_b32 of a provably active lane skips the wave-wide split
# (VICTORY_EXACT_LANE_SPLITS; 5cf00dc3 3.0 -> 0.6 ms), and d16 typed UAV loads of raw half views
# get a uniform guard (VICTORY_GUARD_RAW_TYPED; 7de0f9db 0.74x). Each =0 turns it off; each
# keys its own shader cache. Descriptor records (lower.rs, runs ag4-*, visual-three): one
# struct-end bounds check per group of SRV s_buffer_loads (VICTORY_SRV_STRUCT_GUARD), no records
# table read for constant buffers (VICTORY_SKIP_CBV_TABLE), aligned dword stores joined
# (VICTORY_COALESCE_STORES); top-25 shaders 0.93x / 0.86x. Round 4 (runs r4-*, visual-r4,
# dark-a/b): split_lds barriers only at hazards (VICTORY_MIN_LDS_MEETINGS), raw half reads for
# 16-bit typed SRVs (VICTORY_RAW_TYPED_SRV), constant v_perm_b32 by shift (VICTORY_FAST_PERM),
# unobserved write-guard selects dropped (VICTORY_ELIM_DEAD_GUARDS); 1ea7e2db 0.81x, e4576c6e
# 0.82x, ~0.7 ms a frame; matched-view brightness 1.000 / 0.997 against off.
if [ "$GPU_VENDOR" = intel ]; then
  for v in VICTORY_WAVE_IDIOM_FIRST VICTORY_EXACT_LANE_SPLITS VICTORY_GUARD_RAW_TYPED \
           VICTORY_SRV_STRUCT_GUARD VICTORY_SKIP_CBV_TABLE VICTORY_COALESCE_STORES \
           VICTORY_MIN_LDS_MEETINGS VICTORY_RAW_TYPED_SRV VICTORY_FAST_PERM VICTORY_ELIM_DEAD_GUARDS; do
    if [ "$(printenv "$v")" != 0 ]; then export "$v=1"; fi
  done
fi
if [ "${VICTORY_NATIVE_COMPUTE:-}" = 1 ] && [ -z "${VICTORY_NATIVE_COMPUTE_ONLY:-}" ]; then
  export VICTORY_NATIVE_COMPUTE_ONLY=$(win "$root/config/native-compute.txt")
fi
avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
kept=$(sudo -n cat /sys/kernel/debug/ttm/page_pool 2>/dev/null | awk '/^total/{for(i=1;i<NF;i++) if($(i+1)=="of"){print int($i/256); exit}}')
avail=$((avail+${kept:-0}))
cap=$((avail-${KEEP_FREE:-8192}))
if (( cap < 2048 )); then
  if [ "$mode" != play ]; then echo "not enough free memory: $avail MiB available"; exit 1; fi
  cap=2048
fi
if [ ! -f /proc/self/fd/1 ]; then
  log=$state/run/$mode-$(date +%Y%m%d-%H%M%S).log
  ln -sfn "$log" "$state/run/last.log"
  exec > >(tee "$log") 2>&1
fi
echo "Runtime: ${PROTON_DIR:-$WINE_BIN} | Binary: $exe"
cd "$root"
case "$mode" in
  shaders) args=(shaders "$(win "$GAME/shaders.rpf")");;
  warm) args=(warm --used);;
  play) args=(run "$(win "$GAME/game_scarlett_master.exe")" --execute --console "${CONSOLE:-series-x}");;
  translate) args=(translate --validate --list "$(win "${SHADERS:?SHADERS=<dir of containers>}")");;
  replay) read -ra extra <<< "${REPLAY_ARGS:-}"; args=(replay "$(win "${CAPTURE:?CAPTURE=<capture folder>}")" "${extra[@]}");;
esac
exec systemd-run --user --scope --collect -q --unit "um-$mode-$$" -p "MemoryMax=${cap}M" -p MemorySwapMax=2G -- \
  unshare -rnm --propagation private "$root/tools/play-wine.sh" "$exe" "${args[@]}"
