use victory_shader::emit::{
    MEMORY_FAULTS,
    ray_probe::{NAME as RAY_PROBE_HASH, WORDS as RAY_PROBE_DWORDS, enabled as ray_probe_enabled},
};
use std::collections::HashMap;

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host, transition};
use crate::pipeline::host::HostPipeline;

pub(crate) fn after_dispatch(list: &HostList, pipeline: &HostPipeline) {
    if !ray_probe_enabled() || pipeline.stages[0].shader.hash != RAY_PROBE_HASH {
        return;
    }
    let frame = crate::queue::presented() + 1;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    if LAST
        .fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |last| (last == u64::MAX || frame.saturating_sub(last) >= 32).then_some(frame),
        )
        .is_err()
    {
        return;
    }
    if !pipeline.stages[0]
        .translated()
        .host
        .root_uavs
        .contains(&victory_shader::emit::SLOT_FAULTS)
    {
        tracing::warn!(
            shader = RAY_PROBE_HASH,
            frame,
            "ray intersection fault UAV unavailable"
        );
        return;
    }
    let guard = super::MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let faults = guard.as_ref().map(|memory| memory.faults.0.clone());
    drop(guard);
    let Some(readback) =
        faults.and_then(|faults| copy_counters(list, &faults, MEMORY_FAULTS, RAY_PROBE_DWORDS))
    else {
        tracing::warn!(
            shader = RAY_PROBE_HASH,
            frame,
            "ray intersection readback unavailable"
        );
        return;
    };
    list.after_gpu(move || {
        let Some(words) = read_counters::<{ RAY_PROBE_DWORDS as usize }>(&readback) else {
            tracing::warn!(shader = RAY_PROBE_HASH, frame, "ray intersection readback unavailable");
            return;
        };
        let [visits, candidates, node_lo, node_hi, distance, extent, bary_u, bary_v] = words;
        tracing::info!(
            target: "victory_gpu::trace",
            shader = RAY_PROBE_HASH, frame,
            active_node_visits = visits, finite_triangle_candidates = candidates,
            sample_available = candidates != 0,
            first_node_lo = format_args!("{node_lo:#010x}"), first_node_hi = format_args!("{node_hi:#010x}"),
            first_distance_bits = format_args!("{distance:#010x}"), first_extent_bits = format_args!("{extent:#010x}"),
            first_bary_u_numerator_bits = format_args!("{bary_u:#010x}"),
            first_bary_v_numerator_bits = format_args!("{bary_v:#010x}"),
            "cumulative ray intersection counters after GPU fence"
        );
    });
}

fn copy_counters(
    list: &HostList,
    faults: &ID3D12Resource,
    first: u32,
    words: u32,
) -> Option<ID3D12Resource> {
    let bytes = u64::from(words) * 4;
    let readback = host()?.read_back_buffer(bytes)?;
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
    unsafe {
        list.list.ResourceBarrier(&[transition(faults, uav, copy)]);
        list.list
            .CopyBufferRegion(&readback, 0, faults, u64::from(first) * 4, bytes);
        list.list
            .ResourceBarrier(&[transition(faults, copy, D3D12_RESOURCE_STATE_COMMON)]);
    }
    list.keep(faults);
    list.keep(&readback);
    Some(readback)
}

fn read_counters<const N: usize>(readback: &ID3D12Resource) -> Option<[u32; N]> {
    let mut data = std::ptr::null_mut();
    unsafe {
        let range = D3D12_RANGE {
            Begin: 0,
            End: N * 4,
        };
        readback.Map(0, Some(&range), Some(&mut data)).ok()?;
        let words = std::ptr::NonNull::new(data).map(|p| p.cast::<[u32; N]>().read());
        readback.Unmap(0, Some(&D3D12_RANGE::default()));
        words
    }
}

/// `VICTORY_RT_NATIVE_COUNT=1`: every 64 frames, after a dispatch of a
/// rewritten trace program, the native ray queries' counters so far.
pub(crate) fn rt_count_after_dispatch(list: &HostList, pipeline: &HostPipeline) {
    use victory_shader::emit::rt_count;
    if !rt_count::enabled()
        || !u64::from_str_radix(&pipeline.stages[0].shader.hash, 16)
            .is_ok_and(victory_shader::raytrace::native_trace_for)
    {
        return;
    }
    let frame = crate::queue::presented() + 1;
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(u64::MAX);
    if LAST
        .fetch_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |last| (last == u64::MAX || frame.saturating_sub(last) >= 64).then_some(frame),
        )
        .is_err()
    {
        return;
    }
    let guard = super::MEMORY.lock().unwrap_or_else(|e| e.into_inner());
    let faults = guard.as_ref().map(|memory| memory.faults.0.clone());
    // The histogram's CPU view, to clear it once read.
    let hist = guard
        .as_ref()
        .map_or(0, |memory| memory.faults.1 as usize + 4 * rt_count::hist_base() as usize);
    drop(guard);
    let Some(readback) =
        faults.and_then(|faults| copy_counters(list, &faults, rt_count::base(), rt_count::words()))
    else {
        return;
    };
    list.after_gpu(move || {
        const N: usize = (rt_count::WORDS
            + rt_count::PARITY_SLOTS * rt_count::PARITY_WORDS
            + rt_count::HIST_WORDS
            + rt_count::SAMPLE_WORDS) as usize;
        let Some(all) = read_counters::<N>(&readback) else {
            return;
        };
        // The instances with the most extra native hits since the last
        // report, in the top level structure most slots found.
        let first = (rt_count::WORDS + rt_count::PARITY_SLOTS * rt_count::PARITY_WORDS) as usize;
        let sample_at = first + rt_count::HIST_WORDS as usize;
        let mut leaders: Vec<(u32, u32)> = all[first..sample_at]
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n != 0)
            .map(|(i, &n)| (i as u32, n))
            .collect();
        leaders.sort_unstable_by_key(|&(_, n)| std::cmp::Reverse(n));
        leaders.truncate(12);
        let total: u64 = all[first..sample_at].iter().map(|&n| u64::from(n)).sum();
        let mut tops: HashMap<u64, u64> = HashMap::new();
        for slot in 0..rt_count::PARITY_SLOTS as usize {
            let at = rt_count::WORDS as usize + slot * rt_count::PARITY_WORDS as usize;
            let s = u64::from(all[at + 6]) << 32 | u64::from(all[at + 5]);
            if s != 0 {
                *tops.entry(s).or_default() += u64::from(all[at + rt_count::ONLY_NATIVE as usize]);
            }
        }
        if let Some((&top, _)) = tops.iter().max_by_key(|e| *e.1)
            && !leaders.is_empty()
        {
            let share: u64 = leaders.iter().map(|&(_, n)| u64::from(n)).sum();
            tracing::info!(frame, total, leaders_share = share, "rt parity: extra native hits by instance since the last report");
            crate::nativeas::describe_instances(top & !0xFF & 0xFFFF_FFFF_FFFF, &leaders);
        }
        // The sampled lane, explained in the top level structure its slot
        // found; its flag cleared for the next.
        if all[sample_at] != 0 {
            let w = &all[sample_at + 1..sample_at + rt_count::SAMPLE_WORDS as usize];
            let slot = w[0] as usize % rt_count::PARITY_SLOTS as usize;
            let at = rt_count::WORDS as usize + slot * rt_count::PARITY_WORDS as usize;
            let top = u64::from(all[at + 6]) << 32 | u64::from(all[at + 5]);
            crate::nativeas::explain_sample(top & !0xFF & 0xFFFF_FFFF_FFFF, w);
        }
        if hist != 0 {
            // SAFETY: the faults buffer's mapping, HIST_WORDS dwords there
            // and the sample's flag after them.
            unsafe { std::ptr::write_bytes(hist as *mut u32, 0, rt_count::HIST_WORDS as usize + 1) };
        }
        let [found, missing, candidates, hits, low, high, row_low, row_high] =
            std::array::from_fn(|k| all[k]);
        for slot in 0..rt_count::PARITY_SLOTS as usize {
            let at = rt_count::WORDS as usize + slot * rt_count::PARITY_WORDS as usize;
            let w = &all[at..at + rt_count::PARITY_WORDS as usize];
            if w[..5].iter().any(|&x| x != 0) {
                tracing::info!(
                    frame,
                    slot,
                    both_miss = w[rt_count::SAME_MISS as usize],
                    both_hit_close = w[rt_count::SAME_HIT as usize],
                    both_hit_far = w[rt_count::FAR_HIT as usize],
                    only_console = w[rt_count::ONLY_CONSOLE as usize],
                    only_native = w[rt_count::ONLY_NATIVE as usize],
                    far_native_nearer = w[rt_count::FAR_NATIVE_NEARER as usize],
                    only_native_tiny = w[rt_count::ONLY_NATIVE_TINY as usize],
                    far_native_tiny = w[rt_count::FAR_NATIVE_TINY as usize],
                    structure = format_args!("{:#x}", u64::from(all[at + 6]) << 32 | u64::from(all[at + 5])),
                    "native ray query parity so far"
                );
            }
        }
        tracing::info!(
            frame,
            found,
            missing,
            candidates,
            hits,
            view = format_args!("{high:#010x}:{low:#010x}"),
            first_row = format_args!("low {row_low:#010x} valid {row_high}"),
            "native ray queries so far: lanes that traced, lanes whose structure the directory lacked, non-opaque candidates, committed hits"
        );
    });
}
