//! Native top level structures as the translated trace programs find them
//! (`VICTORY_RT_NATIVE_AS=1`, read by programs rewritten with
//! `VICTORY_RT_NATIVE_TRACE`).
//!
//! A rewritten program knows a structure by its console address, the base
//! of the view the title bound for it. A native ray query needs a view of
//! the native structure instead. Every host view heap keeps [`SLOTS`] slots
//! of ours below the records' ([`first`]): the first a raw view of the
//! directory, the rest views of native top level structures. The directory
//! is [`ENTRIES`] rows of 16 bytes (console address low, high, the heap
//! slot of the native structure's view, valid), in upload memory the card
//! reads when the program runs; the program searches it for its address.
//!
//! Rows change when a structure is first built at an address, when its
//! native block moves (a new view in a fresh slot: lists recorded before
//! still name the old one, which is reused only after [`SLOT_DELAY`]), and
//! when a structure was not built for [`STALE`] (invalid: the bottom level
//! structures it names may be given up). The native block of a top level
//! structure is sized for more instances than it has, so it rarely moves.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// Slots of ours in each view heap: the directory's view, views of native
/// top level structures ([`STRUCTURES`]), a raw view of each one's instance
/// table ([`STRUCTURES`] slots further), and the positions' pool's raw view
/// ([`POOL_SLOT`]).
pub(crate) const SLOTS: u32 = 2 * STRUCTURES + 2;
/// Views of native top level structures in our slots.
pub(crate) const STRUCTURES: u32 = 64;
/// Our slot of the positions' pool's raw view.
pub(crate) const POOL_SLOT: u32 = 2 * STRUCTURES + 1;
const _: () = assert!(
    STRUCTURES == victory_shader::emit::NATIVE_TLAS_TABLES && POOL_SLOT == victory_shader::emit::NATIVE_POOL_SLOT
);
/// Rows of the directory.
pub(crate) const ENTRIES: usize = 64;
/// How long a slot let go waits before it holds another view.
const SLOT_DELAY: Duration = Duration::from_secs(5);
/// A structure not built for this long is no longer valid in the directory.
const STALE: Duration = Duration::from_secs(1);

/// `VICTORY_RT_NATIVE_ROW_DELAY_MS`: how long a row that is new or names
/// a moved structure waits before the directory shows it (0, the default:
/// at once). The card reads the directory when a program runs, not when
/// its list was recorded: lists recorded before the build that are still
/// to run would otherwise find a structure not built yet; meanwhile they
/// find the one before, whose block and view are let go only later.
fn row_delay() -> Duration {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_millis(*MS.get_or_init(|| {
        std::env::var("VICTORY_RT_NATIVE_ROW_DELAY_MS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    }))
}

#[derive(Clone, Copy)]
struct Row {
    console: u64,
    native: u64,
    /// The card address of its instance table (0: none).
    table_at: u64,
    /// Our slot (1..SLOTS) holding its view.
    slot: u32,
    built: Instant,
    valid: bool,
}

struct State {
    /// The directory's buffer and its mapping.
    buffer: Option<(ID3D12Resource, usize)>,
    rows: [Option<Row>; ENTRIES],
    /// Our slots free, and those let go with since when.
    free: Vec<u32>,
    waiting: Vec<(Instant, u32)>,
    /// View heaps to write to: their first CPU handle and increment.
    heaps: Vec<(usize, u32)>,
    first: u32,
    /// The instance table of the structure in each of our slots: its buffer,
    /// first byte and dwords.
    tables: HashMap<u32, Table>,
    /// The positions' pool and its bytes.
    pool: Option<(ID3D12Resource, u64)>,
    /// Rows waiting for [`row_delay`], by console address: when they are
    /// shown, and the row (its slot holds its views already).
    pending: HashMap<u64, (Instant, Row)>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn locked() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// The first of our slots in a view heap whose last slot (the null one) is
/// `null`, with `records` slots reserved before it.
pub(crate) fn first(null: u32, records: u32) -> u32 {
    null - records - SLOTS
}

/// Whether the directory exists: native structures are built and the view
/// heaps have the room ([`register_heap`] was called).
pub(crate) fn on() -> bool {
    crate::nativeas::on()
}

/// Called when a view heap is made: our slots there get the directory's
/// view and the native structures' views.
pub(crate) fn register_heap(cpu: usize, step: u32, first: u32) {
    if !on() {
        return;
    }
    let mut guard = locked();
    let state = guard.get_or_insert_with(|| State {
        buffer: None,
        rows: [None; ENTRIES],
        free: (1..=STRUCTURES).rev().collect(),
        tables: HashMap::new(),
        pool: None,
        pending: HashMap::new(),
        waiting: Vec::new(),
        heaps: Vec::new(),
        first,
    });
    if state.first != first {
        tracing::warn!(
            first,
            ours = state.first,
            "native structures: a view heap with another layout gets no directory"
        );
        return;
    }
    state.heaps.push((cpu, step));
    if state.buffer.is_none() {
        let Some(host) = crate::host::host() else {
            return;
        };
        let bytes = (ENTRIES * 16) as u64;
        let Some((buffer, data)) = host.upload_buffer(bytes) else {
            tracing::warn!("native structures: no directory buffer");
            return;
        };
        // SAFETY: the buffer's whole mapping.
        unsafe { std::ptr::write_bytes(data, 0, bytes as usize) };
        crate::host::name(&buffer, || "native top level structures, directory".into());
        state.buffer = Some((buffer, data as usize));
    }
    let heap = (cpu, step);
    directory_view(state, heap);
    for row in state.rows.iter().flatten() {
        structure_view(state.first, heap, row.slot, row.native);
        if let Some(t) = state.tables.get(&row.slot) {
            table_view(state.first, heap, row.slot, t);
        }
    }
    if let Some(pool) = state.pool.as_ref() {
        raw_view(heap, state.first + POOL_SLOT, &pool.0, 0, (pool.1 / 4) as u32);
    }
    tracing::info!(
        first,
        "native structures: the view heap keeps their directory (VICTORY_RT_NATIVE_TRACE)"
    );
}

/// An instance table: its buffer, first byte and dwords.
pub(crate) type Table = (ID3D12Resource, u64, u32);

/// A raw view of `dwords` dwords of `buffer` from byte `first` at `slot`.
fn raw_view(heap: (usize, u32), slot: u32, buffer: &ID3D12Resource, first: u64, dwords: u32) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: first / 4,
                NumElements: dwords.max(1),
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    // SAFETY: our slot of a live view heap, a live buffer with that range.
    unsafe { host.device.CreateShaderResourceView(buffer, Some(&desc), handle(heap, slot)) };
}

/// The instance table of the structure whose view is in our slot `slot`.
fn table_view(first: u32, heap: (usize, u32), slot: u32, t: &Table) {
    raw_view(heap, first + STRUCTURES + slot, &t.0, t.1, t.2);
}

/// The positions' pool is made ([`crate::nativeas`]): every view heap gets
/// its raw view.
pub(crate) fn pool_made(buffer: &ID3D12Resource, bytes: u64) {
    let mut guard = locked();
    let Some(state) = guard.as_mut() else { return };
    for &heap in &state.heaps {
        raw_view(heap, state.first + POOL_SLOT, buffer, 0, (bytes / 4) as u32);
    }
    state.pool = Some((buffer.clone(), bytes));
}

fn handle(heap: (usize, u32), slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE {
        ptr: heap.0 + slot as usize * heap.1 as usize,
    }
}

fn directory_view(state: &State, heap: (usize, u32)) {
    let (Some(host), Some((buffer, _))) = (crate::host::host(), state.buffer.as_ref()) else {
        return;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: (ENTRIES * 4) as u32,
                StructureByteStride: 0,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
            },
        },
    };
    // SAFETY: our slot of a live view heap, a live buffer of that size.
    unsafe {
        host.device
            .CreateShaderResourceView(buffer, Some(&desc), handle(heap, state.first))
    };
}

fn structure_view(first: u32, heap: (usize, u32), slot: u32, native: u64) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV {
                Location: native,
            },
        },
    };
    // SAFETY: our slot of a live view heap; a view of an address needs no
    // resource.
    unsafe {
        host.device
            .CreateShaderResourceView(None, Some(&desc), handle(heap, first + slot))
    };
}

/// Writes row `i` of the directory.
fn write_row(state: &State, i: usize) {
    let Some((_, data)) = state.buffer.as_ref() else {
        return;
    };
    let words = match state.rows[i] {
        Some(r) => [
            r.console as u32,
            (r.console >> 32) as u32,
            state.first + r.slot,
            u32::from(r.valid),
        ],
        None => [0; 4],
    };
    // SAFETY: row `i` of the mapping; the card reads whole rows, and a
    // row's valid word is written last.
    unsafe {
        let at = (*data as *mut u32).add(4 * i);
        for (k, w) in words.iter().enumerate().take(3) {
            std::ptr::write_volatile(at.add(k), *w);
        }
        std::ptr::write_volatile(at.add(3), words[3]);
    }
}

fn take_slot(state: &mut State) -> Option<u32> {
    let now = Instant::now();
    let (ready, waiting): (Vec<_>, Vec<_>) = state
        .waiting
        .iter()
        .partition(|(since, _)| now.duration_since(*since) >= SLOT_DELAY);
    state.free.extend(ready.into_iter().map(|(_, s)| s));
    state.waiting = waiting;
    state.free.pop()
}

/// The top level structure at console address `console` was built natively
/// at `native` in a list being recorded, with its instance table `table`
/// (and that table's card address, `table_at`).
pub(crate) fn built(console: u64, native: u64, table: Option<Table>, table_at: u64) {
    let mut guard = locked();
    let Some(state) = guard.as_mut() else { return };
    if state.buffer.is_none() {
        return;
    }
    let now = Instant::now();
    let delay = row_delay();
    if !delay.is_zero() {
        show_due(state, now);
        // Waiting already: the same structure, or another in its place.
        if let Some((_, row)) = state.pending.get_mut(&console) {
            if row.native == native && row.table_at == table_at {
                row.built = now;
                return;
            }
            let (_, old) = state.pending.remove(&console).expect("found");
            state.waiting.push((now, old.slot));
        }
        let shown = state
            .rows
            .iter()
            .flatten()
            .find(|r| r.console == console)
            .is_some_and(|r| r.native == native && r.table_at == table_at);
        if !shown {
            let Some(slot) = take_slot(state) else {
                tracing::warn!("native structures: no slot for a view");
                return;
            };
            for &heap in &state.heaps {
                structure_view(state.first, heap, slot, native);
                if let Some(t) = table.as_ref() {
                    table_view(state.first, heap, slot, t);
                }
            }
            match table {
                Some(t) => state.tables.insert(slot, t),
                None => state.tables.remove(&slot),
            };
            let row = Row {
                console,
                native,
                table_at,
                slot,
                built: now,
                valid: true,
            };
            state.pending.insert(console, (now + delay, row));
            // The row shown meanwhile stays valid.
            if let Some(i) = state
                .rows
                .iter()
                .position(|r| r.is_some_and(|r| r.console == console))
            {
                state.rows[i].as_mut().expect("found").built = now;
            }
            return;
        }
    }
    let found = state
        .rows
        .iter()
        .position(|r| r.is_some_and(|r| r.console == console));
    let i = match found {
        Some(i) => i,
        None => {
            // A free row, else the one built longest ago.
            let Some(i) = state
                .rows
                .iter()
                .position(Option::is_none)
                .or_else(|| (0..ENTRIES).min_by_key(|&i| state.rows[i].map(|r| r.built)))
            else {
                return;
            };
            if let Some(old) = state.rows[i].take() {
                state.waiting.push((now, old.slot));
            }
            i
        }
    };
    let same = state.rows[i].is_some_and(|r| r.native == native && r.table_at == table_at);
    if same {
        let row = state.rows[i].as_mut().expect("found");
        row.built = now;
        if !row.valid {
            row.valid = true;
            write_row(state, i);
        }
        return;
    }
    let Some(slot) = take_slot(state) else {
        tracing::warn!("native structures: no slot for a view");
        return;
    };
    if let Some(old) = state.rows[i].take() {
        state.waiting.push((now, old.slot));
    }
    for &heap in &state.heaps {
        structure_view(state.first, heap, slot, native);
        if let Some(t) = table.as_ref() {
            table_view(state.first, heap, slot, t);
        }
    }
    match table {
        Some(t) => state.tables.insert(slot, t),
        None => state.tables.remove(&slot),
    };
    state.rows[i] = Some(Row {
        console,
        native,
        table_at,
        slot,
        built: now,
        valid: true,
    });
    write_row(state, i);
}

/// Rows whose [`row_delay`] is over are shown: in their structure's row,
/// else a free one, else the one built longest ago.
fn show_due(state: &mut State, now: Instant) {
    let due: Vec<u64> = state
        .pending
        .iter()
        .filter(|(_, (when, _))| *when <= now)
        .map(|(&c, _)| c)
        .collect();
    for console in due {
        let Some((_, row)) = state.pending.remove(&console) else {
            continue;
        };
        let Some(i) = state
            .rows
            .iter()
            .position(|r| r.is_some_and(|r| r.console == console))
            .or_else(|| state.rows.iter().position(Option::is_none))
            .or_else(|| (0..ENTRIES).min_by_key(|&i| state.rows[i].map(|r| r.built)))
        else {
            state.waiting.push((now, row.slot));
            continue;
        };
        if let Some(old) = state.rows[i].take() {
            state.waiting.push((now, old.slot));
        }
        state.rows[i] = Some(row);
        write_row(state, i);
    }
}

/// The top level structure at `console` failed to build natively: the
/// directory no longer offers it.
pub(crate) fn failed(console: u64) {
    let mut guard = locked();
    let Some(state) = guard.as_mut() else { return };
    if let Some(i) = state
        .rows
        .iter()
        .position(|r| r.is_some_and(|r| r.console == console && r.valid))
    {
        state.rows[i].as_mut().expect("found").valid = false;
        write_row(state, i);
    }
}

/// Rows of structures not built for [`STALE`] become invalid. Every few
/// seconds a line says which are valid.
pub(crate) fn sweep() {
    static NEXT: Mutex<Option<Instant>> = Mutex::new(None);
    let mut guard = locked();
    let Some(state) = guard.as_mut() else { return };
    if !state.pending.is_empty() {
        show_due(state, Instant::now());
    }
    for i in 0..ENTRIES {
        if let Some(r) = state.rows[i].as_mut()
            && r.valid
            && r.built.elapsed() >= STALE
        {
            r.valid = false;
            write_row(state, i);
        }
    }
    let mut next = NEXT.lock().unwrap_or_else(|e| e.into_inner());
    if next.is_none_or(|t| Instant::now() >= t) {
        *next = Some(Instant::now() + Duration::from_secs(10));
        let valid: Vec<String> = state
            .rows
            .iter()
            .flatten()
            .filter(|r| r.valid)
            .map(|r| format!("{:#x}", r.console))
            .collect();
        tracing::info!(
            rows = state.rows.iter().flatten().count(),
            valid = valid.len(),
            "native structures: directory rows valid at {}",
            valid.join(" ")
        );
    }
}
