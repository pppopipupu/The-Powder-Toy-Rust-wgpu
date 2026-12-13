//! Device-side live-particle count.
//!
//! The kernels create and kill particles without telling the host, so the
//! incrementally maintained [`SimBuffers::active_count`] drifts. The HUD needs
//! the real number, and reading `part_ty` back to count on the CPU moved up to
//! 6 MB per call on a 1024x768 canvas plus a 1.5 M iteration loop on the main
//! thread, every half second. The reduction runs on the device instead and the
//! host reads one word.

// Clippy's rewrite for these lints uses methods the device IR does not have
// (`is_multiple_of`, `clamp`, `Range::contains`, `saturating_sub`), and
// collapsing a nested `if` changes what the CubeCL macro expands, so the plain
// operators are deliberate.
#![allow(clippy::collapsible_if)]

use cubecl::prelude::*;

use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex, mpsc};
use std::task::{Context, Poll, Wake, Waker};

use tpt_core::constants::PT_NONE;
use tpt_core::particle::GpuParticle;

use crate::buffers::{PixelProbe, SimBuffers};

/// `PT_NONE` is the free-slot marker; mirrored as a literal because a `#[cube]`
/// kernel cannot read host constants.
const C_PT_NONE: u32 = 0;
const _: () = assert!(tpt_core::constants::PT_NONE == 0);

/// Sentinel particle id written into `gpu_probe_out[5]` when no particle
/// occupies the probed pixel.
const C_PROBE_NONE: u32 = 0xFFFF_FFFF;

/// Number of `u32` words in `SimBuffers::gpu_probe_out`:
/// `[pmap, photons, wall_bmap, wall_emap, air_pv_bits, id, 14 particle words]`.
pub(crate) const PROBE_OUT_WORDS: usize = 20;

const CUBE_DIM: u32 = 256;

#[cube(launch_unchecked)]
fn reset_live_kernel(live: &mut [Atomic<u32>]) {
    if ABSOLUTE_POS == 0usize {
        live[0].store(0u32);
    }
}

#[allow(clippy::erasing_op)]
#[cube]
fn seed_u32(anchor: u32, value: u32) -> u32 {
    anchor * 0u32 + value
}

#[cube(launch_unchecked)]
fn count_live_kernel(part_ty: &[u32], live: &mut [Atomic<u32>], bound: u32) {
    let idx = ABSOLUTE_POS as u32;
    let mut alive = seed_u32(bound, 0u32);
    if idx < bound && part_ty[idx as usize] != C_PT_NONE {
        alive = 1u32;
    }
    let mut sm = Shared::<[u32]>::new_slice(256usize);
    let tid = UNIT_POS_X as usize;
    sm[tid] = alive;
    sync_cube();
    if tid < 128usize {
        sm[tid] += sm[tid + 128usize];
    }
    sync_cube();
    if tid < 64usize {
        sm[tid] += sm[tid + 64usize];
    }
    sync_cube();
    if tid < 32usize {
        sm[tid] += sm[tid + 32usize];
    }
    sync_cube();
    if tid < 16usize {
        sm[tid] += sm[tid + 16usize];
    }
    sync_cube();
    if tid < 8usize {
        sm[tid] += sm[tid + 8usize];
    }
    sync_cube();
    if tid < 4usize {
        sm[tid] += sm[tid + 4usize];
    }
    sync_cube();
    if tid < 2usize {
        sm[tid] += sm[tid + 2usize];
    }
    sync_cube();
    if tid == 0usize {
        let total = sm[0usize] + sm[1usize];
        if total != 0u32 {
            live[0].fetch_add(total);
        }
    }
}

/// Count the live slots in `0..used_slot_bound()` on the device and return the
/// result, or `None` when the read-back fails.
///
/// The count is exact for every slot the host already knows about plus the
/// device spawn window, which is the same range the old trimmed read-back
/// covered.
fn launch_live_count_kernels(bufs: &SimBuffers, bound: usize) {
    let cubes = (bound as u32).div_ceil(CUBE_DIM).max(1);
    unsafe {
        reset_live_kernel::launch_unchecked(
            &bufs.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(bufs.gpu_live_count.clone(), 1),
        );
        count_live_kernel::launch_unchecked(
            &bufs.client,
            CubeCount::Static(cubes, 1, 1),
            CubeDim::new_1d(CUBE_DIM),
            BufferArg::from_raw_parts(bufs.gpu_part_ty.clone(), bufs.capacity),
            BufferArg::from_raw_parts(bufs.gpu_live_count.clone(), 1),
            bound as u32,
        );
    }
}

#[cube(launch_unchecked)]
fn probe_cell_kernel(
    pmap: &[u32],
    photons: &[u32],
    wall_bmap: &[u32],
    wall_emap: &[u32],
    air_pv: &[u32],
    out: &mut [u32],
    pixel: u32,
    cell: u32,
    capacity: u32,
) {
    if ABSOLUTE_POS != 0usize {
        terminate!();
    }
    let pmap_word = pmap[pixel as usize];
    let photons_word = photons[pixel as usize];
    out[0usize] = pmap_word;
    out[1usize] = photons_word;
    out[2usize] = wall_bmap[cell as usize];
    out[3usize] = wall_emap[cell as usize];
    out[4usize] = air_pv[cell as usize];

    let pmap_raw = pmap_word >> 9u32;
    let phot_raw = photons_word >> 9u32;
    let mut id = seed_u32(pixel, C_PROBE_NONE);
    if pmap_raw != 0u32 {
        let cand = pmap_raw - 1u32;
        if cand < capacity {
            id = cand;
        }
    } else if phot_raw != 0u32 {
        let cand = phot_raw - 1u32;
        if cand < capacity {
            id = cand;
        }
    }
    out[5usize] = id;
    if id == C_PROBE_NONE {
        out[6usize] = C_PT_NONE;
    }
}

#[cube(launch_unchecked)]
fn probe_part_a_kernel(
    part_ty: &[u32],
    part_life: &[u32],
    part_ctype: &[u32],
    part_x: &[u32],
    part_y: &[u32],
    part_vx: &[u32],
    part_vy: &[u32],
    out: &mut [u32],
    capacity: u32,
) {
    if ABSOLUTE_POS != 0usize {
        terminate!();
    }
    let id = out[5usize];
    if id < capacity {
        let idx = id as usize;
        out[6usize] = part_ty[idx];
        out[7usize] = part_life[idx];
        out[8usize] = part_ctype[idx];
        out[9usize] = part_x[idx];
        out[10usize] = part_y[idx];
        out[11usize] = part_vx[idx];
        out[12usize] = part_vy[idx];
    }
}

#[cube(launch_unchecked)]
fn probe_part_b_kernel(
    part_temp: &[u32],
    part_flags: &[u32],
    part_tmp: &[u32],
    part_tmp2: &[u32],
    part_tmp3: &[u32],
    part_tmp4: &[u32],
    part_dcolour: &[u32],
    out: &mut [u32],
    capacity: u32,
) {
    if ABSOLUTE_POS != 0usize {
        terminate!();
    }
    let id = out[5usize];
    if id < capacity {
        let idx = id as usize;
        out[13usize] = part_temp[idx];
        out[14usize] = part_flags[idx];
        out[15usize] = part_tmp[idx];
        out[16usize] = part_tmp2[idx];
        out[17usize] = part_tmp3[idx];
        out[18usize] = part_tmp4[idx];
        out[19usize] = part_dcolour[idx];
    }
}

/// Gathers the pixel cell and occupying particle into `bufs.gpu_probe_out` in
/// one command stream so callers only ever issue a single 80-byte readback on
/// the main thread (never a second `read_async` from the background worker).
pub(crate) fn launch_probe_pixel_kernels(bufs: &SimBuffers, pixel: usize, cell: usize) {
    let num_pixels = bufs.pmap.len();
    let num_cells = bufs.wall_bmap.len();
    let cap = bufs.capacity;
    unsafe {
        probe_cell_kernel::launch_unchecked(
            &bufs.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(bufs.gpu_pmap.clone(), num_pixels),
            BufferArg::from_raw_parts(bufs.gpu_photons.clone(), num_pixels),
            BufferArg::from_raw_parts(bufs.gpu_wall_bmap.clone(), num_cells),
            BufferArg::from_raw_parts(bufs.gpu_wall_emap.clone(), num_cells),
            BufferArg::from_raw_parts(bufs.gpu_air_pv.clone(), num_cells),
            BufferArg::from_raw_parts(bufs.gpu_probe_out.clone(), PROBE_OUT_WORDS),
            pixel as u32,
            cell as u32,
            cap as u32,
        );
        probe_part_a_kernel::launch_unchecked(
            &bufs.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(bufs.gpu_part_ty.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_life.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_ctype.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_x.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_y.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_vx.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_vy.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_probe_out.clone(), PROBE_OUT_WORDS),
            cap as u32,
        );
        probe_part_b_kernel::launch_unchecked(
            &bufs.client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(1),
            BufferArg::from_raw_parts(bufs.gpu_part_temp.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_flags.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_tmp.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_tmp2.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_tmp3.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_tmp4.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_part_dcolour.clone(), cap),
            BufferArg::from_raw_parts(bufs.gpu_probe_out.clone(), PROBE_OUT_WORDS),
            cap as u32,
        );
    }
}

/// Decodes the 20-word `gpu_probe_out` byte slice into a [`PixelProbe`].
pub(crate) fn decode_probe_bytes(raw: &[u8]) -> Option<PixelProbe> {
    if raw.len() < PROBE_OUT_WORDS * 4 {
        return None;
    }
    let w = |index: usize| -> u32 {
        let base = index * 4;
        u32::from_le_bytes([raw[base], raw[base + 1], raw[base + 2], raw[base + 3]])
    };
    let wall = (w(2) & 0xFF) as u8;
    let emap = (w(3) & 0xFF) as u8;
    let pressure = f32::from_bits(w(4));
    let id = w(5);
    let particle = if id != C_PROBE_NONE {
        let p = GpuParticle {
            ty: w(6),
            life: w(7) as i32,
            ctype: w(8),
            x: f32::from_bits(w(9)),
            y: f32::from_bits(w(10)),
            vx: f32::from_bits(w(11)),
            vy: f32::from_bits(w(12)),
            temp: f32::from_bits(w(13)),
            flags: w(14),
            tmp: w(15) as i32,
            tmp2: w(16) as i32,
            tmp3: w(17) as i32,
            tmp4: w(18) as i32,
            dcolour: w(19),
            _pad0: 0,
            _pad1: 0,
        };
        if p.ty == PT_NONE { None } else { Some(p) }
    } else {
        None
    };
    Some(PixelProbe {
        particle,
        wall,
        emap,
        pressure,
    })
}

struct ThreadWaker(std::thread::Thread);

impl Wake for ThreadWaker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

type BoxReadTask = Pin<Box<dyn Future<Output = ()> + Send>>;

static READBACK_WORKER: LazyLock<(mpsc::Sender<BoxReadTask>, Option<std::thread::Thread>)> =
    LazyLock::new(|| {
        let (tx, rx) = mpsc::channel::<BoxReadTask>();
        let thread = std::thread::Builder::new()
            .name("tpt-gpu-readback".to_string())
            .spawn(move || {
                let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
                let mut cx = Context::from_waker(&waker);
                let mut active: Vec<BoxReadTask> = Vec::new();
                loop {
                    if active.is_empty() {
                        let Ok(task) = rx.recv() else {
                            break;
                        };
                        active.push(task);
                    }
                    while let Ok(task) = rx.try_recv() {
                        active.push(task);
                    }
                    let mut i = 0;
                    while i < active.len() {
                        if active[i].as_mut().poll(&mut cx).is_ready() {
                            drop(active.swap_remove(i));
                        } else {
                            i += 1;
                        }
                    }
                    if !active.is_empty() && rx.try_recv().is_err() {
                        std::thread::park();
                    }
                }
            })
            .ok()
            .map(|h| h.thread().clone());
        (tx, thread)
    });

/// Non-blocking handle for an in-flight `Client::read_async` operation.
///
/// Callers MUST invoke `client.read_async(...)` on the simulation thread before
/// handing the resulting future to [`Self::spawn`], so every GPU submission
/// stays on the main stream and the background worker only awaits staging
/// unmapping.
pub struct PendingRead<T> {
    done: Arc<AtomicBool>,
    slot: Arc<Mutex<Option<T>>>,
}

impl<T: Send + 'static> PendingRead<T> {
    /// Polls `fut` once on the caller thread so its single `client.read_async`
    /// submits on the main stream, then hands the pending wait to the readback
    /// worker and wakes it immediately.
    pub fn spawn(mut fut: Pin<Box<dyn Future<Output = T> + Send>>) -> Self {
        let mut cx = Context::from_waker(Waker::noop());
        if let Poll::Ready(val) = fut.as_mut().poll(&mut cx) {
            return Self {
                done: Arc::new(AtomicBool::new(true)),
                slot: Arc::new(Mutex::new(Some(val))),
            };
        }
        let done = Arc::new(AtomicBool::new(false));
        let slot = Arc::new(Mutex::new(None));
        let done_tx = done.clone();
        let slot_tx = slot.clone();
        let task: BoxReadTask = Box::pin(async move {
            let val = fut.await;
            if let Ok(mut guard) = slot_tx.lock() {
                *guard = Some(val);
            }
            done_tx.store(true, Ordering::Release);
        });
        let (tx, thread) = &*READBACK_WORKER;
        let _ = tx.send(task);
        if let Some(thread) = thread {
            thread.unpark();
        }
        Self { done, slot }
    }

    /// Returns `Some(result)` once the async readback has finished.
    pub fn try_take(&self) -> Option<T> {
        if !self.done.load(Ordering::Acquire) {
            return None;
        }
        self.slot.try_lock().ok()?.take()
    }

    /// Whether the async readback has completed.
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

pub(crate) type PendingLiveCount = PendingRead<Option<usize>>;

pub fn refresh_live_count(bufs: &SimBuffers) -> Option<usize> {
    let bound = bufs.used_slot_bound().min(bufs.capacity);
    if bound == 0 {
        return Some(0);
    }
    launch_live_count_kernels(bufs, bound);
    let readback = bufs.client.read(vec![bufs.gpu_live_count.clone()]).ok()?;
    let raw: &[u8] = readback.first()?;
    let word = u32::from_le_bytes(raw.get(..4)?.try_into().ok()?);
    Some(word as usize)
}

/// Polls any in-flight live-count readback without blocking and refreshes
/// `bufs.active_count` if it finished.
pub fn poll_live_count(bufs: &mut SimBuffers) {
    let Some(pending) = bufs.pending_live_count.as_ref() else {
        return;
    };
    if let Some(result) = pending.try_take() {
        bufs.pending_live_count = None;
        if let Some(count) = result {
            bufs.active_count = count;
        }
    }
}

/// Launches a non-blocking live-count reduction if none is already in flight.
pub fn start_live_count_async(bufs: &mut SimBuffers) {
    poll_live_count(bufs);
    if bufs.pending_live_count.is_some() {
        return;
    }
    let bound = bufs.used_slot_bound().min(bufs.capacity);
    if bound == 0 {
        bufs.active_count = 0;
        return;
    }
    launch_live_count_kernels(bufs, bound);
    let client = bufs.client.clone();
    let handle = bufs.gpu_live_count.clone();
    let pending = PendingRead::spawn(Box::pin(async move {
        let readback = client.read_async(vec![handle]).await.ok()?;
        let raw: &[u8] = readback.first()?;
        let word = u32::from_le_bytes(raw.get(..4)?.try_into().ok()?);
        Some(word as usize)
    }));
    if let Some(result) = pending.try_take() {
        if let Some(count) = result {
            bufs.active_count = count;
        }
    } else {
        bufs.pending_live_count = Some(pending);
    }
}
