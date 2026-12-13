//! Leaf and coarse mask rebuild (plan §4.6/§3.4).
//!
//! The renderer skips empty space with the 2³ leaf bits and the six-level
//! coarse pyramid. Over-reporting is allowed (the ray just descends further);
//! under-reporting is not, because it would cull real geometry. The rebuild is
//! therefore split into three ordered passes:
//!
//! 1. [`leaf_rebuild_kernel`] scans the eight voxels of every 2³ block of a
//!    brick and sets or clears its leaf bit exactly,
//! 2. [`coarse_l0_kernel`] derives a 4³ cell from the eight leaf bits just
//!    written, so the 4³ level is exact as well,
//! 3. [`coarse_l1_kernel`] derives the 8³ bit from the eight 4³ bits, sets
//!    `brick_occupied` exactly and only ever *sets* the 16³…128³ bits.
//!
//! Levels 2…5 are monotone: clearing one needs a scan of the whole 16³…128³
//! region, which no thread owns. The plan explicitly permits conservative
//! coarse masks, and the leaf and 8³ levels stop the ray at an empty brick.
//!
//! The pass runs over [`super::super::engine::Voxel3dEngine::mask_list`], which
//! contains `sim_bits | dirty_bricks`; the dirty half covers the bricks a
//! commit, blast or rigid-body displacement wrote during this tick, before the
//! next snapshot folds them into the simulation set.

use cubecl::prelude::*;

use super::super::Voxel3dBuffers;
use super::super::engine::Voxel3dEngine;
use super::{brick_bit, coarse_cell, seed_u32};

/// Threads per brick for the leaf pass: one per 2³ block.
const BLOCK_DIM: u32 = 4;
/// Voxels along one brick edge.
const BRICK: u32 = 8;
/// Voxels along one leaf block edge.
const LEAF: u32 = 2;
/// Coarse levels whose bits are set but never cleared by this pass.
const CONSERVATIVE_FIRST: u32 = 2;

const _: () = assert!(BLOCK_DIM * BLOCK_DIM * BLOCK_DIM == 64);
const _: () = assert!(BRICK as usize == tpt_core::voxel3d::BRICK_DIM as usize);
const _: () = assert!(LEAF as usize == tpt_core::voxel3d::LEAF_BLOCK as usize);

/// Fused leaf + coarse L0/L1..L5 + `brick_occupied` rebuild for one 8³ brick.
///
/// One 4x4x4 workgroup (64 threads) per brick in `mask_list`:
/// 1. Every thread checks its 2³ leaf block and publishes its occupancy bit
///    into shared memory.
/// 2. After `sync_cube`, threads 0 and 1 pack the two 32-bit `leaf_masks` words
///    for this brick with plain non-atomic stores (each brick owns a unique
///    pair of words), while threads `0..8` reduce the eight 4³ coarse-L0 cells
///    and update `coarse_masks` level 0.
/// 3. After a second `sync_cube`, thread 0 reduces the 8³ brick occupancy from
///    the 8 shared L0 bits, updates `coarse_masks` level 1..5 and
///    `brick_occupied`.
#[cube(launch_unchecked)]
fn mask_rebuild_fused_kernel(
    voxel_a: &[u32],
    list: &[u32],
    leaf_masks: &mut [u32],
    coarse_masks: &mut [Atomic<u32>],
    brick_occupied: &mut [Atomic<u32>],
) {
    let brick = list[CUBE_POS_X as usize];
    let bx = brick & 31u32;
    let bz = (brick >> 5u32) & 31u32;
    let by = (brick >> 10u32) & 31u32;
    let tx = UNIT_POS_X;
    let tz = UNIT_POS_Y;
    let ty = UNIT_POS_Z;
    let x0 = bx * BRICK + tx * LEAF;
    let y0 = by * BRICK + ty * LEAF;
    let z0 = bz * BRICK + tz * LEAF;

    let i000 = (y0 << 16u32) | (z0 << 8u32) | x0;
    let i100 = i000 + 1u32;
    let i010 = ((y0 + 1u32) << 16u32) | (z0 << 8u32) | x0;
    let i110 = i010 + 1u32;
    let i001 = (y0 << 16u32) | ((z0 + 1u32) << 8u32) | x0;
    let i101 = i001 + 1u32;
    let i011 = ((y0 + 1u32) << 16u32) | ((z0 + 1u32) << 8u32) | x0;
    let i111 = i011 + 1u32;

    let mut nonempty = seed_u32(brick, 0u32);
    if voxel_a[i000 as usize] != 0u32
        || voxel_a[i100 as usize] != 0u32
        || voxel_a[i010 as usize] != 0u32
        || voxel_a[i110 as usize] != 0u32
        || voxel_a[i001 as usize] != 0u32
        || voxel_a[i101 as usize] != 0u32
        || voxel_a[i011 as usize] != 0u32
        || voxel_a[i111 as usize] != 0u32
    {
        nonempty = 1u32;
    }

    let block = (ty << 4u32) | (tz << 2u32) | tx;
    let mut s_leaf = Shared::<[u32]>::new_slice(64usize);
    let mut s_l0 = Shared::<[u32]>::new_slice(8usize);
    s_leaf[block as usize] = nonempty;
    sync_cube();

    // Non-atomic pack of the brick's two 32-bit leaf words.
    if block < 2u32 {
        let base = block * 32u32;
        let mut word_val = seed_u32(brick, 0u32);
        for bit in 0..32u32 {
            if s_leaf[(base + bit) as usize] != 0u32 {
                word_val |= 1u32 << bit;
            }
        }
        leaf_masks[(brick * 2u32 + block) as usize] = word_val;
    }

    // Coarse level 0 (eight 4³ cells per 8³ brick).
    if block < 8u32 {
        let lx = (block & 1u32) * 4u32;
        let lz = ((block >> 1u32) & 1u32) * 4u32;
        let ly = ((block >> 2u32) & 1u32) * 4u32;
        let b0 = ((ly >> 1u32) << 4u32) | ((lz >> 1u32) << 2u32) | (lx >> 1u32);
        let any0 = s_leaf[b0 as usize]
            | s_leaf[(b0 + 1u32) as usize]
            | s_leaf[(b0 + 4u32) as usize]
            | s_leaf[(b0 + 5u32) as usize]
            | s_leaf[(b0 + 16u32) as usize]
            | s_leaf[(b0 + 17u32) as usize]
            | s_leaf[(b0 + 20u32) as usize]
            | s_leaf[(b0 + 21u32) as usize];
        s_l0[block as usize] = any0;

        let x = bx * BRICK + lx;
        let y = by * BRICK + ly;
        let z = bz * BRICK + lz;
        let (word, mask) = coarse_cell(0u32, x, y, z);
        if any0 != 0u32 {
            coarse_masks[word as usize].fetch_or(mask);
        } else {
            coarse_masks[word as usize].fetch_and(0xFFFF_FFFFu32 ^ mask);
        }
    }
    sync_cube();

    // Coarse levels 1..5 and `brick_occupied`.
    if block == 0u32 {
        let any1 = s_l0[0usize]
            | s_l0[1usize]
            | s_l0[2usize]
            | s_l0[3usize]
            | s_l0[4usize]
            | s_l0[5usize]
            | s_l0[6usize]
            | s_l0[7usize];
        let x = bx * BRICK;
        let y = by * BRICK;
        let z = bz * BRICK;
        let (word, mask) = coarse_cell(1u32, x, y, z);
        if any1 != 0u32 {
            coarse_masks[word as usize].fetch_or(mask);
            for level in CONSERVATIVE_FIRST..6u32 {
                let (word_hi, mask_hi) = coarse_cell(level, x, y, z);
                coarse_masks[word_hi as usize].fetch_or(mask_hi);
            }
        } else {
            coarse_masks[word as usize].fetch_and(0xFFFF_FFFFu32 ^ mask);
        }

        let (bword, bbit) = brick_bit(brick);
        if any1 != 0u32 {
            brick_occupied[bword as usize].fetch_or(bbit);
        } else {
            brick_occupied[bword as usize].fetch_and(0xFFFF_FFFFu32 ^ bbit);
        }
    }
}

/// Rebuilds the leaf and coarse masks for `sim_bits | dirty_bricks`.
pub(crate) fn rebuild(engine: &Voxel3dEngine) {
    let bufs: &Voxel3dBuffers = &engine.bufs;
    let cubes = CubeCount::Dynamic(engine.mask_count.clone().binding());
    let block_dim = CubeDim::new_3d(BLOCK_DIM, BLOCK_DIM, BLOCK_DIM);
    unsafe {
        mask_rebuild_fused_kernel::launch_unchecked(
            &engine.client,
            cubes,
            block_dim,
            BufferArg::from_raw_parts(bufs.voxel_a.clone(), tpt_core::voxel3d::VOXEL_COUNT),
            BufferArg::from_raw_parts(engine.mask_list.clone(), super::C_BRICK_COUNT as usize),
            BufferArg::from_raw_parts(bufs.leaf_masks.clone(), tpt_core::voxel3d::LEAF_WORD_COUNT),
            BufferArg::from_raw_parts(bufs.coarse_masks.clone(), super::super::COARSE_MASK_WORDS),
            BufferArg::from_raw_parts(bufs.brick_occupied.clone(), super::C_BRICK_WORDS as usize),
        );
    }
}
