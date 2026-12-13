//! Radioactive reactions and velocity-driven motion (Simulation.cpp).
//! Thermal writes B. Until movement commits, an active energy source's
//! old A word is available to hold its planned destination. This avoids
//! allocating another dense voxel buffer or splitting a move into unrelated
//! create/kill mutations.
use super::energy::{degrees, delta, is_energy, launch_velocity, slow, velocity};
use super::movement::{C_VOID_KILL, EDGE_VOID, offset_index, sim_has};
use super::reflection::reflect;
use super::{C_PT_ICEI, C_PT_SNOW, C_PT_VOID, C_TPT_NEUTPASS, brick_of_index, iabsf};
use cubecl::prelude::*;

use super::super::Voxel3dBuffers;
use super::super::engine::Voxel3dEngine;
use super::super::mutation::{MODE_CREATE, MODE_REPLACE, push as push_mutation};
use super::{
    C_BRICK_COUNT, C_ELEM_FLAMMABLE, C_ELEM_TPT_PROPS, C_ELEM_WORDS, C_LIFE_MASK, C_LIFE_SHIFT,
    C_NONE, C_PT_ACID, C_PT_COAL, C_PT_DSTW, C_PT_DUST, C_PT_EXOT, C_PT_FIRE, C_PT_GAS, C_PT_GLAS,
    C_PT_GPMP, C_PT_GRVT, C_PT_GUNP, C_PT_ISOZ, C_PT_ISZS, C_PT_LAVA, C_PT_NEUT, C_PT_NSCN,
    C_PT_OIL, C_PT_PHOT, C_PT_PLUT, C_PT_PSCN, C_PT_SPRK, C_PT_URAN, C_PT_WATR, C_PT_WOOD,
    C_TEMP_MASK, C_TEMP_SHIFT, C_TPT_NEUTPENETRATE, C_TPT_PHOTPASS, C_TY_MASK, clampf, hash_u32,
    mix_index, seed_f32, seed_i32, seed_u32,
};

/// Voxels along one brick edge.
const BRICK: u32 = 8;
/// Threads per brick: one per voxel.
const CUBE_DIM: u32 = 8;
/// World edge length.
const WORLD: i32 = 256;
/// TPT `MAX_TEMP` (`ElementDefs.h:5`); the packed field saturates earlier.
const MAX_TEMP_K: f32 = 9999.0;
/// TPT `MIN_TEMP`.
const MIN_TEMP_K: f32 = 0.0;
/// Fixed-point units per TPT pressure unit.
const PV_SCALE_F: f32 = 1024.0;
/// `CFDS = 4 / CELL` (`SimulationConfig.h:33`) with `CELL = 4`.
const CFDS: f32 = 1.0;
/// Temperature of a freshly created photon (`PHOT.cpp:35`).
const PHOT_DEFAULT_TEMP_K: f32 = 1195.15;
/// Life of a freshly created photon (`PHOT.cpp:50`).
const PHOT_DEFAULT_LIFE: u32 = 680;
/// Photon wavelength mask (`PHOT.cpp:51`).
const PHOT_WAVELENGTH: u32 = 0x3FFF_FFFF;
/// Temperature of a freshly created neutron (`NEUT.cpp:36`).
const NEUT_DEFAULT_TEMP_K: f32 = 299.15;
/// Fire temperature used by the ignition branch (`FIRE.cpp:312`).
const FIRE_DEFAULT_TEMP_K: f32 = 695.15;
/// RNG salt of the per-neighbour chain.
const NEIGHBOUR_SALT: u32 = 0xC2B2_AE35u32;

/// Fixed-point temperature to Kelvin.
#[cube]
fn temp_of(word: u32) -> f32 {
    ((word >> C_TEMP_SHIFT) & C_TEMP_MASK) as f32 * 0.125f32
}

/// Packed word of `ty` at `temp_k` with `life`.
#[cube]
fn pack_word(ty: u32, temp_k: f32, life: u32) -> u32 {
    let mut q = seed_f32(temp_k, 0.0f32);
    if temp_k > 0.0f32 {
        q = (temp_k * 8.0f32).round();
    }
    let mut temp_q = q as u32;
    if temp_q > 65_535u32 {
        temp_q = 65_535u32;
    }
    let mut life_out = seed_u32(life, life);
    if life_out > C_LIFE_MASK {
        life_out = C_LIFE_MASK;
    }
    ty | (temp_q << C_TEMP_SHIFT) | (life_out << C_LIFE_SHIFT)
}

/// TPT `rng.chance(a, b)`.
#[cube]
fn chance(seed: u32, a: u32, b: u32) -> bool {
    (hash_u32(seed) % b) < a
}

/// TPT `rng.between(lo, hi)`.
#[cube]
fn between(seed: u32, lo: u32, hi: u32) -> u32 {
    lo + hash_u32(seed) % (hi - lo + 1u32)
}

/// Coarse cell index (`CELL = 4`) of a world coordinate.
#[cube]
fn air_cell(x: u32, y: u32, z: u32) -> u32 {
    ((y >> 2u32) << 12u32) | ((z >> 2u32) << 6u32) | (x >> 2u32)
}

/// TPT `pv` at a world coordinate, in pressure units.
#[cube]
fn pv_at(pv: &mut [Atomic<i32>], x: u32, y: u32, z: u32) -> f32 {
    pv[air_cell(x, y, z) as usize].load() as f32 * (1.0f32 / PV_SCALE_F)
}

/// Adds a TPT pressure impulse to the coarse cell of `(x, y, z)`.
#[cube]
fn pv_add(pv: &mut [Atomic<i32>], x: u32, y: u32, z: u32, impulse: f32) {
    pv[air_cell(x, y, z) as usize].fetch_add((impulse * PV_SCALE_F) as i32);
}

/// World index of a coordinate, or [`C_NONE`] outside the world.
#[cube]
fn world_index(x: i32, y: i32, z: i32) -> u32 {
    let mut out = seed_i32(x, C_NONE as i32);
    // A negative coordinate wraps to a huge u32 and fails the bound.
    if (x as u32) < WORLD as u32 && (y as u32) < WORLD as u32 && (z as u32) < WORLD as u32 {
        out = (((y as u32) << 16u32) | ((z as u32) << 8u32) | x as u32) as i32;
    }
    out as u32
}

/// `PROP_*` bits of element `ty` from the GPU table.
#[cube]
fn props_of(table: &[u32], ty: u32) -> u32 {
    table[(ty as usize) * C_ELEM_WORDS + C_ELEM_TPT_PROPS]
}

/// One thread per voxel of every simulated brick.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn radioactive_kernel(
    voxel_b: &mut [u32],
    reflect_mask: &[u32],
    planned: &mut [u32],
    sim_bits: &[u32],
    edge_mode: u32,
    table: &[u32],
    aux_ctype: &mut [u32],
    aux_tmp: &mut [i32],
    aux_tmp2: &mut [i32],
    aux_tmp3: &mut [i32],
    pv: &mut [Atomic<i32>],
    sim_list: &[u32],
    mutation_queue: &mut [u32],
    mutation_count: &mut [Atomic<u32>],
    tick: u32,
) {
    let brick = sim_list[CUBE_POS_X as usize];
    let x = (brick & 31u32) * BRICK + UNIT_POS_X;
    let y = ((brick >> 10u32) & 31u32) * BRICK + UNIT_POS_Y;
    let z = ((brick >> 5u32) & 31u32) * BRICK + UNIT_POS_Z;
    let index = (y << 16u32) | (z << 8u32) | x;
    let word = voxel_b[index as usize];
    let ty = word & C_TY_MASK;

    // --- URAN (`URAN.cpp:40-51`). ----------------------------------------
    if ty == C_PT_URAN {
        let pressure = pv_at(pv, x, y, z);
        if pressure > 0.0f32 {
            let old_temp = temp_of(word);
            // The seed must be a value the branch actually keeps: `MIN_TEMP`
            // resets to 0.01 K, everything else is heated and clamped.
            let mut next_temp = seed_f32(old_temp, 0.01f32);
            if old_temp != MIN_TEMP_K {
                next_temp = clampf(
                    old_temp * (1.0f32 + pressure / 2000.0f32) + MIN_TEMP_K,
                    MIN_TEMP_K,
                    MAX_TEMP_K,
                );
            }
            voxel_b[index as usize] =
                pack_word(C_PT_URAN, next_temp, (word >> C_LIFE_SHIFT) & C_LIFE_MASK);
        }
    }

    // --- ISOZ / ISZS (`ISOZ.cpp:39-52`, `ISZS.cpp:39-52`). ---------------
    if ty == C_PT_ISOZ || ty == C_PT_ISZS {
        let seed_a = hash_u32(mix_index(index, 0x9E37_79B1u32) ^ tick ^ (ty << 8u32));
        let seed_b = hash_u32(seed_a);
        let pressure = pv_at(pv, x, y, z);
        let numerator = (-4.0f32 * pressure) as i32;
        if chance(seed_a, 1u32, 200u32)
            && numerator > 0i32
            && chance(seed_b, numerator as u32, 1000u32)
        {
            // `create_part(i, x, y, PT_PHOT)` resets the cell to PHOT's
            // DefaultProperties; the velocity roll becomes a random direction.
            voxel_b[index as usize] = pack_word(C_PT_PHOT, PHOT_DEFAULT_TEMP_K, PHOT_DEFAULT_LIFE);
            aux_ctype[index as usize] = PHOT_WAVELENGTH;
            aux_tmp[index as usize] = 0i32;
            aux_tmp2[index as usize] = velocity(
                seed_b,
                degrees(hash_u32(seed_b)),
                between(hash_u32(seed_b ^ index), 128u32, 355u32) as f32 / 127.0f32,
            );
            aux_tmp3[index as usize] = PHOT_DEFAULT_LIFE as i32;
        }
    }

    // --- NEUT (`NEUT.cpp:57-249`). ---------------------------------------
    if ty == C_PT_NEUT {
        let xi = x as i32;
        let yi = y as i32;
        let zi = z as i32;
        let pressure_factor = (3.0f32 + pv_at(pv, x, y, z)) as i32;

        for dx in -1i32..=1i32 {
            for dy in -1i32..=1i32 {
                for dz in -1i32..=1i32 {
                    if dx != 0i32 || dy != 0i32 || dz != 0i32 {
                        let ni = world_index(xi + dx, yi + dy, zi + dz);
                        if ni != C_NONE {
                            let nword = voxel_b[ni as usize];
                            let nty = nword & C_TY_MASK;
                            if nty != 0u32 {
                                let nseed = hash_u32(mix_index(ni, NEIGHBOUR_SALT) ^ tick ^ index);
                                // NEUT.cpp: WATR falls through to ICEI/SNOW.
                                if nty == C_PT_WATR || nty == C_PT_ICEI || nty == C_PT_SNOW {
                                    aux_tmp2[index as usize] =
                                        slow(aux_tmp2[index as usize], 0.995f32);
                                }
                                if nty == C_PT_WATR {
                                    // `NEUT.cpp:70-72`: 3/20 chance to distil.
                                    if chance(nseed, 3u32, 20u32) {
                                        push_mutation(
                                            mutation_queue,
                                            mutation_count,
                                            ni,
                                            MODE_REPLACE,
                                            pack_word(
                                                C_PT_DSTW,
                                                temp_of(nword),
                                                (nword >> C_LIFE_SHIFT) & C_LIFE_MASK,
                                            ),
                                            aux_ctype[ni as usize],
                                            aux_tmp[ni as usize],
                                            aux_tmp2[ni as usize],
                                            aux_tmp3[ni as usize],
                                        );
                                    }
                                } else if nty == C_PT_GUNP {
                                    // `NEUT.cpp:115-118`: 3/200 chance to DUST.
                                    if chance(nseed, 3u32, 200u32) {
                                        push_mutation(
                                            mutation_queue,
                                            mutation_count,
                                            ni,
                                            MODE_REPLACE,
                                            pack_word(
                                                C_PT_DUST,
                                                temp_of(nword),
                                                (nword >> C_LIFE_SHIFT) & C_LIFE_MASK,
                                            ),
                                            aux_ctype[ni as usize],
                                            aux_tmp[ni as usize],
                                            aux_tmp2[ni as usize],
                                            aux_tmp3[ni as usize],
                                        );
                                    }
                                } else if nty == C_PT_COAL {
                                    // `NEUT.cpp:151-154`: 1/20 chance to WOOD.
                                    if chance(nseed, 1u32, 20u32) {
                                        push_mutation(
                                            mutation_queue,
                                            mutation_count,
                                            ni,
                                            MODE_REPLACE,
                                            pack_word(
                                                C_PT_WOOD,
                                                temp_of(nword),
                                                (nword >> C_LIFE_SHIFT) & C_LIFE_MASK,
                                            ),
                                            aux_ctype[ni as usize],
                                            aux_tmp[ni as usize],
                                            aux_tmp2[ni as usize],
                                            aux_tmp3[ni as usize],
                                        );
                                    }
                                } else if nty == C_PT_OIL {
                                    // `NEUT.cpp:144-148`: 3/200 chance to GAS.
                                    if chance(nseed, 3u32, 200u32) {
                                        push_mutation(
                                            mutation_queue,
                                            mutation_count,
                                            ni,
                                            MODE_REPLACE,
                                            pack_word(
                                                C_PT_GAS,
                                                temp_of(nword),
                                                (nword >> C_LIFE_SHIFT) & C_LIFE_MASK,
                                            ),
                                            aux_ctype[ni as usize],
                                            aux_tmp[ni as usize],
                                            aux_tmp2[ni as usize],
                                            aux_tmp3[ni as usize],
                                        );
                                    }
                                } else if nty == C_PT_ACID {
                                    // `NEUT.cpp:170-174`: 1/20 chance to ISOZ.
                                    if chance(nseed, 1u32, 20u32) {
                                        push_mutation(
                                            mutation_queue,
                                            mutation_count,
                                            ni,
                                            MODE_REPLACE,
                                            pack_word(
                                                C_PT_ISOZ,
                                                temp_of(nword),
                                                (nword >> C_LIFE_SHIFT) & C_LIFE_MASK,
                                            ),
                                            aux_ctype[ni as usize],
                                            aux_tmp[ni as usize],
                                            aux_tmp2[ni as usize],
                                            aux_tmp3[ni as usize],
                                        );
                                    }
                                } else if nty == C_PT_EXOT {
                                    // `NEUT.cpp:181-185`: 1/20 chance life = 1500.
                                    // EXOT keeps its full-range life in `tmp3`
                                    // (`EXOT.cpp:48,78`), so the rewrite must
                                    // land there, not in the 8-bit word field.
                                    if chance(nseed, 1u32, 20u32) {
                                        push_mutation(
                                            mutation_queue,
                                            mutation_count,
                                            ni,
                                            MODE_REPLACE,
                                            pack_word(C_PT_EXOT, temp_of(nword), 1500u32),
                                            aux_ctype[ni as usize],
                                            aux_tmp[ni as usize],
                                            aux_tmp2[ni as usize],
                                            1500i32,
                                        );
                                    }
                                } else if nty == C_PT_PLUT {
                                    // `NEUT.cpp:75-107`: fission under pressure.
                                    if pressure_factor > 0i32
                                        && chance(nseed, pressure_factor as u32, 1000u32)
                                    {
                                        let second = hash_u32(nseed ^ 0x5BD1_E995u32);
                                        if chance(second, 1u32, 3u32) {
                                            let third = hash_u32(second);
                                            if chance(third, 2u32, 3u32) {
                                                // LAVA(PLUT): tmp = 100, ctype = PLUT.
                                                push_mutation(
                                                    mutation_queue,
                                                    mutation_count,
                                                    ni,
                                                    MODE_REPLACE,
                                                    pack_word(
                                                        C_PT_LAVA,
                                                        MAX_TEMP_K,
                                                        between(hash_u32(nseed), 240u32, 359u32),
                                                    ),
                                                    C_PT_PLUT,
                                                    100i32,
                                                    aux_tmp2[ni as usize],
                                                    aux_tmp3[ni as usize],
                                                );
                                            } else {
                                                push_mutation(
                                                    mutation_queue,
                                                    mutation_count,
                                                    ni,
                                                    MODE_REPLACE,
                                                    pack_word(
                                                        C_PT_URAN,
                                                        MAX_TEMP_K,
                                                        (nword >> C_LIFE_SHIFT) & C_LIFE_MASK,
                                                    ),
                                                    aux_ctype[ni as usize],
                                                    aux_tmp[ni as usize],
                                                    aux_tmp2[ni as usize],
                                                    aux_tmp3[ni as usize],
                                                );
                                            }
                                        } else {
                                            // 2xNEUT: the target becomes a neutron.
                                            push_mutation(
                                                mutation_queue,
                                                mutation_count,
                                                ni,
                                                MODE_REPLACE,
                                                pack_word(
                                                    C_PT_NEUT,
                                                    NEUT_DEFAULT_TEMP_K,
                                                    between(nseed, 480u32, 959u32),
                                                ),
                                                aux_ctype[ni as usize],
                                                0i32,
                                                launch_velocity(C_PT_NEUT, hash_u32(nseed)),
                                                between(nseed, 480u32, 959u32) as i32,
                                            );
                                        }
                                        pv_add(pv, x, y, z, 10.0f32 * CFDS);
                                    }
                                } else if nty == C_PT_GLAS {
                                    // `Simulation.cpp:1370-1374`: Cherenkov light.
                                    if chance(nseed, 1u32, 10u32) {
                                        let crev = hash_u32(nseed ^ 0x85EB_CA6Bu32);
                                        push_mutation(
                                            mutation_queue,
                                            mutation_count,
                                            ni,
                                            MODE_CREATE,
                                            pack_word(C_PT_PHOT, temp_of(nword), PHOT_DEFAULT_LIFE),
                                            PHOT_WAVELENGTH,
                                            0i32,
                                            launch_velocity(C_PT_PHOT, crev),
                                            PHOT_DEFAULT_LIFE as i32,
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let moving_word = voxel_b[index as usize];
    let moving_ty = moving_word & C_TY_MASK;
    if is_energy(moving_ty) {
        let flight = aux_tmp3[index as usize] as u32;
        let mut packed = aux_tmp2[index as usize];
        let self_temp = temp_of(moving_word);
        let mut dest = seed_u32(index, C_NONE);
        if moving_ty == C_PT_PHOT && (aux_ctype[index as usize] & PHOT_WAVELENGTH) == 0u32 {
            dest = C_VOID_KILL;
        } else {
            // PHOT.cpp::update checks adjacent isotopes even though both
            // have PROP_PHOTPASS (SimulationData.cpp).
            if moving_ty == C_PT_PHOT {
                for dx in -1i32..=1i32 {
                    for dy in -1i32..=1i32 {
                        for dz in -1i32..=1i32 {
                            let ni = world_index(x as i32 + dx, y as i32 + dy, z as i32 + dz);
                            if ni != C_NONE {
                                let nty = voxel_b[ni as usize] & C_TY_MASK;
                                let nseed = hash_u32(mix_index(ni, NEIGHBOUR_SALT) ^ tick ^ index);
                                if (nty == C_PT_ISOZ || nty == C_PT_ISZS)
                                    && chance(nseed, 1u32, 400u32)
                                {
                                    let hi = if nty == C_PT_ISOZ { 255u32 } else { 355u32 };
                                    let speed = between(hash_u32(nseed), 128u32, hi) / 127u32;
                                    let roll = hash_u32(hash_u32(nseed));
                                    push_mutation(
                                        mutation_queue,
                                        mutation_count,
                                        ni,
                                        MODE_REPLACE,
                                        pack_word(
                                            C_PT_PHOT,
                                            PHOT_DEFAULT_TEMP_K,
                                            PHOT_DEFAULT_LIFE,
                                        ),
                                        PHOT_WAVELENGTH,
                                        0i32,
                                        velocity(roll, degrees(roll), speed as f32),
                                        PHOT_DEFAULT_LIFE as i32,
                                    );
                                    pv_add(pv, x, y, z, -15.0f32 * CFDS);
                                    aux_tmp2[index as usize] =
                                        slow(aux_tmp2[index as usize], 0.90f32);
                                }
                            }
                        }
                    }
                }
                packed = aux_tmp2[index as usize];
            }
            let (dx, dy, dz) = delta(packed, ((flight >> 16u32) & 32767u32) as i32);
            aux_tmp3[index as usize] = ((flight + 65536u32) & 0x7FFF_FFFFu32) as i32;
            let mut steps = iabsf(dx);
            if iabsf(dy) > steps {
                steps = iabsf(dy);
            }
            if iabsf(dz) > steps {
                steps = iabsf(dz);
            }
            let mut step = seed_i32(dx, 1i32);
            while step <= steps {
                let f = step as f32 / steps as f32;
                let ni = offset_index(
                    index,
                    (dx as f32 * f + 0.5f32).floor() as i32,
                    (dy as f32 * f + 0.5f32).floor() as i32,
                    (dz as f32 * f + 0.5f32).floor() as i32,
                    edge_mode,
                );
                if ni == C_NONE {
                    if edge_mode == EDGE_VOID {
                        dest = C_VOID_KILL;
                    }
                    break;
                }
                let mut nword = seed_u32(index, 0u32);
                if sim_has(sim_bits, brick_of_index(ni)) != 0u32 {
                    nword = voxel_b[ni as usize];
                }
                let nty = nword & C_TY_MASK;
                let props = props_of(table, nty);
                if nty == 0u32 {
                    dest = ni;
                } else if nty == C_PT_VOID {
                    dest = C_VOID_KILL;
                    break;
                } else if moving_ty == C_PT_PHOT
                    && nty == C_PT_GPMP
                    && (nword >> C_LIFE_SHIFT) == 0u32
                {
                    // Simulation.cpp::try_move preserves velocity and life.
                    voxel_b[index as usize] = (moving_word & !C_TY_MASK) | C_PT_GRVT;
                    aux_tmp[index as usize] = (temp_of(nword) - 273.15f32) as i32;
                    break;
                } else if moving_ty == C_PT_NEUT && (props & C_TPT_NEUTPENETRATE) != 0u32 {
                    // Simulation.cpp::try_move swaps penetrated matter.
                    let dword = nword;
                    let self_word = moving_word;
                    dest = ni;
                    push_mutation(
                        mutation_queue,
                        mutation_count,
                        dest,
                        MODE_REPLACE,
                        self_word,
                        aux_ctype[index as usize],
                        aux_tmp[index as usize],
                        aux_tmp2[index as usize],
                        aux_tmp3[index as usize],
                    );
                    push_mutation(
                        mutation_queue,
                        mutation_count,
                        index,
                        MODE_REPLACE,
                        dword,
                        aux_ctype[dest as usize],
                        aux_tmp[dest as usize],
                        aux_tmp2[dest as usize],
                        aux_tmp3[dest as usize],
                    );
                    dest = C_NONE;
                    break;
                } else if !is_energy(nty)
                    && moving_ty != C_PT_GRVT
                    && !(moving_ty == C_PT_NEUT && (props & C_TPT_NEUTPASS) != 0u32)
                    && !(moving_ty == C_PT_PHOT
                        && ((props & C_TPT_PHOTPASS) != 0u32
                            || (nty == C_PT_GPMP && (nword >> C_LIFE_SHIFT) < 10u32)))
                {
                    // SimulationData.cpp::init_can_move. No other GRVT
                    // exclusions are present in the 3D element table.
                    if moving_ty == C_PT_PHOT {
                        let nseed = hash_u32(mix_index(ni, NEIGHBOUR_SALT) ^ tick ^ index);
                        if nty == C_PT_PSCN {
                            // `Simulation.cpp:1568-1580` photoelectric effect:
                            // a PSCN with a face-adjacent NSCN sparks.
                            let nx = ni & 255u32;
                            let nz = (ni >> 8u32) & 255u32;
                            let ny = (ni >> 16u32) & 255u32;
                            let mut has_nscn = seed_u32(ni, 0u32);
                            for ox in -1i32..=1i32 {
                                for oz in -1i32..=1i32 {
                                    for oy in -1i32..=1i32 {
                                        let faces = (ox == 0i32) as u32
                                            + (oy == 0i32) as u32
                                            + (oz == 0i32) as u32;
                                        if faces == 2u32 {
                                            let ci = world_index(
                                                nx as i32 + ox,
                                                ny as i32 + oy,
                                                nz as i32 + oz,
                                            );
                                            if ci != C_NONE
                                                && (voxel_b[ci as usize] & C_TY_MASK) == C_PT_NSCN
                                            {
                                                has_nscn = 1u32;
                                            }
                                        }
                                    }
                                }
                            }
                            if has_nscn != 0u32 && ((nword >> C_LIFE_SHIFT) & C_LIFE_MASK) == 0u32 {
                                push_mutation(
                                    mutation_queue,
                                    mutation_count,
                                    ni,
                                    MODE_REPLACE,
                                    pack_word(C_PT_SPRK, temp_of(nword), 4u32),
                                    C_PT_PSCN,
                                    aux_tmp[ni as usize],
                                    aux_tmp2[ni as usize],
                                    aux_tmp3[ni as usize],
                                );
                            }
                        } else {
                            // `FIRE.cpp:304-321` via `PHOT.cpp:65-67`: a hot
                            // photon ignites flammable matter one time in ten.
                            let flammable = table[(nty as usize) * C_ELEM_WORDS + C_ELEM_FLAMMABLE];
                            if self_temp > 506.0f32
                                && chance(hash_u32(nseed ^ 0x85EB_CA6Bu32), 1u32, 10u32)
                                && flammable > 0u32
                                && chance(nseed, flammable, 1000u32)
                            {
                                push_mutation(
                                    mutation_queue,
                                    mutation_count,
                                    ni,
                                    MODE_REPLACE,
                                    pack_word(
                                        C_PT_FIRE,
                                        FIRE_DEFAULT_TEMP_K + flammable as f32 * 0.5f32,
                                        between(nseed, 180u32, 259u32),
                                    ),
                                    0u32,
                                    0i32,
                                    aux_tmp2[ni as usize],
                                    aux_tmp3[ni as usize],
                                );
                            }
                        }
                        aux_ctype[index as usize] &= reflect_mask[nty as usize];
                    }
                    // Simulation.cpp:3015-3099. A second blocked move while
                    // FLAG_STAGNANT is set kills the ray. Use bit 31 of tmp3.
                    let bounce_seed = hash_u32(mix_index(index, NEIGHBOUR_SALT) ^ tick);
                    dest = C_VOID_KILL;
                    if (flight & 0x8000_0000u32) == 0u32
                        && !(moving_ty == C_PT_NEUT && chance(bounce_seed, 1u32, 10u32))
                        && !(moving_ty == C_PT_PHOT
                            && (aux_ctype[index as usize] & PHOT_WAVELENGTH) == 0u32)
                    {
                        let (ok, bounced) = reflect(voxel_b, table, moving_ty, index, packed);
                        if ok || moving_ty == C_PT_NEUT {
                            aux_tmp2[index as usize] = bounced;
                            aux_tmp3[index as usize] =
                                ((flight & 65535u32) | 0x8000_0000u32) as i32;
                            dest = C_NONE;
                        }
                    }
                    break;
                }
                step += 1i32;
            }
        }
        planned[index as usize] = dest;
    }
}
/// Runs the radioactive pass over the tick's bricks.
pub(crate) fn apply(engine: &Voxel3dEngine) {
    let bufs: &Voxel3dBuffers = &engine.bufs;
    unsafe {
        radioactive_kernel::launch_unchecked(
            &engine.client,
            CubeCount::Dynamic(bufs.sim_count.clone().binding()),
            CubeDim::new_3d(CUBE_DIM, CUBE_DIM, CUBE_DIM),
            BufferArg::from_raw_parts(bufs.voxel_b.clone(), tpt_core::voxel3d::VOXEL_COUNT),
            BufferArg::from_raw_parts(engine.elements.reflect.clone(), 256),
            BufferArg::from_raw_parts(bufs.voxel_a.clone(), tpt_core::voxel3d::VOXEL_COUNT),
            BufferArg::from_raw_parts(bufs.sim_bits.clone(), super::C_BRICK_WORDS as usize),
            engine.config.edge_mode as u32,
            BufferArg::from_raw_parts(engine.elements.table.clone(), C_ELEM_WORDS * 256),
            BufferArg::from_raw_parts(bufs.aux_ctype.clone(), tpt_core::voxel3d::VOXEL_COUNT),
            BufferArg::from_raw_parts(bufs.aux_tmp.clone(), tpt_core::voxel3d::VOXEL_COUNT),
            BufferArg::from_raw_parts(bufs.aux_tmp2.clone(), tpt_core::voxel3d::VOXEL_COUNT),
            BufferArg::from_raw_parts(bufs.aux_tmp3.clone(), tpt_core::voxel3d::VOXEL_COUNT),
            BufferArg::from_raw_parts(engine.air.pv.clone(), tpt_core::voxel3d::AIR_COUNT),
            BufferArg::from_raw_parts(bufs.sim_list.clone(), C_BRICK_COUNT as usize),
            BufferArg::from_raw_parts(
                bufs.mutation_queue.clone(),
                (super::super::mutation::MUTATION_CAPACITY
                    * super::super::mutation::MUTATION_STRIDE) as usize,
            ),
            BufferArg::from_raw_parts(bufs.mutation_count.clone(), 3),
            engine.tick as u32,
        );
    }
}
