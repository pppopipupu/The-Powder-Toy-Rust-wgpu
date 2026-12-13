//! Simulation.cpp::get_normal_interp, get_normal, find_next_boundary and
//! direction_to_map. Trace both ends of the surface in the ray's launch
//! plane. SimulationConfig.h defines NORMAL_FRAC=16, NORMAL_INTERP=20,
//! SURF_RANGE=10 and NORMAL_MIN_EST=3.
use super::{
    C_ELEM_TPT_PROPS, C_ELEM_WORDS, C_PT_GPMP, C_PT_PHOT, C_PT_VOID, C_TPT_NEUTPASS,
    C_TPT_NEUTPENETRATE, C_TPT_PHOTPASS, C_TY_MASK, energy::is_energy, seed_i32, seed_u32,
};
use cubecl::prelude::*;

#[cube]
fn direction(dx: f32, dy: f32) -> u32 {
    ((dx >= 0.0f32) as u32)
        | (((dx + dy >= 0.0f32) as u32) << 1u32)
        | (((dy >= 0.0f32) as u32) << 2u32)
        | (((dy - dx >= 0.0f32) as u32) << 3u32)
        | (((dx <= 0.0f32) as u32) << 4u32)
        | (((dx + dy <= 0.0f32) as u32) << 5u32)
        | (((dy <= 0.0f32) as u32) << 6u32)
        | (((dy - dx <= 0.0f32) as u32) << 7u32)
}

// CubeCL does not expand RangeInclusive::contains.
#[allow(clippy::manual_range_contains)]
#[cube]
fn offset(i: u32) -> (i32, i32) {
    let mut a = seed_i32(i as i32, 0i32);
    let mut b = seed_i32(i as i32, 0i32);
    if i <= 1u32 || i == 7u32 {
        a = 1i32;
    } else if i >= 3u32 && i <= 5u32 {
        a = -1i32;
    }
    if i >= 1u32 && i <= 3u32 {
        b = 1i32;
    } else if i >= 5u32 {
        b = -1i32;
    }
    (a, b)
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn blocking(
    world: &mut [u32],
    table: &[u32],
    ty: u32,
    base: u32,
    plane: u32,
    x: i32,
    y: i32,
) -> bool {
    let mut out = seed_u32(base, 1u32);
    if (x as u32) < 256u32 && (y as u32) < 256u32 {
        let mut idx = base | (x as u32) | ((y as u32) << 16u32);
        if plane == 1u32 {
            idx = base | (x as u32) | ((y as u32) << 8u32);
        } else if plane == 2u32 {
            idx = base | ((x as u32) << 16u32) | ((y as u32) << 8u32);
        }
        let word = world[idx as usize];
        let target = word & C_TY_MASK;
        let props = table[(target as usize) * C_ELEM_WORDS + C_ELEM_TPT_PROPS];
        if target == 0u32 || target == C_PT_VOID || is_energy(target) {
            out = 0u32;
        } else if ty == C_PT_PHOT {
            if (props & C_TPT_PHOTPASS) != 0u32 || (target == C_PT_GPMP && (word >> 24u32) < 10u32)
            {
                out = 0u32;
            }
        } else if (props & (C_TPT_NEUTPASS | C_TPT_NEUTPENETRATE)) != 0u32 {
            out = 0u32;
        }
    }
    out != 0u32
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn next(
    world: &mut [u32],
    table: &[u32],
    ty: u32,
    base: u32,
    plane: u32,
    x: i32,
    y: i32,
    dm: u32,
    prev: u32,
    reverse: bool,
) -> u32 {
    let mut result = seed_u32(base, 8u32);
    if x > 0i32 && x < 255i32 && y > 0i32 && y < 255i32 {
        let mut allowed = dm;
        if prev < 8u32 {
            allowed &= (1u32 << prev)
                | (1u32 << ((prev + 1u32) & 7u32))
                | (1u32 << ((prev + 7u32) & 7u32));
        }
        let mut mask = seed_u32(base, 0u32);
        for i in 0..8u32 {
            let (a, b) = offset(i);
            if (allowed & (1u32 << i)) != 0u32
                && blocking(world, table, ty, base, plane, x + a, y + b)
            {
                mask |= 1u32 << i;
            }
        }
        for i in 0..8u32 {
            let n = (i + if reverse { 1u32 } else { 7u32 }) & 7u32;
            if (mask & (1u32 << i)) != 0u32 && (mask & (1u32 << n)) == 0u32 {
                result = i;
                break;
            }
        }
    }
    result
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn walk(
    world: &mut [u32],
    table: &[u32],
    ty: u32,
    base: u32,
    plane: u32,
    start_x: i32,
    start_y: i32,
    dm: u32,
    reverse: bool,
) -> (i32, i32, u32) {
    let mut x = start_x;
    let mut y = start_y;
    let mut prev = seed_u32(base, 8u32);
    let mut count = seed_u32(base, 0u32);
    for _ in 0..10u32 {
        let i = next(world, table, ty, base, plane, x, y, dm, prev, reverse);
        if i == 8u32 {
            break;
        }
        let (a, b) = offset(i);
        x += a;
        y += b;
        prev = i;
        count += 1u32;
    }
    (x, y, count)
}

/// Simulation.cpp:3065-3099 defers movement after a successful reflection.
#[cube]
pub fn reflect(world: &mut [u32], table: &[u32], ty: u32, index: u32, packed: i32) -> (bool, i32) {
    let plane = (packed as u32) >> 30u32;
    let vx = (((packed >> 15i32) & 32767i32) - 16384i32) as f32 / 2048.0f32;
    let vy = ((packed & 32767i32) - 16384i32) as f32 / 2048.0f32;
    let mut base = index & 0xFF00u32;
    let mut a = (index & 255u32) as f32;
    let mut b = (index >> 16u32) as f32;
    if plane == 1u32 {
        base = index & 0xFF0000u32;
        b = ((index >> 8u32) & 255u32) as f32;
    } else if plane == 2u32 {
        base = index & 255u32;
        a = (index >> 16u32) as f32;
        b = ((index >> 8u32) & 255u32) as f32;
    }
    let mut result = packed;
    let mut found = seed_u32(index, 0u32);
    let mut x = seed_i32(index as i32, 0i32);
    let mut y = seed_i32(index as i32, 0i32);
    for _ in 0..20u32 {
        x = (a + 0.5f32) as i32;
        y = (b + 0.5f32) as i32;
        if (x as u32) >= 256u32 || (y as u32) >= 256u32 {
            break;
        }
        if blocking(world, table, ty, base, plane, x, y)
            && !(blocking(world, table, ty, base, plane, x - 1i32, y)
                && blocking(world, table, ty, base, plane, x + 1i32, y)
                && blocking(world, table, ty, base, plane, x, y - 1i32)
                && blocking(world, table, ty, base, plane, x, y + 1i32))
        {
            found = 1u32;
            break;
        }
        a += vx / 16.0f32;
        b += vy / 16.0f32;
    }
    let mut ok = seed_u32(index, 0u32);
    if found != 0u32 {
        let (lx, ly, lc) = walk(
            world,
            table,
            ty,
            base,
            plane,
            x,
            y,
            direction(-vy, vx),
            true,
        );
        let (rx, ry, rc) = walk(
            world,
            table,
            ty,
            base,
            plane,
            x,
            y,
            direction(vy, -vx),
            false,
        );
        if lc + rc >= 3u32 && (lx != rx || ly != ry) {
            let ex = (rx - lx) as f32;
            let ey = (ry - ly) as f32;
            let inv = 1.0f32 / (ex * ex + ey * ey).sqrt();
            let nx = ey * inv;
            let ny = -ex * inv;
            let dp = nx * vx + ny * vy;
            let u = ((vx - 2.0f32 * dp * nx) * 2048.0f32).round() as i32 + 16384i32;
            let v = ((vy - 2.0f32 * dp * ny) * 2048.0f32).round() as i32 + 16384i32;
            result = ((plane << 30u32) | ((u as u32) << 15u32) | (v as u32)) as i32;
            ok = 1u32;
        }
    }
    (ok != 0u32, result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn photon_reflects_at_a_flat_metal_surface_in_each_plane() {
        use tpt_core::constants::PT_METL;
        let table = tpt_core::voxel3d::gpu_table();
        let mut world = vec![0; 32 * 65536];
        let index = 16 * 65536 + 16 * 256 + 16;
        for plane in 0..3u32 {
            world.fill(0);
            let (u, v) = match plane {
                0 => (1, 65536),
                1 => (1, 256),
                _ => (65536, 256),
            };
            for y in 2..=30 {
                world[(index + 2 * u + y * v - 16 * v) as usize] = PT_METL;
            }
            let packed = ((plane << 30) | ((16384 + 3 * 2048) << 15) | 16384) as i32;
            let (ok, bounced) = reflect(&mut world, &table, C_PT_PHOT, index, packed);
            assert!(ok);
            assert_eq!(
                bounced as u32,
                (plane << 30) | ((16384 - 3 * 2048) << 15) | 16384
            );
        }
    }
}
