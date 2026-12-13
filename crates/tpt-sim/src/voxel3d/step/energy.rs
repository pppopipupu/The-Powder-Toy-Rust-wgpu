//! Energy creation and sub-voxel motion (Simulation.cpp, PHOT.cpp,
//! GRVT.cpp and NEUT.cpp). The voxel grid has no separate particle slots.
//! For these three types tmp2 stores velocity and tmp3 stores the full
//! remaining life (low 16 bits) and flight age (bits 16..30). Bit 31 marks a reflection.
use super::{C_PT_GRVT, C_PT_NEUT, C_PT_PHOT, hash_u32, seed_f32, seed_i32};
use cubecl::prelude::*;

#[cube]
pub fn is_energy(ty: u32) -> bool {
    ty == C_PT_PHOT || ty == C_PT_NEUT || ty == C_PT_GRVT
}

/// PHOT.cpp and NEUT.cpp scale both velocity components on interaction.
#[cube]
pub fn slow(packed: i32, factor: f32) -> i32 {
    let a = ((packed >> 15i32) & 32767i32) - 16384i32;
    let b = (packed & 32767i32) - 16384i32;
    let x = (a as f32 * factor).round() as i32 + 16384i32;
    let y = (b as f32 * factor).round() as i32 + 16384i32;
    ((packed as u32 & 0xC000_0000u32) | ((x as u32) << 15u32) | y as u32) as i32
}

/// Apply the C++ planar launch in one of the three coordinate planes.
/// Two signed Q11 components fit in 15 bits each, including SING's speed 5.
#[cube]
pub fn velocity(seed: u32, angle: f32, speed: f32) -> i32 {
    let a = (speed * angle.cos() * 2048.0f32).round() as i32;
    let b = (speed * angle.sin() * 2048.0f32).round() as i32;
    (((hash_u32(seed) % 3u32) << 30u32)
        | (((a + 16384i32) as u32) << 15u32)
        | ((b + 16384i32) as u32)) as i32
}

#[cube]
pub fn degrees(seed: u32) -> f32 {
    (seed % 360u32) as f32 * (core::f32::consts::PI / 180.0f32)
}

// PHOT.cpp::create specifies the rounded literal 0.78540f.
#[cube]
#[allow(clippy::approx_constant)]
pub fn launch_velocity(ty: u32, seed: u32) -> i32 {
    let mut angle = degrees(seed);
    let mut speed = seed_f32(angle, 2.0f32);
    if ty == C_PT_PHOT {
        // PHOT.cpp::create
        angle = (seed % 8u32) as f32 * 0.78540f32;
        speed = 3.0f32;
    } else if ty == C_PT_NEUT {
        // NEUT.cpp::create
        speed = (128u32 + hash_u32(seed) % 128u32) as f32 / 127.0f32;
    }
    velocity(hash_u32(seed), angle, speed)
}

/// Difference of rounded positions preserves fractional travel between
/// ticks without accumulating a whole-voxel rounding error per step.
#[cube]
fn displacement(v: i32, age: i32) -> i32 {
    ((v * (age + 1i32) + 1024i32) >> 11i32) - ((v * age + 1024i32) >> 11i32)
}

#[cube]
pub fn delta(packed: i32, age: i32) -> (i32, i32, i32) {
    let plane = (packed as u32) >> 30u32;
    let a = displacement(((packed >> 15i32) & 32767i32) - 16384i32, age);
    let b = displacement((packed & 32767i32) - 16384i32, age);
    let mut dx = seed_i32(a, a);
    let mut dy = seed_i32(b, b);
    let mut dz = seed_i32(a, 0i32);
    if plane == 1u32 {
        dy = 0i32;
        dz = b;
    } else if plane == 2u32 {
        dx = 0i32;
        dy = a;
        dz = b;
    }
    (dx, dy, dz)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_travel_accumulates_in_each_plane() {
        // PHOT.cpp::create, diagonal launch at speed 3.
        for plane in 0..3u32 {
            let packed = ((plane << 30) | ((16384 + 4344) << 15) | (16384 - 4344)) as i32;
            let mut pos = [0; 3];
            for age in 0..100 {
                let (x, y, z) = delta(packed, age);
                pos[0] += x;
                pos[1] += y;
                pos[2] += z;
            }
            assert_eq!(
                pos,
                [[212, -212, 0], [212, 0, -212], [0, 212, -212]][plane as usize]
            );
        }
    }

    #[test]
    fn neutron_moderation_preserves_plane_and_signs() {
        let packed = ((2u32 << 30) | ((16384 - 2048) << 15) | (16384 + 2048)) as i32;
        assert_eq!(delta(slow(packed, 0.995), 0), (0, -1, 1));
    }
}
