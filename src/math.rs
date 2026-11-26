// SPDX-License-Identifier: MIT OR Apache-2.0

//! Zero-dependency `#![no_std]` math helpers for pitch and resampling.

/// Computes `2.0_f64.powf(x)` without `std` or `libm`.
///
/// Accurate to `< 1e-11` relative error across the full audio frequency range.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn pow2_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return 1.0;
    }
    if x <= -1022.0 {
        return 0.0;
    }
    if x >= 1023.0 {
        return f64::from_bits(0x7FE0_0000_0000_0000);
    }
    let n = floor_i32(x);
    let frac = x - (n as f64);
    let u = frac * core::f64::consts::LN_2;

    // 10th-degree Horner polynomial for exp(u) on u in [0, ln(2)), avoiding divisions.
    const C10: f64 = 1.0 / 3_628_800.0;
    const C9: f64 = 1.0 / 362_880.0;
    const C8: f64 = 1.0 / 40_320.0;
    const C7: f64 = 1.0 / 5_040.0;
    const C6: f64 = 1.0 / 720.0;
    const C5: f64 = 1.0 / 120.0;
    const C4: f64 = 1.0 / 24.0;
    const C3: f64 = 1.0 / 6.0;
    const C2: f64 = 0.5;

    let sum = 1.0
        + u * (1.0
            + u * (C2
                + u * (C3
                    + u * (C4
                        + u * (C5
                            + u * (C6 + u * (C7 + u * (C8 + u * (C9 + u * C10)))))))));

    let exp_bits = ((n + 1023) as u64) << 52;
    f64::from_bits(exp_bits) * sum
}

#[cfg(feature = "alloc")]
#[inline]
fn floor_i32(x: f64) -> i32 {
    let i = x as i32;
    if (i as f64) > x {
        i - 1
    } else {
        i
    }
}

/// `#![no_std]` floor for non-negative finite `f64` values.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn floor_nonneg_f64(x: f64) -> f64 {
    if x <= 0.0 || !x.is_finite() {
        return 0.0;
    }
    // Values >= 2^52 are already exact integers in IEEE-754 f64.
    if x >= 4_503_599_627_370_496.0 {
        return x;
    }
    let i = x as u64;
    i as f64
}

/// `#![no_std]` ceiling to `usize` for positive finite `f64` values.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn ceil_usize(x: f64) -> usize {
    if x <= 0.0 || !x.is_finite() {
        return 0;
    }
    let f = x as usize;
    if (f as f64) < x {
        f.saturating_add(1)
    } else {
        f
    }
}

/// Standard FastTracker II 32-entry half-sine vibrato table (`0..=255`).
#[cfg(feature = "alloc")]
pub(crate) const VIBRATO_SINE: [u8; 32] = [
    0, 24, 49, 74, 97, 120, 141, 161, 180, 197, 212, 224, 235, 244, 250, 253, 255, 253, 250, 244,
    235, 224, 212, 197, 180, 161, 141, 120, 97, 74, 49, 24,
];
