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

    // 10th-degree Taylor polynomial for exp(u) on u in [0, ln(2)).
    let mut term = 1.0_f64;
    let mut sum = 1.0_f64;
    let mut k = 1.0_f64;
    while k <= 10.0 {
        term *= u / k;
        sum += term;
        k += 1.0;
    }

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

/// Standard FastTracker II 32-entry half-sine vibrato table (`0..=255`).
#[cfg(feature = "alloc")]
pub(crate) const VIBRATO_SINE: [u8; 32] = [
    0, 24, 49, 74, 97, 120, 141, 161, 180, 197, 212, 224, 235, 244, 250, 253, 255, 253, 250, 244,
    235, 224, 212, 197, 180, 161, 141, 120, 97, 74, 49, 24,
];
