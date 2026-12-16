//! IEEE-754 canonicalization and overflow-free 1-ULP split-point arithmetic.

#![deny(unsafe_code)]

/// Canonicalizes IEEE-754 `-0.0` (`0x8000_0000_0000_0000`) to `+0.0` (`0x0000_0000_0000_0000`)
/// while preserving `NaN` and every finite subnormal (`±5e-324..=±2.225e-308`) bit-for-bit.
#[inline]
pub fn canonicalize_f64(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Computes a finite split upper bound `u` strictly separating two canonicalized finite floats
/// `a < b` under closed-right bin semantics (`value <= upper_bound`).
///
/// # Mathematical Guarantee
/// For all finite IEEE-754 `f64` values `a < b` (including `0.0` vs `5e-324`, adjacent
/// subnormals, 1-ULP neighbors `[1.0, 1.0 + f64::EPSILON]`, and extreme `[1e308, f64::MAX]`
/// or `[-f64::MAX, f64::MAX]`):
/// 1. `u` is finite (never overflows to `±inf`), and
/// 2. `a <= u < b` always holds (`a <= u` is `true` and `b <= u` is `false`).
#[inline]
pub fn safe_upper_bound_midpoint(a: f64, b: f64) -> f64 {
    debug_assert!(a.is_finite() && b.is_finite() && a < b);
    let mid = if (a >= 0.0) == (b >= 0.0) {
        a + 0.5 * (b - a)
    } else {
        0.5 * a + 0.5 * b
    };
    let clamped = if mid >= b {
        b.next_down()
    } else if mid < a {
        a
    } else {
        mid
    };
    canonicalize_f64(clamped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Xoshiro256PlusPlus;

    #[test]
    fn canonicalize_f64_normalizes_negative_zero_and_preserves_subnormals_and_nan() {
        assert_eq!(canonicalize_f64(-0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(canonicalize_f64(0.0).to_bits(), 0.0f64.to_bits());

        let min_pos_subnormal = f64::from_bits(1);
        let min_neg_subnormal = -min_pos_subnormal;
        let max_subnormal = f64::from_bits(0x000F_FFFF_FFFF_FFFF);
        let samples = [
            min_pos_subnormal,
            min_neg_subnormal,
            1.4e-45,
            -1.4e-45,
            1e-40,
            -1e-40,
            1e-36,
            -1e-36,
            max_subnormal,
            -max_subnormal,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::MAX,
            -f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for v in samples {
            assert_eq!(canonicalize_f64(v).to_bits(), v.to_bits());
        }

        let nan = f64::from_bits(0x7FF8_0000_0000_0042);
        let canon_nan = canonicalize_f64(nan);
        assert!(canon_nan.is_nan());
        assert_eq!(canon_nan.to_bits(), nan.to_bits());
    }

    fn assert_strict_separator(a: f64, b: f64) {
        let u = safe_upper_bound_midpoint(a, b);
        assert!(
            u.is_finite(),
            "midpoint overflowed for ({a:e}, {b:e}) -> {u:?}"
        );
        assert!(
            a <= u && u < b,
            "separator invariant failed for ({a:e}, {b:e}) -> {u:e}"
        );
        assert!(a.le(&u) && !b.le(&u));
        // Never emit -0.0.
        assert_ne!(u.to_bits(), (-0.0f64).to_bits());
    }

    #[test]
    fn t04_midpoint_separates_1ulp_subnormals_and_extreme_f64_max_without_overflow() {
        let min_sub = f64::from_bits(1); // ~4.94e-324 (5e-324)
        let two_sub = f64::from_bits(2);
        let three_sub = f64::from_bits(3);

        // Zero and subnormal 1-ULP neighbors.
        assert_strict_separator(0.0, min_sub);
        assert_strict_separator(-0.0, min_sub);
        assert_strict_separator(-min_sub, 0.0);
        assert_strict_separator(-min_sub, min_sub);
        assert_strict_separator(min_sub, two_sub);
        assert_strict_separator(two_sub, three_sub);
        assert_strict_separator(-two_sub, -min_sub);
        assert_strict_separator(-three_sub, -two_sub);
        assert_strict_separator(1.4e-45, (1.4e-45_f64).next_up());
        assert_strict_separator(1e-40, 1e-36);
        assert_strict_separator(-1e-36, -1e-40);

        // Even and odd LSB 1-ULP neighbors around 1.0 and -1.0.
        let one_even = 1.0_f64;
        let one_odd = one_even.next_up();
        let one_even2 = one_odd.next_up();
        assert_strict_separator(one_even, one_odd);
        assert_strict_separator(one_odd, one_even2);
        assert_strict_separator(one_even.next_down(), one_even);
        assert_strict_separator(-one_odd, -one_even);
        assert_strict_separator(-one_even2, -one_odd);

        // Extreme f64::MAX pairs (LightGBM `(a + b) / 2.0` overflows to +inf here!).
        assert_strict_separator(1.0e308, 1.5e308);
        assert_strict_separator(1.0e308, f64::MAX);
        assert_strict_separator(f64::MAX.next_down(), f64::MAX);
        assert_strict_separator(f64::MAX.next_down().next_down(), f64::MAX.next_down());
        assert_strict_separator(-f64::MAX, -1.0e308);
        assert_strict_separator(-f64::MAX, (-f64::MAX).next_up());
        assert_strict_separator((-f64::MAX).next_up(), (-f64::MAX).next_up().next_up());

        // Extreme opposite-sign pairs.
        assert_strict_separator(-f64::MAX, f64::MAX);
        assert_strict_separator(-f64::MAX, 0.0);
        assert_strict_separator(0.0, f64::MAX);
        assert_strict_separator(-f64::MIN_POSITIVE, f64::MAX);
        assert_strict_separator(-f64::MAX, f64::MIN_POSITIVE);
    }

    #[test]
    fn t04_midpoint_property_over_random_ieee754_bit_patterns() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0x004D_3254_3034_u64);
        #[cfg(miri)]
        const PAIRS: usize = 256;
        #[cfg(not(miri))]
        const PAIRS: usize = 10_000;

        for _ in 0..PAIRS {
            let a_raw = f64::from_bits(rng.next_u64());
            let b_raw = f64::from_bits(rng.next_u64());
            if !a_raw.is_finite() || !b_raw.is_finite() {
                continue;
            }
            let a = canonicalize_f64(a_raw);
            let b = canonicalize_f64(b_raw);
            if a < b {
                assert_strict_separator(a, b);
                // Also test immediate 1-ULP neighbor of `a` (always <= b).
                let next = canonicalize_f64(a.next_up());
                if next.is_finite() && a < next {
                    assert_strict_separator(a, next);
                }
            } else if b < a {
                assert_strict_separator(b, a);
            }
        }
    }
}
