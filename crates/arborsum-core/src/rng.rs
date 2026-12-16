//! Bit-exact deterministic pseudo-random number generators.
//!
//! Implements Blackman & Vigna's `SplitMix64` and `Xoshiro256++` directly in
//! pure Rust so synthetic datasets, subsampling, and parallel streams remain
//! bit-for-bit reproducible across platforms without external dependency drift.

/// 64-bit SplitMix64 generator, primarily used to seed [`Xoshiro256PlusPlus`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new `SplitMix64` stream initialized with `seed`.
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the internal state and returns the next 64-bit pseudo-random word.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// 256-bit `xoshiro256++` generator with $2^{128}$ jump support and portable Gaussian draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xoshiro256PlusPlus {
    s: [u64; 4],
}

impl Xoshiro256PlusPlus {
    /// Initializes `Xoshiro256++` from a 64-bit seed using four consecutive [`SplitMix64`] draws.
    #[inline]
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        Self {
            s: [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()],
        }
    }

    /// Generates the next 64-bit unsigned integer.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Advances the generator state by $2^{128}$ steps in constant time.
    ///
    /// Useful for carving non-overlapping parallel sub-streams out of a single parent state.
    pub fn jump(&mut self) {
        const JUMP: [u64; 4] = [
            0x180e_c6d3_3cfd_0aba,
            0xd5a6_1266_f0c9_392c,
            0xa958_2618_e03f_c9aa,
            0x39ab_dc45_29b1_661c,
        ];

        let mut s0 = 0u64;
        let mut s1 = 0u64;
        let mut s2 = 0u64;
        let mut s3 = 0u64;

        for &word in &JUMP {
            for bit in 0..64 {
                if (word & (1u64 << bit)) != 0 {
                    s0 ^= self.s[0];
                    s1 ^= self.s[1];
                    s2 ^= self.s[2];
                    s3 ^= self.s[3];
                }
                let _ = self.next_u64();
            }
        }

        self.s = [s0, s1, s2, s3];
    }

    /// Derives a deterministic independent sub-stream for block-parallel sampling.
    #[inline]
    pub fn fork_stream(&self, stream_id: u64) -> Self {
        let mixed = self.s[0]
            ^ self.s[1].rotate_left(17)
            ^ self.s[2].rotate_left(33)
            ^ self.s[3].rotate_left(49)
            ^ stream_id.wrapping_mul(0xD1B5_4A32_D192_ED03);
        let mut sm = SplitMix64::new(mixed);
        let derived_seed = sm.next_u64() ^ stream_id.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        Self::from_seed(derived_seed)
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)` using the top 53 bits.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)` using the top 24 bits.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Generates an independent pair of standard normal variates `N(0, 1)` via the
    /// Marsaglia polar method (avoiding `sin`/`cos` libm platform drift).
    #[inline]
    pub fn next_normal_pair(&mut self) -> (f64, f64) {
        loop {
            let u = 2.0 * self.next_f64() - 1.0;
            let v = 2.0 * self.next_f64() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                return (u * scale, v * scale);
            }
        }
    }

    /// Returns an unbiased uniform integer in `0..bound`.
    ///
    /// # Panics
    ///
    /// Panics if `bound == 0`.
    #[inline]
    pub(crate) fn next_usize_below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "upper bound must be > 0");
        let bound_u64 = bound as u64;
        let threshold = bound_u64.wrapping_neg() % bound_u64;
        loop {
            let r = self.next_u64();
            if r >= threshold {
                return (r % bound_u64) as usize;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_exact_vector_seed_zero() {
        let mut rng = SplitMix64::new(0);
        let draws = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        assert_eq!(
            draws,
            [
                0xE220_A839_7B1D_CDAF,
                0x6E78_9E6A_A1B9_65F4,
                0x06C4_5D18_8009_454F,
                0xF88B_B8A8_724C_81EC,
            ]
        );
    }

    #[test]
    fn splitmix64_exact_vector_seed_arborsum_ascii() {
        let mut rng = SplitMix64::new(0x4152_424F_5253_554D);
        let draws = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        assert_eq!(
            draws,
            [
                0x0D92_7CAF_0BFF_5D60,
                0xF5C9_F792_D434_BFF0,
                0x373D_F468_9DDF_8022,
                0xBFCA_4CF5_D139_817E,
            ]
        );
    }

    #[test]
    fn xoshiro256pp_exact_vector_seed_zero() {
        let mut rng = Xoshiro256PlusPlus::from_seed(0);
        let draws = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        assert_eq!(
            draws,
            [
                0x5317_5D61_490B_23DF,
                0x61DA_6F3D_C380_D507,
                0x5C0F_DF91_EC9A_7BFC,
                0x02EE_BF8C_3BBE_5E1A,
                0x7ECA_04EB_AF4A_5EEA,
                0x0543_C377_57F0_8D9A,
            ]
        );
    }

    #[test]
    fn xoshiro256pp_exact_vector_seed_42() {
        let mut rng = Xoshiro256PlusPlus::from_seed(42);
        let draws = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        assert_eq!(
            draws,
            [
                0xD076_4D4F_4476_689F,
                0x519E_4174_576F_3791,
                0xFBE0_7CFB_0C24_ED8C,
                0xB37D_9F60_0CD8_35B8,
                0xCB23_1C38_7484_6A73,
                0x968D_9F00_4E50_DE7D,
            ]
        );
    }

    #[test]
    fn xoshiro256pp_exact_vector_seed_42_after_jump() {
        let mut rng = Xoshiro256PlusPlus::from_seed(42);
        let before_jump = rng;
        rng.jump();
        assert_ne!(rng, before_jump);

        let draws = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        assert_eq!(
            draws,
            [
                0xC0B6_F4BE_293B_1AE5,
                0x5DB3_DD96_83E7_BB33,
                0x08D1_77EF_BA75_B08E,
                0xDD4B_9019_A605_434D,
            ]
        );
    }

    #[test]
    fn xoshiro256pp_fork_stream_is_deterministic_and_independent() {
        let base = Xoshiro256PlusPlus::from_seed(42);
        let s0_a = base.fork_stream(0);
        let s0_b = base.fork_stream(0);
        let s1 = base.fork_stream(1);
        let other_base = Xoshiro256PlusPlus::from_seed(43);
        let s0_other = other_base.fork_stream(0);

        assert_eq!(s0_a, s0_b);
        assert_ne!(s0_a, base);
        assert_ne!(s0_a, s1);
        assert_ne!(s0_a, s0_other);
    }

    #[test]
    fn uniform_f64_and_f32_stay_within_unit_interval() {
        let mut rng = Xoshiro256PlusPlus::from_seed(12345);
        for _ in 0..10_000 {
            let v64 = rng.next_f64();
            assert!(v64.is_finite());
            assert!((0.0..1.0).contains(&v64));

            let v32 = rng.next_f32();
            assert!(v32.is_finite());
            assert!((0.0..1.0).contains(&v32));
        }
    }

    #[test]
    fn marsaglia_normal_pair_matches_standard_normal_moments() {
        let mut rng = Xoshiro256PlusPlus::from_seed(2026);
        let pairs = 25_000usize;
        let n = (pairs * 2) as f64;
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        for _ in 0..pairs {
            let (z0, z1) = rng.next_normal_pair();
            assert!(z0.is_finite());
            assert!(z1.is_finite());
            sum += z0 + z1;
            sum_sq += z0 * z0 + z1 * z1;
        }
        let mean = sum / n;
        let var = sum_sq / n - mean * mean;
        assert!(mean.abs() < 0.02, "expected |mean| < 0.02, got {mean}");
        assert!(
            (var - 1.0).abs() < 0.03,
            "expected |var - 1| < 0.03, got {var}"
        );
    }

    #[test]
    fn xoshiro256pp_jump_commutes_with_stepping() {
        let mut a = Xoshiro256PlusPlus::from_seed(42);
        a.jump();
        for _ in 0..17 {
            let _ = a.next_u64();
        }

        let mut b = Xoshiro256PlusPlus::from_seed(42);
        for _ in 0..17 {
            let _ = b.next_u64();
        }
        b.jump();

        assert_eq!(a, b);
        assert_eq!(a.next_u64(), b.next_u64());
    }
}
