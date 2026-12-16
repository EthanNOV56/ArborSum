//! Cache- and SIMD-friendly core numeric primitives.

/// Sample-level first- and second-order gradient pair (8 bytes, interleaved AoS).
///
/// Interleaving `(grad, hess)` halves random-gather cache-line touches compared to
/// separate SoA `f32` arrays during leaf gradient reordering and row-wise accumulation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GradHess {
    /// First-order derivative (gradient) for a sample.
    pub grad: f32,
    /// Second-order derivative (hessian) for a sample.
    pub hess: f32,
}

const _: () = {
    assert!(core::mem::size_of::<GradHess>() == 8);
    assert!(core::mem::align_of::<GradHess>() == 4);
};

impl GradHess {
    /// Creates a new `(grad, hess)` pair.
    #[inline]
    pub const fn new(grad: f32, hess: f32) -> Self {
        Self { grad, hess }
    }

    /// Returns `true` if both `grad` and `hess` are finite IEEE-754 floats.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.grad.is_finite() && self.hess.is_finite()
    }
}

/// Histogram bin accumulator in IEEE-754 `f64` (16 bytes, 16-byte aligned).
///
/// 256 bins occupy exactly 4,096 bytes (64 cache lines), fitting comfortably inside
/// both 32 KiB E-core and 48 KiB P-core L1d caches while preventing catastrophic
/// cancellation during `parent - smaller_child` histogram subtraction.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HistBin {
    /// Accumulated first-order gradients in `f64`.
    pub sum_grad: f64,
    /// Accumulated second-order hessians in `f64`.
    pub sum_hess: f64,
}

const _: () = {
    assert!(core::mem::size_of::<HistBin>() == 16);
    assert!(core::mem::align_of::<HistBin>() == 16);
};

impl HistBin {
    /// Returns a zero-initialized histogram bin.
    #[inline]
    pub const fn zero() -> Self {
        Self {
            sum_grad: 0.0,
            sum_hess: 0.0,
        }
    }

    /// Accumulates a sample-level [`GradHess`] pair into this `f64` bin.
    #[inline]
    pub fn accumulate(&mut self, gh: GradHess) {
        self.sum_grad += f64::from(gh.grad);
        self.sum_hess += f64::from(gh.hess);
    }

    /// Adds another histogram bin into `self`.
    #[inline]
    pub fn add_assign(&mut self, rhs: Self) {
        self.sum_grad += rhs.sum_grad;
        self.sum_hess += rhs.sum_hess;
    }

    /// Computes `parent - sibling` for histogram subtraction.
    #[inline]
    pub fn subtract(parent: Self, sibling: Self) -> Self {
        Self {
            sum_grad: parent.sum_grad - sibling.sum_grad,
            sum_hess: parent.sum_hess - sibling.sum_hess,
        }
    }
}

/// Logical feature domain descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureKind {
    /// Continuous or ordinal numeric feature (`NaN` denotes missing).
    Numerical,
    /// Unordered integer-coded categorical feature in `0..cardinality` (`NaN` or `< 0` missing).
    Categorical {
        /// Number of distinct integer category codes (`0..cardinality`).
        cardinality: u32,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grad_hess_size_align_and_default() {
        assert_eq!(core::mem::size_of::<GradHess>(), 8);
        assert_eq!(core::mem::align_of::<GradHess>(), 4);
        assert_eq!(GradHess::default(), GradHess::new(0.0, 0.0));
    }

    #[test]
    fn grad_hess_finiteness_rejects_nan_and_infinities() {
        assert!(GradHess::new(-1.25, 0.5).is_finite());
        assert!(!GradHess::new(f32::NAN, 1.0).is_finite());
        assert!(!GradHess::new(1.0, f32::NAN).is_finite());
        assert!(!GradHess::new(1.0, f32::INFINITY).is_finite());
        assert!(!GradHess::new(f32::NEG_INFINITY, 0.0).is_finite());
    }

    #[test]
    fn hist_bin_size_align_and_zero() {
        assert_eq!(core::mem::size_of::<HistBin>(), 16);
        assert_eq!(core::mem::align_of::<HistBin>(), 16);
        assert_eq!(HistBin::default(), HistBin::zero());
        assert_eq!(HistBin::zero().sum_grad, 0.0);
        assert_eq!(HistBin::zero().sum_hess, 0.0);
    }

    #[test]
    fn hist_bin_accumulate_and_add_assign() {
        let mut left = HistBin::zero();
        left.accumulate(GradHess::new(-2.5, 1.0));
        left.accumulate(GradHess::new(1.25, 0.5));
        assert_eq!(left.sum_grad, -1.25);
        assert_eq!(left.sum_hess, 1.5);

        let mut right = HistBin::zero();
        right.accumulate(GradHess::new(3.75, 2.25));

        let mut parent = left;
        parent.add_assign(right);
        assert_eq!(parent.sum_grad, 2.5);
        assert_eq!(parent.sum_hess, 3.75);
    }

    #[test]
    fn hist_bin_subtract_preserves_f64_precision_and_signs() {
        // Large parent plus small sibling that would lose precision in f32 (24-bit mantissa)
        // remains exact in f64 (53-bit mantissa).
        let big = HistBin {
            sum_grad: 16_777_216.0,
            sum_hess: 16_777_216.0,
        };
        let small = HistBin {
            sum_grad: 0.125,
            sum_hess: 0.25,
        };
        let mut parent = big;
        parent.add_assign(small);
        assert_eq!(HistBin::subtract(parent, big), small);

        // Verify signed subtraction when sibling has larger positive gradient than parent.
        let flipped = HistBin::subtract(
            HistBin {
                sum_grad: -10.0,
                sum_hess: 4.0,
            },
            HistBin {
                sum_grad: 6.5,
                sum_hess: 1.5,
            },
        );
        assert_eq!(flipped.sum_grad, -16.5);
        assert_eq!(flipped.sum_hess, 2.5);
    }

    #[test]
    fn feature_kind_variants_are_distinct() {
        let num = FeatureKind::Numerical;
        let cat16 = FeatureKind::Categorical { cardinality: 16 };
        let cat64 = FeatureKind::Categorical { cardinality: 64 };
        assert_ne!(num, cat16);
        assert_ne!(cat16, cat64);
        assert_eq!(cat16, FeatureKind::Categorical { cardinality: 16 });
    }
}
