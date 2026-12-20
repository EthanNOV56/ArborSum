//! Cache- and SIMD-friendly core numeric primitives.

use core::fmt::Debug;
use core::ops::Range;

use crate::arena::Zeroable;
use crate::error::{ArborError, Result};

mod private {
    pub trait Sealed {}
}

/// Zero-copy borrowed 1D slice view over either `f32` or `f64` scalars.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FloatSlice<'a> {
    /// Borrowed `f32` slice.
    F32(&'a [f32]),
    /// Borrowed `f64` slice.
    F64(&'a [f64]),
}

/// Borrowed target vector (`f32` or `f64`).
pub type TargetSlice<'a> = FloatSlice<'a>;

/// Borrowed sample-weight vector (`f32` or `f64`).
pub type WeightSlice<'a> = FloatSlice<'a>;

/// Concrete `f64`-widening iterator over a [`FloatSlice`].
#[derive(Clone, Debug)]
pub enum FloatSliceIter<'a> {
    /// Iterating over an `f32` slice, widening each element to `f64`.
    F32(core::slice::Iter<'a, f32>),
    /// Iterating over an `f64` slice.
    F64(core::slice::Iter<'a, f64>),
}

impl Iterator for FloatSliceIter<'_> {
    type Item = f64;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::F32(it) => it.next().map(|&v| f64::from(v)),
            Self::F64(it) => it.next().copied(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::F32(it) => it.size_hint(),
            Self::F64(it) => it.size_hint(),
        }
    }
}

impl ExactSizeIterator for FloatSliceIter<'_> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::F32(it) => it.len(),
            Self::F64(it) => it.len(),
        }
    }
}

impl DoubleEndedIterator for FloatSliceIter<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        match self {
            Self::F32(it) => it.next_back().map(|&v| f64::from(v)),
            Self::F64(it) => it.next_back().copied(),
        }
    }
}

impl core::iter::FusedIterator for FloatSliceIter<'_> {}

impl<'a> FloatSlice<'a> {
    /// Wraps a borrowed `f32` slice.
    #[inline]
    pub const fn from_f32(slice: &'a [f32]) -> Self {
        Self::F32(slice)
    }

    /// Wraps a borrowed `f64` slice.
    #[inline]
    pub const fn from_f64(slice: &'a [f64]) -> Self {
        Self::F64(slice)
    }

    /// Returns the number of elements in the slice.
    #[inline]
    pub const fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    /// Returns `true` if the slice contains zero elements.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.len() == 0
    }

    /// Returns `Some(slice)` if backed by `f32`, or `None` if backed by `f64`.
    #[inline]
    pub const fn as_f32(self) -> Option<&'a [f32]> {
        match self {
            Self::F32(s) => Some(s),
            Self::F64(_) => None,
        }
    }

    /// Returns `Some(slice)` if backed by `f64`, or `None` if backed by `f32`.
    #[inline]
    pub const fn as_f64(self) -> Option<&'a [f64]> {
        match self {
            Self::F32(_) => None,
            Self::F64(s) => Some(s),
        }
    }

    /// Returns the element at `index` widened to `f64`, or `None` if out of bounds.
    #[inline]
    pub fn get_f64(self, index: usize) -> Option<f64> {
        match self {
            Self::F32(s) => s.get(index).map(|&v| f64::from(v)),
            Self::F64(s) => s.get(index).copied(),
        }
    }

    /// Returns the element at `index` widened to `f64`.
    ///
    /// # Panics
    /// Panics if `index >= self.len()`.
    #[inline]
    pub fn at_f64(self, index: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[index]),
            Self::F64(s) => s[index],
        }
    }

    /// Returns a validated sub-slice over `range`, rejecting out-of-bounds or inverted ranges
    /// with [`ArborError::InvalidData`].
    pub fn subslice(self, range: Range<usize>) -> Result<Self> {
        let len = self.len();
        if range.start > range.end || range.end > len {
            return Err(ArborError::InvalidData {
                context: "FloatSlice::subslice",
                reason: format!(
                    "range {}..{} out of bounds for length {len}",
                    range.start, range.end
                ),
            });
        }
        Ok(match self {
            Self::F32(s) => Self::F32(&s[range]),
            Self::F64(s) => Self::F64(&s[range]),
        })
    }

    /// Returns an `ExactSizeIterator + DoubleEndedIterator` yielding elements widened to `f64`.
    #[inline]
    pub fn iter_f64(self) -> FloatSliceIter<'a> {
        match self {
            Self::F32(s) => FloatSliceIter::F32(s.iter()),
            Self::F64(s) => FloatSliceIter::F64(s.iter()),
        }
    }
}

impl<'a> From<&'a [f32]> for FloatSlice<'a> {
    #[inline]
    fn from(slice: &'a [f32]) -> Self {
        Self::F32(slice)
    }
}

impl<'a> From<&'a [f64]> for FloatSlice<'a> {
    #[inline]
    fn from(slice: &'a [f64]) -> Self {
        Self::F64(slice)
    }
}

impl<'a> From<&'a Vec<f32>> for FloatSlice<'a> {
    #[inline]
    fn from(vec: &'a Vec<f32>) -> Self {
        Self::F32(vec.as_slice())
    }
}

impl<'a> From<&'a Vec<f64>> for FloatSlice<'a> {
    #[inline]
    fn from(vec: &'a Vec<f64>) -> Self {
        Self::F64(vec.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [f32; N]> for FloatSlice<'a> {
    #[inline]
    fn from(arr: &'a [f32; N]) -> Self {
        Self::F32(arr.as_slice())
    }
}

impl<'a, const N: usize> From<&'a [f64; N]> for FloatSlice<'a> {
    #[inline]
    fn from(arr: &'a [f64; N]) -> Self {
        Self::F64(arr.as_slice())
    }
}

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

/// High-precision sample-level first- and second-order gradient pair in `f64`
/// (16 bytes, 16-byte aligned, interleaved AoS).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GradHessF64 {
    /// First-order derivative (gradient) for a sample in `f64`.
    pub grad: f64,
    /// Second-order derivative (hessian) for a sample in `f64`.
    pub hess: f64,
}

const _: () = {
    assert!(core::mem::size_of::<GradHessF64>() == 16);
    assert!(core::mem::align_of::<GradHessF64>() == 16);
};

impl GradHessF64 {
    /// Creates a new `f64` `(grad, hess)` pair.
    #[inline]
    pub const fn new(grad: f64, hess: f64) -> Self {
        Self { grad, hess }
    }

    /// Returns `true` if both `grad` and `hess` are finite IEEE-754 `f64` floats.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.grad.is_finite() && self.hess.is_finite()
    }

    /// Narrows `(grad, hess)` to an 8-byte [`GradHess`] with IEEE-754 round-to-nearest-even.
    #[inline]
    pub fn to_f32_lossy(self) -> GradHess {
        GradHess::new(self.grad as f32, self.hess as f32)
    }
}

impl From<GradHess> for GradHessF64 {
    #[inline]
    fn from(gh: GradHess) -> Self {
        Self::new(f64::from(gh.grad), f64::from(gh.hess))
    }
}

/// Sealed trait unifying sample-level gradient pairs ([`GradHess`] and [`GradHessF64`]) across
/// histogram accumulation and objective gradient kernels without code duplication.
pub trait GradSample:
    Copy + Zeroable + Send + Sync + Debug + Default + PartialEq + private::Sealed + 'static
{
    /// Widens or returns this gradient pair as `(grad, hess)` in `f64`.
    fn to_f64_pair(self) -> (f64, f64);

    /// Accumulates this sample gradient pair directly into an `f64` [`HistBin`].
    #[inline]
    fn accumulate_into(self, bin: &mut HistBin) {
        let (g, h) = self.to_f64_pair();
        bin.sum_grad += g;
        bin.sum_hess += h;
    }

    /// Constructs a finite sample gradient pair from `f64` `(grad, hess)`, returning `None`
    /// if either component is non-finite or overflows the target representation.
    fn from_f64_checked(grad: f64, hess: f64) -> Option<Self>;
}

impl private::Sealed for GradHess {}

impl GradSample for GradHess {
    #[inline]
    fn to_f64_pair(self) -> (f64, f64) {
        (f64::from(self.grad), f64::from(self.hess))
    }

    #[inline]
    fn accumulate_into(self, bin: &mut HistBin) {
        bin.accumulate(self);
    }

    #[inline]
    fn from_f64_checked(grad: f64, hess: f64) -> Option<Self> {
        let g = grad as f32;
        let h = hess as f32;
        if g.is_finite() && h.is_finite() {
            Some(Self::new(g, h))
        } else {
            None
        }
    }
}

impl private::Sealed for GradHessF64 {}

impl GradSample for GradHessF64 {
    #[inline]
    fn to_f64_pair(self) -> (f64, f64) {
        (self.grad, self.hess)
    }

    #[inline]
    fn accumulate_into(self, bin: &mut HistBin) {
        bin.accumulate_f64(self);
    }

    #[inline]
    fn from_f64_checked(grad: f64, hess: f64) -> Option<Self> {
        if grad.is_finite() && hess.is_finite() {
            Some(Self::new(grad, hess))
        } else {
            None
        }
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

    /// Accumulates a sample-level [`GradHessF64`] pair into this `f64` bin.
    #[inline]
    pub fn accumulate_f64(&mut self, gh: GradHessF64) {
        self.sum_grad += gh.grad;
        self.sum_hess += gh.hess;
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

    #[test]
    fn float_slice_accessors_subslice_iter_and_from_impls() {
        let arr32 = [1.5_f32, -2.25, 0.0, 4.0];
        let vec32 = arr32.to_vec();
        let arr64 = [1e13_f64 + 0.25, 1e-50, -0.0, 1e12];
        let vec64 = arr64.to_vec();

        let s32_a = FloatSlice::from_f32(&arr32);
        let s32_b: TargetSlice<'_> = FloatSlice::from(arr32.as_slice());
        let s32_c: WeightSlice<'_> = FloatSlice::from(&vec32);
        let s32_d = FloatSlice::from(&arr32);
        assert_eq!(s32_a, s32_b);
        assert_eq!(s32_a, s32_c);
        assert_eq!(s32_a, s32_d);
        assert_eq!(s32_a.len(), 4);
        assert!(!s32_a.is_empty());
        assert_eq!(s32_a.as_f32(), Some(arr32.as_slice()));
        assert_eq!(s32_a.as_f64(), None);
        assert_eq!(s32_a.get_f64(1), Some(-2.25));
        assert_eq!(s32_a.get_f64(4), None);
        assert_eq!(s32_a.at_f64(3), 4.0);

        let s64_a = FloatSlice::from_f64(&arr64);
        let s64_b = FloatSlice::from(arr64.as_slice());
        let s64_c = FloatSlice::from(&vec64);
        let s64_d = FloatSlice::from(&arr64);
        assert_eq!(s64_a, s64_b);
        assert_eq!(s64_a, s64_c);
        assert_eq!(s64_a, s64_d);
        assert_eq!(s64_a.as_f32(), None);
        assert_eq!(s64_a.as_f64(), Some(arr64.as_slice()));
        assert_eq!(s64_a.at_f64(0), 1e13 + 0.25);
        assert_eq!(s64_a.at_f64(1), 1e-50);

        let sub = s64_a.subslice(1..3).unwrap();
        assert_eq!(sub.len(), 2);
        let fwd: Vec<f64> = sub.iter_f64().collect();
        let rev: Vec<f64> = sub.iter_f64().rev().collect();
        assert_eq!(fwd, vec![1e-50, -0.0]);
        assert_eq!(rev, vec![-0.0, 1e-50]);
        assert_eq!(sub.iter_f64().len(), 2);

        let sub32 = s32_a.subslice(1..3).unwrap();
        assert_eq!(sub32.iter_f64().rev().collect::<Vec<_>>(), vec![0.0, -2.25]);

        assert!(FloatSlice::from_f32(&[]).is_empty());
        #[allow(clippy::reversed_empty_ranges)]
        let rev_range = 3..2;
        assert!(matches!(
            s64_a.subslice(rev_range),
            Err(ArborError::InvalidData { .. })
        ));
        assert!(matches!(
            s64_a.subslice(0..5),
            Err(ArborError::InvalidData { .. })
        ));
    }

    #[test]
    fn grad_hess_f64_layout_zeroable_and_grad_sample_contract() {
        assert_eq!(core::mem::size_of::<GradHessF64>(), 16);
        assert_eq!(core::mem::align_of::<GradHessF64>(), 16);
        assert_eq!(GradHessF64::default(), GradHessF64::new(0.0, 0.0));

        let g = GradHessF64::new(1e-50, 1e40);
        assert!(g.is_finite());
        assert!(!GradHessF64::new(f64::NAN, 1.0).is_finite());
        assert!(!GradHessF64::new(1.0, f64::INFINITY).is_finite());

        let widened: GradHessF64 = GradHess::new(-1.25, 0.5).into();
        assert_eq!(widened, GradHessF64::new(-1.25, 0.5));
        assert_eq!(widened.to_f32_lossy(), GradHess::new(-1.25, 0.5));

        // GradHess rejects f32 overflow while GradHessF64 accepts full f64 range.
        assert!(GradHess::from_f64_checked(1e40, 1.0).is_none());
        assert!(GradHess::from_f64_checked(1.0, 1e40).is_none());
        assert_eq!(
            GradHessF64::from_f64_checked(1e-50, 1e40),
            Some(GradHessF64::new(1e-50, 1e40))
        );

        let mut bin = HistBin::zero();
        bin.accumulate_f64(GradHessF64::new(1e-50, 1e12));
        GradHessF64::new(2e-50, 3e12).accumulate_into(&mut bin);
        assert_eq!(bin.sum_grad, 3e-50);
        assert_eq!(bin.sum_hess, 4e12);

        // Zeroable + 64B AlignedVec check (Miri-verified).
        let z = crate::arena::AlignedVec::<GradHessF64, 64>::try_zeroed(17).unwrap();
        assert!(z.as_ptr().addr().is_multiple_of(64));
        assert!(
            z.as_slice()
                .iter()
                .all(|&x| x == GradHessF64::new(0.0, 0.0))
        );
    }
}
