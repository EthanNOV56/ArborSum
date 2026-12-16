//! Sealed marker trait for plain-old-data types safely initializable from all-zero bytes.

#![deny(unsafe_code)]

use crate::parallel::{CacheLineAligned, CachePadded};
use crate::types::{GradHess, HistBin};

mod private {
    pub trait Sealed {}
}

/// Marker trait for `Copy` plain-old-data types for which an all-zero byte pattern (`0x00`)
/// is a valid, initialized value of `Self`.
///
/// This trait is sealed to guarantee that only audited types whose all-zero bit
/// representation is valid can be allocated via [`crate::arena::AlignedVec::try_zeroed`]
/// or cleared in-place via [`crate::arena::AlignedVec::zero_fill`].
///
/// # Safety
/// Every byte of `Self` (including any padding) being `0x00` must represent a valid value
/// of `Self`.
#[allow(unsafe_code)]
pub unsafe trait Zeroable: Copy + private::Sealed {}

macro_rules! impl_zeroable_ints {
    ($($ty:ty),* $(,)?) => {
        $(
            impl private::Sealed for $ty {}

            // SAFETY: All-zero bytes represent the valid integer value `0` for this primitive type.
            #[allow(unsafe_code)]
            unsafe impl Zeroable for $ty {}
        )*
    };
}

macro_rules! impl_zeroable_floats {
    ($($ty:ty),* $(,)?) => {
        $(
            impl private::Sealed for $ty {}

            // SAFETY: All-zero bytes represent IEEE-754 `+0.0`, which is a valid value of this
            // floating-point type.
            #[allow(unsafe_code)]
            unsafe impl Zeroable for $ty {}
        )*
    };
}

impl_zeroable_ints!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);
impl_zeroable_floats!(f32, f64);

impl private::Sealed for bool {}

// SAFETY: The all-zero byte `0x00` is the defined bit representation of `false`.
#[allow(unsafe_code)]
unsafe impl Zeroable for bool {}

impl<T: Zeroable, const N: usize> private::Sealed for [T; N] {}

// SAFETY: `[T; N]` consists of `N` contiguous `T` elements with no inter-element padding;
// since `T: Zeroable`, all-zero bytes validly initialize every element.
#[allow(unsafe_code)]
unsafe impl<T: Zeroable, const N: usize> Zeroable for [T; N] {}

impl private::Sealed for GradHess {}

// SAFETY: `GradHess` is `#[repr(C)]` with two contiguous `f32` fields (8 bytes, no padding);
// all-zero bytes represent `GradHess { grad: 0.0, hess: 0.0 }`.
#[allow(unsafe_code)]
unsafe impl Zeroable for GradHess {}

impl private::Sealed for HistBin {}

// SAFETY: `HistBin` is `#[repr(C, align(16))]` with two contiguous `f64` fields (16 bytes,
// no padding); all-zero bytes represent `HistBin { sum_grad: 0.0, sum_hess: 0.0 }`.
#[allow(unsafe_code)]
unsafe impl Zeroable for HistBin {}

impl<T: Zeroable> private::Sealed for CacheLineAligned<T> {}

// SAFETY: `CacheLineAligned<T>` contains a single field `value: T` plus trailing alignment
// padding up to a 64-byte multiple. Because `T: Zeroable`, all-zero bytes initialize `value`
// to a valid `T`, and `0x00` is a valid byte pattern in trailing padding (`Zeroable` only
// permits constructing `Self` from zeroed bytes and never reads padding bytes as `&[u8]`).
#[allow(unsafe_code)]
unsafe impl<T: Zeroable> Zeroable for CacheLineAligned<T> {}

impl<T: Zeroable> private::Sealed for CachePadded<T> {}

// SAFETY: `CachePadded<T>` contains a single field `value: T` plus trailing alignment
// padding up to a 128-byte multiple. Because `T: Zeroable`, all-zero bytes initialize `value`
// to a valid `T`, and `0x00` is a valid byte pattern in trailing padding (`Zeroable` only
// permits constructing `Self` from zeroed bytes and never reads padding bytes as `&[u8]`).
#[allow(unsafe_code)]
unsafe impl<T: Zeroable> Zeroable for CachePadded<T> {}
