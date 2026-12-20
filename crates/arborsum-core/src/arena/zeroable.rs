//! Sealed marker trait for plain-old-data types safely initializable from all-zero bytes.

#![deny(unsafe_code)]

use crate::parallel::{CacheLineAligned, CachePadded};
use crate::types::{GradHess, GradHessF64, HistBin};

const _: () = {
    assert!(core::mem::size_of::<GradHessF64>() == 16);
    assert!(core::mem::align_of::<GradHessF64>() == 16);
};

mod private {
    pub trait Sealed {}
}

/// ArborSum's audited subset of [`linearspan_core::Zeroable`].
///
/// Only these types can be allocated via [`crate::arena::AlignedVec::try_zeroed`]
/// or cleared via [`crate::arena::AlignedVec::zero_fill`].
pub trait Zeroable: linearspan_core::Zeroable + private::Sealed {}

impl<T: linearspan_core::Zeroable + private::Sealed> Zeroable for T {}

macro_rules! seal_primitives {
    ($($ty:ty),*) => { $(impl private::Sealed for $ty {})* };
}

seal_primitives!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64, bool
);

impl<T: Zeroable, const N: usize> private::Sealed for [T; N] {}

impl private::Sealed for GradHess {}

// SAFETY: `GradHess` is `#[repr(C)]` with two contiguous `f32` fields (8 bytes, no padding);
// all-zero bytes represent `GradHess { grad: 0.0, hess: 0.0 }`.
#[allow(unsafe_code)]
unsafe impl linearspan_core::Zeroable for GradHess {}

impl private::Sealed for GradHessF64 {}

// SAFETY: `GradHessF64` is `#[repr(C, align(16))]` with two contiguous `f64` fields (16 bytes,
// 16-byte aligned, no padding); all-zero bytes represent `GradHessF64 { grad: 0.0, hess: 0.0 }`.
#[allow(unsafe_code)]
unsafe impl linearspan_core::Zeroable for GradHessF64 {}

impl private::Sealed for HistBin {}

// SAFETY: `HistBin` is `#[repr(C, align(16))]` with two contiguous `f64` fields (16 bytes,
// no padding); all-zero bytes represent `HistBin { sum_grad: 0.0, sum_hess: 0.0 }`.
#[allow(unsafe_code)]
unsafe impl linearspan_core::Zeroable for HistBin {}

impl<T: Zeroable> private::Sealed for CacheLineAligned<T> {}

// SAFETY: `CacheLineAligned<T>` contains a single field `value: T` plus trailing alignment
// padding up to a 64-byte multiple. Because `T: Zeroable`, all-zero bytes initialize `value`
// to a valid `T`, and `0x00` is a valid byte pattern in trailing padding (`Zeroable` only
// permits constructing `Self` from zeroed bytes and never reads padding bytes as `&[u8]`).
#[allow(unsafe_code)]
unsafe impl<T: Zeroable> linearspan_core::Zeroable for CacheLineAligned<T> {}

impl<T: Zeroable> private::Sealed for CachePadded<T> {}

// SAFETY: `CachePadded<T>` contains a single field `value: T` plus trailing alignment
// padding up to a 128-byte multiple. Because `T: Zeroable`, all-zero bytes initialize `value`
// to a valid `T`, and `0x00` is a valid byte pattern in trailing padding (`Zeroable` only
// permits constructing `Self` from zeroed bytes and never reads padding bytes as `&[u8]`).
#[allow(unsafe_code)]
unsafe impl<T: Zeroable> linearspan_core::Zeroable for CachePadded<T> {}
