//! Cache-line and spatial-prefetcher alignment wrappers preventing false sharing.

#![deny(unsafe_code)]

use core::fmt;
use core::ops::{Deref, DerefMut};

/// 128-byte aligned wrapper defeating both 64-byte L1/L2 cache-line false sharing and
/// Intel L2 128-byte spatial-prefetcher sector false sharing (as well as 128-byte ARM/Apple
/// coherence granules).
#[repr(align(128))]
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CachePadded<T> {
    /// Wrapped value placed at the start of a 128-byte aligned region.
    pub value: T,
}

impl<T> CachePadded<T> {
    /// Wraps `value` in a 128-byte aligned container.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self { value }
    }

    /// Consumes the wrapper and returns the inner value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T> DerefMut for CachePadded<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

impl<T> From<T> for CachePadded<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: fmt::Debug> fmt::Debug for CachePadded<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CachePadded")
            .field("value", &self.value)
            .finish()
    }
}

/// 64-byte L1d cache-line aligned wrapper.
#[repr(align(64))]
#[derive(Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CacheLineAligned<T> {
    /// Wrapped value placed at the start of a 64-byte aligned region.
    pub value: T,
}

impl<T> CacheLineAligned<T> {
    /// Wraps `value` in a 64-byte aligned container.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self { value }
    }

    /// Consumes the wrapper and returns the inner value.
    #[inline]
    pub fn into_inner(self) -> T {
        self.value
    }
}

impl<T> Deref for CacheLineAligned<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

impl<T> DerefMut for CacheLineAligned<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.value
    }
}

impl<T> From<T> for CacheLineAligned<T> {
    #[inline]
    fn from(value: T) -> Self {
        Self::new(value)
    }
}

impl<T: fmt::Debug> fmt::Debug for CacheLineAligned<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CacheLineAligned")
            .field("value", &self.value)
            .finish()
    }
}

const _: () = {
    assert!(core::mem::align_of::<CachePadded<u8>>() == 128);
    assert!(core::mem::size_of::<CachePadded<u8>>() == 128);
    assert!(core::mem::align_of::<CacheLineAligned<u8>>() == 64);
    assert!(core::mem::size_of::<CacheLineAligned<u8>>() == 64);
};

#[cfg(test)]
mod tests {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    use super::*;

    #[test]
    fn cache_padded_and_cache_line_aligned_layout_and_traits() {
        assert_eq!(core::mem::align_of::<CachePadded<u8>>(), 128);
        assert_eq!(core::mem::size_of::<CachePadded<u8>>(), 128);
        assert_eq!(core::mem::align_of::<CachePadded<u64>>(), 128);
        assert_eq!(core::mem::size_of::<CachePadded<u64>>(), 128);
        assert_eq!(core::mem::align_of::<CachePadded<[u8; 129]>>(), 128);
        assert_eq!(core::mem::size_of::<CachePadded<[u8; 129]>>(), 256);
        assert_eq!(core::mem::align_of::<CachePadded<()>>(), 128);
        assert_eq!(core::mem::size_of::<CachePadded<()>>(), 0);

        assert_eq!(core::mem::align_of::<CacheLineAligned<u8>>(), 64);
        assert_eq!(core::mem::size_of::<CacheLineAligned<u8>>(), 64);
        assert_eq!(core::mem::align_of::<CacheLineAligned<u64>>(), 64);
        assert_eq!(core::mem::size_of::<CacheLineAligned<u64>>(), 64);
        assert_eq!(core::mem::align_of::<CacheLineAligned<[u8; 65]>>(), 64);
        assert_eq!(core::mem::size_of::<CacheLineAligned<[u8; 65]>>(), 128);
        assert_eq!(core::mem::align_of::<CacheLineAligned<()>>(), 64);
        assert_eq!(core::mem::size_of::<CacheLineAligned<()>>(), 0);

        // Runtime pointer alignment checks on both stack and heap using strict-provenance `.addr()`.
        let stack_padded = [CachePadded::new(10u64), CachePadded::new(20u64)];
        for item in &stack_padded {
            assert!(core::ptr::from_ref(item).addr().is_multiple_of(128));
        }
        assert_eq!(
            core::ptr::from_ref(&stack_padded[1])
                .addr()
                .wrapping_sub(core::ptr::from_ref(&stack_padded[0]).addr()),
            128
        );

        let heap_padded = vec![CachePadded::new(1u64), CachePadded::new(2u64)];
        for item in &heap_padded {
            assert!(core::ptr::from_ref(item).addr().is_multiple_of(128));
        }

        let stack_line = [CacheLineAligned::new(10u64), CacheLineAligned::new(20u64)];
        for item in &stack_line {
            assert!(core::ptr::from_ref(item).addr().is_multiple_of(64));
        }
        let heap_line = vec![CacheLineAligned::new(1u64), CacheLineAligned::new(2u64)];
        for item in &heap_line {
            assert!(core::ptr::from_ref(item).addr().is_multiple_of(64));
        }

        // Trait coverage for CachePadded.
        let mut a = CachePadded::from(41u32);
        assert_eq!(*a, 41);
        *a += 1;
        assert_eq!(*a, 42);
        let b = a;
        assert_eq!(a, b);
        assert!(CachePadded::default() < a);
        assert!(format!("{a:?}").contains("42"));

        let mut h1 = DefaultHasher::new();
        let mut h2 = DefaultHasher::new();
        a.hash(&mut h1);
        b.hash(&mut h2);
        assert_eq!(h1.finish(), h2.finish());
        assert_eq!(a.into_inner(), 42);

        // Trait coverage for CacheLineAligned.
        let mut c = CacheLineAligned::from(7u32);
        assert_eq!(*c, 7);
        *c += 3;
        assert_eq!(*c, 10);
        let d = c;
        assert_eq!(c, d);
        assert!(CacheLineAligned::default() < c);
        assert!(format!("{c:?}").contains("10"));
        assert_eq!(c.into_inner(), 10);
    }
}
