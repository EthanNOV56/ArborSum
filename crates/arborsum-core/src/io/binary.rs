//! Compact versioned little-endian binary codec (`.arbor` v3, with `0`-ULP backward-compatible
//! `v1` decode) for [`TreeEnsemble`].
//!
//! All multi-byte integers and IEEE-754 `f64` values are encoded in explicit little-endian
//! byte order (`0`-ULP bit-exact across `x86_64` and `aarch64`), protected by a 4-byte
//! IEEE 802.3 CRC-32 integrity trailer and pre-allocation `checked_mul` anti-OOM bounds checks.
//!
//! # Layout (`.arbor` v3)
//! 1. **Fixed Header (32 bytes):** `"ARBR"` magic, `format_version = 3` (`1` accepted on decode),
//!    `section_flags` ([`SECTION_FLAG_GBDT_META`], [`SECTION_FLAG_OBLIVIOUS`],
//!    [`SECTION_FLAG_VECTOR_LEAF`]), `n_features`, `num_outputs`, `post_transform`, 3 reserved
//!    zero bytes, `num_trees`, and `ensemble_payload_len`.
//! 2. **TreeEnsemble Payload (`ensemble_payload_len` bytes):**
//!    - For `v3`: `leaf_vector_dim: u32`, followed by `base_scores: [f64; num_outputs]`, followed
//!      by `num_trees` either [`FlatTree`] records (including vector-leaf `leaf_values` slab when
//!      `leaf_vector_dim >= 2`) or [`ObliviousTree`] records (when [`SECTION_FLAG_OBLIVIOUS`] is
//!      set).
//!    - For legacy `v1`: `base_scores: [f64; num_outputs]` followed by `num_trees` scalar
//!      [`FlatTree`] records (`leaf_vector_dim == 1`).
//! 3. **Optional GBDT Metadata Section (iff `section_flags & SECTION_FLAG_GBDT_META != 0`):**
//!    `"GBDT"` magic, `gbdt_section_len`, and opaque section body consumed by `arborsum-gbdt`.
//! 4. **Integrity Trailer (4 bytes):** IEEE 802.3 CRC-32 over `[0 .. len - 4]`.

#![deny(unsafe_code)]

use std::path::Path;

use crate::arena::AlignedVec;
use crate::error::{ArborError, Result};
use crate::tree::{
    EnsembleTrees, FlatTree, MAX_OBLIVIOUS_DEPTH, ObliviousLeafStat, ObliviousSplit, ObliviousTree,
    PostTransform, TreeEnsemble, TreeNode, TreeNodeStat,
};

/// 4-byte magic prefix for `.arbor` binary streams.
pub const ARBOR_MAGIC: [u8; 4] = *b"ARBR";

/// Current `.arbor` binary format version (`3`; `v1` remains backward-compatible on decode).
pub const ARBOR_FORMAT_VERSION: u16 = 3;

/// Legacy `.arbor` binary format version (`1`), supported losslessly (`0`-ULP) on decode.
const ARBOR_FORMAT_VERSION_V1: u16 = 1;

/// Fixed header byte size (`32` bytes).
pub const ARBOR_HEADER_SIZE: usize = 32;

/// Fixed CRC-32 integrity trailer byte size (`4` bytes).
pub const ARBOR_TRAILER_SIZE: usize = 4;

/// Section flag bit 0 (`0x0001`): stream contains an appended Section 3 `"GBDT"` metadata block.
pub const SECTION_FLAG_GBDT_META: u16 = 0x0001;

/// Section flag bit 1 (`0x0002`): Section 2 encodes symmetric [`ObliviousTree`] records rather
/// than [`FlatTree`] records (`.arbor` v3+).
pub const SECTION_FLAG_OBLIVIOUS: u16 = 0x0002;

/// Section flag bit 2 (`0x0004`): Section 2 encodes vector-leaf trees with `leaf_vector_dim >= 2`
/// (`.arbor` v3+).
pub const SECTION_FLAG_VECTOR_LEAF: u16 = 0x0004;

/// Valid `section_flags` bitmask for `.arbor` v1 streams.
const SECTION_FLAGS_V1_MASK: u16 = SECTION_FLAG_GBDT_META;

/// Valid `section_flags` bitmask for `.arbor` v3 streams.
const SECTION_FLAGS_V3_MASK: u16 =
    SECTION_FLAG_GBDT_META | SECTION_FLAG_OBLIVIOUS | SECTION_FLAG_VECTOR_LEAF;

/// 4-byte magic prefix for Section 3 GBDT metadata framing.
pub const GBDT_SECTION_MAGIC: [u8; 4] = *b"GBDT";

/// Per-tree record flag bit 0 (`0x01`) for [`FlatTree`]: includes parallel [`TreeNodeStat`]s.
const TREE_RECORD_FLAG_HAS_STATS: u8 = 0x01;

/// Per-tree record flag bit 0 (`0x01`) for [`ObliviousTree`]: includes [`ObliviousLeafStat`]s.
const OBLIVIOUS_FLAG_HAS_LEAF_STATS: u8 = 0x01;

/// Per-tree record flag bit 1 (`0x02`) for [`ObliviousTree`]: includes `level_split_gains`.
const OBLIVIOUS_FLAG_HAS_LEVEL_GAINS: u8 = 0x02;

/// Valid per-tree flags bitmask for [`ObliviousTree`] records.
const OBLIVIOUS_FLAGS_MASK: u8 = OBLIVIOUS_FLAG_HAS_LEAF_STATS | OBLIVIOUS_FLAG_HAS_LEVEL_GAINS;

/// Encoded header byte size of one [`FlatTree`] record (`num_nodes: u32`, `flags: u8`,
/// `reserved: [u8; 3]`, `cat_words: u32`).
const FLAT_TREE_HEADER_BYTES: usize = 12;

/// Encoded header byte size of one [`ObliviousTree`] record (`depth: u8`, `flags: u8`,
/// `reserved: [u8; 2]`, `cat_words: u32`).
const OBLIVIOUS_TREE_HEADER_BYTES: usize = 8;

/// Serialized byte size of one [`TreeNode`] record.
const SERIALIZED_NODE_BYTES: usize = 32;

/// Serialized byte size of one [`TreeNodeStat`] record.
const SERIALIZED_STAT_BYTES: usize = 32;

/// Serialized byte size of one [`ObliviousSplit`] record.
const SERIALIZED_OBLIVIOUS_SPLIT_BYTES: usize = 32;

/// Serialized byte size of one [`ObliviousLeafStat`] record (`sum_hess: f64` + `sample_count: u32`).
const SERIALIZED_OBLIVIOUS_LEAF_STAT_BYTES: usize = 12;

/// Compile-time IEEE 802.3 CRC-32 lookup table (reflected polynomial `0xEDB8_8320`).
const CRC32_TABLE: [u32; 256] = build_crc32_table();

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0usize;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

/// Computes the standard IEEE 802.3 CRC-32 checksum (polynomial `0xEDB8_8320`).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &b in data {
        let idx = ((crc ^ u32::from(b)) & 0xFF) as usize;
        crc = (crc >> 8) ^ CRC32_TABLE[idx];
    }
    !crc
}

/// Explicit little-endian binary writer backed by a contiguous `Vec<u8>`.
#[derive(Clone, Debug, Default)]
pub struct BinaryWriter {
    buf: Vec<u8>,
}

impl BinaryWriter {
    /// Creates an empty writer.
    #[inline]
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates an empty writer with at least `capacity` bytes reserved.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    /// Consumes the writer and returns the encoded bytes.
    #[inline]
    pub fn into_vec(self) -> Vec<u8> {
        self.buf
    }

    /// Borrows the encoded bytes written so far.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.buf
    }

    /// Number of bytes written so far.
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns `true` when zero bytes have been written.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// Appends raw bytes verbatim.
    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    /// Appends one `u8`.
    #[inline]
    pub fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    /// Appends one little-endian `u16`.
    #[inline]
    pub fn write_u16(&mut self, v: u16) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends one little-endian `u32`.
    #[inline]
    pub fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends one little-endian `u64`.
    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    /// Appends one little-endian IEEE-754 `f64` bit-exact.
    #[inline]
    pub fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
}

/// Bounds-checked little-endian binary reader over an immutable byte slice.
#[derive(Clone, Debug)]
pub struct BinaryReader<'a> {
    bytes: &'a [u8],
    pos: usize,
    context: &'static str,
}

impl<'a> BinaryReader<'a> {
    /// Creates a reader positioned at byte `0` of `bytes`.
    #[inline]
    pub const fn new(bytes: &'a [u8], context: &'static str) -> Self {
        Self {
            bytes,
            pos: 0,
            context,
        }
    }

    /// Number of unread bytes remaining in the slice.
    #[inline]
    pub const fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    /// Verifies that at least `need` bytes remain before any allocation or read.
    #[inline]
    pub fn require_remaining(&self, need: usize) -> Result<()> {
        if need > self.remaining() {
            return Err(ArborError::InvalidData {
                context: self.context,
                reason: format!(
                    "truncated stream at byte {}: need {need} bytes, only {} remaining",
                    self.pos,
                    self.remaining()
                ),
            });
        }
        Ok(())
    }

    /// Reads an exact slice of `len` bytes.
    #[inline]
    pub fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        self.require_remaining(len)?;
        let start = self.pos;
        self.pos += len;
        Ok(&self.bytes[start..self.pos])
    }

    /// Reads a fixed-size `[u8; N]` array.
    #[inline]
    pub fn read_array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let slice = self.read_bytes(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    /// Reads one `u8`.
    #[inline]
    pub fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_array::<1>()?[0])
    }

    /// Reads one little-endian `u16`.
    #[inline]
    pub fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    /// Reads one little-endian `u32`.
    #[inline]
    pub fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    /// Reads one little-endian `u64`.
    #[inline]
    pub fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Reads one little-endian IEEE-754 `f64` bit-exact.
    #[inline]
    pub fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_array::<8>()?))
    }

    /// Verifies that zero unread trailing bytes remain.
    #[inline]
    pub fn ensure_exhausted(&self) -> Result<()> {
        if self.remaining() != 0 {
            return Err(ArborError::InvalidData {
                context: self.context,
                reason: format!(
                    "unexpected trailing payload: {} unconsumed byte(s)",
                    self.remaining()
                ),
            });
        }
        Ok(())
    }
}

#[inline]
const fn post_transform_to_tag(pt: PostTransform) -> u8 {
    match pt {
        PostTransform::Identity => 0,
        PostTransform::Sigmoid => 1,
        PostTransform::Exp => 2,
        PostTransform::Softmax => 3,
    }
}

#[inline]
fn post_transform_from_tag(tag: u8, context: &'static str) -> Result<PostTransform> {
    match tag {
        0 => Ok(PostTransform::Identity),
        1 => Ok(PostTransform::Sigmoid),
        2 => Ok(PostTransform::Exp),
        3 => Ok(PostTransform::Softmax),
        other => Err(ArborError::InvalidData {
            context,
            reason: format!("unknown post_transform tag: {other}"),
        }),
    }
}

/// Computes the exact serialized byte length of Section 2 (`TreeEnsemble` v3 payload).
fn ensemble_payload_byte_len_v3(ensemble: &TreeEnsemble) -> usize {
    // 4-byte `leaf_vector_dim: u32` prefix + `base_scores`.
    let mut total = 4usize.saturating_add(ensemble.num_outputs().saturating_mul(8));
    match ensemble.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for tree in trees {
                let n_nodes = tree.num_nodes();
                total = total.saturating_add(FLAT_TREE_HEADER_BYTES);
                total = total.saturating_add(n_nodes.saturating_mul(SERIALIZED_NODE_BYTES));
                if let Some(leaf_vals) = tree.leaf_values() {
                    total = total.saturating_add(leaf_vals.len().saturating_mul(8));
                }
                if tree.stats().is_some() {
                    total = total.saturating_add(n_nodes.saturating_mul(SERIALIZED_STAT_BYTES));
                }
                total = total.saturating_add(tree.cat_bitsets().len().saturating_mul(8));
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for tree in trees {
                let depth = tree.depth();
                let num_leaves = tree.num_leaves() as usize;
                total = total.saturating_add(OBLIVIOUS_TREE_HEADER_BYTES);
                total =
                    total.saturating_add(depth.saturating_mul(SERIALIZED_OBLIVIOUS_SPLIT_BYTES));
                total = total.saturating_add(tree.leaf_values().len().saturating_mul(8));
                if tree.leaf_stats().is_some() {
                    total = total.saturating_add(
                        num_leaves.saturating_mul(SERIALIZED_OBLIVIOUS_LEAF_STAT_BYTES),
                    );
                }
                if tree.level_split_gains().is_some() {
                    total = total.saturating_add(depth.saturating_mul(8));
                }
                total = total.saturating_add(tree.cat_bitsets().len().saturating_mul(8));
            }
        }
    }
    total
}

/// Encodes a [`TreeEnsemble`] into `.arbor` v3 binary bytes, optionally framing a Section 3
/// `"GBDT"` metadata payload before the 4-byte IEEE CRC-32 integrity trailer.
///
/// Supports scalar and vector-leaf [`FlatTree`] and [`ObliviousTree`] ensembles with `0`-ULP
/// bit-exact IEEE-754 encoding. Used directly by [`TreeEnsemble::to_arbor_bytes`]
/// (`gbdt_section_body = None`) and by `arborsum-gbdt` (`gbdt_section_body = Some(...)`).
pub fn encode_arbor_with_gbdt_section(
    ensemble: &TreeEnsemble,
    gbdt_section_body: Option<&[u8]>,
) -> Vec<u8> {
    let payload_len = ensemble_payload_byte_len_v3(ensemble);
    let section3_len = gbdt_section_body.map_or(0, |b| 12 + b.len());
    let total_len = ARBOR_HEADER_SIZE + payload_len + section3_len + ARBOR_TRAILER_SIZE;

    let mut w = BinaryWriter::with_capacity(total_len);
    let mut section_flags = 0u16;
    if gbdt_section_body.is_some() {
        section_flags |= SECTION_FLAG_GBDT_META;
    }
    if ensemble.is_oblivious() {
        section_flags |= SECTION_FLAG_OBLIVIOUS;
    }
    if ensemble.leaf_vector_dim() > 1 {
        section_flags |= SECTION_FLAG_VECTOR_LEAF;
    }

    // Section 1: Fixed Header (32 bytes).
    w.write_bytes(&ARBOR_MAGIC);
    w.write_u16(ARBOR_FORMAT_VERSION);
    w.write_u16(section_flags);
    w.write_u32(ensemble.n_features() as u32);
    w.write_u32(ensemble.num_outputs() as u32);
    w.write_u8(post_transform_to_tag(ensemble.post_transform()));
    w.write_bytes(&[0u8; 3]);
    w.write_u32(ensemble.num_trees() as u32);
    w.write_u64(payload_len as u64);

    // Section 2: TreeEnsemble v3 Payload.
    w.write_u32(ensemble.leaf_vector_dim());
    for &base in ensemble.base_scores() {
        w.write_f64(base);
    }

    match ensemble.tree_storage() {
        EnsembleTrees::Flat(trees) => {
            for tree in trees {
                let nodes = tree.nodes();
                let stats = tree.stats();
                let bitsets = tree.cat_bitsets();
                let tree_flags = if stats.is_some() {
                    TREE_RECORD_FLAG_HAS_STATS
                } else {
                    0
                };
                w.write_u32(nodes.len() as u32);
                w.write_u8(tree_flags);
                w.write_bytes(&[0u8; 3]);
                w.write_u32(bitsets.len() as u32);

                for node in nodes {
                    w.write_f64(node.threshold_or_value);
                    w.write_u32(node.left_child);
                    w.write_u32(node.right_child_or_leaf_id);
                    w.write_u32(node.feature);
                    w.write_u32(node.cat_bitset_offset);
                    w.write_u16(node.cat_bitset_words);
                    w.write_u8(node.flags);
                    w.write_u8(node.depth);
                    w.write_u32(node.reserved);
                }

                if let Some(leaf_vals) = tree.leaf_values() {
                    for &v in leaf_vals {
                        w.write_f64(v);
                    }
                }

                if let Some(node_stats) = stats {
                    for stat in node_stats {
                        w.write_f64(stat.sum_hess);
                        w.write_f64(stat.base_value);
                        w.write_f64(stat.split_gain);
                        w.write_u32(stat.sample_count);
                        w.write_u32(stat.parent);
                    }
                }

                for &word in bitsets {
                    w.write_u64(word);
                }
            }
        }
        EnsembleTrees::Oblivious(trees) => {
            for tree in trees {
                let splits = tree.splits();
                let leaf_stats = tree.leaf_stats();
                let level_gains = tree.level_split_gains();
                let bitsets = tree.cat_bitsets();
                let mut tree_flags = 0u8;
                if leaf_stats.is_some() {
                    tree_flags |= OBLIVIOUS_FLAG_HAS_LEAF_STATS;
                }
                if level_gains.is_some() {
                    tree_flags |= OBLIVIOUS_FLAG_HAS_LEVEL_GAINS;
                }
                w.write_u8(splits.len() as u8);
                w.write_u8(tree_flags);
                w.write_bytes(&[0u8; 2]);
                w.write_u32(bitsets.len() as u32);

                for split in splits {
                    w.write_f64(split.threshold);
                    w.write_u32(split.feature);
                    w.write_u32(split.cat_bitset_offset);
                    w.write_u16(split.cat_bitset_words);
                    w.write_u8(split.flags);
                    w.write_bytes(&split.reserved);
                }

                for &v in tree.leaf_values() {
                    w.write_f64(v);
                }

                if let Some(stats) = leaf_stats {
                    for stat in stats {
                        w.write_f64(stat.sum_hess);
                        w.write_u32(stat.sample_count);
                    }
                }

                if let Some(gains) = level_gains {
                    for &g in gains {
                        w.write_f64(g);
                    }
                }

                for &word in bitsets {
                    w.write_u64(word);
                }
            }
        }
    }

    // Section 3: Optional GBDT Metadata Section.
    if let Some(gbdt_body) = gbdt_section_body {
        w.write_bytes(&GBDT_SECTION_MAGIC);
        w.write_u64(gbdt_body.len() as u64);
        w.write_bytes(gbdt_body);
    }

    // Section 4: IEEE CRC-32 Trailer over all preceding bytes.
    let crc = crc32_ieee(w.as_slice());
    w.write_u32(crc);

    debug_assert_eq!(w.len(), total_len);
    w.into_vec()
}

/// Decodes Section 2 [`FlatTree`] records (shared by `.arbor` v1 and v3).
fn decode_flat_trees_section(
    sec2: &mut BinaryReader<'_>,
    n_features: usize,
    num_trees: usize,
    leaf_vector_dim: u32,
    ctx: &'static str,
) -> Result<Vec<FlatTree>> {
    let leaf_dim_usize = usize::try_from(leaf_vector_dim).map_err(|_| ArborError::InvalidData {
        context: ctx,
        reason: format!("leaf_vector_dim ({leaf_vector_dim}) overflows usize"),
    })?;
    let min_leaf_slab_bytes = if leaf_vector_dim > 1 {
        leaf_dim_usize
            .checked_mul(8)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("leaf_vector_dim ({leaf_vector_dim}) byte size overflow"),
            })?
    } else {
        0
    };
    let min_tree_bytes = FLAT_TREE_HEADER_BYTES
        .checked_add(SERIALIZED_NODE_BYTES)
        .and_then(|v| v.checked_add(min_leaf_slab_bytes))
        .ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: "minimum flat tree record byte size overflow".to_string(),
        })?;
    let min_trees_bytes =
        num_trees
            .checked_mul(min_tree_bytes)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("declared num_trees ({num_trees}) overflows payload bounds"),
            })?;
    sec2.require_remaining(min_trees_bytes)?;

    let mut trees = Vec::with_capacity(num_trees);
    for tree_idx in 0..num_trees {
        let num_nodes_u32 = sec2.read_u32()?;
        let tree_flags = sec2.read_u8()?;
        let reserved_tree = sec2.read_array::<3>()?;
        let cat_words_u32 = sec2.read_u32()?;

        if (tree_flags & !TREE_RECORD_FLAG_HAS_STATS) != 0 {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!(
                    "tree {tree_idx} has unknown tree_record_flags bits: 0x{tree_flags:02x}"
                ),
            });
        }
        if reserved_tree != [0u8; 3] {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!(
                    "tree {tree_idx} has non-zero reserved bytes: {:?}",
                    reserved_tree
                ),
            });
        }
        if num_nodes_u32 == 0 || num_nodes_u32.is_multiple_of(2) {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!(
                    "tree {tree_idx} num_nodes must be odd and >= 1, got {num_nodes_u32}"
                ),
            });
        }

        let num_nodes = usize::try_from(num_nodes_u32).map_err(|_| ArborError::InvalidData {
            context: ctx,
            reason: format!("tree {tree_idx} num_nodes ({num_nodes_u32}) overflows usize"),
        })?;
        let num_leaves = num_nodes.div_ceil(2);
        let cat_words = usize::try_from(cat_words_u32).map_err(|_| ArborError::InvalidData {
            context: ctx,
            reason: format!(
                "tree {tree_idx} cat_bitset_words_len ({cat_words_u32}) overflows usize"
            ),
        })?;
        let has_stats = (tree_flags & TREE_RECORD_FLAG_HAS_STATS) != 0;

        let nodes_bytes = num_nodes
            .checked_mul(SERIALIZED_NODE_BYTES)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("tree {tree_idx} node byte size overflow"),
            })?;
        let leaf_slab_elems = if leaf_vector_dim > 1 {
            num_leaves
                .checked_mul(leaf_dim_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!("tree {tree_idx} vector-leaf element count overflow"),
                })?
        } else {
            0
        };
        let leaf_slab_bytes =
            leaf_slab_elems
                .checked_mul(8)
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!("tree {tree_idx} vector-leaf slab byte size overflow"),
                })?;
        let stats_bytes = if has_stats {
            num_nodes
                .checked_mul(SERIALIZED_STAT_BYTES)
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!("tree {tree_idx} stat byte size overflow"),
                })?
        } else {
            0
        };
        let bitsets_bytes = cat_words
            .checked_mul(8)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("tree {tree_idx} cat_bitset byte size overflow"),
            })?;
        let required_tree_bytes = nodes_bytes
            .checked_add(leaf_slab_bytes)
            .and_then(|v| v.checked_add(stats_bytes))
            .and_then(|v| v.checked_add(bitsets_bytes))
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("tree {tree_idx} total record size overflow"),
            })?;
        sec2.require_remaining(required_tree_bytes)?;

        let mut nodes = AlignedVec::<TreeNode, 64>::try_with_capacity(num_nodes)?;
        for _ in 0..num_nodes {
            let threshold_or_value = sec2.read_f64()?;
            let left_child = sec2.read_u32()?;
            let right_child_or_leaf_id = sec2.read_u32()?;
            let feature = sec2.read_u32()?;
            let cat_bitset_offset = sec2.read_u32()?;
            let cat_bitset_words = sec2.read_u16()?;
            let flags = sec2.read_u8()?;
            let depth = sec2.read_u8()?;
            let reserved = sec2.read_u32()?;
            nodes.try_push(TreeNode {
                threshold_or_value,
                left_child,
                right_child_or_leaf_id,
                feature,
                cat_bitset_offset,
                cat_bitset_words,
                flags,
                depth,
                reserved,
            })?;
        }

        let leaf_values = if leaf_vector_dim > 1 {
            let mut slab = AlignedVec::<f64, 64>::try_with_capacity(leaf_slab_elems)?;
            for _ in 0..leaf_slab_elems {
                slab.try_push(sec2.read_f64()?)?;
            }
            Some(slab)
        } else {
            None
        };

        let stats = if has_stats {
            let mut v = Vec::with_capacity(num_nodes);
            for _ in 0..num_nodes {
                let sum_hess = sec2.read_f64()?;
                let base_value = sec2.read_f64()?;
                let split_gain = sec2.read_f64()?;
                let sample_count = sec2.read_u32()?;
                let parent = sec2.read_u32()?;
                v.push(TreeNodeStat {
                    sum_hess,
                    base_value,
                    split_gain,
                    sample_count,
                    parent,
                });
            }
            Some(v)
        } else {
            None
        };

        let mut cat_bitsets = Vec::with_capacity(cat_words);
        for _ in 0..cat_words {
            cat_bitsets.push(sec2.read_u64()?);
        }

        trees.push(FlatTree::try_from_aligned_vector(
            n_features,
            nodes,
            leaf_vector_dim,
            leaf_values,
            stats,
            cat_bitsets,
        )?);
    }

    Ok(trees)
}

/// Decodes Section 2 [`ObliviousTree`] records (`.arbor` v3).
fn decode_oblivious_trees_section(
    sec2: &mut BinaryReader<'_>,
    n_features: usize,
    num_trees: usize,
    leaf_vector_dim: u32,
    ctx: &'static str,
) -> Result<Vec<ObliviousTree>> {
    let leaf_dim_usize = usize::try_from(leaf_vector_dim).map_err(|_| ArborError::InvalidData {
        context: ctx,
        reason: format!("leaf_vector_dim ({leaf_vector_dim}) overflows usize"),
    })?;
    let min_leaf_bytes = leaf_dim_usize
        .checked_mul(8)
        .ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: format!("leaf_vector_dim ({leaf_vector_dim}) byte size overflow"),
        })?;
    let min_tree_bytes = OBLIVIOUS_TREE_HEADER_BYTES
        .checked_add(min_leaf_bytes)
        .ok_or_else(|| ArborError::InvalidData {
            context: ctx,
            reason: "minimum oblivious tree record byte size overflow".to_string(),
        })?;
    let min_trees_bytes =
        num_trees
            .checked_mul(min_tree_bytes)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("declared num_trees ({num_trees}) overflows payload bounds"),
            })?;
    sec2.require_remaining(min_trees_bytes)?;

    let mut trees = Vec::with_capacity(num_trees);
    for tree_idx in 0..num_trees {
        let depth_u8 = sec2.read_u8()?;
        let tree_flags = sec2.read_u8()?;
        let reserved_tree = sec2.read_array::<2>()?;
        let cat_words_u32 = sec2.read_u32()?;

        if (tree_flags & !OBLIVIOUS_FLAGS_MASK) != 0 {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!(
                    "oblivious tree {tree_idx} has unknown tree_record_flags bits: 0x{tree_flags:02x}"
                ),
            });
        }
        if reserved_tree != [0u8; 2] {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!(
                    "oblivious tree {tree_idx} has non-zero reserved bytes: {:?}",
                    reserved_tree
                ),
            });
        }

        let depth = usize::from(depth_u8);
        if depth > MAX_OBLIVIOUS_DEPTH {
            return Err(ArborError::InvalidData {
                context: ctx,
                reason: format!(
                    "oblivious tree {tree_idx} depth ({depth}) exceeds MAX_OBLIVIOUS_DEPTH ({MAX_OBLIVIOUS_DEPTH})"
                ),
            });
        }
        let num_leaves = 1usize << depth;
        let cat_words = usize::try_from(cat_words_u32).map_err(|_| ArborError::InvalidData {
            context: ctx,
            reason: format!(
                "oblivious tree {tree_idx} cat_bitset_words_len ({cat_words_u32}) overflows usize"
            ),
        })?;
        let has_leaf_stats = (tree_flags & OBLIVIOUS_FLAG_HAS_LEAF_STATS) != 0;
        let has_level_gains = (tree_flags & OBLIVIOUS_FLAG_HAS_LEVEL_GAINS) != 0;

        let splits_bytes = depth
            .checked_mul(SERIALIZED_OBLIVIOUS_SPLIT_BYTES)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("oblivious tree {tree_idx} splits byte size overflow"),
            })?;
        let leaf_elems =
            num_leaves
                .checked_mul(leaf_dim_usize)
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!("oblivious tree {tree_idx} leaf value count overflow"),
                })?;
        let leaf_bytes = leaf_elems
            .checked_mul(8)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("oblivious tree {tree_idx} leaf value byte size overflow"),
            })?;
        let leaf_stats_bytes = if has_leaf_stats {
            num_leaves
                .checked_mul(SERIALIZED_OBLIVIOUS_LEAF_STAT_BYTES)
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!("oblivious tree {tree_idx} leaf_stats byte size overflow"),
                })?
        } else {
            0
        };
        let level_gains_bytes = if has_level_gains {
            depth
                .checked_mul(8)
                .ok_or_else(|| ArborError::InvalidData {
                    context: ctx,
                    reason: format!(
                        "oblivious tree {tree_idx} level_split_gains byte size overflow"
                    ),
                })?
        } else {
            0
        };
        let bitsets_bytes = cat_words
            .checked_mul(8)
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("oblivious tree {tree_idx} cat_bitset byte size overflow"),
            })?;
        let required_tree_bytes = splits_bytes
            .checked_add(leaf_bytes)
            .and_then(|v| v.checked_add(leaf_stats_bytes))
            .and_then(|v| v.checked_add(level_gains_bytes))
            .and_then(|v| v.checked_add(bitsets_bytes))
            .ok_or_else(|| ArborError::InvalidData {
                context: ctx,
                reason: format!("oblivious tree {tree_idx} total record size overflow"),
            })?;
        sec2.require_remaining(required_tree_bytes)?;

        let mut splits = AlignedVec::<ObliviousSplit, 64>::try_with_capacity(depth)?;
        for _ in 0..depth {
            let threshold = sec2.read_f64()?;
            let feature = sec2.read_u32()?;
            let cat_bitset_offset = sec2.read_u32()?;
            let cat_bitset_words = sec2.read_u16()?;
            let flags = sec2.read_u8()?;
            let reserved = sec2.read_array::<13>()?;
            splits.try_push(ObliviousSplit {
                threshold,
                feature,
                cat_bitset_offset,
                cat_bitset_words,
                flags,
                reserved,
            })?;
        }

        let mut leaf_values = AlignedVec::<f64, 64>::try_with_capacity(leaf_elems)?;
        for _ in 0..leaf_elems {
            leaf_values.try_push(sec2.read_f64()?)?;
        }

        let leaf_stats = if has_leaf_stats {
            let mut v = Vec::with_capacity(num_leaves);
            for _ in 0..num_leaves {
                let sum_hess = sec2.read_f64()?;
                let sample_count = sec2.read_u32()?;
                v.push(ObliviousLeafStat {
                    sum_hess,
                    sample_count,
                });
            }
            Some(v)
        } else {
            None
        };

        let level_split_gains = if has_level_gains {
            let mut v = Vec::with_capacity(depth);
            for _ in 0..depth {
                v.push(sec2.read_f64()?);
            }
            Some(v)
        } else {
            None
        };

        let mut cat_bitsets = Vec::with_capacity(cat_words);
        for _ in 0..cat_words {
            cat_bitsets.push(sec2.read_u64()?);
        }

        trees.push(ObliviousTree::try_from_aligned(
            n_features,
            splits,
            leaf_values,
            leaf_vector_dim,
            cat_bitsets,
            leaf_stats,
            level_split_gains,
        )?);
    }

    Ok(trees)
}

/// Decodes and validates a `.arbor` v3 or backward-compatible v1 binary stream, returning the
/// validated [`TreeEnsemble`] alongside an optional borrowed Section 3 `"GBDT"` body slice when
/// [`SECTION_FLAG_GBDT_META`] is set.
///
/// Enforces upfront magic, version, flags, reserved-byte, IEEE CRC-32, exact section-length
/// framing, anti-OOM `checked_mul` allocation guards, and full [`FlatTree`] / [`ObliviousTree`] /
/// [`TreeEnsemble`] structural validation.
pub fn decode_arbor_with_gbdt_section(bytes: &[u8]) -> Result<(TreeEnsemble, Option<&[u8]>)> {
    const CTX: &str = "TreeEnsemble::from_arbor_bytes";

    if bytes.len() < ARBOR_HEADER_SIZE + ARBOR_TRAILER_SIZE {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "truncated .arbor stream: expected at least {} bytes, got {}",
                ARBOR_HEADER_SIZE + ARBOR_TRAILER_SIZE,
                bytes.len()
            ),
        });
    }

    let body_end = bytes.len() - ARBOR_TRAILER_SIZE;
    let body = &bytes[..body_end];
    let trailer = &bytes[body_end..];

    let mut hdr = BinaryReader::new(&body[..ARBOR_HEADER_SIZE], CTX);
    let magic = hdr.read_array::<4>()?;
    if magic != ARBOR_MAGIC {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "invalid .arbor magic: expected {:?}, got {:?}",
                ARBOR_MAGIC, magic
            ),
        });
    }

    let version = hdr.read_u16()?;
    let known_flags_mask = match version {
        ARBOR_FORMAT_VERSION_V1 => SECTION_FLAGS_V1_MASK,
        ARBOR_FORMAT_VERSION => SECTION_FLAGS_V3_MASK,
        other => {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "unsupported .arbor format version: expected {ARBOR_FORMAT_VERSION_V1} or {ARBOR_FORMAT_VERSION}, got {other}"
                ),
            });
        }
    };

    let section_flags = hdr.read_u16()?;
    if (section_flags & !known_flags_mask) != 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("unknown .arbor v{version} section_flags bits: 0x{section_flags:04x}"),
        });
    }

    let n_features_u32 = hdr.read_u32()?;
    let num_outputs_u32 = hdr.read_u32()?;
    let post_transform_tag = hdr.read_u8()?;
    let reserved_hdr = hdr.read_array::<3>()?;
    if reserved_hdr != [0u8; 3] {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!("non-zero header reserved bytes: {:?}", reserved_hdr),
        });
    }
    let num_trees_u32 = hdr.read_u32()?;
    let ensemble_payload_len_u64 = hdr.read_u64()?;

    // Verify full-stream CRC-32 integrity before parsing sections.
    let expected_crc = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let computed_crc = crc32_ieee(body);
    if computed_crc != expected_crc {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "CRC-32 mismatch: expected 0x{expected_crc:08x}, computed 0x{computed_crc:08x}"
            ),
        });
    }

    let post_transform = post_transform_from_tag(post_transform_tag, CTX)?;
    let n_features = usize::try_from(n_features_u32).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("n_features ({n_features_u32}) overflows usize"),
    })?;
    let num_outputs = usize::try_from(num_outputs_u32).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("num_outputs ({num_outputs_u32}) overflows usize"),
    })?;
    let num_trees = usize::try_from(num_trees_u32).map_err(|_| ArborError::InvalidData {
        context: CTX,
        reason: format!("num_trees ({num_trees_u32}) overflows usize"),
    })?;
    let ensemble_payload_len =
        usize::try_from(ensemble_payload_len_u64).map_err(|_| ArborError::InvalidData {
            context: CTX,
            reason: format!("ensemble_payload_len ({ensemble_payload_len_u64}) overflows usize"),
        })?;

    if n_features == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "n_features must be >= 1, got 0".to_string(),
        });
    }
    if num_outputs == 0 {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: "num_outputs must be >= 1, got 0".to_string(),
        });
    }

    let after_header = &body[ARBOR_HEADER_SIZE..];
    if ensemble_payload_len > after_header.len() {
        return Err(ArborError::InvalidData {
            context: CTX,
            reason: format!(
                "truncated stream: ensemble_payload_len ({ensemble_payload_len}) exceeds remaining payload bytes ({})",
                after_header.len()
            ),
        });
    }

    let sec2_bytes = &after_header[..ensemble_payload_len];
    let sec3_bytes = &after_header[ensemble_payload_len..];

    // Section 2: TreeEnsemble Payload with anti-OOM pre-allocation bounds checks.
    let mut sec2 = BinaryReader::new(sec2_bytes, CTX);
    let (is_oblivious, leaf_vector_dim) = if version == ARBOR_FORMAT_VERSION_V1 {
        (false, 1u32)
    } else {
        let is_obliv = (section_flags & SECTION_FLAG_OBLIVIOUS) != 0;
        let has_vector_flag = (section_flags & SECTION_FLAG_VECTOR_LEAF) != 0;
        let dim = sec2.read_u32()?;
        if dim == 0 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: "leaf_vector_dim must be >= 1, got 0".to_string(),
            });
        }
        if has_vector_flag && dim < 2 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "SECTION_FLAG_VECTOR_LEAF requires leaf_vector_dim >= 2, got {dim}"
                ),
            });
        }
        if !has_vector_flag && dim != 1 {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "leaf_vector_dim ({dim}) > 1 requires SECTION_FLAG_VECTOR_LEAF to be set"
                ),
            });
        }
        let dim_usize = usize::try_from(dim).map_err(|_| ArborError::InvalidData {
            context: CTX,
            reason: format!("leaf_vector_dim ({dim}) overflows usize"),
        })?;
        if dim_usize != 1 && dim_usize != num_outputs {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!("leaf_vector_dim ({dim}) must be 1 or num_outputs ({num_outputs})"),
            });
        }
        (is_obliv, dim)
    };

    let base_scores_bytes = num_outputs
        .checked_mul(8)
        .ok_or_else(|| ArborError::InvalidData {
            context: CTX,
            reason: format!("base_scores byte size overflow for num_outputs={num_outputs}"),
        })?;
    sec2.require_remaining(base_scores_bytes)?;

    let mut base_scores = Vec::with_capacity(num_outputs);
    for _ in 0..num_outputs {
        base_scores.push(sec2.read_f64()?);
    }

    let ensemble = if is_oblivious {
        let trees =
            decode_oblivious_trees_section(&mut sec2, n_features, num_trees, leaf_vector_dim, CTX)?;
        sec2.ensure_exhausted()?;
        TreeEnsemble::from_oblivious(
            n_features,
            base_scores,
            post_transform,
            leaf_vector_dim,
            trees,
        )?
    } else {
        let trees =
            decode_flat_trees_section(&mut sec2, n_features, num_trees, leaf_vector_dim, CTX)?;
        sec2.ensure_exhausted()?;
        TreeEnsemble::try_new_with_leaf_dim(
            n_features,
            base_scores,
            post_transform,
            leaf_vector_dim,
            trees,
        )?
    };

    // Section 3: Optional GBDT Metadata Framing Validation.
    let gbdt_section = if (section_flags & SECTION_FLAG_GBDT_META) == 0 {
        if !sec3_bytes.is_empty() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "unexpected trailing bytes after Section 2 without GBDT flag: {} byte(s)",
                    sec3_bytes.len()
                ),
            });
        }
        None
    } else {
        let mut sec3 = BinaryReader::new(sec3_bytes, CTX);
        let gbdt_magic = sec3.read_array::<4>()?;
        if gbdt_magic != GBDT_SECTION_MAGIC {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "invalid Section 3 GBDT magic: expected {:?}, got {:?}",
                    GBDT_SECTION_MAGIC, gbdt_magic
                ),
            });
        }
        let gbdt_len_u64 = sec3.read_u64()?;
        let gbdt_len = usize::try_from(gbdt_len_u64).map_err(|_| ArborError::InvalidData {
            context: CTX,
            reason: format!("gbdt_section_len ({gbdt_len_u64}) overflows usize"),
        })?;
        if gbdt_len != sec3.remaining() {
            return Err(ArborError::InvalidData {
                context: CTX,
                reason: format!(
                    "Section 3 gbdt_section_len ({gbdt_len}) does not match remaining bytes ({})",
                    sec3.remaining()
                ),
            });
        }
        Some(sec3.read_bytes(gbdt_len)?)
    };

    Ok((ensemble, gbdt_section))
}

impl TreeEnsemble {
    /// Serializes this [`TreeEnsemble`] into compact `.arbor` v3 little-endian binary bytes
    /// with IEEE CRC-32 integrity protection (`0`-ULP bit-exact).
    pub fn to_arbor_bytes(&self) -> Vec<u8> {
        encode_arbor_with_gbdt_section(self, None)
    }

    /// Deserializes and validates a [`TreeEnsemble`] from `.arbor` v3 (or backward-compatible v1)
    /// binary bytes.
    ///
    /// Accepts both pure `TreeEnsemble` `.arbor` files and `GbdtModel` `.arbor` files
    /// (`SECTION_FLAG_GBDT_META`, validating full-file CRC-32 and Section 3 framing before
    /// returning the ensemble).
    pub fn from_arbor_bytes(bytes: &[u8]) -> Result<Self> {
        decode_arbor_with_gbdt_section(bytes).map(|(ensemble, _)| ensemble)
    }

    /// Writes `.arbor` v3 binary bytes for this [`TreeEnsemble`] to `path`.
    pub fn save_arbor<P: AsRef<Path>>(&self, path: P) -> Result<()> {
        std::fs::write(path, self.to_arbor_bytes()).map_err(|err| ArborError::Io {
            context: "TreeEnsemble::save_arbor",
            message: err.to_string(),
        })
    }

    /// Reads and validates a [`TreeEnsemble`] from a `.arbor` v3 (or v1) binary file at `path`.
    pub fn load_arbor<P: AsRef<Path>>(path: P) -> Result<Self> {
        let bytes = std::fs::read(path).map_err(|err| ArborError::Io {
            context: "TreeEnsemble::load_arbor",
            message: err.to_string(),
        })?;
        Self::from_arbor_bytes(&bytes)
    }
}
