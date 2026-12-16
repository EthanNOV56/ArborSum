//! Canonical deterministic synthetic benchmark workloads.
//!
//! Provides five reproducible tabular workloads spanning dense regression,
//! binary classification, streaming quantitative panels, wide sparse
//! Exclusive Feature Bundling (EFB) matrices, and high-cardinality categorical
//! tables. All generators rely solely on [`Xoshiro256PlusPlus`] and avoid
//! trigonometric `sin`/`cos` libm calls for cross-platform bit reproducibility.

use crate::error::{ArborError, Result};
use crate::rng::{SplitMix64, Xoshiro256PlusPlus};
use crate::types::FeatureKind;

const FNV1A_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV1A_PRIME: u64 = 0x0000_0100_0000_01b3;
const CANONICAL_NAN_BITS: u32 = 0x7FC0_0000;

/// Canonical benchmark workload families.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Dense numerical regression with nonlinear tree interactions and informative `NaN` shift.
    DenseRegression,
    /// Dense numerical binary classification with multi-modal features and logistic target.
    DenseBinary,
    /// Time-ordered quantitative panel with heavy tails, exact-zero dead zones, and low-cardinality flags.
    StreamingQuantPanel,
    /// Wide sparse matrix combining dense columns with mutually-exclusive sparse feature bundles.
    WideSparseEfb,
    /// Mixed categorical/numerical binary classification with Zipf-skewed categories and planted partitions.
    CategoricalRich,
}

impl WorkloadKind {
    /// All five canonical workloads in fixed order.
    pub const ALL: [Self; 5] = [
        Self::DenseRegression,
        Self::DenseBinary,
        Self::StreamingQuantPanel,
        Self::WideSparseEfb,
        Self::CategoricalRich,
    ];

    /// Stable machine-readable workload identifier.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::DenseRegression => "dense-regression",
            Self::DenseBinary => "dense-binary",
            Self::StreamingQuantPanel => "streaming-quant-panel",
            Self::WideSparseEfb => "wide-sparse-efb",
            Self::CategoricalRich => "categorical-rich",
        }
    }

    /// Default `(n_rows, n_cols)` dimensions for a given [`WorkloadScale`].
    pub const fn default_dims(self, scale: WorkloadScale) -> (usize, usize) {
        match (self, scale) {
            (Self::DenseRegression, WorkloadScale::Smoke) => (2_000, 24),
            (Self::DenseRegression, WorkloadScale::Standard) => (50_000, 64),
            (Self::DenseRegression, WorkloadScale::Full) => (1_000_000, 100),

            (Self::DenseBinary, WorkloadScale::Smoke) => (2_000, 24),
            (Self::DenseBinary, WorkloadScale::Standard) => (50_000, 64),
            (Self::DenseBinary, WorkloadScale::Full) => (1_000_000, 100),

            (Self::StreamingQuantPanel, WorkloadScale::Smoke) => (4_000, 24),
            (Self::StreamingQuantPanel, WorkloadScale::Standard) => (100_000, 48),
            (Self::StreamingQuantPanel, WorkloadScale::Full) => (2_000_000, 48),

            (Self::WideSparseEfb, WorkloadScale::Smoke) => (2_000, 120),
            (Self::WideSparseEfb, WorkloadScale::Standard) => (40_000, 400),
            (Self::WideSparseEfb, WorkloadScale::Full) => (250_000, 1_000),

            (Self::CategoricalRich, WorkloadScale::Smoke) => (2_000, 20),
            (Self::CategoricalRich, WorkloadScale::Standard) => (50_000, 48),
            (Self::CategoricalRich, WorkloadScale::Full) => (500_000, 64),
        }
    }

    /// Minimum number of columns required by the workload's generative schema.
    pub const fn min_cols(self) -> usize {
        match self {
            Self::DenseRegression => 8,
            Self::DenseBinary => 7,
            Self::StreamingQuantPanel => 8,
            Self::WideSparseEfb => 32,
            Self::CategoricalRich => 10,
        }
    }

    /// Returns `true` if the workload produces binary `{0.0, 1.0}` classification targets.
    pub const fn is_binary(self) -> bool {
        matches!(self, Self::DenseBinary | Self::CategoricalRich)
    }
}

/// Preset dataset scale tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadScale {
    /// Fast unit tests and oracle smoke checks.
    Smoke,
    /// Medium-scale regression and quick CLI benchmarks.
    Standard,
    /// Full CPU bandwidth, cache, and C++ parity benchmarks.
    Full,
}

/// Validated specification for generating a [`SyntheticDataset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyntheticSpec {
    /// Workload family to generate.
    pub kind: WorkloadKind,
    /// Scale tier metadata.
    pub scale: WorkloadScale,
    /// Number of rows to generate (`>= 1`).
    pub n_rows: usize,
    /// Number of feature columns to generate (`>= kind.min_cols()`).
    pub n_cols: usize,
    /// Deterministic PRNG seed.
    pub seed: u64,
}

impl SyntheticSpec {
    /// Constructs a spec with canonical default dimensions for `kind` and `scale`.
    pub const fn for_workload(kind: WorkloadKind, scale: WorkloadScale, seed: u64) -> Self {
        let (n_rows, n_cols) = kind.default_dims(scale);
        Self {
            kind,
            scale,
            n_rows,
            n_cols,
            seed,
        }
    }

    /// Validates dimensions against workload requirements and index overflow bounds.
    pub fn validate(&self) -> Result<()> {
        if self.n_rows == 0 {
            return Err(ArborError::InvalidConfig {
                field: "n_rows",
                reason: "must be >= 1, got 0".to_string(),
            });
        }
        let min_cols = self.kind.min_cols();
        if self.n_cols < min_cols {
            return Err(ArborError::InvalidConfig {
                field: "n_cols",
                reason: format!(
                    "workload '{}' requires n_cols >= {min_cols}, got {}",
                    self.kind.slug(),
                    self.n_cols
                ),
            });
        }
        if u32::try_from(self.n_cols).is_err() {
            return Err(ArborError::InvalidConfig {
                field: "n_cols",
                reason: format!("n_cols ({}) exceeds u32::MAX", self.n_cols),
            });
        }
        if self.n_rows.checked_mul(self.n_cols).is_none() {
            return Err(ArborError::InvalidConfig {
                field: "n_rows",
                reason: format!(
                    "n_rows ({}) * n_cols ({}) overflows usize",
                    self.n_rows, self.n_cols
                ),
            });
        }
        Ok(())
    }

    /// Generates the synthetic dataset described by `self`.
    pub fn generate(&self) -> Result<SyntheticDataset> {
        SyntheticDataset::generate(self)
    }
}

/// Compressed Sparse Row (CSR) view of a feature matrix excluding exact `0.0` entries.
///
/// Both non-zero finite values and `f32::NAN` missing indicators are preserved explicitly.
#[derive(Clone, Debug)]
pub struct CsrMatrix {
    /// Number of rows.
    pub n_rows: usize,
    /// Number of columns.
    pub n_cols: usize,
    /// Row pointer offsets of length `n_rows + 1`.
    pub indptr: Vec<usize>,
    /// Zero-based column indices of stored entries.
    pub indices: Vec<u32>,
    /// Stored non-zero or `NaN` feature values aligned with `indices`.
    pub values: Vec<f32>,
}

impl CsrMatrix {
    /// Returns the number of explicitly stored entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Returns the fraction of stored entries over `n_rows * n_cols`.
    pub fn density(&self) -> f64 {
        let total = self.n_rows.saturating_mul(self.n_cols);
        if total == 0 {
            0.0
        } else {
            self.values.len() as f64 / total as f64
        }
    }
}

/// Generated synthetic tabular dataset in row-major `f32` storage.
#[derive(Clone, Debug)]
pub struct SyntheticDataset {
    /// Canonical workload slug name.
    pub name: &'static str,
    /// Workload family.
    pub kind: WorkloadKind,
    /// Number of rows.
    pub n_rows: usize,
    /// Number of columns.
    pub n_cols: usize,
    /// Per-column domain descriptors of length `n_cols`.
    pub feature_kinds: Vec<FeatureKind>,
    /// Row-major `n_rows * n_cols` feature matrix (`f32::NAN` for missing entries).
    pub features: Vec<f32>,
    /// Target vector of length `n_rows` (finite `f32`; `{0.0, 1.0}` for binary).
    pub targets: Vec<f32>,
    /// Optional non-negative finite sample weights of length `n_rows`.
    pub weights: Option<Vec<f32>>,
}

impl SyntheticDataset {
    /// Generates a deterministic synthetic dataset from a validated [`SyntheticSpec`].
    pub fn generate(spec: &SyntheticSpec) -> Result<Self> {
        spec.validate()?;
        match spec.kind {
            WorkloadKind::DenseRegression => generate_dense_regression(spec),
            WorkloadKind::DenseBinary => generate_dense_binary(spec),
            WorkloadKind::StreamingQuantPanel => generate_streaming_quant_panel(spec),
            WorkloadKind::WideSparseEfb => generate_wide_sparse_efb(spec),
            WorkloadKind::CategoricalRich => generate_categorical_rich(spec),
        }
    }

    /// Computes a cross-platform canonical 64-bit FNV-1a checksum over dataset metadata,
    /// feature kinds, features, targets, and optional weights.
    ///
    /// Canonicalizes every `NaN` bit pattern to `0x7FC0_0000` and `-0.0` to `+0.0`
    /// (`0x0000_0000`) before hashing in little-endian byte order.
    pub fn checksum_u64(&self) -> u64 {
        let mut hash = FNV1A_OFFSET;
        hash = fnv1a_update(hash, &(self.n_rows as u64).to_le_bytes());
        hash = fnv1a_update(hash, &(self.n_cols as u64).to_le_bytes());

        for kind in &self.feature_kinds {
            match *kind {
                FeatureKind::Numerical => {
                    hash = fnv1a_update(hash, &[0u8]);
                    hash = fnv1a_update(hash, &0u32.to_le_bytes());
                }
                FeatureKind::Categorical { cardinality } => {
                    hash = fnv1a_update(hash, &[1u8]);
                    hash = fnv1a_update(hash, &cardinality.to_le_bytes());
                }
            }
        }

        for &v in &self.features {
            hash = fnv1a_update(hash, &canonical_f32_bits(v).to_le_bytes());
        }
        for &y in &self.targets {
            hash = fnv1a_update(hash, &canonical_f32_bits(y).to_le_bytes());
        }
        match &self.weights {
            None => {
                hash = fnv1a_update(hash, &[0u8]);
            }
            Some(ws) => {
                hash = fnv1a_update(hash, &[1u8]);
                for &w in ws {
                    hash = fnv1a_update(hash, &canonical_f32_bits(w).to_le_bytes());
                }
            }
        }

        hash
    }

    /// Splits rows into contiguous `[0..train_rows]` and `[train_rows..n_rows]` partitions
    /// without reshuffling, preserving temporal ordering for panel workloads.
    pub fn split_train_test(&self, train_rows: usize) -> Result<(Self, Self)> {
        self.validate_internal_shapes()?;
        if train_rows == 0 || train_rows >= self.n_rows {
            return Err(ArborError::InvalidConfig {
                field: "train_rows",
                reason: format!("must be in 1..{}, got {train_rows}", self.n_rows),
            });
        }

        let test_rows = self.n_rows - train_rows;
        let split_cell = train_rows * self.n_cols;

        let (train_weights, test_weights) = match &self.weights {
            None => (None, None),
            Some(w) => (
                Some(w[..train_rows].to_vec()),
                Some(w[train_rows..].to_vec()),
            ),
        };

        let train = Self {
            name: self.name,
            kind: self.kind,
            n_rows: train_rows,
            n_cols: self.n_cols,
            feature_kinds: self.feature_kinds.clone(),
            features: self.features[..split_cell].to_vec(),
            targets: self.targets[..train_rows].to_vec(),
            weights: train_weights,
        };
        let test = Self {
            name: self.name,
            kind: self.kind,
            n_rows: test_rows,
            n_cols: self.n_cols,
            feature_kinds: self.feature_kinds.clone(),
            features: self.features[split_cell..].to_vec(),
            targets: self.targets[train_rows..].to_vec(),
            weights: test_weights,
        };

        Ok((train, test))
    }

    /// Converts the row-major feature matrix into a [`CsrMatrix`] omitting exact `0.0`
    /// values while preserving all non-zero finite values and `NaN` missing entries.
    pub fn to_csr(&self) -> Result<CsrMatrix> {
        self.validate_internal_shapes()?;
        if u32::try_from(self.n_cols).is_err() {
            return Err(ArborError::InvalidData {
                context: "SyntheticDataset::to_csr",
                reason: format!("n_cols ({}) exceeds u32::MAX", self.n_cols),
            });
        }

        let mut indptr = Vec::with_capacity(self.n_rows + 1);
        let mut indices = Vec::new();
        let mut values = Vec::new();
        indptr.push(0);

        for row in 0..self.n_rows {
            let row_slice = &self.features[row * self.n_cols..(row + 1) * self.n_cols];
            for (col, &val) in row_slice.iter().enumerate() {
                if val.is_nan() || val != 0.0 {
                    indices.push(col as u32);
                    values.push(val);
                }
            }
            indptr.push(values.len());
        }

        Ok(CsrMatrix {
            n_rows: self.n_rows,
            n_cols: self.n_cols,
            indptr,
            indices,
            values,
        })
    }

    fn validate_internal_shapes(&self) -> Result<()> {
        let expected_cells =
            self.n_rows
                .checked_mul(self.n_cols)
                .ok_or_else(|| ArborError::InvalidData {
                    context: "SyntheticDataset",
                    reason: "n_rows * n_cols overflows usize".to_string(),
                })?;
        if self.features.len() != expected_cells {
            return Err(ArborError::ShapeMismatch {
                context: "SyntheticDataset::features",
                expected: expected_cells,
                actual: self.features.len(),
            });
        }
        if self.targets.len() != self.n_rows {
            return Err(ArborError::ShapeMismatch {
                context: "SyntheticDataset::targets",
                expected: self.n_rows,
                actual: self.targets.len(),
            });
        }
        if self.feature_kinds.len() != self.n_cols {
            return Err(ArborError::ShapeMismatch {
                context: "SyntheticDataset::feature_kinds",
                expected: self.n_cols,
                actual: self.feature_kinds.len(),
            });
        }
        if let Some(w) = &self.weights
            && w.len() != self.n_rows
        {
            return Err(ArborError::ShapeMismatch {
                context: "SyntheticDataset::weights",
                expected: self.n_rows,
                actual: w.len(),
            });
        }
        Ok(())
    }
}

#[inline]
fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        CANONICAL_NAN_BITS
    } else if v == 0.0 {
        0x0000_0000
    } else {
        v.to_bits()
    }
}

#[inline]
fn fnv1a_update(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(FNV1A_PRIME);
    }
    hash
}

#[inline]
fn sigmoid(eta: f64) -> f64 {
    if eta >= 0.0 {
        1.0 / (1.0 + (-eta).exp())
    } else {
        let e = eta.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn clean_f32(v: f64) -> f32 {
    let f = v as f32;
    if f == 0.0 { 0.0 } else { f }
}

/// Buffered standard normal variate stream over [`Xoshiro256PlusPlus`].
struct NormalBuffer {
    spare: Option<f64>,
}

impl NormalBuffer {
    const fn new() -> Self {
        Self { spare: None }
    }

    #[inline]
    fn next(&mut self, rng: &mut Xoshiro256PlusPlus) -> f64 {
        if let Some(z) = self.spare.take() {
            z
        } else {
            let (z0, z1) = rng.next_normal_pair();
            self.spare = Some(z1);
            z0
        }
    }
}

fn generate_dense_regression(spec: &SyntheticSpec) -> Result<SyntheticDataset> {
    let n_rows = spec.n_rows;
    let n_cols = spec.n_cols;
    let mut rng = Xoshiro256PlusPlus::from_seed(spec.seed);
    let mut norm = NormalBuffer::new();

    let mut features = vec![0.0f32; n_rows * n_cols];
    let mut targets = vec![0.0f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut latent = [0.0f64; 8];
        let mut x0_missing = false;
        let mut x2_missing = false;

        for j in 0..n_cols {
            let val = match j % 4 {
                0 => 4.0 * rng.next_f64() - 2.0,
                1 => norm.next(&mut rng),
                2 => {
                    let z = norm.next(&mut rng);
                    z * z - 0.8
                }
                _ => {
                    // 11 discrete quantized levels in [-2.0, 2.0] with heavy duplicates.
                    let level = rng.next_usize_below(11) as f64;
                    (level - 5.0) * 0.4
                }
            };

            let is_missing = rng.next_f64() < 0.02;
            if j < 8 {
                latent[j] = val;
                if j == 0 && is_missing {
                    x0_missing = true;
                } else if j == 2 && is_missing {
                    x2_missing = true;
                }
            }

            features[base + j] = if is_missing { f32::NAN } else { clean_f32(val) };
        }

        let x0 = if x0_missing { 0.0 } else { latent[0] };
        let x1 = latent[1];
        let x2 = if x2_missing { 0.0 } else { latent[2] };
        let x3 = latent[3];
        let x4 = latent[4];
        let x5 = latent[5];
        let x6 = latent[6];
        let x7 = latent[7];

        let missing_shift =
            (if x0_missing { 0.6 } else { 0.0 }) + (if x2_missing { 0.6 } else { 0.0 });
        let ind_x2 = if x2 > 0.2 { 1.0 } else { 0.0 };
        let ind_x6_x7 = if x6 < -0.3 && x7 > 0.1 { 1.0 } else { 0.0 };
        let eps = norm.next(&mut rng);

        let y = 4.0 * x0 * x1 + 2.5 * ind_x2 * (x3 - 0.5) - 1.8 * x4.max(0.0) + 1.2 * x5 * x5
            - 0.9 * ind_x6_x7
            + missing_shift
            + 0.35 * eps;
        *target_slot = clean_f32(y);
    }

    Ok(SyntheticDataset {
        name: spec.kind.slug(),
        kind: spec.kind,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    })
}

fn generate_dense_binary(spec: &SyntheticSpec) -> Result<SyntheticDataset> {
    let n_rows = spec.n_rows;
    let n_cols = spec.n_cols;
    let mut rng = Xoshiro256PlusPlus::from_seed(spec.seed);
    let mut norm = NormalBuffer::new();

    let mut features = vec![0.0f32; n_rows * n_cols];
    let mut targets = vec![0.0f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut latent = [0.0f64; 7];

        for j in 0..n_cols {
            let val = match j % 3 {
                0 => norm.next(&mut rng),
                1 => 2.0 * rng.next_f64() - 1.0,
                _ => {
                    let center = if (rng.next_u64() & 1) == 0 { -1.0 } else { 1.0 };
                    center + 0.45 * norm.next(&mut rng)
                }
            };

            if j < 7 {
                latent[j] = val;
            }
            let is_missing = rng.next_f64() < 0.03;
            features[base + j] = if is_missing { f32::NAN } else { clean_f32(val) };
        }

        let x0 = latent[0];
        let x1 = latent[1];
        let x2 = latent[2];
        let x3 = latent[3];
        let x4_clamped = latent[4].clamp(-2.0, 2.0);
        let x5 = latent[5];
        let x6 = latent[6];

        let ind_x2 = if x2 > 0.0 { 1.0 } else { 0.0 };
        let ind_x56 = if x5 + x6 > 0.5 { 1.0 } else { 0.0 };
        let eta = -0.6 + 2.2 * x0 * x1 - 1.7 * ind_x2 * x3 + 1.4 * x4_clamped * x4_clamped
            - 1.1 * ind_x56;
        let p = sigmoid(eta);
        *target_slot = if rng.next_f64() < p { 1.0 } else { 0.0 };
    }

    Ok(SyntheticDataset {
        name: spec.kind.slug(),
        kind: spec.kind,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    })
}

fn generate_streaming_quant_panel(spec: &SyntheticSpec) -> Result<SyntheticDataset> {
    const BLOCK_ROWS: usize = 64;
    let n_rows = spec.n_rows;
    let n_cols = spec.n_cols;
    let mut rng = Xoshiro256PlusPlus::from_seed(spec.seed);
    let mut norm = NormalBuffer::new();

    let mut features = vec![0.0f32; n_rows * n_cols];
    let mut targets = vec![0.0f32; n_rows];

    let mut sigma_t = 0.35f64;

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let block_idx = row / BLOCK_ROWS;
        if row % BLOCK_ROWS == 0 {
            // Deterministic regime-switching volatility factor per cross-sectional timestamp.
            let shock = 0.08 * norm.next(&mut rng);
            let regime_anchor = if (block_idx / 8).is_multiple_of(2) {
                0.28
            } else {
                0.62
            };
            sigma_t = (0.75 * sigma_t + 0.25 * regime_anchor + shock).clamp(0.15, 0.85);
        }

        // Structured missingness: 14% in stress blocks (10% of timestamps), 4% otherwise -> 5.0% mean.
        let nan_prob = if block_idx.is_multiple_of(10) {
            0.14
        } else {
            0.04
        };
        let base = row * n_cols;
        let mut latent = [0.0f64; 5];

        for j in 0..n_cols {
            let val = if j < 5 {
                if rng.next_f64() < 0.15 {
                    0.0
                } else {
                    let z1 = norm.next(&mut rng);
                    let z2 = norm.next(&mut rng);
                    0.5 * (z1 / (z2.abs() + 0.25)) * (0.6 + sigma_t)
                }
            } else {
                match (j - 5) % 3 {
                    0 => {
                        // Exact 0.0 dead-zone indicator column.
                        let z = norm.next(&mut rng);
                        if z.abs() < 0.7 { 0.0 } else { z }
                    }
                    1 => {
                        // Low-cardinality regime flags (<= 12 distinct values for DenseU4).
                        if rng.next_f64() < 0.25 {
                            0.0
                        } else {
                            (1 + rng.next_usize_below(11)) as f64
                        }
                    }
                    _ => {
                        if rng.next_f64() < 0.15 {
                            0.0
                        } else {
                            let z1 = norm.next(&mut rng);
                            let z2 = norm.next(&mut rng);
                            0.5 * (z1 / (z2.abs() + 0.25))
                        }
                    }
                }
            };

            if j < 5 {
                latent[j] = val;
            }
            let is_missing = rng.next_f64() < nan_prob;
            features[base + j] = if is_missing { f32::NAN } else { clean_f32(val) };
        }

        let x0 = latent[0];
        let x1 = latent[1];
        let x2 = latent[2];
        let x3 = latent[3];
        let x4 = latent[4];

        let ind_x2 = if x2 > 0.0 { 1.0 } else { 0.0 };
        let sign_x3 = if x3 > 0.0 {
            1.0
        } else if x3 < 0.0 {
            -1.0
        } else {
            0.0
        };
        let eps = norm.next(&mut rng);
        let y = 0.15 * x0 - 0.12 * x1 * ind_x2 + 0.08 * sign_x3 * x4.abs().sqrt() + sigma_t * eps;
        *target_slot = clean_f32(y);
    }

    Ok(SyntheticDataset {
        name: spec.kind.slug(),
        kind: spec.kind,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    })
}

fn generate_wide_sparse_efb(spec: &SyntheticSpec) -> Result<SyntheticDataset> {
    const DENSE_COLS: usize = 16;
    const BUNDLE_ACTIVE_PROB: f64 = 0.25;
    const CONFLICT_NOISE_PROB: f64 = 0.00005;

    let n_rows = spec.n_rows;
    let n_cols = spec.n_cols;
    let mut rng = Xoshiro256PlusPlus::from_seed(spec.seed);
    let mut norm = NormalBuffer::new();

    // Partition sparse columns 16..n_cols evenly into mutually-exclusive bundles of ~24 cols.
    let sparse_cols = n_cols - DENSE_COLS;
    let n_bundles = (sparse_cols / 24).max(1);
    let base_width = sparse_cols / n_bundles;
    let remainder = sparse_cols % n_bundles;
    let mut bundles = Vec::with_capacity(n_bundles);
    let mut cursor = DENSE_COLS;
    for b in 0..n_bundles {
        let width = base_width + usize::from(b < remainder);
        bundles.push((cursor, width));
        cursor += width;
    }

    // Pre-fill with exact 0.0 so sparse bundle writes remain O(nnz).
    let mut features = vec![0.0f32; n_rows * n_cols];
    let mut targets = vec![0.0f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut dense_latent = [0.0f64; 4];

        for j in 0..DENSE_COLS {
            let val = norm.next(&mut rng);
            if j < 4 {
                dense_latent[j] = val;
            }
            let is_missing = rng.next_f64() < 0.01;
            features[base + j] = if is_missing { f32::NAN } else { clean_f32(val) };
        }

        let mut sparse_signal = 0.0f64;
        for (bundle_idx, &(start, width)) in bundles.iter().enumerate() {
            if rng.next_f64() < BUNDLE_ACTIVE_PROB {
                let slot = rng.next_usize_below(width);
                let sign = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                let val = sign * (0.5 + 1.5 * rng.next_f64());
                features[base + start + slot] = clean_f32(val);

                // Deterministic per-(bundle, slot) linear weight in [-0.75, +0.75].
                let h = SplitMix64::new(spec.seed ^ ((bundle_idx as u64) << 32) ^ (slot as u64))
                    .next_u64();
                let weight = ((h >> 11) as f64 / ((1u64 << 53) as f64) - 0.5) * 1.5;
                sparse_signal += weight * val;

                // Inject tiny conflict noise (0.005%) so EFB conflict tolerance is exercised.
                if width > 1 && rng.next_f64() < CONFLICT_NOISE_PROB {
                    let alt_offset = 1 + rng.next_usize_below(width - 1);
                    let conflict_slot = (slot + alt_offset) % width;
                    let c_val = 0.5 + rng.next_f64();
                    features[base + start + conflict_slot] = clean_f32(c_val);
                }
            }
        }

        let eps = norm.next(&mut rng);
        let y = 1.5 * dense_latent[0] * dense_latent[1] - 1.2 * dense_latent[2]
            + 0.8 * dense_latent[3].max(0.0)
            + sparse_signal
            + 0.3 * eps;
        *target_slot = clean_f32(y);
    }

    Ok(SyntheticDataset {
        name: spec.kind.slug(),
        kind: spec.kind,
        n_rows,
        n_cols,
        feature_kinds: vec![FeatureKind::Numerical; n_cols],
        features,
        targets,
        weights: None,
    })
}

fn build_zipf_cdf(cardinality: u32) -> Vec<f64> {
    let k = cardinality as usize;
    let mut cdf = Vec::with_capacity(k);
    let mut total = 0.0f64;
    for c in 0..k {
        let w = ((c + 1) as f64).powf(-1.1);
        total += w;
        cdf.push(total);
    }
    for p in &mut cdf {
        *p /= total;
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    cdf
}

fn generate_categorical_rich(spec: &SyntheticSpec) -> Result<SyntheticDataset> {
    const CAT_CARDINALITIES: [u32; 4] = [6, 16, 64, 256];

    let n_rows = spec.n_rows;
    let n_cols = spec.n_cols;
    let n_cat = (n_cols * 2) / 5;
    let mut rng = Xoshiro256PlusPlus::from_seed(spec.seed);
    let mut norm = NormalBuffer::new();

    let zipf_cdfs = [
        build_zipf_cdf(CAT_CARDINALITIES[0]),
        build_zipf_cdf(CAT_CARDINALITIES[1]),
        build_zipf_cdf(CAT_CARDINALITIES[2]),
        build_zipf_cdf(CAT_CARDINALITIES[3]),
    ];

    let mut feature_kinds = Vec::with_capacity(n_cols);
    let mut planted_partitions = Vec::with_capacity(n_cat);

    for j in 0..n_cat {
        let cardinality = CAT_CARDINALITIES[j % CAT_CARDINALITIES.len()];
        feature_kinds.push(FeatureKind::Categorical { cardinality });

        let mut subset = Vec::with_capacity(cardinality as usize);
        for c in 0..cardinality {
            if c == 0 {
                // Alternate the dominant Zipf mode across columns to keep class balance centered.
                subset.push(j % 2 == 0);
            } else {
                let h = SplitMix64::new(
                    spec.seed ^ ((j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ u64::from(c),
                )
                .next_u64();
                subset.push((h & 1) == 1);
            }
        }
        planted_partitions.push(subset);
    }
    feature_kinds.resize(n_cols, FeatureKind::Numerical);

    let mut features = vec![0.0f32; n_rows * n_cols];
    let mut targets = vec![0.0f32; n_rows];

    for (row, target_slot) in targets.iter_mut().enumerate() {
        let base = row * n_cols;
        let mut eta = 0.0f64;
        let mut cat0_sign = 1.0f64;

        for (j, subset) in planted_partitions.iter().enumerate() {
            let cdf = &zipf_cdfs[j % zipf_cdfs.len()];
            let u = rng.next_f64();
            let cat = cdf.partition_point(|&p| p <= u).min(cdf.len() - 1);
            let sign = if subset[cat] { 1.0 } else { -1.0 };
            if j == 0 {
                cat0_sign = sign;
            }
            let mag = if j < 4 { 0.9 } else { 0.35 };
            eta += mag * sign;

            let is_missing = rng.next_f64() < 0.025;
            features[base + j] = if is_missing { f32::NAN } else { cat as f32 };
        }

        let mut num_latent = [0.0f64; 4];
        for j in n_cat..n_cols {
            let num_idx = j - n_cat;
            let val = if num_idx.is_multiple_of(2) {
                norm.next(&mut rng)
            } else {
                4.0 * rng.next_f64() - 2.0
            };
            if num_idx < 4 {
                num_latent[num_idx] = val;
            }
            let is_missing = rng.next_f64() < 0.02;
            features[base + j] = if is_missing { f32::NAN } else { clean_f32(val) };
        }

        let ind_num3 = if num_latent[3] > 0.0 { 1.0 } else { -1.0 };
        eta +=
            0.8 * num_latent[0] * num_latent[1] - 0.6 * num_latent[2] + 0.5 * ind_num3 * cat0_sign;

        let p = sigmoid(eta);
        *target_slot = if rng.next_f64() < p { 1.0 } else { 0.0 };
    }

    Ok(SyntheticDataset {
        name: spec.kind.slug(),
        kind: spec.kind,
        n_rows,
        n_cols,
        feature_kinds,
        features,
        targets,
        weights: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn synthetic_spec_validation_rejects_invalid_dimensions() {
        let mut zero_rows =
            SyntheticSpec::for_workload(WorkloadKind::DenseRegression, WorkloadScale::Smoke, 42);
        zero_rows.n_rows = 0;
        assert!(matches!(
            zero_rows.validate(),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));

        let mut too_few_cols =
            SyntheticSpec::for_workload(WorkloadKind::WideSparseEfb, WorkloadScale::Smoke, 42);
        too_few_cols.n_cols = 20;
        assert!(matches!(
            too_few_cols.validate(),
            Err(ArborError::InvalidConfig {
                field: "n_cols",
                ..
            })
        ));

        let overflow = SyntheticSpec {
            kind: WorkloadKind::DenseRegression,
            scale: WorkloadScale::Full,
            n_rows: usize::MAX,
            n_cols: 16,
            seed: 42,
        };
        assert!(matches!(
            overflow.validate(),
            Err(ArborError::InvalidConfig {
                field: "n_rows",
                ..
            })
        ));
    }

    #[test]
    fn checksum_canonicalizes_nan_payloads_and_negative_zero() {
        let mut a = SyntheticDataset {
            name: "test",
            kind: WorkloadKind::DenseRegression,
            n_rows: 1,
            n_cols: 3,
            feature_kinds: vec![FeatureKind::Numerical; 3],
            features: vec![-0.0f32, f32::from_bits(0x7FC0_0001), 1.5f32],
            targets: vec![-0.0f32],
            weights: Some(vec![1.0f32]),
        };
        let b = SyntheticDataset {
            name: "test",
            kind: WorkloadKind::DenseRegression,
            n_rows: 1,
            n_cols: 3,
            feature_kinds: vec![FeatureKind::Numerical; 3],
            features: vec![0.0f32, f32::from_bits(0x7FFF_FFFF), 1.5f32],
            targets: vec![0.0f32],
            weights: Some(vec![1.0f32]),
        };
        assert_eq!(a.checksum_u64(), b.checksum_u64());

        a.features[2] = 1.500_001f32;
        assert_ne!(a.checksum_u64(), b.checksum_u64());
    }

    #[test]
    fn split_train_test_preserves_order_and_validates_bounds() {
        let spec = SyntheticSpec::for_workload(
            WorkloadKind::StreamingQuantPanel,
            WorkloadScale::Smoke,
            42,
        );
        let ds = spec.generate().expect("valid spec");
        assert!(ds.split_train_test(0).is_err());
        assert!(ds.split_train_test(ds.n_rows).is_err());

        let (train, test) = ds.split_train_test(3_000).expect("valid split");
        assert_eq!(train.n_rows, 3_000);
        assert_eq!(test.n_rows, 1_000);
        assert_eq!(train.n_cols, ds.n_cols);
        assert_eq!(test.n_cols, ds.n_cols);
        assert_eq!(train.targets.len(), 3_000);
        assert_eq!(test.targets.len(), 1_000);
        assert_eq!(train.targets[0].to_bits(), ds.targets[0].to_bits());
        assert_eq!(test.targets[0].to_bits(), ds.targets[3_000].to_bits());
    }

    #[test]
    fn dense_regression_smoke_determinism_and_statistics() {
        let spec42 =
            SyntheticSpec::for_workload(WorkloadKind::DenseRegression, WorkloadScale::Smoke, 42);
        let ds1 = spec42.generate().expect("generate run 1");
        let ds2 = spec42.generate().expect("generate run 2");
        assert_eq!(ds1.checksum_u64(), ds2.checksum_u64());

        let ds43 =
            SyntheticSpec::for_workload(WorkloadKind::DenseRegression, WorkloadScale::Smoke, 43)
                .generate()
                .expect("generate seed 43");
        assert_ne!(ds1.checksum_u64(), ds43.checksum_u64());

        assert_eq!(ds1.n_rows, 2_000);
        assert_eq!(ds1.n_cols, 24);
        assert!(ds1.targets.iter().all(|y| y.is_finite()));
        assert!(ds1.features.iter().all(|v| v.is_nan() || v.is_finite()));

        let nan_rate =
            ds1.features.iter().filter(|v| v.is_nan()).count() as f64 / ds1.features.len() as f64;
        assert!(
            (0.014..0.026).contains(&nan_rate),
            "expected ~2% NaN rate, got {nan_rate}"
        );
    }

    #[test]
    fn dense_binary_smoke_determinism_and_class_balance() {
        let spec = SyntheticSpec::for_workload(WorkloadKind::DenseBinary, WorkloadScale::Smoke, 42);
        let ds1 = spec.generate().expect("generate run 1");
        let ds2 = spec.generate().expect("generate run 2");
        assert_eq!(ds1.checksum_u64(), ds2.checksum_u64());

        let ds43 = SyntheticSpec::for_workload(WorkloadKind::DenseBinary, WorkloadScale::Smoke, 43)
            .generate()
            .expect("generate seed 43");
        assert_ne!(ds1.checksum_u64(), ds43.checksum_u64());

        assert!(ds1.targets.iter().all(|&y| y == 0.0 || y == 1.0));
        let pos_rate = ds1.targets.iter().filter(|&&y| y == 1.0).count() as f64 / ds1.n_rows as f64;
        assert!(
            (0.15..0.85).contains(&pos_rate),
            "expected balanced binary rate in (0.15, 0.85), got {pos_rate}"
        );

        let nan_rate =
            ds1.features.iter().filter(|v| v.is_nan()).count() as f64 / ds1.features.len() as f64;
        assert!(
            (0.022..0.038).contains(&nan_rate),
            "expected ~3% NaN rate, got {nan_rate}"
        );
    }

    #[test]
    fn streaming_quant_panel_smoke_zero_nan_separation_and_low_cardinality_flags() {
        let spec = SyntheticSpec::for_workload(
            WorkloadKind::StreamingQuantPanel,
            WorkloadScale::Smoke,
            42,
        );
        let ds = spec.generate().expect("generate panel");
        let ds_repeat = spec.generate().expect("repeat panel");
        assert_eq!(ds.checksum_u64(), ds_repeat.checksum_u64());
        assert_eq!(ds.n_rows, 4_000);
        assert_eq!(ds.n_cols, 24);
        assert!(ds.targets.iter().all(|y| y.is_finite()));

        let nan_rate =
            ds.features.iter().filter(|v| v.is_nan()).count() as f64 / ds.features.len() as f64;
        assert!(
            (0.04..0.06).contains(&nan_rate),
            "expected ~5% structured NaN rate, got {nan_rate}"
        );

        let zero_rate = ds
            .features
            .iter()
            .filter(|&&v| !v.is_nan() && v == 0.0)
            .count() as f64
            / ds.features.len() as f64;
        assert!(
            zero_rate >= 0.15,
            "expected >= 15% exact 0.0 values, got {zero_rate}"
        );

        // Verify low-cardinality regime flag columns (j >= 5 && (j - 5) % 3 == 1) have <= 12 finite values.
        let mut distinct = BTreeSet::new();
        for row in 0..ds.n_rows {
            let v = ds.features[row * ds.n_cols + 6];
            if !v.is_nan() {
                distinct.insert(v.to_bits());
            }
        }
        assert!(
            distinct.len() <= 12,
            "expected <= 12 distinct regime flag values, got {}",
            distinct.len()
        );
    }

    #[test]
    fn wide_sparse_efb_smoke_sparsity_mutual_exclusivity_and_csr() {
        let spec =
            SyntheticSpec::for_workload(WorkloadKind::WideSparseEfb, WorkloadScale::Smoke, 42);
        let ds = spec.generate().expect("generate wide sparse");
        let ds_repeat = spec.generate().expect("repeat wide sparse");
        assert_eq!(ds.checksum_u64(), ds_repeat.checksum_u64());
        assert_eq!(ds.n_rows, 2_000);
        assert_eq!(ds.n_cols, 120);
        assert!(ds.targets.iter().all(|y| y.is_finite()));

        let zero_count = ds
            .features
            .iter()
            .filter(|&&v| !v.is_nan() && v == 0.0)
            .count();
        let zero_rate = zero_count as f64 / ds.features.len() as f64;
        assert!(
            zero_rate > 0.85,
            "expected > 85% exact zeros overall, got {zero_rate}"
        );

        // Verify bundled columns 16..120 (4 bundles of 26) have ultra-low conflict rate.
        let mut conflict_rows = 0usize;
        for row in 0..ds.n_rows {
            let row_slice = &ds.features[row * ds.n_cols..(row + 1) * ds.n_cols];
            for bundle_start in (16..120).step_by(26) {
                let active_in_bundle = row_slice[bundle_start..bundle_start + 26]
                    .iter()
                    .filter(|&&v| v.is_nan() || v != 0.0)
                    .count();
                if active_in_bundle > 1 {
                    conflict_rows += 1;
                }
            }
        }
        let conflict_rate = conflict_rows as f64 / (ds.n_rows * 4) as f64;
        assert!(
            conflict_rate < 1e-3,
            "expected low EFB bundle conflict rate, got {conflict_rate}"
        );

        // Verify to_csr() omits exact 0.0 while preserving both NaNs and non-zero finite values.
        let csr = ds.to_csr().expect("to_csr");
        assert_eq!(csr.n_rows, ds.n_rows);
        assert_eq!(csr.n_cols, ds.n_cols);
        assert_eq!(csr.indptr.len(), ds.n_rows + 1);
        assert_eq!(csr.indices.len(), csr.values.len());
        assert_eq!(*csr.indptr.last().expect("indptr non-empty"), csr.nnz());
        assert_eq!(csr.nnz(), ds.features.len() - zero_count);
        assert!(csr.values.iter().all(|&v| v.is_nan() || v != 0.0));
        assert!(
            csr.values.iter().any(|v| v.is_nan()),
            "CSR view must preserve NaN entries from dense columns"
        );
        assert!(csr.density() < 0.15);
    }

    #[test]
    fn categorical_rich_smoke_category_domains_and_class_balance() {
        let spec =
            SyntheticSpec::for_workload(WorkloadKind::CategoricalRich, WorkloadScale::Smoke, 42);
        let ds = spec.generate().expect("generate cat rich");
        let ds_repeat = spec.generate().expect("repeat cat rich");
        assert_eq!(ds.checksum_u64(), ds_repeat.checksum_u64());
        assert_eq!(ds.n_rows, 2_000);
        assert_eq!(ds.n_cols, 20);
        assert!(ds.targets.iter().all(|&y| y == 0.0 || y == 1.0));

        let pos_rate = ds.targets.iter().filter(|&&y| y == 1.0).count() as f64 / ds.n_rows as f64;
        assert!(
            (0.15..0.85).contains(&pos_rate),
            "expected balanced binary rate in (0.15, 0.85), got {pos_rate}"
        );

        // First 40% (8 columns) must be Categorical with valid integer codes in 0..cardinality or NaN.
        for (col, kind) in ds.feature_kinds.iter().enumerate() {
            if col < 8 {
                let FeatureKind::Categorical { cardinality } = *kind else {
                    panic!("expected categorical kind at column {col}");
                };
                for row in 0..ds.n_rows {
                    let v = ds.features[row * ds.n_cols + col];
                    if !v.is_nan() {
                        assert!(v.is_finite());
                        assert_eq!(v.fract(), 0.0, "category code must be integral");
                        assert!(
                            v >= 0.0 && (v as u32) < cardinality,
                            "category {v} out of range 0..{cardinality}"
                        );
                    }
                }
            } else {
                assert_eq!(*kind, FeatureKind::Numerical);
            }
        }
    }

    #[test]
    fn to_csr_preserves_nan_and_subnormals_while_excluding_signed_zeros() {
        let ds = SyntheticDataset {
            name: "csr-edge",
            kind: WorkloadKind::WideSparseEfb,
            n_rows: 2,
            n_cols: 4,
            feature_kinds: vec![FeatureKind::Numerical; 4],
            features: vec![0.0, -0.0, f32::NAN, 1e-40_f32, -2.5, 0.0, 0.0, 3.0],
            targets: vec![1.0, 2.0],
            weights: None,
        };
        let csr = ds.to_csr().expect("to_csr");
        assert_eq!(csr.indptr, vec![0, 2, 4]);
        assert_eq!(csr.indices, vec![2, 3, 0, 3]);
        assert!(csr.values[0].is_nan());
        assert_eq!(csr.values[1], 1e-40_f32);
        assert_eq!(csr.values[2], -2.5);
        assert_eq!(csr.values[3], 3.0);
    }

    #[test]
    fn workload_kind_default_dims_and_metadata_match_spec() {
        assert_eq!(
            WorkloadKind::DenseRegression.default_dims(WorkloadScale::Smoke),
            (2_000, 24)
        );
        assert_eq!(
            WorkloadKind::DenseRegression.default_dims(WorkloadScale::Standard),
            (50_000, 64)
        );
        assert_eq!(
            WorkloadKind::DenseRegression.default_dims(WorkloadScale::Full),
            (1_000_000, 100)
        );

        assert_eq!(
            WorkloadKind::DenseBinary.default_dims(WorkloadScale::Smoke),
            (2_000, 24)
        );
        assert_eq!(
            WorkloadKind::DenseBinary.default_dims(WorkloadScale::Standard),
            (50_000, 64)
        );
        assert_eq!(
            WorkloadKind::DenseBinary.default_dims(WorkloadScale::Full),
            (1_000_000, 100)
        );

        assert_eq!(
            WorkloadKind::StreamingQuantPanel.default_dims(WorkloadScale::Smoke),
            (4_000, 24)
        );
        assert_eq!(
            WorkloadKind::StreamingQuantPanel.default_dims(WorkloadScale::Standard),
            (100_000, 48)
        );
        assert_eq!(
            WorkloadKind::StreamingQuantPanel.default_dims(WorkloadScale::Full),
            (2_000_000, 48)
        );

        assert_eq!(
            WorkloadKind::WideSparseEfb.default_dims(WorkloadScale::Smoke),
            (2_000, 120)
        );
        assert_eq!(
            WorkloadKind::WideSparseEfb.default_dims(WorkloadScale::Standard),
            (40_000, 400)
        );
        assert_eq!(
            WorkloadKind::WideSparseEfb.default_dims(WorkloadScale::Full),
            (250_000, 1_000)
        );

        assert_eq!(
            WorkloadKind::CategoricalRich.default_dims(WorkloadScale::Smoke),
            (2_000, 20)
        );
        assert_eq!(
            WorkloadKind::CategoricalRich.default_dims(WorkloadScale::Standard),
            (50_000, 48)
        );
        assert_eq!(
            WorkloadKind::CategoricalRich.default_dims(WorkloadScale::Full),
            (500_000, 64)
        );

        assert!(!WorkloadKind::DenseRegression.is_binary());
        assert!(WorkloadKind::DenseBinary.is_binary());
        assert!(!WorkloadKind::StreamingQuantPanel.is_binary());
        assert!(!WorkloadKind::WideSparseEfb.is_binary());
        assert!(WorkloadKind::CategoricalRich.is_binary());
    }

    #[test]
    fn split_train_test_slices_optional_weights() {
        let mut ds = SyntheticDataset {
            name: "weighted",
            kind: WorkloadKind::DenseRegression,
            n_rows: 4,
            n_cols: 2,
            feature_kinds: vec![FeatureKind::Numerical; 2],
            features: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            targets: vec![10.0, 20.0, 30.0, 40.0],
            weights: Some(vec![0.5, 1.5, 2.5, 3.5]),
        };

        let (train, test) = ds.split_train_test(3).expect("valid weighted split");
        assert_eq!(train.weights.as_deref(), Some(&[0.5, 1.5, 2.5][..]));
        assert_eq!(test.weights.as_deref(), Some(&[3.5][..]));

        ds.weights = Some(vec![1.0, 2.0]);
        assert!(matches!(
            ds.split_train_test(2),
            Err(ArborError::ShapeMismatch {
                context: "SyntheticDataset::weights",
                expected: 4,
                actual: 2,
            })
        ));
    }

    #[test]
    fn all_five_smoke_workloads_match_pinned_canonical_checksums() {
        let expected: [(WorkloadKind, u64); 5] = [
            (WorkloadKind::DenseRegression, 0xBA53_3E11_05AC_ABBC),
            (WorkloadKind::DenseBinary, 0x3C82_55B3_E4CF_79F6),
            (WorkloadKind::StreamingQuantPanel, 0x8A75_5EBF_8C56_3D3F),
            (WorkloadKind::WideSparseEfb, 0xB500_1AC4_997F_101F),
            (WorkloadKind::CategoricalRich, 0x7A67_6692_F490_C3F2),
        ];

        let mut seen = BTreeSet::new();
        for (kind, pinned_checksum) in expected {
            let ds = SyntheticSpec::for_workload(kind, WorkloadScale::Smoke, 42)
                .generate()
                .expect("smoke workload");
            let actual = ds.checksum_u64();
            assert_eq!(
                actual,
                pinned_checksum,
                "checksum drift on {} (seed=42): expected 0x{pinned_checksum:016X}, got 0x{actual:016X}",
                kind.slug()
            );
            assert!(seen.insert(actual), "duplicate checksum across workloads");
        }
    }
}
