//! L2 facade re-export and multi-output `TreeSHAP` interoperability tests for Phase 3B
//! (`arborsum` top-level + `arborsum::prelude` + `arborsum-shap` over vector-leaf
//! `FittedMultiChannelCustomForest` ensembles).

#![forbid(unsafe_code)]

use core::convert::Infallible;

use arborsum::prelude::*;

struct FacadeMultiDimRule {
    dim: usize,
}

impl MultiChannelHistogramSplitRule<()> for FacadeMultiDimRule {
    type Scratch = Vec<f64>;
    type Error = Infallible;

    fn make_scratch(
        &self,
        _max_bins: usize,
        num_channels: usize,
    ) -> std::result::Result<Self::Scratch, Self::Error> {
        Ok(vec![0.0_f64; num_channels])
    }

    fn score_histogram(
        &self,
        node: &MultiChannelHistogramNodeContext<'_>,
        feature: &MultiChannelFeatureHistogramView<'_>,
        _ctx: &(),
        _cat_bitset_out: &mut [u64],
        scratch: &mut Self::Scratch,
    ) -> std::result::Result<Option<HistogramSplitChoice>, Self::Error> {
        let c = self.dim + 1;
        let k_fin = usize::from(feature.meta.num_non_missing_bins());
        scratch[..c].fill(0.0);
        let mut lc = 0u32;
        let mut best: Option<HistogramSplitChoice> = None;
        let wp = node.node_sums[self.dim];
        for b in 0..k_fin.saturating_sub(1) {
            let cb = feature.counts[b];
            if cb > 0 {
                lc += cb;
                let bs = feature.bin_sums(b);
                for ch in 0..c {
                    scratch[ch] += bs[ch];
                }
            }
            let rc = node.sample_count.saturating_sub(lc);
            let wl = scratch[self.dim];
            let wr = wp - wl;
            if lc < node.min_samples_leaf || rc < node.min_samples_leaf || wl <= 0.0 || wr <= 0.0 {
                continue;
            }
            let mut sum_sq = 0.0_f64;
            for d in 0..self.dim {
                let sl = scratch[d];
                let sr = node.node_sums[d] - sl;
                let delta = sl / wl - sr / wr;
                sum_sq += delta * delta;
            }
            let score = ((wl * wr) / wp) * sum_sq;
            if score.is_finite() && score > 1e-12 && best.is_none_or(|p| score > p.score) {
                best = Some(HistogramSplitChoice {
                    kind: HistogramSplitKind::Numerical {
                        threshold_bin: b as u16,
                    },
                    default_left: None,
                    score,
                });
            }
        }
        Ok(best)
    }
}

#[test]
fn l2_facade_exports_multichannel_and_27b_primitives() {
    // Exercise L0 27B re-exports directly through `arborsum::prelude::*`.
    let values = [1.0_f64, 2.0, 3.0, 4.0];
    let weights = [1.0_f64, 2.0, 1.0, 2.0];
    let rows = [0u32, 1, 2, 3];
    let stats: SufficientStatsF64 =
        accumulate_indexed_sums_f64(&rows, &values, Some(&weights), KernelBackend::Auto).unwrap();
    assert_eq!(stats.count, 4);
    assert!((stats.sum_w - 6.0).abs() < 1e-15);
    assert!((stats.sum_wy - 16.0).abs() < 1e-15);

    let topo = CpuTopology::get();
    assert!(topo.physical_cores() >= 1);
}

#[test]
fn vector_leaf_multichannel_forest_treeshap_efficiency_all_modes() {
    let n_rows = 128usize;
    let n_cols = 4usize;
    let mut x = vec![0.0_f32; n_rows * n_cols];
    for r in 0..n_rows {
        let f0 = ((r % 16) as f32 - 7.5) * 0.25;
        let f1 = (((r * 7) % 13) as f32 - 6.0) * 0.3;
        let f2 = (((r * 5) % 11) as f32 - 5.0) * 0.2;
        x[r * n_cols] = f0;
        x[r * n_cols + 1] = f1;
        x[r * n_cols + 2] = f2;
        x[r * n_cols + 3] = 0.0; // constant dummy feature
    }
    let view = RowMajorView::try_new(&x, n_rows, n_cols).unwrap();
    let q_rows = 16usize;
    let q_view = RowMajorView::try_new(&x[..q_rows * n_cols], q_rows, n_cols).unwrap();
    let bg_view = RowMajorView::try_new(&x[..32 * n_cols], 32, n_cols).unwrap();

    for &dim in &[1usize, 2, 5] {
        let mut y = vec![0.0_f64; n_rows * dim];
        for r in 0..n_rows {
            let f0 = f64::from(x[r * n_cols]);
            let f1 = f64::from(x[r * n_cols + 1]);
            let f2 = f64::from(x[r * n_cols + 2]);
            for d in 0..dim {
                let k = (d + 1) as f64;
                y[r * dim + d] = k * f0 - 0.8 * (d as f64 + 0.5) * f1 + 0.4 * f0 * f2;
            }
        }

        let relabeler = WeightedTargetsRelabeler::try_new(&y, n_rows, dim, None).unwrap();
        let estimator = IdentityLeafMeanEstimator::with_dim(&y, dim).unwrap();
        let rule = FacadeMultiDimRule { dim };

        let model = MultiChannelCustomForestBuilder::new(8)
            .with_max_depth(4)
            .with_min_samples_leaf(3)
            .with_max_features(MaxFeatures::All)
            .with_seed(4242)
            .with_threads(2)
            .fit_block(
                RowBlockView::from(view),
                &rule,
                &relabeler,
                &estimator,
                &(),
                ForestFitOptions::default(),
            )
            .unwrap();

        let preds = model.predict_row_major_f32(q_view).unwrap();
        assert_eq!(preds.len(), q_rows * dim);

        // 1. PathDependent & Linear TreeSHAP efficiency axiom + dummy feature == 0.0.
        for alg in [TreeShapAlgorithm::PathDependent, TreeShapAlgorithm::Linear] {
            let cfg = TreeShapConfig::default().with_algorithm(alg);
            let explainer = TreeShapExplainer::new(model.ensemble(), cfg).unwrap();
            let shap = explainer.explain_block(RowBlockView::from(q_view)).unwrap();
            let stride = n_cols + 1;
            assert_eq!(shap.len(), q_rows * dim * stride);
            for r in 0..q_rows {
                for d in 0..dim {
                    let row_slice = &shap[(r * dim + d) * stride..(r * dim + d + 1) * stride];
                    let sum: f64 = row_slice.iter().sum();
                    let pred = preds[r * dim + d];
                    assert!(
                        (sum - pred).abs() < 1e-10 * pred.abs().max(1.0),
                        "dim={dim} alg={alg:?} r={r} d={d}: shap_sum={sum} vs pred={pred}"
                    );
                    assert_eq!(
                        row_slice[3], 0.0,
                        "constant dummy feature must have 0.0 SHAP"
                    );
                    assert!((row_slice[n_cols] - explainer.expected_values()[d]).abs() < 1e-12);
                }
            }
        }

        // 2. Pairwise TreeSHAP Interactions efficiency axiom:
        //    sum_{i, j} phi_{i, j, d} + bias_d == pred_d.
        let inter_explainer = TreeShapExplainer::new(
            model.ensemble(),
            TreeShapConfig::default().with_algorithm(TreeShapAlgorithm::PathDependent),
        )
        .unwrap();
        let inter = inter_explainer
            .explain_interactions_block(RowBlockView::from(q_view))
            .unwrap();
        let inter_stride = n_cols * n_cols + 1;
        assert_eq!(inter.len(), q_rows * dim * inter_stride);
        for r in 0..q_rows {
            for d in 0..dim {
                let mat = &inter[(r * dim + d) * inter_stride..(r * dim + d + 1) * inter_stride];
                let sum: f64 = mat.iter().sum();
                let pred = preds[r * dim + d];
                assert!(
                    (sum - pred).abs() < 1e-10 * pred.abs().max(1.0),
                    "dim={dim} interactions r={r} d={d}: sum={sum} vs pred={pred}"
                );
            }
        }

        // 3. Interventional TreeSHAP efficiency axiom.
        let iv_explainer = InterventionalTreeShapExplainer::new(
            model.ensemble(),
            RowBlockView::from(bg_view),
            ParallelismConfig::default().with_threads(2),
        )
        .unwrap();
        let iv_shap = iv_explainer
            .explain_block(RowBlockView::from(q_view))
            .unwrap();
        let stride = n_cols + 1;
        assert_eq!(iv_shap.len(), q_rows * dim * stride);
        for r in 0..q_rows {
            for d in 0..dim {
                let row_slice = &iv_shap[(r * dim + d) * stride..(r * dim + d + 1) * stride];
                let sum: f64 = row_slice.iter().sum();
                let pred = preds[r * dim + d];
                assert!(
                    (sum - pred).abs() < 1e-10 * pred.abs().max(1.0),
                    "dim={dim} interventional r={r} d={d}: sum={sum} vs pred={pred}"
                );
            }
        }
    }

    // 4. Degenerate zero-weight honest I_2 root stump with TreeSHAP `CoverSource::Auto`!
    let dim = 3usize;
    let y3: Vec<f64> = (0..n_rows * dim).map(|i| (i % 7) as f64).collect();
    let mut zero_i2_w = vec![1.0_f64; n_rows];
    for w in &mut zero_i2_w[96..128] {
        *w = 0.0;
    }
    let pool = ThreadPool::new(1).unwrap();
    let (ds, mappers) = arborsum::QuantizedDataset::from_block(
        RowBlockView::from(view),
        &[FeatureKind::Numerical; 4],
        &BinningConfig::default(),
        &DeterminismConfig::default(),
        &pool,
    )
    .unwrap();
    let i1: Vec<u32> = (0..96).collect();
    let i2: Vec<u32> = (96..128).collect();
    let splits = [TreeSampleSplit::Honest {
        structure_rows: &i1,
        estimation_rows: &i2,
    }];
    let rel = WeightedTargetsRelabeler::try_new(&y3, n_rows, dim, None).unwrap();
    let est = IdentityLeafMeanEstimator::with_dim(&y3, dim).unwrap();
    let rule = FacadeMultiDimRule { dim };
    let stump_model = MultiChannelCustomForestBuilder::new(1)
        .with_max_depth(4)
        .fit_quantized_splits_with_pool(
            &ds,
            &mappers,
            &splits,
            &rule,
            &rel,
            &est,
            &(),
            Some(WeightSlice::from_f64(&zero_i2_w)),
            &pool,
        )
        .unwrap();
    let stump_shap = TreeShapExplainer::new(
        stump_model.ensemble(),
        TreeShapConfig::default().with_cover_source(CoverSource::Auto),
    )
    .unwrap();
    let out = stump_shap
        .explain_block(RowBlockView::from(q_view))
        .unwrap();
    let stump_preds = stump_model.predict_row_major_f32(q_view).unwrap();
    let stride = n_cols + 1;
    for r in 0..q_rows {
        for d in 0..dim {
            let row_slice = &out[(r * dim + d) * stride..(r * dim + d + 1) * stride];
            let sum: f64 = row_slice.iter().sum();
            assert!((sum - stump_preds[r * dim + d]).abs() < 1e-12);
        }
    }
}
