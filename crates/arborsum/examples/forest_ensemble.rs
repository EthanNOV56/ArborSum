//! End-to-end showcase of all four `arborsum-forest` model families through `arborsum::prelude`:
//! CART, Random Forest (with OOB & MDI), ExtraTrees (multiclass), and Isolation Forest.
//!
//! Run with: `cargo run --example forest_ensemble`

#![forbid(unsafe_code)]

use arborsum::core::Xoshiro256PlusPlus;
use arborsum::gbdt::metrics;
use arborsum::prelude::*;

fn make_friedman1(n_rows: usize, n_cols: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        for c in 0..n_cols {
            x[r * n_cols + c] = rng.next_f64() as f32;
        }
        let x0 = f64::from(x[r * n_cols]);
        let x1 = f64::from(x[r * n_cols + 1]);
        let x2 = f64::from(x[r * n_cols + 2]);
        let x3 = f64::from(x[r * n_cols + 3]);
        let x4 = f64::from(x[r * n_cols + 4]);
        let (eps, _) = rng.next_normal_pair();
        y[r] = (10.0 * (core::f64::consts::PI * x0 * x1).sin()
            + 20.0 * (x2 - 0.5) * (x2 - 0.5)
            + 10.0 * x3
            + 5.0 * x4
            + 0.5 * eps) as f32;
    }
    (x, y)
}

fn make_multiclass_blobs(
    n_rows: usize,
    n_cols: usize,
    n_classes: usize,
    seed: u64,
) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Xoshiro256PlusPlus::from_seed(seed);
    let mut x = vec![0.0_f32; n_rows * n_cols];
    let mut y = vec![0.0_f32; n_rows];
    for r in 0..n_rows {
        let cls = r % n_classes;
        let angle = (cls as f64) * (2.0 * core::f64::consts::PI / (n_classes as f64));
        let (z0, z1) = rng.next_normal_pair();
        x[r * n_cols] = (2.4 * angle.cos() + 0.6 * z0) as f32;
        x[r * n_cols + 1] = (2.4 * angle.sin() + 0.6 * z1) as f32;
        for c in 2..n_cols {
            let (zn, _) = rng.next_normal_pair();
            x[r * n_cols + c] = zn as f32;
        }
        y[r] = cls as f32;
    }
    (x, y)
}

fn main() -> arborsum::Result<()> {
    // 1. Standalone CART vs Bagged Random Forest on Friedman #1 regression.
    let (fx, fy) = make_friedman1(800, 8, 101);
    let split = 640usize;
    let tr = RowMajorView::try_new(&fx[..split * 8], split, 8)?;
    let te = RowMajorView::try_new(&fx[split * 8..], 800 - split, 8)?;

    let cart = CartRegressor::new(
        CartConfig::default()
            .with_max_depth(8)
            .with_threads(2)
            .with_seed(101),
    )?
    .fit_row_major_f32(tr, &fy[..split])?;
    let cart_r2 = metrics::r2_score(&cart.predict_row_major_f32(te)?, &fy[split..], None)?;

    let rf = RandomForestRegressor::new(
        RandomForestConfig::default()
            .with_n_trees(32)
            .with_max_depth(10)
            .with_oob_score(true)
            .with_threads(2)
            .with_seed(101),
    )?
    .fit_row_major_f32(tr, &fy[..split])?;
    let rf_r2 = metrics::r2_score(&rf.predict_row_major_f32(te)?, &fy[split..], None)?;
    let rf_oob = rf.oob_score().unwrap_or(f64::NAN);

    println!("=== Forest 1: CART vs Random Forest Regression ===");
    println!("CART held-out R^2={cart_r2:.4}");
    println!(
        "RandomForest (T={}): held-out R^2={rf_r2:.4}, OOB R^2={rf_oob:.4}",
        rf.num_trees()
    );
    println!(
        "Top-5 signal MDI sum={:.4} vs 3 noise features={:.4}",
        rf.feature_importances()[..5].iter().sum::<f64>(),
        rf.feature_importances()[5..].iter().sum::<f64>()
    );

    // 2. Multiclass ExtraTrees Classifier (K = 3) with 0-ULP TreeEnsemble probability parity.
    let (mx, my) = make_multiclass_blobs(600, 6, 3, 202);
    let m_split = 480usize;
    let m_tr = RowMajorView::try_new(&mx[..m_split * 6], m_split, 6)?;
    let m_te = RowMajorView::try_new(&mx[m_split * 6..], 600 - m_split, 6)?;

    let et = ExtraTreesClassifier::new(
        ExtraTreesConfig::default()
            .with_n_trees(32)
            .with_max_depth(8)
            .with_n_random_splits(2)
            .with_threads(2)
            .with_seed(202),
        ClassificationCriterion::Gini,
    )?
    .fit_row_major_f32(m_tr, &my[..m_split])?;
    let preds_cls = et.predict_class_row_major_f32(m_te)?;
    let correct = preds_cls
        .iter()
        .zip(&my[m_split..])
        .filter(|&(&p, &y)| p == (y as u32))
        .count();
    let acc = (correct as f64) / ((600 - m_split) as f64);

    let pool = ThreadPool::new(2)?;
    let mut proba_fast = vec![0.0_f64; (600 - m_split) * 3];
    let mut proba_ens = vec![0.0_f64; (600 - m_split) * 3];
    et.predict_proba_block_into(m_te.into(), &mut proba_fast, &pool)?;
    et.ensemble()
        .predict_block_into(m_te.into(), false, &mut proba_ens, &pool)?;
    let proba_zero_ulp = proba_fast
        .iter()
        .zip(&proba_ens)
        .all(|(a, b)| a.to_bits() == b.to_bits());

    println!("\n=== Forest 2: Multiclass ExtraTrees Classifier (K=3) ===");
    println!(
        "trees={}, held-out accuracy={acc:.4}, predict_proba == ensemble() 0-ULP={proba_zero_ulp}",
        et.num_trees()
    );

    // 3. Continuous Isolation Forest anomaly detection.
    let mut rng = Xoshiro256PlusPlus::from_seed(303);
    let n_inliers = 380usize;
    let n_outliers = 20usize;
    let n_iso_cols = 4usize;
    let mut iso_x = vec![0.0_f32; (n_inliers + n_outliers) * n_iso_cols];
    for r in 0..n_inliers {
        for c in 0..n_iso_cols {
            let (z, _) = rng.next_normal_pair();
            iso_x[r * n_iso_cols + c] = z as f32;
        }
    }
    for r in n_inliers..(n_inliers + n_outliers) {
        for c in 0..n_iso_cols {
            let sign = if (r + c).is_multiple_of(2) { 1.0 } else { -1.0 };
            iso_x[r * n_iso_cols + c] = (sign * 6.5) as f32;
        }
    }
    let iso_view = RowMajorView::try_new(&iso_x, n_inliers + n_outliers, n_iso_cols)?;
    let iso = IsolationForest::new(
        IsolationForestConfig::default()
            .with_n_trees(64)
            .with_max_samples(SubsampleSpec::Count(128))
            .with_contamination(0.05)
            .with_threads(2)
            .with_seed(303),
    )?
    .fit_row_major_f32(iso_view)?;

    let scores = iso.anomaly_score_row_major_f32(iso_view)?;
    let mean_inlier: f64 = scores[..n_inliers].iter().sum::<f64>() / (n_inliers as f64);
    let mean_outlier: f64 = scores[n_inliers..].iter().sum::<f64>() / (n_outliers as f64);
    let flagged_outliers = iso.predict_is_anomaly_block(iso_view.into())?[n_inliers..]
        .iter()
        .filter(|&&flag| flag)
        .count();

    println!("\n=== Forest 3: Continuous Isolation Forest ===");
    println!(
        "trees={}, psi={}, threshold={:.4}, mean_inlier_score={mean_inlier:.4}, mean_outlier_score={mean_outlier:.4}, outliers_flagged={flagged_outliers}/{n_outliers}",
        iso.num_trees(),
        iso.subsample_size(),
        iso.threshold()
    );

    Ok(())
}
