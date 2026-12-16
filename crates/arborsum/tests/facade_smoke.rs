use arborsum::VERSION;
use arborsum::core::{
    BoostingConfig, GradHess, HistBin, SyntheticSpec, WorkloadKind, WorkloadScale,
    Xoshiro256PlusPlus,
};
use arborsum::forest::ForestConfig;
use arborsum::gbdt::validate_gbdt_config;
use arborsum::shap::ShapOutputLayout;

#[test]
fn facade_reexports_all_layers_cleanly() {
    assert_eq!(VERSION, "0.1.0");

    let cfg = BoostingConfig::default();
    assert!(validate_gbdt_config(&cfg).is_ok());

    let forest_cfg = ForestConfig::default();
    assert!(forest_cfg.validate().is_ok());

    let shap_layout = ShapOutputLayout {
        n_rows: 16,
        n_features: 8,
    };
    assert_eq!(shap_layout.checked_buffer_len().expect("valid layout"), 144);

    let mut bin = HistBin::zero();
    bin.accumulate(GradHess::new(1.5, 0.5));
    assert_eq!(bin.sum_grad, 1.5);
    assert_eq!(bin.sum_hess, 0.5);

    let mut rng = Xoshiro256PlusPlus::from_seed(42);
    assert_eq!(rng.next_u64(), 0xD076_4D4F_4476_689F);

    let ds = SyntheticSpec::for_workload(WorkloadKind::DenseRegression, WorkloadScale::Smoke, 42)
        .generate()
        .expect("smoke dataset");
    assert_eq!(ds.n_rows, 2_000);
    assert_eq!(ds.n_cols, 24);
}
