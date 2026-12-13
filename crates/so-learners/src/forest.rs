//! Deterministic Rayon-parallel Random Forests supporting both classic Breiman
//! bootstrap bagging and Athey–Imbens (2016) Honest Subsampling, with exact
//! out-of-bag (OOB) predictions, feature importances, and sparse forest weights $\alpha_i(x)$.

use std::collections::BTreeMap;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use so_core::{SoError, SoResult, SoRng};
use so_linalg::{Mat, MatRef};

use crate::traits::{ClassifierFactory, Predictor, ProbPredictor, RegressorFactory};
use crate::tree::{
    TreeConfig, TreeCriterion, TreeLeafTable, TreeNode, fit_cart_tree_core, traverse_col_row,
    traverse_mat_row,
};
use crate::utils::{
    ColumnMajorFeatures, clip_prob, normalize_importances, validate_binary_targets,
    validate_predict_x, validate_xyw,
};

/// Sparse normalized forest observation weights $\alpha_i(x) \ge 0$, $\sum_i \alpha_i(x) = 1$,
/// returned by [`RandomForestRegressor::forest_weights`], [`RandomForestClassifier::forest_weights`],
/// and Generalized Random Forests.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SparseForestWeights {
    /// Number of query rows.
    pub n_queries: usize,
    /// Number of training observations.
    pub n_train: usize,
    /// For each query row, sorted `(train_idx, alpha_i)` pairs with strictly positive weights.
    pub rows: Vec<Vec<(usize, f64)>>,
}

impl SparseForestWeights {
    /// Retrieve sparse `(train_idx, weight)` entries for query `query_idx`.
    #[must_use]
    pub fn row(&self, query_idx: usize) -> &[(usize, f64)] {
        &self.rows[query_idx]
    }

    /// Materialize sparse forest weights into a dense `n_queries x n_train` matrix.
    #[must_use]
    pub fn to_dense(&self) -> Mat<f64> {
        let mut mat = Mat::<f64>::zeros(self.n_queries, self.n_train);
        for (q, entries) in self.rows.iter().enumerate() {
            for &(train_idx, w) in entries {
                mat[(q, train_idx)] = w;
            }
        }
        mat
    }
}

/// Compute exact sparse normalized forest weights $\alpha_i(x) = \frac{1}{B}\sum_b \alpha_{b,i}(x)$
/// across an ensemble of flat trees and their [`TreeLeafTable`]s.
pub(crate) fn compute_sparse_forest_weights(
    trees: &[Vec<TreeNode>],
    leaf_tables: &[TreeLeafTable],
    n_train: usize,
    x_query: MatRef<'_, f64>,
) -> SparseForestWeights {
    let n_queries = x_query.nrows();
    let inv_b = 1.0 / (trees.len() as f64);

    let rows: Vec<Vec<(usize, f64)>> = (0..n_queries)
        .into_par_iter()
        .map(|q| {
            let mut acc: BTreeMap<usize, f64> = BTreeMap::new();
            for (nodes, table) in trees.iter().zip(leaf_tables.iter()) {
                let leaf = traverse_mat_row(nodes, x_query, q);
                for &(obs_idx, w_leaf) in table.leaf_entries(leaf) {
                    *acc.entry(obs_idx).or_insert(0.0) += w_leaf * inv_b;
                }
            }
            acc.into_iter().collect()
        })
        .collect();

    SparseForestWeights {
        n_queries,
        n_train,
        rows,
    }
}

/// Hyperparameter configuration for [`RandomForestRegressor`] and [`RandomForestClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ForestConfig {
    /// Number of trees in the ensemble (default `200`).
    pub n_trees: usize,
    /// Maximum tree depth (default `16`).
    pub max_depth: usize,
    /// Minimum samples required to attempt splitting an internal node (default `2`).
    pub min_samples_split: usize,
    /// Minimum samples required per leaf (default `1` for Breiman RF, `5` for honest forests).
    pub min_samples_leaf: usize,
    /// Number of candidate features per split (`None` uses Breiman default: `max(1, p/3)` for
    /// regression and `max(1, floor(sqrt(p)))` for classification).
    pub max_features: Option<usize>,
    /// Subsample fraction in `(0, 1]` (default `1.0`: bootstrap with replacement when `honesty == false`;
    /// without-replacement subsampling when `< 1.0` or `honesty == true`).
    pub sample_fraction: f64,
    /// Enable Athey–Imbens (2016) honest subsampling: disjoint $I_1$ (structure) and $I_2$
    /// (leaf estimation) halves sampled without replacement (default `false`).
    pub honesty: bool,
    /// Fraction of each tree's subsample assigned to tree structure $I_1$ when `honesty == true`
    /// (default `0.5`).
    pub honesty_fraction: f64,
    /// Splitting impurity criterion (`Mse` for regression; `Gini` or `Entropy` for classification).
    pub criterion: TreeCriterion,
    /// Deterministic master RNG seed (default `42`).
    pub seed: u64,
}

impl Default for ForestConfig {
    fn default() -> Self {
        Self {
            n_trees: 200,
            max_depth: 16,
            min_samples_split: 2,
            min_samples_leaf: 1,
            max_features: None,
            sample_fraction: 1.0,
            honesty: false,
            honesty_fraction: 0.5,
            criterion: TreeCriterion::Mse,
            seed: 42,
        }
    }
}

impl ForestConfig {
    /// Construct an Athey–Imbens (2016) Honest Subsampled Forest configuration with `n_trees` trees.
    #[must_use]
    pub fn honest(n_trees: usize) -> Self {
        Self {
            n_trees,
            max_depth: 12,
            min_samples_split: 10,
            min_samples_leaf: 5,
            max_features: None,
            sample_fraction: 0.5,
            honesty: true,
            honesty_fraction: 0.5,
            criterion: TreeCriterion::Mse,
            seed: 42,
        }
    }

    fn validate(&self, n_obs: usize, n_features: usize, for_classification: bool) -> SoResult<()> {
        if self.n_trees == 0 {
            return Err(SoError::InvalidInput(
                "ForestConfig::n_trees must be at least 1".to_owned(),
            ));
        }
        if !self.sample_fraction.is_finite()
            || self.sample_fraction <= 0.0
            || self.sample_fraction > 1.0
        {
            return Err(SoError::InvalidInput(format!(
                "ForestConfig::sample_fraction must lie in (0, 1], got {}",
                self.sample_fraction
            )));
        }
        if self.honesty
            && (!self.honesty_fraction.is_finite()
                || self.honesty_fraction <= 0.0
                || self.honesty_fraction >= 1.0)
        {
            return Err(SoError::InvalidInput(format!(
                "ForestConfig::honesty_fraction must lie strictly in (0, 1), got {}",
                self.honesty_fraction
            )));
        }
        if self.honesty && n_obs < 4 {
            return Err(SoError::InsufficientObservations {
                context: "honest RandomForest".to_owned(),
                required: 4,
                actual: n_obs,
            });
        }
        let tree_cfg = self.resolve_tree_config(n_features, for_classification);
        tree_cfg.validate(n_features, for_classification)
    }

    fn resolve_tree_config(&self, n_features: usize, for_classification: bool) -> TreeConfig {
        let default_mtry = if for_classification {
            ((n_features as f64).sqrt().floor() as usize).clamp(1, n_features)
        } else if n_features >= 3 {
            (n_features / 3).max(1)
        } else {
            n_features
        };
        let criterion = if for_classification && matches!(self.criterion, TreeCriterion::Mse) {
            TreeCriterion::Gini
        } else {
            self.criterion
        };
        TreeConfig {
            criterion,
            max_depth: self.max_depth,
            min_samples_split: self.min_samples_split,
            min_samples_leaf: self.min_samples_leaf,
            max_features: Some(self.max_features.unwrap_or(default_mtry)),
            min_impurity_decrease: 0.0,
            honest_split_fraction: None,
        }
    }
}

struct BuiltTreeArtifact {
    nodes: Vec<TreeNode>,
    leaf_table: TreeLeafTable,
    importances: Vec<f64>,
    oob_preds: Vec<(usize, f64)>,
}

struct ForestBuildOutput {
    trees: Vec<Vec<TreeNode>>,
    leaf_tables: Vec<TreeLeafTable>,
    oob_predictions: Vec<f64>,
    feature_importances: Vec<f64>,
}

fn build_forest_parallel(
    cols: &ColumnMajorFeatures,
    y: &[f64],
    weights: Option<&[f64]>,
    config: &ForestConfig,
    for_classification: bool,
) -> SoResult<ForestBuildOutput> {
    let n = cols.nrows;
    let p = cols.ncols;
    let active_rows: Vec<usize> = match weights {
        Some(w) => (0..n).filter(|&i| w[i] > 0.0).collect(),
        None => (0..n).collect(),
    };
    let n_active = active_rows.len();
    if n_active == 0 {
        return Err(SoError::InvalidInput(
            "RandomForest::fit: no observations with strictly positive weight remain".to_owned(),
        ));
    }
    let tree_cfg = config.resolve_tree_config(p, for_classification);
    let streams = SoRng::seed(config.seed).split_streams(config.n_trees);

    let artifacts: Vec<SoResult<BuiltTreeArtifact>> = streams
        .into_par_iter()
        .map(|mut rng| {
            let mut in_bag = vec![false; n];
            let (struct_idx, est_idx): (Vec<usize>, Vec<usize>) = if config.honesty {
                let sub_n = (((n_active as f64) * config.sample_fraction).round() as usize)
                    .clamp(4, n_active);
                let mut sub: Vec<usize> = rng
                    .sample_indices_without_replacement(n_active, sub_n)?
                    .into_iter()
                    .map(|k| active_rows[k])
                    .collect();
                for &idx in &sub {
                    in_bag[idx] = true;
                }
                let n_split = (((sub_n as f64) * config.honesty_fraction).round() as usize)
                    .clamp(2, sub_n - 2);
                let est = sub.split_off(n_split);
                (sub, est)
            } else if (config.sample_fraction - 1.0).abs() <= 1e-12 {
                let boot: Vec<usize> = rng
                    .sample_indices_with_replacement(n_active, n_active)?
                    .into_iter()
                    .map(|k| active_rows[k])
                    .collect();
                for &idx in &boot {
                    in_bag[idx] = true;
                }
                (boot.clone(), boot)
            } else {
                let sub_n = (((n_active as f64) * config.sample_fraction).round() as usize)
                    .clamp(2.min(n_active), n_active);
                let sub: Vec<usize> = rng
                    .sample_indices_without_replacement(n_active, sub_n)?
                    .into_iter()
                    .map(|k| active_rows[k])
                    .collect();
                for &idx in &sub {
                    in_bag[idx] = true;
                }
                (sub.clone(), sub)
            };

            let (nodes, importances) = fit_cart_tree_core(
                cols,
                y,
                weights,
                &struct_idx,
                if config.honesty {
                    Some(est_idx.as_slice())
                } else {
                    None
                },
                &tree_cfg,
                &mut rng,
            );
            let leaf_table = TreeLeafTable::build(&nodes, cols, &est_idx, weights);

            let mut oob_preds = Vec::new();
            for (i, &is_in) in in_bag.iter().enumerate() {
                if !is_in {
                    let leaf = traverse_col_row(&nodes, cols, i);
                    oob_preds.push((i, nodes[leaf].value));
                }
            }
            Ok(BuiltTreeArtifact {
                nodes,
                leaf_table,
                importances,
                oob_preds,
            })
        })
        .collect();

    let mut trees = Vec::with_capacity(config.n_trees);
    let mut leaf_tables = Vec::with_capacity(config.n_trees);
    let mut oob_sum = vec![0.0_f64; n];
    let mut oob_cnt = vec![0usize; n];
    let mut imp_acc = vec![0.0_f64; p];

    for res in artifacts {
        let art = res?;
        for &(i, val) in &art.oob_preds {
            oob_sum[i] += val;
            oob_cnt[i] += 1;
        }
        for (slot, &imp) in imp_acc.iter_mut().zip(art.importances.iter()) {
            *slot += imp;
        }
        trees.push(art.nodes);
        leaf_tables.push(art.leaf_table);
    }

    let oob_predictions: Vec<f64> = oob_sum
        .into_iter()
        .zip(oob_cnt)
        .map(|(s, c)| if c > 0 { s / (c as f64) } else { f64::NAN })
        .collect();
    normalize_importances(&mut imp_acc);

    Ok(ForestBuildOutput {
        trees,
        leaf_tables,
        oob_predictions,
        feature_importances: imp_acc,
    })
}

// ============================================================================
// 1. RandomForestRegressor
// ============================================================================

/// Deterministic Rayon-parallel Random Forest Regressor supporting bootstrap bagging
/// and Athey–Imbens (2016) honest subsampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomForestRegressor {
    n_features: usize,
    n_train: usize,
    trees: Vec<Vec<TreeNode>>,
    leaf_tables: Vec<TreeLeafTable>,
    oob_predictions: Vec<f64>,
    feature_importances: Vec<f64>,
    config: ForestConfig,
}

impl RandomForestRegressor {
    /// Fit a Random Forest Regressor on `(x, y)` with optional observation `weights`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, dimensions, weights, or configuration.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &ForestConfig,
    ) -> SoResult<Self> {
        let (n, p) = validate_xyw("RandomForestRegressor::fit", x, y, weights)?;
        let n_active = weights.map_or(n, |w| w.iter().filter(|&&wi| wi > 0.0).count());
        config.validate(n_active, p, false)?;
        let cols = ColumnMajorFeatures::from_mat(x);
        let built = build_forest_parallel(&cols, y, weights, config, false)?;
        Ok(Self {
            n_features: p,
            n_train: n,
            trees: built.trees,
            leaf_tables: built.leaf_tables,
            oob_predictions: built.oob_predictions,
            feature_importances: built.feature_importances,
            config: config.clone(),
        })
    }

    /// Predict continuous outcomes by averaging across all trees.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("RandomForestRegressor::predict", x, self.n_features)?;
        let inv_b = 1.0 / (self.trees.len() as f64);
        let preds: Vec<f64> = (0..x.nrows())
            .into_par_iter()
            .map(|i| {
                let mut acc = 0.0_f64;
                for nodes in &self.trees {
                    let leaf = traverse_mat_row(nodes, x, i);
                    acc += nodes[leaf].value;
                }
                acc * inv_b
            })
            .collect();
        Ok(preds)
    }

    /// Compute exact sparse normalized observation weights $\alpha_i(x)$ for every row of `x_query`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x_query: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        validate_predict_x(
            "RandomForestRegressor::forest_weights",
            x_query,
            self.n_features,
        )?;
        Ok(compute_sparse_forest_weights(
            &self.trees,
            &self.leaf_tables,
            self.n_train,
            x_query,
        ))
    }

    /// Out-of-bag predictions aligned with the training observations (`NaN` if never OOB).
    #[must_use]
    pub fn oob_predictions(&self) -> &[f64] {
        &self.oob_predictions
    }

    /// Normalized mean impurity-decrease feature importances.
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Number of fitted trees in the forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Configuration used to train this forest.
    #[must_use]
    pub fn config(&self) -> &ForestConfig {
        &self.config
    }
}

impl Predictor for RandomForestRegressor {
    fn predict(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict(self, x)
    }
}

/// [`RegressorFactory`] wrapper for [`RandomForestRegressor`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct RandomForestRegressorFactory {
    /// Forest configuration (`seed` is overridden per `fit(..., seed)` call).
    pub config: ForestConfig,
}

impl RandomForestRegressorFactory {
    /// Construct a Random Forest regressor factory.
    #[must_use]
    pub fn new(config: ForestConfig) -> Self {
        Self { config }
    }
}

impl RegressorFactory for RandomForestRegressorFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn Predictor>> {
        let mut cfg = self.config.clone();
        cfg.seed = seed;
        cfg.criterion = TreeCriterion::Mse;
        Ok(Box::new(RandomForestRegressor::fit(x, y, weights, &cfg)?))
    }
}

// ============================================================================
// 2. RandomForestClassifier
// ============================================================================

/// Deterministic Rayon-parallel Random Forest Binary Classifier supporting bootstrap bagging
/// and Athey–Imbens (2016) honest subsampling.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomForestClassifier {
    n_features: usize,
    n_train: usize,
    trees: Vec<Vec<TreeNode>>,
    leaf_tables: Vec<TreeLeafTable>,
    oob_predictions: Vec<f64>,
    feature_importances: Vec<f64>,
    config: ForestConfig,
}

impl RandomForestClassifier {
    /// Fit a Random Forest binary classifier on `(x, y)` with `y` in `[0, 1]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on invalid data, non-binary targets, weights, or configuration.
    pub fn fit(
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        config: &ForestConfig,
    ) -> SoResult<Self> {
        let (n, p) = validate_xyw("RandomForestClassifier::fit", x, y, weights)?;
        validate_binary_targets("RandomForestClassifier::fit", y)?;
        let mut cls_cfg = config.clone();
        if matches!(cls_cfg.criterion, TreeCriterion::Mse) {
            cls_cfg.criterion = TreeCriterion::Gini;
        }
        let n_active = weights.map_or(n, |w| w.iter().filter(|&&wi| wi > 0.0).count());
        cls_cfg.validate(n_active, p, true)?;
        let cols = ColumnMajorFeatures::from_mat(x);
        let built = build_forest_parallel(&cols, y, weights, &cls_cfg, true)?;
        let oob_predictions = built
            .oob_predictions
            .into_iter()
            .map(|p_hat| {
                if p_hat.is_finite() {
                    clip_prob(p_hat)
                } else {
                    p_hat
                }
            })
            .collect();
        Ok(Self {
            n_features: p,
            n_train: n,
            trees: built.trees,
            leaf_tables: built.leaf_tables,
            oob_predictions,
            feature_importances: built.feature_importances,
            config: cls_cfg,
        })
    }

    /// Predict positive-class probabilities clipped safely to `[1e-12, 1 - 1e-12]`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        validate_predict_x("RandomForestClassifier::predict_proba", x, self.n_features)?;
        let inv_b = 1.0 / (self.trees.len() as f64);
        let probs: Vec<f64> = (0..x.nrows())
            .into_par_iter()
            .map(|i| {
                let mut acc = 0.0_f64;
                for nodes in &self.trees {
                    let leaf = traverse_mat_row(nodes, x, i);
                    acc += nodes[leaf].value;
                }
                clip_prob(acc * inv_b)
            })
            .collect();
        Ok(probs)
    }

    /// Compute exact sparse normalized observation weights $\alpha_i(x)$ for every row of `x_query`.
    ///
    /// # Errors
    ///
    /// Returns [`SoError`] on column mismatch or non-finite inputs.
    pub fn forest_weights(&self, x_query: MatRef<'_, f64>) -> SoResult<SparseForestWeights> {
        validate_predict_x(
            "RandomForestClassifier::forest_weights",
            x_query,
            self.n_features,
        )?;
        Ok(compute_sparse_forest_weights(
            &self.trees,
            &self.leaf_tables,
            self.n_train,
            x_query,
        ))
    }

    /// Out-of-bag positive-class probability predictions aligned with training observations.
    #[must_use]
    pub fn oob_predictions(&self) -> &[f64] {
        &self.oob_predictions
    }

    /// Normalized mean impurity-decrease feature importances.
    #[must_use]
    pub fn feature_importances(&self) -> &[f64] {
        &self.feature_importances
    }

    /// Number of fitted trees in the forest.
    #[must_use]
    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// Configuration used to train this forest.
    #[must_use]
    pub fn config(&self) -> &ForestConfig {
        &self.config
    }
}

impl ProbPredictor for RandomForestClassifier {
    fn predict_proba(&self, x: MatRef<'_, f64>) -> SoResult<Vec<f64>> {
        Self::predict_proba(self, x)
    }
}

/// [`ClassifierFactory`] wrapper for [`RandomForestClassifier`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomForestClassifierFactory {
    /// Forest configuration (`seed` is overridden per `fit(..., seed)` call).
    pub config: ForestConfig,
}

impl RandomForestClassifierFactory {
    /// Construct a Random Forest classifier factory.
    #[must_use]
    pub fn new(config: ForestConfig) -> Self {
        Self { config }
    }
}

impl Default for RandomForestClassifierFactory {
    fn default() -> Self {
        Self {
            config: ForestConfig {
                criterion: TreeCriterion::Gini,
                ..ForestConfig::default()
            },
        }
    }
}

impl ClassifierFactory for RandomForestClassifierFactory {
    fn fit(
        &self,
        x: MatRef<'_, f64>,
        y: &[f64],
        weights: Option<&[f64]>,
        seed: u64,
    ) -> SoResult<Box<dyn ProbPredictor>> {
        let mut cfg = self.config.clone();
        cfg.seed = seed;
        if matches!(cfg.criterion, TreeCriterion::Mse) {
            cfg.criterion = TreeCriterion::Gini;
        }
        Ok(Box::new(RandomForestClassifier::fit(x, y, weights, &cfg)?))
    }
}
