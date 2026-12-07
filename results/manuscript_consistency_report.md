# Manuscript Consistency Report (corrected run)

Generated automatically from the files in `results/`. Every value below is read from an executed run of the corrected pipeline; no value is typed in by hand.


## 1. Datasets and splits

| dataset | total_n | train_n | test_n | attrition_count | non_attrition_count | attrition_pct | n_predictors | random_seed | split_seed | test_size |
|---|---|---|---|---|---|---|---|---|---|---|
| ibm | 1470 | 1249 | 221 | 237 | 1233 | 16.122448979591837 | 30 | 42 | 42 | 0.15 |
| saudi | 1191 | 1012 | 179 | 515 | 676 | 43.24097397145256 | 33 | 42 | 42 | 0.15 |

## 2. Models, tuning, hyperparameters

- Hyperparameter selection: **predefined/fixed hyperparameters (no grid search)**

| dataset | model | parameter | hyperparameter_source | grid_search_performed | random_seed |
|---|---|---|---|---|---|
| ibm | Logistic Regression | C=0.1, penalty=l2 | predefined (fixed) | False | 42 |
| ibm | Decision Tree | max_depth=5, min_samples_leaf=2 | predefined (fixed) | False | 42 |
| ibm | Random Forest | max_depth=10, n_estimators=200 | predefined (fixed) | False | 42 |
| ibm | XGBoost | learning_rate=0.03, max_depth=3, n_estimators=500, subsample=0.8 | predefined (fixed) | False | 42 |
| saudi | Logistic Regression | C=0.1, penalty=l2 | predefined (fixed) | False | 42 |
| saudi | Decision Tree | max_depth=5, min_samples_leaf=2 | predefined (fixed) | False | 42 |
| saudi | Random Forest | max_depth=10, n_estimators=200 | predefined (fixed) | False | 42 |
| saudi | XGBoost | learning_rate=0.03, max_depth=3, n_estimators=500, subsample=0.8 | predefined (fixed) | False | 42 |

## 3. Test-set metrics (all 8 metrics)

| dataset | model | accuracy | precision | recall | f1 | balanced_accuracy | roc_auc | pr_auc | brier |
|---|---|---|---|---|---|---|---|---|---|
| ibm | Logistic Regression | 0.7828 | 0.4091 | 0.7500 | 0.5294 | 0.7696 | 0.8402 | 0.6305 | 0.1474 |
| ibm | Decision Tree | 0.8416 | 0.5263 | 0.2778 | 0.3636 | 0.6146 | 0.7101 | 0.3668 | 0.1341 |
| ibm | Random Forest | 0.8643 | 0.7143 | 0.2778 | 0.4000 | 0.6281 | 0.8107 | 0.5460 | 0.1068 |
| ibm | XGBoost | 0.8643 | 0.7143 | 0.2778 | 0.4000 | 0.6281 | 0.8191 | 0.5899 | 0.0995 |
| saudi | Logistic Regression | 0.9832 | 0.9868 | 0.9740 | 0.9804 | 0.9821 | 0.9975 | 0.9972 | 0.0252 |
| saudi | Decision Tree | 0.9944 | 1.0000 | 0.9870 | 0.9935 | 0.9935 | 0.9938 | 0.9927 | 0.0055 |
| saudi | Random Forest | 0.9777 | 0.9867 | 0.9610 | 0.9737 | 0.9756 | 0.9913 | 0.9932 | 0.0513 |
| saudi | XGBoost | 0.9944 | 1.0000 | 0.9870 | 0.9935 | 0.9935 | 0.9992 | 0.9991 | 0.0063 |

## 4. Bootstrap 95% CIs (1000 resamples, percentile method, seed 42)

| dataset | model | metric | point_estimate | bootstrap_mean | ci_lower | ci_upper | ci_level | ci_method | n_bootstrap_requested | n_bootstrap_valid | bootstrap_seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ibm | Logistic Regression | accuracy | 0.7828 | 0.7826 | 0.7285 | 0.8371 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Logistic Regression | precision | 0.4091 | 0.4075 | 0.2857 | 0.5345 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Logistic Regression | recall | 0.7500 | 0.7543 | 0.6052 | 0.8936 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Logistic Regression | f1 | 0.5294 | 0.5267 | 0.4082 | 0.6422 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Logistic Regression | balanced_accuracy | 0.7696 | 0.7686 | 0.6839 | 0.8436 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Logistic Regression | roc_auc | 0.8402 | 0.8392 | 0.7559 | 0.9086 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Logistic Regression | pr_auc | 0.6305 | 0.6349 | 0.4960 | 0.7719 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Logistic Regression | brier | 0.1474 | 0.1470 | 0.1197 | 0.1773 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | accuracy | 0.8416 | 0.8428 | 0.7919 | 0.8869 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | precision | 0.5263 | 0.5236 | 0.3075 | 0.7368 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | recall | 0.2778 | 0.2773 | 0.1379 | 0.4334 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | f1 | 0.3636 | 0.3575 | 0.1852 | 0.5107 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | balanced_accuracy | 0.6146 | 0.6150 | 0.5418 | 0.6935 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | roc_auc | 0.7101 | 0.7063 | 0.6022 | 0.8072 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | pr_auc | 0.3668 | 0.3778 | 0.2469 | 0.5314 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Decision Tree | brier | 0.1341 | 0.1328 | 0.1035 | 0.1653 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | accuracy | 0.8643 | 0.8651 | 0.8145 | 0.9095 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | precision | 0.7143 | 0.7128 | 0.4444 | 0.9536 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | recall | 0.2778 | 0.2780 | 0.1333 | 0.4286 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | f1 | 0.4000 | 0.3950 | 0.2273 | 0.5582 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | balanced_accuracy | 0.6281 | 0.6277 | 0.5584 | 0.7024 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | roc_auc | 0.8107 | 0.8090 | 0.7296 | 0.8828 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | pr_auc | 0.5460 | 0.5578 | 0.4126 | 0.7089 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | Random Forest | brier | 0.1068 | 0.1060 | 0.0828 | 0.1301 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | accuracy | 0.8643 | 0.8649 | 0.8100 | 0.9095 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | precision | 0.7143 | 0.7138 | 0.4545 | 0.9376 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | recall | 0.2778 | 0.2780 | 0.1333 | 0.4286 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | f1 | 0.4000 | 0.3948 | 0.2286 | 0.5626 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | balanced_accuracy | 0.6281 | 0.6278 | 0.5575 | 0.7018 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | roc_auc | 0.8191 | 0.8174 | 0.7284 | 0.8937 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | pr_auc | 0.5899 | 0.5970 | 0.4546 | 0.7336 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| ibm | XGBoost | brier | 0.0995 | 0.0986 | 0.0724 | 0.1269 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | accuracy | 0.9832 | 0.9834 | 0.9665 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | precision | 0.9868 | 0.9861 | 0.9559 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | recall | 0.9740 | 0.9744 | 0.9350 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | f1 | 0.9804 | 0.9798 | 0.9524 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | balanced_accuracy | 0.9821 | 0.9822 | 0.9602 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | roc_auc | 0.9975 | 0.9975 | 0.9921 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | pr_auc | 0.9972 | 0.9970 | 0.9902 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Logistic Regression | brier | 0.0252 | 0.0255 | 0.0168 | 0.0372 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | accuracy | 0.9944 | 0.9945 | 0.9832 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | precision | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | recall | 0.9870 | 0.9872 | 0.9595 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | f1 | 0.9935 | 0.9933 | 0.9762 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | balanced_accuracy | 0.9935 | 0.9933 | 0.9795 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | roc_auc | 0.9938 | 0.9939 | 0.9787 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | pr_auc | 0.9927 | 0.9929 | 0.9747 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Decision Tree | brier | 0.0055 | 0.0057 | 0.0000 | 0.0165 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | accuracy | 0.9777 | 0.9779 | 0.9553 | 0.9944 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | precision | 0.9867 | 0.9865 | 0.9531 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | recall | 0.9610 | 0.9607 | 0.9125 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | f1 | 0.9737 | 0.9728 | 0.9457 | 0.9939 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | balanced_accuracy | 0.9756 | 0.9755 | 0.9485 | 0.9951 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | roc_auc | 0.9913 | 0.9915 | 0.9732 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | pr_auc | 0.9932 | 0.9930 | 0.9783 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | Random Forest | brier | 0.0513 | 0.0515 | 0.0416 | 0.0625 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | accuracy | 0.9944 | 0.9944 | 0.9832 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | precision | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | recall | 0.9870 | 0.9873 | 0.9565 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | f1 | 0.9935 | 0.9931 | 0.9787 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | balanced_accuracy | 0.9935 | 0.9937 | 0.9792 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | roc_auc | 0.9992 | 0.9993 | 0.9973 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | pr_auc | 0.9991 | 0.9990 | 0.9961 | 1.0000 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |
| saudi | XGBoost | brier | 0.0063 | 0.0064 | 0.0007 | 0.0166 | 0.9500 | percentile bootstrap | 1000.0000 | 1000.0000 | 42.0000 |

## 5. Calibration

- Method: isotonic regression fitted on out-of-fold TRAINING predictions only (the holdout test labels are never used to fit the calibrator).

| dataset | model | calibration_method | calibration_fitted_on | ece_n_bins | ece_binning | ece_before | ece_after | brier_before | brier_after | roc_auc_before | roc_auc_after | selection_threshold | threshold_selected_using_test_labels | selection_threshold_source |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ibm | Logistic Regression | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.1862 | 0.0529 | 0.1474 | 0.0972 | 0.8402 | 0.8411 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |
| ibm | Decision Tree | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.0851 | 0.0567 | 0.1341 | 0.1135 | 0.7101 | 0.7837 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |
| ibm | Random Forest | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.0542 | 0.0441 | 0.1068 | 0.1018 | 0.8107 | 0.8277 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |
| ibm | XGBoost | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.0291 | 0.0376 | 0.0995 | 0.0993 | 0.8191 | 0.8261 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |
| saudi | Logistic Regression | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.0997 | 0.0185 | 0.0252 | 0.0153 | 0.9975 | 0.9983 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |
| saudi | Decision Tree | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.0015 | 0.0016 | 0.0055 | 0.0055 | 0.9938 | 0.9938 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |
| saudi | Random Forest | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.1668 | 0.0220 | 0.0513 | 0.0206 | 0.9913 | 0.9921 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |
| saudi | XGBoost | isotonic | training set only (5-fold, out-of-fold predictions) | 10.0000 | equal_width | 0.0093 | 0.0123 | 0.0063 | 0.0069 | 0.9992 | 0.9990 | 0.5000 | 0.0000 | sklearn default (0.5); not tuned on test data |

- ECE binning: 10 equal-width bins; bin-level data in `calibration_curves_data.csv`.


## 6. Explainability configuration

- SHAP: `TreeExplainer` for tree ensembles/trees, `LinearExplainer` for Logistic Regression.
- LIME: `num_samples=5000`, `random_state=42`, compared on the canonical transformed-feature-index namespace (not raw one-hot strings).
- Stability metric is the true Jaccard similarity |A∩B|/|A∪B| (top-10, 20 bootstraps, seed 42).


### Explanation stability

| dataset | model | top_k | n_bootstrap | seed | metric | mean_jaccard | std_jaccard | ci_lower | ci_upper | ci_level | mean_top_k_hit_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ibm | Logistic Regression | 10.0000 | 20.0000 | 42.0000 | Jaccard similarity = |A ∩ B| / |A ∪ B| | 0.8227 | 0.0939 | 0.6667 | 1.0000 | 0.9500 | 0.9000 |
| saudi | XGBoost | 10.0000 | 20.0000 | 42.0000 | Jaccard similarity = |A ∩ B| / |A ∪ B| | 0.8303 | 0.0865 | 0.6667 | 1.0000 | 0.9500 | 0.9050 |

### SHAP-LIME consistency (top-5)

| dataset | model | n_instances | top_k | mean_jaccard | std_jaccard | metric | lime_num_samples | lime_random_state |
|---|---|---|---|---|---|---|---|---|
| ibm | Logistic Regression | 30.0000 | 5.0000 | 0.3102 | 0.1224 | Jaccard similarity = |A ∩ B| / |A ∪ B| on canonical feature indices | 5000.0000 | 42.0000 |
| saudi | XGBoost | 30.0000 | 5.0000 | 0.3816 | 0.1629 | Jaccard similarity = |A ∩ B| / |A ∪ B| on canonical feature indices | 5000.0000 | 42.0000 |

## 7. Fairness

- Fairness is evaluated for the best-AUC model only (selection criterion recorded in `fairness_metrics.csv`).

| dataset | model | protected_attribute | subgroup | subgroup_count | n_positive | n_negative | positive_prediction_rate | tpr | fpr | accuracy | dpd | eo_difference | fpr_difference | equalized_odds_disparity | selection_criterion |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ibm | Logistic Regression | Gender | Female | 88.0000 | 12.0000 | 76.0000 | 0.2727 | 0.7500 | 0.1974 | 0.7955 | 0.0431 | 0.0000 | 0.0228 | 0.0228 | highest holdout test ROC-AUC (0.8402) |
| ibm | Logistic Regression | Gender | Male | 133.0000 | 24.0000 | 109.0000 | 0.3158 | 0.7500 | 0.2202 | 0.7744 | 0.0431 | 0.0000 | 0.0228 | 0.0228 | highest holdout test ROC-AUC (0.8402) |
| ibm | Logistic Regression | Age_Group | 18-29 | 52.0000 | 14.0000 | 38.0000 | 0.5000 | 0.9286 | 0.3421 | 0.7308 | 0.3571 | 0.4286 | 0.2833 | 0.4286 | highest holdout test ROC-AUC (0.8402) |
| ibm | Logistic Regression | Age_Group | 30-39 | 94.0000 | 10.0000 | 84.0000 | 0.2766 | 0.8000 | 0.2143 | 0.7872 | 0.3571 | 0.4286 | 0.2833 | 0.4286 | highest holdout test ROC-AUC (0.8402) |
| ibm | Logistic Regression | Age_Group | 40-49 | 54.0000 | 8.0000 | 46.0000 | 0.2037 | 0.5000 | 0.1522 | 0.7963 | 0.3571 | 0.4286 | 0.2833 | 0.4286 | highest holdout test ROC-AUC (0.8402) |
| ibm | Logistic Regression | Age_Group | 50+ | 21.0000 | 4.0000 | 17.0000 | 0.1429 | 0.5000 | 0.0588 | 0.8571 | 0.3571 | 0.4286 | 0.2833 | 0.4286 | highest holdout test ROC-AUC (0.8402) |
| saudi | XGBoost | Gender | Female | 114.0000 | 48.0000 | 66.0000 | 0.4123 | 0.9792 | 0.0000 | 0.9912 | 0.0339 | 0.0208 | 0.0000 | 0.0208 | highest holdout test ROC-AUC (0.9992) |
| saudi | XGBoost | Gender | Male | 65.0000 | 29.0000 | 36.0000 | 0.4462 | 1.0000 | 0.0000 | 1.0000 | 0.0339 | 0.0208 | 0.0000 | 0.0208 | highest holdout test ROC-AUC (0.9992) |
| saudi | XGBoost | Age_Group | 21-30 | 90.0000 | 45.0000 | 45.0000 | 0.5000 | 1.0000 | 0.0000 | 1.0000 | 0.9333 | 0.5000 | 0.0000 | 0.5000 | highest holdout test ROC-AUC (0.9992) |
| saudi | XGBoost | Age_Group | 31-40 | 72.0000 | 28.0000 | 44.0000 | 0.3889 | 1.0000 | 0.0000 | 1.0000 | 0.9333 | 0.5000 | 0.0000 | 0.5000 | highest holdout test ROC-AUC (0.9992) |
| saudi | XGBoost | Age_Group | 41-50 | 15.0000 | 2.0000 | 13.0000 | 0.0667 | 0.5000 | 0.0000 | 0.9333 | 0.9333 | 0.5000 | 0.0000 | 0.5000 | highest holdout test ROC-AUC (0.9992) |
| saudi | XGBoost | Age_Group | 51-60 | 2.0000 | 2.0000 | 0.0000 | 1.0000 | 1.0000 | n/a | 1.0000 | 0.9333 | 0.5000 | 0.0000 | 0.5000 | highest holdout test ROC-AUC (0.9992) |

### Permutation tests (1000 permutations, alpha=0.05, seed 42)

| dataset | test | null_hypothesis | sensitive_attribute | observed_dpd | observed_abs_dpd | p_value | n_permutations | alpha | significant_at_alpha | permutation_seed | null_dpd_mean | null_dpd_std | model |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ibm | DPD permutation test | H0: the model's predictions are independent of the protected attribute; the observed |DPD| is no larger than DPDs from randomly permuted group labels. | Gender | 0.0431 | 0.0431 | 0.5654 | 1000.0000 | 0.0500 | 0.0000 | 42.0000 | 0.0513 | 0.0374 | Logistic Regression |
| ibm | DPD permutation test | H0: the model's predictions are independent of the protected attribute; the observed |DPD| is no larger than DPDs from randomly permuted group labels. | Age_Group | 0.3571 | 0.3571 | 0.0030 | 1000.0000 | 0.0500 | 1.0000 | 42.0000 | 0.1431 | 0.0613 | Logistic Regression |
| saudi | DPD permutation test | H0: the model's predictions are independent of the protected attribute; the observed |DPD| is no larger than DPDs from randomly permuted group labels. | Gender | 0.0339 | 0.0339 | 0.7552 | 1000.0000 | 0.0500 | 0.0000 | 42.0000 | 0.0605 | 0.0453 | XGBoost |
| saudi | DPD permutation test | H0: the model's predictions are independent of the protected attribute; the observed |DPD| is no larger than DPDs from randomly permuted group labels. | Age_Group | 0.9333 | 0.9333 | 0.0010 | 1000.0000 | 0.0500 | 1.0000 | 42.0000 | 0.3702 | 0.2106 | XGBoost |

## 8. Statistical tests

| dataset | test | comparison | statistical_unit | statistic | p_value | notes |
|---|---|---|---|---|---|---|
| ibm | McNemar | Logistic Regression vs XGBoost | paired binary predictions on the same holdout observations | 5.3519 | 0.0207 | n01=18, n10=36, n_paired=221 |
| ibm | paired bootstrap (roc_auc) | Logistic Regression vs XGBoost | holdout test observation (paired predictions) | 0.0212 | 0.3600 | 95% CI [-0.0197, 0.0623]; McNemar not applicable to this continuous metric |
| ibm | paired bootstrap (pr_auc) | Logistic Regression vs XGBoost | holdout test observation (paired predictions) | 0.0406 | 0.4020 | 95% CI [-0.0460, 0.1214]; McNemar not applicable to this continuous metric |
| ibm | paired bootstrap (brier) | Logistic Regression vs XGBoost | holdout test observation (paired predictions) | 0.0479 | 0.0020 | 95% CI [0.0171, 0.0785]; McNemar not applicable to this continuous metric |
| ibm | Friedman (repeated-CV block means) + Nemenyi | all 4 models | mean CV ROC-AUC of one repeated-CV block (1 unit per repeat) | 14.0400 | 0.0029 | n_units=5; Nemenyi applied=True; average ranks={'Logistic Regression': 4.0, 'Decision Tree': 1.0, 'Random Forest': 2.0, 'XGBoost': 3.0} |
| saudi | McNemar | XGBoost vs Logistic Regression | paired binary predictions on the same holdout observations | 0.0000 | 0.5000 | n01=2, n10=0, n_paired=179 |
| saudi | paired bootstrap (roc_auc) | XGBoost vs Logistic Regression | holdout test observation (paired predictions) | 0.0018 | 0.2480 | 95% CI [0.0000, 0.0053]; McNemar not applicable to this continuous metric |
| saudi | paired bootstrap (pr_auc) | XGBoost vs Logistic Regression | holdout test observation (paired predictions) | 0.0019 | 0.2340 | 95% CI [-0.0000, 0.0057]; McNemar not applicable to this continuous metric |
| saudi | paired bootstrap (brier) | XGBoost vs Logistic Regression | holdout test observation (paired predictions) | -0.0189 | 0.0000 | 95% CI [-0.0260, -0.0130]; McNemar not applicable to this continuous metric |
| saudi | Friedman (repeated-CV block means) + Nemenyi | all 4 models | mean CV ROC-AUC of one repeated-CV block (1 unit per repeat) | 15.0000 | 0.0018 | n_units=5; Nemenyi applied=True; average ranks={'Logistic Regression': 2.0, 'Decision Tree': 1.0, 'Random Forest': 3.0, 'XGBoost': 4.0} |

## 9. Environment

- Python: 3.14.3 (tags/v3.14.3:323c59a, Feb  3 2026, 16:04:56) [MSC v.1944 64 bit (AMD64)]
- OS: Windows-10-10.0.19045-SP0 / AMD64
- CPU: Intel64 Family 6 Model 142 Stepping 9, GenuineIntel; logical CPUs: 4
- GPU: not reported (CPU-only execution); RAM: psutil not installed; not measured
- Git commit: None (git executable not found on PATH)
- Seeds: {'primary_seed': 42, 'split_seed': 42, 'cv_seed': 42, 'smote_seed': 42, 'bootstrap_seed': 42, 'permutation_seed': 42, 'lime_seed': 42, 'model_seed': 42}
- Experiment config: {"test_size": 0.15, "cv_folds": 5, "n_bootstrap_ci": 1000, "ci_alpha": 0.05, "n_bootstrap_stability": 20, "stability_top_k": 10, "shap_lime_top_k": 5, "shap_lime_instances": 30, "lime_num_samples": 5000, "ece_n_bins": 10, "ece_binning": "equal_width", "calibration_method": "isotonic", "calibration_cv": 5, "fairness_n_permutations": 1000, "fairness_alpha": 0.05, "run_grid_search": false}
- Validation checks: 32/32 passed.

| package | version |
|---|---|
| numpy | 2.4.6 |
| pandas | 3.0.5 |
| scikit-learn | 1.9.0 |
| imbalanced-learn | 0.14.2 |
| xgboost | 3.3.0 |
| shap | 0.52.0 |
| lime | 0.2.0.1 |
| matplotlib | 3.11.1 |
| seaborn | 0.13.2 |
| fairlearn | 0.14.0 |
| statsmodels | 0.14.6 |
| scikit-posthocs | 0.14.0 |
| scipy | 1.18.0 |
| openpyxl | 3.1.5 |
| PyYAML | 6.0.3 |

## 10. Claims the code does NOT support

- **Grid search**: `run_grid_search = False`; models use predefined/fixed hyperparameters. Any manuscript text implying a grid/ hyperparameter search for the reported results must be corrected.
- **External validation**: no IBM-trained model was applied to Saudi data (or vice versa). Any cross-dataset external-validation claim is unsupported.
- **HULAAN composite score**: the Excellent/Good/Fair/Poor labels are heuristic reporting categories with undocumented thresholds; they are not empirically validated scores and no aggregated HULAAN score is computed.
- **Stability metric**: any earlier description of the explanation-stability value as top-k overlap is incorrect; the corrected value is true Jaccard similarity.
- **Fairness scope**: fairness statistics are reported for the best-AUC model per dataset, not for all four models.
- **McNemar scope**: McNemar is applied only to paired binary holdout predictions, never to AUC/PR-AUC/Brier.

