"""
Dropout Prediction using Classification Techniques
====================================================
DWDM Mini Project - Main Execution Script (Research Paper Version)

This script runs the complete ML pipeline for predicting student dropout
using various classification algorithms with novel contributions:

1. Hybrid Feature Selection (Filter + Embedded methods)
2. Stratified 10-Fold Cross-Validation (SMOTE inside each fold)
3. SHAP Explainability Analysis
4. Friedman + Nemenyi Statistical Comparison

Base Paper: "Comparison of Machine Learning Methods for Early Detection of Student Dropouts"
            IEEE UBMK 2023 Conference

Author: Krishna Reddy
Date: December 2025 (Updated: February 2026)
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))

from src.data_preprocessing import DataPreprocessor, create_sample_dataset
from src.classifiers import DropoutClassifiers, get_model_info
from src.evaluation import ModelEvaluator, KFoldEvaluator
from src.visualization import Visualizer
from src.feature_selection import HybridFeatureSelector
from src.explainability import SHAPExplainer
from src.statistical_tests import StatisticalComparator

import pandas as pd
import numpy as np


def print_header():
    """Print project header."""
    print("\n" + "="*70)
    print("||" + " "*66 + "||")
    print("||    DROPOUT PREDICTION USING CLASSIFICATION TECHNIQUES         ||")
    print("||" + " "*66 + "||")
    print("||    DWDM Mini Project — Research Paper Version                  ||")
    print("||    Based on: IEEE UBMK 2023 Conference Paper                  ||")
    print("||" + " "*66 + "||")
    print("||  Novelty: Hybrid Feature Selection + SHAP + Statistical Tests ||")
    print("||" + " "*66 + "||")
    print("="*70 + "\n")


def run_pipeline(data_path=None, sampling_method='smote', n_folds=10, top_k_features=15):
    """
    Run the complete ML pipeline with research paper novelty features.
    
    Parameters
    ----------
    data_path : str
        Path to the dataset CSV file. If None, uses sample data.
    sampling_method : str
        Sampling method: 'smote', 'adasyn', 'borderline'
    n_folds : int
        Number of folds for cross-validation
    top_k_features : int
        Number of top features per method in hybrid selection
    
    Returns
    -------
    dict : Complete results including all analyses
    """
    print_header()
    
    # Initialize components
    preprocessor = DataPreprocessor(random_state=42)
    classifiers = DropoutClassifiers(random_state=42)
    evaluator = ModelEvaluator()
    kfold_evaluator = KFoldEvaluator(n_splits=n_folds, random_state=42)
    visualizer = Visualizer(output_dir='outputs/figures')
    feature_selector = HybridFeatureSelector(top_k=top_k_features, min_features=10, random_state=42)
    shap_explainer = SHAPExplainer(output_dir='outputs/figures')
    stat_comparator = StatisticalComparator(output_dir='outputs/figures')
    
    # Create output directories
    os.makedirs('outputs/figures', exist_ok=True)
    os.makedirs('outputs/results', exist_ok=True)
    
    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    print("\n" + "="*50)
    print("[FILE] STEP 1: LOADING DATA")
    print("="*50)
    
    if data_path and os.path.exists(data_path):
        df = preprocessor.load_data(data_path)
    else:
        print("[WARN] Dataset not found. Using sample data for demonstration.")
        print("  To use real data, place 'students_dropout.csv' in 'data/' folder")
        print("  Download from: https://archive.ics.uci.edu/dataset/697/")
        df = create_sample_dataset()
        
        # Save sample data
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/sample_students_dropout.csv', index=False)
        print("[OK] Sample dataset saved to 'data/sample_students_dropout.csv'")
    
    # =========================================================================
    # STEP 2: Explore Data
    # =========================================================================
    print("\n" + "="*50)
    print("[SEARCH] STEP 2: EXPLORING DATA")
    print("="*50)
    
    summary = preprocessor.explore_data(df)
    
    # =========================================================================
    # STEP 3: Preprocess Data
    # =========================================================================
    print("\n" + "="*50)
    print("[PROC] STEP 3: PREPROCESSING DATA")
    print("="*50)
    
    X, y, feature_names = preprocessor.preprocess(df, target_column='Target')
    
    # Define class names
    class_names = ['Dropout', 'Enrolled', 'Graduate']
    
    # Visualize target distribution
    visualizer.plot_target_distribution(y, class_names=class_names)
    
    # =========================================================================
    # STEP 4: HYBRID FEATURE SELECTION (NOVELTY #1)
    # =========================================================================
    print("\n" + "="*50)
    print("[NEW] STEP 4: HYBRID FEATURE SELECTION")
    print("="*50)
    
    selected_indices, selected_names = feature_selector.select_features(
        X, y, feature_names=feature_names
    )
    
    # Transform data to use only selected features
    X_selected = feature_selector.transform(X)
    
    # Generate feature selection visualization
    feature_selector.plot_feature_selection_summary(output_dir='outputs/figures')
    
    # Save feature selection results
    vote_table = feature_selector.get_feature_votes()
    if vote_table is not None:
        vote_table.to_csv('outputs/results/feature_selection_votes.csv')
        print(f"  ✓ Feature vote table saved to outputs/results/feature_selection_votes.csv")
    
    print(f"\n  ✓ Feature space reduced: {X.shape[1]} → {X_selected.shape[1]} features")
    
    # =========================================================================
    # STEP 5: STRATIFIED K-FOLD CROSS-VALIDATION (NOVELTY #2)
    # =========================================================================
    print("\n" + "="*50)
    print(f"[NEW] STEP 5: STRATIFIED {n_folds}-FOLD CROSS-VALIDATION")
    print("="*50)
    
    # Get model instances (unfitted)
    models_dict = classifiers.get_all_models()
    
    # Run K-fold CV with SMOTE inside each fold
    fold_results, kfold_summary = kfold_evaluator.evaluate_kfold(
        models_dict, X_selected, y, sampling_method=sampling_method
    )
    
    # Save K-fold results
    kfold_evaluator.save_fold_results('outputs/results/kfold_results.csv')
    kfold_evaluator.save_summary('outputs/results/kfold_summary.csv')
    
    # =========================================================================
    # STEP 6: Train Final Models (on full train set for SHAP & visualization)
    # =========================================================================
    print("\n" + "="*50)
    print("[TRAIN] STEP 6: TRAINING FINAL MODELS")
    print("="*50)
    
    # Split for final model training (for SHAP analysis and visualizations)
    X_train, X_test, y_train, y_test = preprocessor.split_data(X_selected, y, test_size=0.2)
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    X_train_resampled, y_train_resampled = preprocessor.apply_sampling(
        X_train_scaled, y_train, method=sampling_method
    )
    
    # Train all models on the full training set
    trained_models = classifiers.train_all_models(X_train_resampled, y_train_resampled)
    
    # Evaluate on holdout test set
    comparison_df = evaluator.evaluate_all_models(
        trained_models, X_test_scaled, y_test, class_names=class_names
    )
    evaluator.print_summary()
    
    # =========================================================================
    # STEP 7: Generate Standard Visualizations
    # =========================================================================
    print("\n" + "="*50)
    print("[CHART] STEP 7: GENERATING VISUALIZATIONS")
    print("="*50)
    
    # Model comparison plots
    visualizer.plot_model_comparison(comparison_df, metric='Accuracy')
    visualizer.plot_all_metrics_comparison(comparison_df)
    
    # ROC Curves
    visualizer.plot_roc_curves(trained_models, X_test_scaled, y_test)
    
    # Feature importance for tree-based models
    for model_name in ['Random Forest', 'XGBoost', 'LightGBM', 'Decision Tree']:
        if model_name in trained_models:
            visualizer.plot_feature_importance(
                trained_models[model_name], selected_names, model_name
            )
            break  # Just plot one for brevity
    
    # Confusion matrix for best model
    best_model_name, best_score = evaluator.get_best_model()
    if best_model_name:
        best_model = trained_models[best_model_name]
        y_pred = best_model.predict(X_test_scaled)
        visualizer.plot_confusion_matrix(y_test, y_pred, class_names, best_model_name)
        evaluator.print_classification_report(
            best_model, best_model_name, X_test_scaled, y_test, class_names
        )
    
    # =========================================================================
    # STEP 8: SHAP EXPLAINABILITY ANALYSIS (NOVELTY #3)
    # =========================================================================
    print("\n" + "="*50)
    print("[NEW] STEP 8: SHAP EXPLAINABILITY ANALYSIS")
    print("="*50)
    
    # Use the best model for SHAP if it's tree-based, otherwise use Random Forest
    # Tree-based models work best with TreeExplainer (fast and exact)
    tree_models = {'Random Forest', 'XGBoost', 'LightGBM', 'Decision Tree'}
    
    shap_model_name = None
    # First choice: best model from K-fold if it's tree-based
    if best_model_name and best_model_name in tree_models and best_model_name in trained_models:
        shap_model_name = best_model_name
    else:
        # Fall back to any available tree-based model in preference order
        for preferred in ['Random Forest', 'XGBoost', 'LightGBM', 'Decision Tree']:
            if preferred in trained_models:
                shap_model_name = preferred
                break
    
    if shap_model_name:
        shap_explainer.explain_model(
            trained_models[shap_model_name],
            X_test_scaled,
            feature_names=selected_names,
            model_name=shap_model_name,
            class_names=class_names
        )
    
    # =========================================================================
    # STEP 9: STATISTICAL COMPARISON (NOVELTY #4)
    # =========================================================================
    print("\n" + "="*50)
    print("[NEW] STEP 9: FRIEDMAN + NEMENYI STATISTICAL TESTS")
    print("="*50)
    
    stat_comparator.set_fold_results(fold_results)
    stat_report = stat_comparator.generate_full_report(alpha=0.05)
    stat_comparator.save_results('outputs/results/statistical_tests.csv')
    
    # =========================================================================
    # STEP 10: Save All Results
    # =========================================================================
    print("\n" + "="*50)
    print("[SAVE] STEP 10: SAVING ALL RESULTS")
    print("="*50)
    
    # Save holdout comparison table
    evaluator.save_results('outputs/results/model_comparison.csv')
    
    # =========================================================================
    # Final Summary
    # =========================================================================
    print("\n" + "="*70)
    print("[OK] COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
    print("="*70)
    
    # K-fold best
    kfold_best = max(kfold_summary.items(), key=lambda x: x[1]['Accuracy_mean'])
    
    print(f"\n🔬 RESEARCH PAPER RESULTS:")
    print(f"   ─────────────────────────────────────────")
    print(f"   Features selected (hybrid):  {len(selected_names)} / {len(feature_names)}")
    print(f"   Feature selection strategy:  {feature_selector.selection_results.get('strategy', 'N/A')}")
    print(f"   Cross-validation:            Stratified {n_folds}-Fold")
    print(f"   Best Model (K-Fold):         {kfold_best[0]}")
    print(f"   Best Accuracy (K-Fold):      {kfold_best[1]['Accuracy']}")
    print(f"   Best ROC-AUC (K-Fold):       {kfold_best[1]['ROC-AUC']}")
    
    if stat_report.get('friedman'):
        fr = stat_report['friedman']
        print(f"   Friedman p-value:            {fr['p_value']:.6f} ({'Significant' if fr['significant'] else 'Not significant'})")
    
    if stat_report.get('nemenyi'):
        print(f"   Nemenyi CD:                  {stat_report['nemenyi']['cd']:.4f}")
    
    print(f"\n[FILE] All outputs saved in:")
    print(f"   - outputs/figures/  (visualizations + SHAP plots)")
    print(f"   - outputs/results/  (CSV files + statistical tests)")
    print("="*70 + "\n")
    
    return {
        'trained_models': trained_models,
        'evaluator': evaluator,
        'kfold_evaluator': kfold_evaluator,
        'comparison': comparison_df,
        'feature_selector': feature_selector,
        'stat_report': stat_report,
        'kfold_summary': kfold_summary,
        'best_model': (best_model_name, trained_models.get(best_model_name)),
    }


def main():
    """Main entry point."""
    import argparse
    
    # Resolve project root (directory containing this script)
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)
    
    # Parse optional CLI arguments
    parser = argparse.ArgumentParser(description='Dropout Prediction Pipeline')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to dataset CSV file')
    parser.add_argument('--folds', type=int, default=10,
                        help='Number of cross-validation folds')
    parser.add_argument('--sampling', type=str, default='smote',
                        choices=['smote', 'adasyn', 'borderline'],
                        help='Sampling method for class imbalance')
    parser.add_argument('--top-k', type=int, default=15,
                        help='Number of top features per method')
    args = parser.parse_args()
    
    # Determine dataset path
    data_path = args.data
    if data_path is None:
        # Search common locations (relative to project root)
        data_paths = [
            os.path.join(project_root, 'data', 'students_dropout.csv'),
            os.path.join(project_root, 'data', 'data.csv'),
            os.path.join(project_root, 'data', 'dataset.csv'),
            os.path.join(project_root, 'data.csv'),  # root-level fallback
        ]
        
        for path in data_paths:
            if os.path.exists(path):
                data_path = path
                break
    
    # Run the complete pipeline
    results = run_pipeline(
        data_path=data_path,
        sampling_method=args.sampling,
        n_folds=args.folds,
        top_k_features=args.top_k
    )
    
    return results


if __name__ == "__main__":
    main()
