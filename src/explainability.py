"""
SHAP Explainability Module
Provides model-agnostic and model-specific explanations for dropout predictions.

Generates:
    - Global feature importance (SHAP bar plot)
    - SHAP summary beeswarm plot
    - Per-student waterfall explanations
    - SHAP dependence plots for top features
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("⚠ SHAP not available. Install with: pip install shap")


class SHAPExplainer:
    """
    SHAP-based model explainability for dropout prediction.
    
    Provides both global (dataset-level) and local (per-student)
    explanations using SHAP values.
    """
    
    def __init__(self, output_dir='outputs/figures'):
        self.output_dir = output_dir
        self.shap_values = None
        self.explainer = None
        self.expected_value = None
        os.makedirs(output_dir, exist_ok=True)
    
    def explain_model(self, model, X_test, feature_names=None, model_name='Model',
                      class_names=None, max_samples=500):
        """
        Generate SHAP explanations for a trained model.
        
        Parameters
        ----------
        model : trained sklearn/xgboost/lightgbm estimator
        X_test : array-like
            Test data to explain
        feature_names : list
            Feature names
        model_name : str
            Name of the model (for titles)
        class_names : list
            Names of target classes
        max_samples : int
            Max samples for SHAP computation (for speed)
        """
        if not SHAP_AVAILABLE:
            print("⚠ SHAP not available. Skipping explainability analysis.")
            return
        
        print("\n" + "="*50)
        print("🔍 SHAP EXPLAINABILITY ANALYSIS")
        print("="*50)
        print(f"  Model: {model_name}")
        
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X_test.shape[1])]
        
        # Subsample for speed if needed
        if X_test.shape[0] > max_samples:
            indices = np.random.RandomState(42).choice(
                X_test.shape[0], max_samples, replace=False
            )
            X_explain = X_test[indices] if isinstance(X_test, np.ndarray) else X_test.iloc[indices]
        else:
            X_explain = X_test
        
        # Convert to numpy if needed
        if isinstance(X_explain, pd.DataFrame):
            X_explain = X_explain.values
        
        # Choose appropriate explainer
        model_type = type(model).__name__
        tree_models = [
            'RandomForestClassifier', 'XGBClassifier', 'LGBMClassifier',
            'DecisionTreeClassifier', 'GradientBoostingClassifier',
            'ExtraTreesClassifier'
        ]
        
        try:
            if model_type in tree_models:
                print(f"  Using TreeExplainer for {model_type}...")
                self.explainer = shap.TreeExplainer(model)
            else:
                print(f"  Using KernelExplainer for {model_type} (may be slower)...")
                # Use a background sample for KernelExplainer
                bg_size = min(100, X_explain.shape[0])
                background = shap.sample(X_explain, bg_size) if hasattr(shap, 'sample') else X_explain[:bg_size]
                self.explainer = shap.KernelExplainer(model.predict_proba, background)
            
            print("  Computing SHAP values...")
            self.shap_values = self.explainer.shap_values(X_explain)
            
            # Generate all plots
            self._plot_summary_bar(X_explain, feature_names, model_name, class_names)
            self._plot_summary_beeswarm(X_explain, feature_names, model_name, class_names)
            self._plot_dependence(X_explain, feature_names, model_name)
            self._plot_waterfall_examples(X_explain, feature_names, model_name, class_names)
            
            print(f"\n  ✓ SHAP analysis complete for {model_name}")
            
        except Exception as e:
            print(f"  ⚠ SHAP analysis failed: {e}")
            print(f"  Trying fallback with simpler explainer...")
            try:
                self._fallback_shap(model, X_explain, feature_names, model_name)
            except Exception as e2:
                print(f"  ⚠ Fallback also failed: {e2}")
    
    def _fallback_shap(self, model, X_explain, feature_names, model_name):
        """Fallback using permutation-based explanation."""
        print("  Using permutation-based feature importance as fallback...")
        from sklearn.inspection import permutation_importance
        
        # Need y for permutation importance - skip if not available
        print("  ⚠ Generating feature importance bar chart instead of SHAP.")
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            
            fig, ax = plt.subplots(figsize=(10, 8))
            sorted_idx = np.argsort(importances)[::-1][:15]
            
            ax.barh(range(len(sorted_idx)), importances[sorted_idx][::-1],
                    color='#3498db', edgecolor='black')
            ax.set_yticks(range(len(sorted_idx)))
            ax.set_yticklabels([feature_names[i] for i in sorted_idx][::-1], fontsize=9)
            ax.set_xlabel('Feature Importance', fontsize=11)
            ax.set_title(f'Feature Importance - {model_name} (Fallback)', fontsize=13, fontweight='bold')
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, 'shap_bar_fallback.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved: {filepath}")
            plt.close()
    
    def _plot_summary_bar(self, X_explain, feature_names, model_name, class_names=None):
        """
        SHAP Bar Plot: Mean |SHAP value| per feature.
        Shows global feature importance.
        """
        try:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            # Handle multiclass: shap_values is a list of arrays
            if isinstance(self.shap_values, list):
                # Average absolute SHAP values across all classes
                mean_shap = np.mean(
                    [np.abs(sv).mean(axis=0) for sv in self.shap_values], axis=0
                )
            else:
                if self.shap_values.ndim == 3:
                    mean_shap = np.mean(
                        [np.abs(self.shap_values[:, :, i]).mean(axis=0) 
                         for i in range(self.shap_values.shape[2])], axis=0
                    )
                else:
                    mean_shap = np.abs(self.shap_values).mean(axis=0)
            
            sorted_idx = np.argsort(mean_shap)[::-1][:15]
            
            colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(sorted_idx)))
            ax.barh(range(len(sorted_idx)), mean_shap[sorted_idx][::-1],
                    color=colors[::-1], edgecolor='black', linewidth=0.5)
            ax.set_yticks(range(len(sorted_idx)))
            ax.set_yticklabels([feature_names[i] for i in sorted_idx][::-1], fontsize=9)
            ax.set_xlabel('Mean |SHAP Value|', fontsize=11)
            ax.set_title(f'SHAP Feature Importance - {model_name}', fontsize=13, fontweight='bold')
            
            plt.tight_layout()
            filepath = os.path.join(self.output_dir, 'shap_bar.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved: {filepath}")
            plt.close()
            
        except Exception as e:
            print(f"  ⚠ Could not generate SHAP bar plot: {e}")
    
    def _plot_summary_beeswarm(self, X_explain, feature_names, model_name, class_names=None):
        """
        SHAP Summary (Beeswarm) Plot.
        Shows feature importance AND direction of effect.
        """
        try:
            fig = plt.figure(figsize=(12, 8))
            
            if isinstance(self.shap_values, list):
                # For multiclass, plot the dropout class (index 0)
                sv = self.shap_values[0]
                title_suffix = " (Dropout Class)"
            else:
                if self.shap_values.ndim == 3:
                    sv = self.shap_values[:, :, 0]
                    title_suffix = " (Dropout Class)"
                else:
                    sv = self.shap_values
                    title_suffix = ""
            
            shap.summary_plot(
                sv, X_explain,
                feature_names=feature_names,
                max_display=15,
                show=False,
                plot_size=None
            )
            plt.title(f'SHAP Summary - {model_name}{title_suffix}', 
                      fontsize=13, fontweight='bold')
            
            plt.tight_layout()
            filepath = os.path.join(self.output_dir, 'shap_summary.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved: {filepath}")
            plt.close()
            
        except Exception as e:
            print(f"  ⚠ Could not generate SHAP summary plot: {e}")
    
    def _plot_dependence(self, X_explain, feature_names, model_name, top_n=3):
        """
        SHAP Dependence Plots for top features.
        Shows how a single feature affects the prediction.
        """
        try:
            if isinstance(self.shap_values, list):
                sv = self.shap_values[0]
            elif self.shap_values.ndim == 3:
                sv = self.shap_values[:, :, 0]
            else:
                sv = self.shap_values
            
            mean_abs = np.abs(sv).mean(axis=0)
            top_indices = np.argsort(mean_abs)[::-1][:top_n]
            
            fig, axes = plt.subplots(1, top_n, figsize=(6*top_n, 5))
            if top_n == 1:
                axes = [axes]
            
            for idx, (ax, feat_idx) in enumerate(zip(axes, top_indices)):
                plt.sca(ax)
                shap.dependence_plot(
                    feat_idx, sv, X_explain,
                    feature_names=feature_names,
                    ax=ax, show=False
                )
                ax.set_title(f'{feature_names[feat_idx]}', fontsize=11, fontweight='bold')
            
            plt.suptitle(f'SHAP Dependence Plots - {model_name}', 
                        fontsize=13, fontweight='bold', y=1.02)
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, 'shap_dependence.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved: {filepath}")
            plt.close()
            
        except Exception as e:
            print(f"  ⚠ Could not generate SHAP dependence plots: {e}")
    
    def _plot_waterfall_examples(self, X_explain, feature_names, model_name, 
                                  class_names=None, n_examples=3):
        """
        SHAP Waterfall Plots for individual students.
        Shows per-student explanation of why the model predicted as it did.
        """
        try:
            if isinstance(self.shap_values, list):
                sv = self.shap_values[0]  # Dropout class
                if hasattr(self.explainer, 'expected_value'):
                    if isinstance(self.explainer.expected_value, (list, np.ndarray)):
                        base_value = self.explainer.expected_value[0]
                    else:
                        base_value = self.explainer.expected_value
                else:
                    base_value = 0
            elif self.shap_values.ndim == 3:
                sv = self.shap_values[:, :, 0]
                if hasattr(self.explainer, 'expected_value'):
                    if isinstance(self.explainer.expected_value, (list, np.ndarray)):
                        base_value = self.explainer.expected_value[0]
                    else:
                        base_value = self.explainer.expected_value
                else:
                    base_value = 0
            else:
                sv = self.shap_values
                base_value = self.explainer.expected_value if hasattr(self.explainer, 'expected_value') else 0
            
            fig, axes = plt.subplots(n_examples, 1, figsize=(12, 5*n_examples))
            if n_examples == 1:
                axes = [axes]
            
            # Pick diverse examples
            example_indices = np.linspace(0, min(len(sv)-1, 100), n_examples, dtype=int)
            
            for i, (ax, ex_idx) in enumerate(zip(axes, example_indices)):
                # Create a manual waterfall-style bar chart
                shap_vals = sv[ex_idx]
                sorted_idx = np.argsort(np.abs(shap_vals))[::-1][:10]
                
                names = [feature_names[j] for j in sorted_idx]
                values = shap_vals[sorted_idx]
                
                colors = ['#e74c3c' if v > 0 else '#3498db' for v in values]
                
                ax.barh(range(len(names)), values, color=colors, edgecolor='black', linewidth=0.5)
                ax.set_yticks(range(len(names)))
                ax.set_yticklabels(names, fontsize=9)
                ax.set_xlabel('SHAP Value (impact on dropout prediction)', fontsize=10)
                ax.set_title(f'Student #{ex_idx+1} - Individual Explanation', fontsize=11, fontweight='bold')
                ax.axvline(x=0, color='black', linewidth=0.8)
                ax.invert_yaxis()
            
            plt.suptitle(f'Per-Student SHAP Explanations - {model_name}', 
                        fontsize=13, fontweight='bold', y=1.01)
            plt.tight_layout()
            
            filepath = os.path.join(self.output_dir, 'shap_waterfall.png')
            plt.savefig(filepath, dpi=300, bbox_inches='tight')
            print(f"  ✓ Saved: {filepath}")
            plt.close()
            
        except Exception as e:
            print(f"  ⚠ Could not generate SHAP waterfall plots: {e}")
    
    def get_top_features(self, n=10):
        """
        Get top N features by mean |SHAP value|.
        
        Returns
        -------
        list of tuples : (feature_name, mean_abs_shap_value)
        """
        if self.shap_values is None:
            return []
        
        if isinstance(self.shap_values, list):
            mean_shap = np.mean([np.abs(sv).mean(axis=0) for sv in self.shap_values], axis=0)
        elif self.shap_values.ndim == 3:
            mean_shap = np.mean(
                [np.abs(self.shap_values[:, :, i]).mean(axis=0) 
                 for i in range(self.shap_values.shape[2])], axis=0
            )
        else:
            mean_shap = np.abs(self.shap_values).mean(axis=0)
        
        sorted_idx = np.argsort(mean_shap)[::-1][:n]
        return [(f'Feature_{i}', mean_shap[i]) for i in sorted_idx]


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    X, y = make_classification(
        n_samples=500, n_features=20, n_informative=10,
        n_classes=3, random_state=42
    )
    feature_names = [f'Feature_{i}' for i in range(20)]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    
    explainer = SHAPExplainer()
    explainer.explain_model(rf, X_test, feature_names, 'Random Forest',
                           class_names=['Dropout', 'Enrolled', 'Graduate'])
    
    print("\n✓ Explainability module test complete!")
