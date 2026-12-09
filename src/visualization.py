"""
Visualization Module
Creates all plots and visualizations for dropout prediction analysis.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize
import os
import warnings
warnings.filterwarnings('ignore')

# Set style — handle different matplotlib versions
try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    try:
        plt.style.use('seaborn-whitegrid')
    except OSError:
        plt.style.use('ggplot')  # safe fallback
sns.set_palette("husl")


class Visualizer:
    """Handles all visualization tasks."""
    
    def __init__(self, output_dir='outputs/figures'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Color palette
        self.colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12',
                       '#1abc9c', '#e67e22', '#34495e', '#95a5a6']
    
    def plot_target_distribution(self, y, class_names=None, title='Target Distribution', save=True):
        """
        Plot distribution of target classes.
        
        Parameters:
        -----------
        y : array-like
            Target variable
        class_names : list
            Names of classes
        title : str
            Plot title
        save : bool
            Whether to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        unique, counts = np.unique(y, return_counts=True)
        if class_names:
            labels = class_names
        else:
            labels = [str(u) for u in unique]
        
        ax1 = axes[0]
        bars = ax1.bar(labels, counts, color=self.colors[:len(unique)], edgecolor='black')
        ax1.set_xlabel('Class', fontsize=12)
        ax1.set_ylabel('Count', fontsize=12)
        ax1.set_title(f'{title} - Bar Chart', fontsize=14, fontweight='bold')
        
        # Add count labels
        for bar, count in zip(bars, counts):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                    str(count), ha='center', va='bottom', fontsize=11)
        
        # Pie chart
        ax2 = axes[1]
        ax2.pie(counts, labels=labels, autopct='%1.1f%%', colors=self.colors[:len(unique)],
                explode=[0.05]*len(unique), shadow=True, startangle=90)
        ax2.set_title(f'{title} - Pie Chart', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'target_distribution.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()
    
    def plot_feature_importance(self, model, feature_names, model_name='Model', top_n=15, save=True):
        """
        Plot feature importance.
        
        Parameters:
        -----------
        model : sklearn estimator
            Trained model with feature_importances_
        feature_names : list
            Names of features
        model_name : str
            Name of the model
        top_n : int
            Number of top features to show
        save : bool
            Whether to save the plot
        """
        if not hasattr(model, 'feature_importances_'):
            print(f"⚠ Model {model_name} doesn't have feature_importances_")
            return
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Horizontal bar chart
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, top_n))
        ax.barh(range(top_n), importances[indices][::-1], color=colors, edgecolor='black')
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([feature_names[i] for i in indices][::-1], fontsize=10)
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(f'Top {top_n} Feature Importance - {model_name}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, f'feature_importance_{model_name.lower().replace(" ", "_")}.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names=None, model_name='Model', save=True):
        """
        Plot confusion matrix.
        
        Parameters:
        -----------
        y_true : array-like
            True labels
        y_pred : array-like
            Predicted labels
        class_names : list
            Names of classes
        model_name : str
            Name of the model
        save : bool
            Whether to save the plot
        """
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=class_names, yticklabels=class_names,
                    annot_kws={'size': 14})
        
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, f'confusion_matrix_{model_name.lower().replace(" ", "_")}.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()
    
    def plot_model_comparison(self, results_df, metric='Accuracy', save=True):
        """
        Plot comparison of all models.
        
        Parameters:
        -----------
        results_df : pd.DataFrame
            DataFrame with model results
        metric : str
            Metric to compare
        save : bool
            Whether to save the plot
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        models = results_df.index.tolist()
        scores = results_df[metric].values
        
        # Sort by score
        sorted_idx = np.argsort(scores)[::-1]
        models = [models[i] for i in sorted_idx]
        scores = scores[sorted_idx]
        
        # Color gradient
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(models)))
        
        bars = ax.bar(models, scores, color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels
        for bar, score in zip(bars, scores):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                   f'{score:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel(metric, fontsize=12)
        ax.set_title(f'Model Comparison by {metric}', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.1)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'model_comparison.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()
    
    def plot_all_metrics_comparison(self, results_df, save=True):
        """
        Plot comparison of all metrics for all models.
        
        Parameters:
        -----------
        results_df : pd.DataFrame
            DataFrame with model results
        save : bool
            Whether to save the plot
        """
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        available_metrics = [m for m in metrics if m in results_df.columns]
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for idx, metric in enumerate(available_metrics):
            ax = axes[idx]
            
            models = results_df.index.tolist()
            scores = results_df[metric].values
            
            sorted_idx = np.argsort(scores)[::-1]
            models_sorted = [models[i] for i in sorted_idx]
            scores_sorted = scores[sorted_idx]
            
            colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(models)))
            
            ax.barh(models_sorted[::-1], scores_sorted[::-1], color=colors, edgecolor='black')
            ax.set_xlabel(metric, fontsize=11)
            ax.set_title(metric, fontsize=12, fontweight='bold')
            ax.set_xlim(0, 1)
            
            # Add value labels
            for i, score in enumerate(scores_sorted[::-1]):
                ax.text(score + 0.01, i, f'{score:.3f}', va='center', fontsize=9)
        
        plt.suptitle('Model Performance Comparison - All Metrics', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'all_metrics_comparison.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()
    
    def plot_roc_curves(self, models, X_test, y_test, save=True):
        """
        Plot ROC curves for all models.
        
        Parameters:
        -----------
        models : dict
            Dictionary of model name -> trained model
        X_test : array-like
            Test features
        y_test : array-like
            Test target
        save : bool
            Whether to save the plot
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        n_classes = len(np.unique(y_test))
        
        for idx, (name, model) in enumerate(models.items()):
            try:
                if hasattr(model, 'predict_proba'):
                    y_proba = model.predict_proba(X_test)
                    
                    if n_classes == 2:
                        fpr, tpr, _ = roc_curve(y_test, y_proba[:, 1])
                        roc_auc = auc(fpr, tpr)
                        ax.plot(fpr, tpr, color=self.colors[idx % len(self.colors)],
                               lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
                    else:
                        # For multiclass, plot macro-average ROC
                        y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
                        
                        # Compute ROC for each class
                        fpr_all, tpr_all = [], []
                        for i in range(n_classes):
                            fpr_i, tpr_i, _ = roc_curve(y_test_bin[:, i], y_proba[:, i])
                            fpr_all.append(fpr_i)
                            tpr_all.append(tpr_i)
                        
                        # Macro-average ROC
                        all_fpr = np.unique(np.concatenate(fpr_all))
                        mean_tpr = np.zeros_like(all_fpr)
                        for i in range(n_classes):
                            mean_tpr += np.interp(all_fpr, fpr_all[i], tpr_all[i])
                        mean_tpr /= n_classes
                        roc_auc = auc(all_fpr, mean_tpr)
                        
                        ax.plot(all_fpr, mean_tpr, color=self.colors[idx % len(self.colors)],
                               lw=2, label=f'{name} (AUC = {roc_auc:.3f})')
            except Exception as e:
                print(f"⚠ Could not plot ROC for {name}: {e}")
        
        # Diagonal line
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=9)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'roc_curves.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()
    
    def plot_sampling_comparison(self, sampling_results, save=True):
        """
        Plot comparison of sampling methods.
        
        Parameters:
        -----------
        sampling_results : pd.DataFrame
            Results from different sampling methods
        save : bool
            Whether to save the plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        x = np.arange(len(sampling_results.index))
        width = 0.2
        
        metrics = ['Accuracy', 'F1-Score', 'Precision', 'Recall']
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
        
        for i, metric in enumerate(metrics):
            if metric in sampling_results.columns:
                ax.bar(x + i*width, sampling_results[metric], width, label=metric, color=colors[i])
        
        ax.set_xlabel('Sampling Method', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Comparison of Data Balancing Techniques', fontsize=14, fontweight='bold')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(sampling_results.index)
        ax.legend()
        ax.set_ylim(0, 1.1)
        
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'sampling_comparison.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()
    
    def plot_correlation_heatmap(self, df, top_n=20, save=True):
        """
        Plot correlation heatmap of top features.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with features
        top_n : int
            Number of features to show
        save : bool
            Whether to save the plot
        """
        # Select numeric columns only
        numeric_df = df.select_dtypes(include=[np.number])
        
        if len(numeric_df.columns) > top_n:
            # Select columns with highest variance
            variances = numeric_df.var()
            top_cols = variances.nlargest(top_n).index
            numeric_df = numeric_df[top_cols]
        
        corr = numeric_df.corr()
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        mask = np.triu(np.ones_like(corr, dtype=bool))
        
        sns.heatmap(corr, mask=mask, annot=False, cmap='RdBu_r', center=0,
                    square=True, linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})
        
        ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
        
        plt.xticks(rotation=45, ha='right', fontsize=8)
        plt.yticks(fontsize=8)
        plt.tight_layout()
        
        if save:
            filepath = os.path.join(self.output_dir, 'correlation_heatmap.png')
            plt.savefig(filepath, dpi=600, bbox_inches='tight')
            print(f"✓ Saved: {filepath}")
        
        plt.close()


if __name__ == "__main__":
    # Test the module
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    
    # Create dummy data
    X, y = make_classification(
        n_samples=500, n_features=20, n_informative=10,
        n_classes=3, random_state=42
    )
    
    feature_names = [f'Feature_{i}' for i in range(20)]
    
    # Create visualizer
    viz = Visualizer()
    
    # Test plots
    viz.plot_target_distribution(y, class_names=['Dropout', 'Enrolled', 'Graduate'])
    
    # Train a model
    rf = RandomForestClassifier(random_state=42).fit(X, y)
    viz.plot_feature_importance(rf, feature_names, 'Random Forest')
    
    print("\n✓ Visualization module test complete!")
