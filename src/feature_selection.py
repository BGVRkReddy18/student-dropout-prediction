"""
Hybrid Feature Selection Module
Implements a novel multi-stage feature selection framework combining
filter and embedded methods for improved dropout prediction.

Methods:
    Filter:   Chi-Square Test, Mutual Information
    Embedded: LASSO (L1 Regularization), Random Forest Importance
    Hybrid:   Intersection/Union of top-K features from all methods
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.feature_selection import (
    chi2, mutual_info_classif, SelectKBest
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MinMaxScaler
import os
import warnings
warnings.filterwarnings('ignore')


class HybridFeatureSelector:
    """
    Novel Hybrid Feature Selection combining filter and embedded methods.
    
    This is the primary novelty contribution of the paper.
    Uses the intersection of features selected by multiple independent
    methods to identify the most robust predictors.
    """
    
    def __init__(self, top_k=15, min_features=10, random_state=42):
        """
        Parameters
        ----------
        top_k : int
            Number of top features to select from each method
        min_features : int
            Minimum number of features to retain (uses union if intersection is too small)
        random_state : int
            Random state for reproducibility
        """
        self.top_k = top_k
        self.min_features = min_features
        self.random_state = random_state
        self.selection_results = {}
        self.selected_features = None
        self.feature_names = None
        self.method_rankings = {}
    
    def _chi_square_selection(self, X, y):
        """
        Filter Method 1: Chi-Square Test
        
        Measures dependence between feature and target.
        Higher chi2 score = more informative feature.
        Requires non-negative features, so MinMax scaling is applied.
        """
        # Chi-square requires non-negative values
        scaler = MinMaxScaler()
        X_scaled = scaler.fit_transform(X)
        
        selector = SelectKBest(chi2, k=min(self.top_k, X.shape[1]))
        selector.fit(X_scaled, y)
        
        scores = selector.scores_
        # Handle NaN scores
        scores = np.nan_to_num(scores, nan=0.0)
        
        ranked_indices = np.argsort(scores)[::-1]
        top_features = set(ranked_indices[:self.top_k])
        
        self.method_rankings['Chi-Square'] = {
            'scores': scores,
            'ranked_indices': ranked_indices,
            'top_features': top_features
        }
        
        print(f"  ✓ Chi-Square: selected {len(top_features)} features")
        return top_features
    
    def _mutual_info_selection(self, X, y):
        """
        Filter Method 2: Mutual Information
        
        Measures mutual dependence between feature and target.
        Non-parametric, captures non-linear relationships.
        """
        mi_scores = mutual_info_classif(
            X, y, random_state=self.random_state, n_neighbors=5
        )
        mi_scores = np.nan_to_num(mi_scores, nan=0.0)
        
        ranked_indices = np.argsort(mi_scores)[::-1]
        top_features = set(ranked_indices[:self.top_k])
        
        self.method_rankings['Mutual Information'] = {
            'scores': mi_scores,
            'ranked_indices': ranked_indices,
            'top_features': top_features
        }
        
        print(f"  ✓ Mutual Information: selected {len(top_features)} features")
        return top_features
    
    def _lasso_selection(self, X, y):
        """
        Embedded Method 1: LASSO (L1 Regularization)
        
        Logistic Regression with L1 penalty drives irrelevant
        feature coefficients to zero.
        """
        lasso = LogisticRegression(
            penalty='l1', solver='saga', max_iter=2000,
            random_state=self.random_state, C=1.0,
        )  # multinomial is the default for multiclass (multi_class was removed in scikit-learn 1.8)
        lasso.fit(X, y)
        
        # For multi-class, take mean absolute coefficient across classes
        importances = np.mean(np.abs(lasso.coef_), axis=0)
        importances = np.nan_to_num(importances, nan=0.0)
        
        ranked_indices = np.argsort(importances)[::-1]
        
        # Select features with non-zero coefficients (up to top_k)
        nonzero_mask = importances > 0
        if np.sum(nonzero_mask) >= self.top_k:
            top_features = set(ranked_indices[:self.top_k])
        else:
            top_features = set(np.where(nonzero_mask)[0])
            # If too few non-zero, take top_k anyway
            if len(top_features) < self.min_features:
                top_features = set(ranked_indices[:self.top_k])
        
        self.method_rankings['LASSO'] = {
            'scores': importances,
            'ranked_indices': ranked_indices,
            'top_features': top_features
        }
        
        print(f"  ✓ LASSO (L1): selected {len(top_features)} features")
        return top_features
    
    def _random_forest_selection(self, X, y):
        """
        Embedded Method 2: Random Forest Feature Importance
        
        Uses Gini impurity-based feature importance from an
        ensemble of decision trees.
        """
        rf = RandomForestClassifier(
            n_estimators=100, random_state=self.random_state,
            max_depth=15, n_jobs=-1
        )
        rf.fit(X, y)
        
        importances = rf.feature_importances_
        importances = np.nan_to_num(importances, nan=0.0)
        
        ranked_indices = np.argsort(importances)[::-1]
        top_features = set(ranked_indices[:self.top_k])
        
        self.method_rankings['Random Forest'] = {
            'scores': importances,
            'ranked_indices': ranked_indices,
            'top_features': top_features
        }
        
        print(f"  ✓ Random Forest: selected {len(top_features)} features")
        return top_features
    
    def select_features(self, X, y, feature_names=None):
        """
        Run the complete hybrid feature selection pipeline.
        
        Strategy:
        1. Run all 4 methods independently
        2. Take INTERSECTION of features chosen by all methods
        3. If intersection is too small (< min_features), use UNION
           ranked by number of methods that selected each feature
        
        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Feature matrix
        y : array-like of shape (n_samples,)
            Target vector
        feature_names : list, optional
            Names of features
            
        Returns
        -------
        selected_indices : list
            Indices of selected features
        selected_names : list
            Names of selected features
        """
        if feature_names is None:
            feature_names = [f'Feature_{i}' for i in range(X.shape[1])]
        
        self.feature_names = feature_names
        
        # Convert to numpy array if DataFrame
        if isinstance(X, pd.DataFrame):
            X_arr = X.values
        else:
            X_arr = np.array(X)
        
        print("\n" + "="*50)
        print("🔬 HYBRID FEATURE SELECTION")
        print("="*50)
        print(f"  Original features: {X_arr.shape[1]}")
        print(f"  Target top-K per method: {self.top_k}")
        print()
        
        # Run all 4 methods
        print("  [Filter Methods]")
        chi2_features = self._chi_square_selection(X_arr, y)
        mi_features = self._mutual_info_selection(X_arr, y)
        
        print("  [Embedded Methods]")
        lasso_features = self._lasso_selection(X_arr, y)
        rf_features = self._random_forest_selection(X_arr, y)
        
        # Hybrid combination
        all_sets = [chi2_features, mi_features, lasso_features, rf_features]
        method_names = ['Chi-Square', 'Mutual Information', 'LASSO', 'Random Forest']
        
        # Step 1: Try intersection
        intersection = chi2_features & mi_features & lasso_features & rf_features
        
        print(f"\n  [Hybrid Combination]")
        print(f"  Intersection (all 4 methods): {len(intersection)} features")
        
        if len(intersection) >= self.min_features:
            selected_indices = sorted(intersection)
            strategy = "intersection"
        else:
            # Step 2: Rank by vote count (how many methods selected each feature)
            vote_count = {}
            for feature_set in all_sets:
                for idx in feature_set:
                    vote_count[idx] = vote_count.get(idx, 0) + 1
            
            # Sort by votes (desc), then by average rank
            sorted_by_votes = sorted(
                vote_count.items(),
                key=lambda x: (-x[1], x[0])
            )
            
            # Take features with >= 2 votes, or top min_features
            selected_indices = []
            for idx, votes in sorted_by_votes:
                if votes >= 2 or len(selected_indices) < self.min_features:
                    selected_indices.append(idx)
            
            selected_indices = sorted(selected_indices[:max(self.min_features, self.top_k)])
            strategy = "vote-based union"
        
        selected_names = [feature_names[i] for i in selected_indices]
        
        self.selected_features = selected_indices
        self.selection_results = {
            'strategy': strategy,
            'n_original': X_arr.shape[1],
            'n_selected': len(selected_indices),
            'selected_indices': selected_indices,
            'selected_names': selected_names,
            'method_sets': {name: s for name, s in zip(method_names, all_sets)}
        }
        
        print(f"  Strategy used: {strategy}")
        print(f"  ✓ Selected {len(selected_indices)} / {X_arr.shape[1]} features")
        print(f"\n  Selected features:")
        for i, name in enumerate(selected_names):
            print(f"    {i+1:2d}. {name}")
        
        return selected_indices, selected_names
    
    def transform(self, X):
        """
        Transform data to keep only selected features.
        
        Parameters
        ----------
        X : array-like
            Feature matrix
            
        Returns
        -------
        X_selected : array-like
            Reduced feature matrix
        """
        if self.selected_features is None:
            raise ValueError("Call select_features() first.")
        
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.selected_features]
        else:
            return np.array(X)[:, self.selected_features]
    
    def get_feature_votes(self):
        """
        Get a DataFrame showing which methods selected which features.
        
        Returns
        -------
        pd.DataFrame : Vote table with methods as columns
        """
        if not self.method_rankings:
            return None
        
        vote_data = {}
        for method_name, info in self.method_rankings.items():
            vote_data[method_name] = [
                1 if i in info['top_features'] else 0
                for i in range(len(self.feature_names))
            ]
        
        df = pd.DataFrame(vote_data, index=self.feature_names)
        df['Total Votes'] = df.sum(axis=1)
        df = df.sort_values('Total Votes', ascending=False)
        
        return df
    
    def plot_feature_selection_summary(self, output_dir='outputs/figures'):
        """
        Generate visualization of the hybrid feature selection results.
        
        Creates:
        1. Method agreement heatmap
        2. Feature importance comparison across methods
        """
        if not self.method_rankings:
            print("⚠ No selection results to plot. Run select_features() first.")
            return
        
        os.makedirs(output_dir, exist_ok=True)
        
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        
        # --- Plot 1: Normalized scores comparison ---
        ax1 = axes[0]
        methods = list(self.method_rankings.keys())
        n_features = len(self.feature_names)
        
        # Normalize scores to [0, 1] for comparison
        score_matrix = np.zeros((n_features, len(methods)))
        for j, method in enumerate(methods):
            scores = self.method_rankings[method]['scores']
            if scores.max() > 0:
                score_matrix[:, j] = scores / scores.max()
        
        # Show top features by average normalized score
        avg_scores = score_matrix.mean(axis=1)
        top_idx = np.argsort(avg_scores)[::-1][:20]
        
        x = np.arange(len(top_idx))
        width = 0.2
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
        
        for j, method in enumerate(methods):
            ax1.barh(
                x + j * width,
                score_matrix[top_idx, j],
                width, label=method, color=colors[j], alpha=0.85
            )
        
        ax1.set_yticks(x + width * 1.5)
        ax1.set_yticklabels([self.feature_names[i] for i in top_idx], fontsize=8)
        ax1.set_xlabel('Normalized Importance Score', fontsize=11)
        ax1.set_title('Feature Importance by Method (Top 20)', fontsize=13, fontweight='bold')
        ax1.legend(fontsize=9, loc='lower right')
        ax1.invert_yaxis()
        
        # --- Plot 2: Vote count per feature ---
        ax2 = axes[1]
        vote_df = self.get_feature_votes()
        if vote_df is not None:
            top_vote_df = vote_df.head(20)
            
            colors_bar = ['#27ae60' if name in self.selection_results.get('selected_names', [])
                         else '#bdc3c7' for name in top_vote_df.index]
            
            ax2.barh(
                range(len(top_vote_df)),
                top_vote_df['Total Votes'],
                color=colors_bar, edgecolor='black', linewidth=0.5
            )
            ax2.set_yticks(range(len(top_vote_df)))
            ax2.set_yticklabels(top_vote_df.index, fontsize=8)
            ax2.set_xlabel('Number of Methods Selecting Feature', fontsize=11)
            ax2.set_title('Feature Selection Agreement (Top 20)', fontsize=13, fontweight='bold')
            ax2.set_xticks([0, 1, 2, 3, 4])
            ax2.axvline(x=2, color='red', linestyle='--', alpha=0.5, label='Threshold (≥2)')
            ax2.legend(fontsize=9)
            ax2.invert_yaxis()
            
            # Add legend for colors
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='#27ae60', label='Selected'),
                Patch(facecolor='#bdc3c7', label='Not Selected')
            ]
            ax2.legend(handles=legend_elements, loc='lower right', fontsize=9)
        
        plt.suptitle('Hybrid Feature Selection Analysis', fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        filepath = os.path.join(output_dir, 'hybrid_feature_selection.png')
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"  ✓ Saved: {filepath}")
        plt.close()


if __name__ == "__main__":
    from sklearn.datasets import make_classification
    
    # Create test data
    X, y = make_classification(
        n_samples=500, n_features=30, n_informative=10,
        n_classes=3, random_state=42
    )
    feature_names = [f'Feature_{i}' for i in range(30)]
    
    selector = HybridFeatureSelector(top_k=10, min_features=8)
    indices, names = selector.select_features(X, y, feature_names)
    
    X_selected = selector.transform(X)
    print(f"\nReduced shape: {X_selected.shape}")
    
    selector.plot_feature_selection_summary()
    
    vote_table = selector.get_feature_votes()
    print("\nVote Table (top 10):")
    print(vote_table.head(10))
    
    print("\n✓ Feature selection module test complete!")
