"""
Statistical Comparison Module
Implements Friedman test and Nemenyi post-hoc test for rigorous
statistical comparison of classifier performance.

These tests are critical for research paper publication as they
prove that performance differences are statistically significant.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import os
import warnings
warnings.filterwarnings('ignore')


class StatisticalComparator:
    """
    Statistical comparison of multiple classifiers using
    non-parametric tests recommended by Demsar (2006).
    
    Reference: Demsar, J. (2006). Statistical comparisons of classifiers
    over multiple data sets. JMLR, 7, 1-30.
    """
    
    def __init__(self, output_dir='outputs/figures'):
        self.output_dir = output_dir
        self.fold_results = None
        self.friedman_result = None
        self.nemenyi_result = None
        os.makedirs(output_dir, exist_ok=True)
    
    def set_fold_results(self, fold_results_df):
        """
        Set the per-fold results for statistical analysis.
        
        Parameters
        ----------
        fold_results_df : pd.DataFrame
            DataFrame with columns = model names, rows = fold results
            Each cell contains the accuracy (or other metric) for that
            model on that fold.
        """
        self.fold_results = fold_results_df
        print(f"  ✓ Loaded results: {fold_results_df.shape[0]} folds × {fold_results_df.shape[1]} models")
    
    def friedman_test(self, alpha=0.05):
        """
        Perform the Friedman test.
        
        The Friedman test is a non-parametric equivalent of repeated-measures
        ANOVA. It tests the null hypothesis that all classifiers perform 
        equally across k folds.
        
        Parameters
        ----------
        alpha : float
            Significance level
            
        Returns
        -------
        dict : Test results including statistic, p-value, and conclusion
        """
        if self.fold_results is None:
            raise ValueError("Set fold results first using set_fold_results()")
        
        print("\n" + "="*50)
        print("📊 FRIEDMAN TEST")
        print("="*50)
        
        # Prepare data: each column is a model, each row is a fold
        model_scores = [self.fold_results[col].values for col in self.fold_results.columns]
        
        # Perform Friedman test
        statistic, p_value = stats.friedmanchisquare(*model_scores)
        
        # Calculate average ranks
        n_folds = self.fold_results.shape[0]
        n_models = self.fold_results.shape[1]
        
        ranks = np.zeros((n_folds, n_models))
        for i in range(n_folds):
            row = self.fold_results.iloc[i].values
            # Rank in descending order (higher accuracy = rank 1)
            ranks[i] = stats.rankdata(-row)
        
        avg_ranks = ranks.mean(axis=0)
        
        self.friedman_result = {
            'statistic': statistic,
            'p_value': p_value,
            'alpha': alpha,
            'significant': p_value < alpha,
            'avg_ranks': dict(zip(self.fold_results.columns, avg_ranks)),
            'n_folds': n_folds,
            'n_models': n_models
        }
        
        print(f"  χ² statistic: {statistic:.4f}")
        print(f"  p-value: {p_value:.6f}")
        print(f"  α: {alpha}")
        
        if p_value < alpha:
            print(f"  ✓ SIGNIFICANT: Reject H₀ — classifiers perform differently (p < {alpha})")
            print(f"  → Proceeding with Nemenyi post-hoc test...")
        else:
            print(f"  ✗ NOT SIGNIFICANT: Fail to reject H₀ — no evidence of difference (p ≥ {alpha})")
        
        print(f"\n  Average Ranks (1 = best):")
        sorted_ranks = sorted(self.friedman_result['avg_ranks'].items(), key=lambda x: x[1])
        for rank_pos, (name, rank) in enumerate(sorted_ranks, 1):
            print(f"    {rank_pos}. {name}: {rank:.2f}")
        
        return self.friedman_result
    
    def nemenyi_test(self, alpha=0.05):
        """
        Perform Nemenyi post-hoc test.
        
        After a significant Friedman test, the Nemenyi test identifies
        which pairs of classifiers differ significantly.
        
        Uses Critical Difference (CD) to determine significant differences:
        CD = q_α * sqrt(k(k+1) / (6*N))
        where k = number of classifiers, N = number of folds
        
        Parameters
        ----------
        alpha : float
            Significance level
            
        Returns
        -------
        dict : Pairwise comparison results
        """
        if self.friedman_result is None:
            self.friedman_test(alpha)
        
        print("\n" + "="*50)
        print("📊 NEMENYI POST-HOC TEST")
        print("="*50)
        
        n_models = self.friedman_result['n_models']
        n_folds = self.friedman_result['n_folds']
        avg_ranks = self.friedman_result['avg_ranks']
        model_names = list(avg_ranks.keys())
        
        # Critical values for Nemenyi test (q_α)
        # Table from Demsar (2006) for α = 0.05
        # k = number of groups
        q_alpha_table_005 = {
            2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
            6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102,
            10: 3.164, 11: 3.219, 12: 3.268
        }
        
        q_alpha_table_010 = {
            2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459,
            6: 2.589, 7: 2.693, 8: 2.780, 9: 2.855,
            10: 2.920, 11: 2.978, 12: 3.030
        }
        
        q_table = q_alpha_table_005 if alpha == 0.05 else q_alpha_table_010
        
        if n_models in q_table:
            q_alpha = q_table[n_models]
        else:
            # Approximate using Studentized Range distribution
            q_alpha = 2.569 + 0.1 * (n_models - 4)  # rough approximation
        
        # Critical Difference
        cd = q_alpha * np.sqrt(n_models * (n_models + 1) / (6 * n_folds))
        
        print(f"  Number of classifiers (k): {n_models}")
        print(f"  Number of folds (N): {n_folds}")
        print(f"  q_α ({alpha}): {q_alpha:.4f}")
        print(f"  Critical Difference (CD): {cd:.4f}")
        
        # Pairwise comparisons
        pairwise_results = []
        print(f"\n  Pairwise Comparisons:")
        print(f"  {'Model A':<25} {'Model B':<25} {'|Rank Diff|':<12} {'CD':<8} {'Significant'}")
        print(f"  {'-'*90}")
        
        for i in range(len(model_names)):
            for j in range(i+1, len(model_names)):
                name_a = model_names[i]
                name_b = model_names[j]
                rank_diff = abs(avg_ranks[name_a] - avg_ranks[name_b])
                is_sig = rank_diff > cd
                
                pairwise_results.append({
                    'Model A': name_a,
                    'Model B': name_b,
                    'Rank Diff': rank_diff,
                    'CD': cd,
                    'Significant': is_sig
                })
                
                sig_marker = "✓ YES" if is_sig else "  no"
                print(f"  {name_a:<25} {name_b:<25} {rank_diff:<12.4f} {cd:<8.4f} {sig_marker}")
        
        self.nemenyi_result = {
            'cd': cd,
            'q_alpha': q_alpha,
            'pairwise': pairwise_results,
            'avg_ranks': avg_ranks
        }
        
        return self.nemenyi_result
    
    def plot_critical_difference(self):
        """
        Generate a Critical Difference (CD) diagram.
        
        This is the standard visualization used in ML research papers
        to show statistical comparison of classifiers.
        """
        if self.nemenyi_result is None:
            print("⚠ Run nemenyi_test() first.")
            return
        
        avg_ranks = self.nemenyi_result['avg_ranks']
        cd = self.nemenyi_result['cd']
        
        # Sort models by rank
        sorted_models = sorted(avg_ranks.items(), key=lambda x: x[1])
        model_names = [m[0] for m in sorted_models]
        model_ranks = [m[1] for m in sorted_models]
        n_models = len(model_names)
        
        fig, ax = plt.subplots(figsize=(14, max(4, n_models * 0.6)))
        
        # Draw the rank axis
        min_rank = 1
        max_rank = n_models
        ax.set_xlim(min_rank - 0.5, max_rank + 0.5)
        ax.set_ylim(-0.5, n_models + 1)
        
        # Draw top axis with rank numbers
        ax.hlines(y=n_models + 0.3, xmin=min_rank, xmax=max_rank, 
                  color='black', linewidth=2)
        for r in range(min_rank, max_rank + 1):
            ax.vlines(x=r, ymin=n_models + 0.15, ymax=n_models + 0.45,
                     color='black', linewidth=1.5)
            ax.text(r, n_models + 0.6, str(r), ha='center', va='bottom', fontsize=11)
        
        ax.text((min_rank + max_rank) / 2, n_models + 1.0, 'Average Rank',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        # Draw CD bar at top
        cd_x_start = min_rank
        cd_x_end = min_rank + cd
        y_cd = n_models + 0.8
        
        # Draw models and their ranks
        half = n_models // 2
        left_models = sorted_models[:half]
        right_models = sorted_models[half:]
        
        # Left side (best ranked)
        for i, (name, rank) in enumerate(left_models):
            y_pos = half - i - 0.5
            ax.plot(rank, n_models + 0.3, 'ko', markersize=6)
            ax.hlines(y=y_pos, xmin=min_rank - 0.3, xmax=rank, 
                     color='gray', linewidth=1, linestyle='--')
            ax.vlines(x=rank, ymin=y_pos, ymax=n_models + 0.3,
                     color='gray', linewidth=1, linestyle='--')
            ax.text(min_rank - 0.4, y_pos, f'{name} ({rank:.2f})', 
                   ha='right', va='center', fontsize=10)
        
        # Right side
        for i, (name, rank) in enumerate(right_models):
            y_pos = half - i - 0.5
            ax.plot(rank, n_models + 0.3, 'ko', markersize=6)
            ax.hlines(y=y_pos, xmin=rank, xmax=max_rank + 0.3,
                     color='gray', linewidth=1, linestyle='--')
            ax.vlines(x=rank, ymin=y_pos, ymax=n_models + 0.3,
                     color='gray', linewidth=1, linestyle='--')
            ax.text(max_rank + 0.4, y_pos, f'({rank:.2f}) {name}',
                   ha='left', va='center', fontsize=10)
        
        # Draw CD groups (models that are NOT significantly different)
        pairwise = self.nemenyi_result['pairwise']
        groups = self._find_cd_groups(sorted_models, cd)
        
        group_colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6', '#f39c12']
        for g_idx, group in enumerate(groups):
            if len(group) > 1:
                group_ranks = [avg_ranks[m] for m in group]
                min_r = min(group_ranks)
                max_r = max(group_ranks)
                y_group = -0.2 - g_idx * 0.25
                color = group_colors[g_idx % len(group_colors)]
                ax.hlines(y=y_group, xmin=min_r, xmax=max_r,
                         color=color, linewidth=4, alpha=0.7)
        
        # CD indicator
        ax.annotate('', xy=(cd_x_end, n_models + 0.85), xytext=(cd_x_start, n_models + 0.85),
                    arrowprops=dict(arrowstyle='<->', color='red', lw=2))
        ax.text((cd_x_start + cd_x_end) / 2, n_models + 1.0, f'CD = {cd:.3f}',
                ha='center', va='bottom', fontsize=10, color='red', fontweight='bold')
        
        ax.set_title('Critical Difference Diagram\n(Connected models are NOT significantly different)',
                     fontsize=13, fontweight='bold', pad=20)
        ax.axis('off')
        
        plt.tight_layout()
        filepath = os.path.join(self.output_dir, 'critical_difference.png')
        plt.savefig(filepath, dpi=600, bbox_inches='tight')
        print(f"  ✓ Saved: {filepath}")
        plt.close()
    
    def _find_cd_groups(self, sorted_models, cd):
        """Find groups of models that are not significantly different."""
        groups = []
        used = set()
        
        for i, (name_i, rank_i) in enumerate(sorted_models):
            if name_i in used:
                continue
            group = [name_i]
            for j, (name_j, rank_j) in enumerate(sorted_models):
                if j != i and name_j not in used:
                    if abs(rank_i - rank_j) <= cd:
                        group.append(name_j)
            if len(group) > 1:
                groups.append(group)
                used.update(group)
        
        return groups
    
    def plot_fold_boxplots(self):
        """
        Generate boxplots showing the distribution of scores across folds
        for each model.
        """
        if self.fold_results is None:
            print("⚠ No fold results. Run k-fold evaluation first.")
            return
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        # Sort by median accuracy
        medians = self.fold_results.median().sort_values(ascending=False)
        ordered_cols = medians.index.tolist()
        
        data_to_plot = [self.fold_results[col].values for col in ordered_cols]
        
        bp = ax.boxplot(data_to_plot, patch_artist=True, tick_labels=ordered_cols,
                       widths=0.6, showmeans=True,
                       meanprops=dict(marker='D', markerfacecolor='red', markersize=6))
        
        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(ordered_cols)))
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        
        ax.set_xlabel('Classifier', fontsize=12)
        ax.set_ylabel('Accuracy', fontsize=12)
        ax.set_title('10-Fold Cross-Validation Score Distribution', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1.05)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        filepath = os.path.join(self.output_dir, 'fold_boxplots.png')
        plt.savefig(filepath, dpi=600, bbox_inches='tight')
        print(f"  ✓ Saved: {filepath}")
        plt.close()
    
    def generate_full_report(self, alpha=0.05):
        """
        Run the complete statistical analysis pipeline.
        
        Returns
        -------
        dict : Complete analysis results
        """
        friedman = self.friedman_test(alpha)
        
        if friedman['significant']:
            nemenyi = self.nemenyi_test(alpha)
            self.plot_critical_difference()
        else:
            nemenyi = None
            print("\n  ℹ Skipping Nemenyi test (Friedman was not significant)")
        
        self.plot_fold_boxplots()
        
        return {
            'friedman': friedman,
            'nemenyi': nemenyi
        }
    
    def save_results(self, filepath='outputs/results/statistical_tests.csv'):
        """Save statistical test results to CSV."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        if self.friedman_result:
            results = {
                'Friedman χ²': [self.friedman_result['statistic']],
                'Friedman p-value': [self.friedman_result['p_value']],
                'Significant': [self.friedman_result['significant']],
            }
            
            if self.nemenyi_result:
                results['Critical Difference'] = [self.nemenyi_result['cd']]
            
            df = pd.DataFrame(results)
            df.to_csv(filepath, index=False)
            print(f"  ✓ Statistical results saved to {filepath}")
        
        # Save average ranks
        if self.friedman_result:
            ranks_df = pd.DataFrame(
                list(self.friedman_result['avg_ranks'].items()),
                columns=['Model', 'Average Rank']
            ).sort_values('Average Rank')
            
            ranks_path = filepath.replace('.csv', '_ranks.csv')
            ranks_df.to_csv(ranks_path, index=False)
            print(f"  ✓ Rankings saved to {ranks_path}")


if __name__ == "__main__":
    # Test with simulated k-fold results
    np.random.seed(42)
    
    models = ['Logistic Reg', 'Decision Tree', 'Random Forest', 
              'SVM', 'Naive Bayes', 'KNN', 'XGBoost', 'LightGBM', 'Stacking']
    
    # Simulate 10-fold results
    base_scores = [0.70, 0.68, 0.75, 0.72, 0.65, 0.69, 0.76, 0.76, 0.74]
    
    fold_data = {}
    for name, base in zip(models, base_scores):
        fold_data[name] = base + np.random.normal(0, 0.02, 10)
    
    fold_df = pd.DataFrame(fold_data)
    
    comparator = StatisticalComparator()
    comparator.set_fold_results(fold_df)
    report = comparator.generate_full_report()
    comparator.save_results()
    
    print("\n✓ Statistical comparison module test complete!")
