"""
Model Evaluation Module
Handles model evaluation, comparison, and metrics calculation.
"""

import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """Handles model evaluation and comparison."""
    
    def __init__(self):
        self.results = {}
        self.confusion_matrices = {}
        self.roc_data = {}
    
    def evaluate_model(self, model, model_name, X_test, y_test, class_names=None):
        """
        Evaluate a single model.
        
        Parameters:
        -----------
        model : sklearn estimator
            Trained model
        model_name : str
            Name of the model
        X_test : array-like
            Test features
        y_test : array-like
            Test target
        class_names : list
            Names of classes
            
        Returns:
        --------
        dict : Evaluation metrics
        """
        # Get predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, average='weighted', zero_division=0)
        }
        
        # Calculate ROC-AUC for multiclass
        try:
            if hasattr(model, 'predict_proba'):
                y_proba = model.predict_proba(X_test)
                n_classes = len(np.unique(y_test))
                
                if n_classes == 2:
                    metrics['ROC-AUC'] = roc_auc_score(y_test, y_proba[:, 1])
                else:
                    y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
                    metrics['ROC-AUC'] = roc_auc_score(y_test_bin, y_proba, multi_class='ovr', average='weighted')
                
                # Store ROC data for plotting
                self.roc_data[model_name] = {
                    'y_test': y_test,
                    'y_proba': y_proba,
                    'classes': np.unique(y_test)
                }
        except Exception as e:
            metrics['ROC-AUC'] = None
        
        # Store confusion matrix
        self.confusion_matrices[model_name] = confusion_matrix(y_test, y_pred)
        
        # Store results
        self.results[model_name] = metrics
        
        return metrics
    
    def evaluate_all_models(self, trained_models, X_test, y_test, class_names=None):
        """
        Evaluate all trained models.
        
        Parameters:
        -----------
        trained_models : dict
            Dictionary of model name -> trained estimator
        X_test : array-like
            Test features
        y_test : array-like
            Test target
        class_names : list
            Names of classes
            
        Returns:
        --------
        pd.DataFrame : Comparison table
        """
        print("\n" + "="*50)
        print("📊 EVALUATING ALL MODELS")
        print("="*50)
        
        for name, model in trained_models.items():
            print(f"Evaluating {name}...", end=" ")
            try:
                self.evaluate_model(model, name, X_test, y_test, class_names)
                print(f"✓ Accuracy: {self.results[name]['Accuracy']:.4f}")
            except Exception as e:
                print(f"✗ Error: {e}")
        
        return self.get_comparison_table()
    
    def get_comparison_table(self):
        """
        Get comparison table of all models.
        
        Returns:
        --------
        pd.DataFrame : Comparison table sorted by accuracy
        """
        if not self.results:
            print("No results to compare. Run evaluate_all_models first.")
            return None
        
        df = pd.DataFrame(self.results).T
        df = df.round(4)
        df = df.sort_values('Accuracy', ascending=False)
        
        return df
    
    def get_best_model(self, metric='Accuracy'):
        """
        Get the best performing model.
        
        Parameters:
        -----------
        metric : str
            Metric to use for comparison
            
        Returns:
        --------
        tuple : (model_name, score)
        """
        if not self.results:
            return None, None
        
        best_name = None
        best_score = -1
        
        for name, metrics in self.results.items():
            if metrics.get(metric) and metrics[metric] > best_score:
                best_score = metrics[metric]
                best_name = name
        
        return best_name, best_score
    
    def print_classification_report(self, model, model_name, X_test, y_test, class_names=None):
        """
        Print detailed classification report for a model.
        
        Parameters:
        -----------
        model : sklearn estimator
            Trained model
        model_name : str
            Name of the model
        X_test : array-like
            Test features
        y_test : array-like
            Test target
        class_names : list
            Names of classes
        """
        y_pred = model.predict(X_test)
        
        print(f"\n{'='*50}")
        print(f"📋 CLASSIFICATION REPORT: {model_name}")
        print("="*50)
        print(classification_report(y_test, y_pred, target_names=class_names))
    
    def print_summary(self):
        """Print a summary of all evaluations."""
        if not self.results:
            print("No results available.")
            return
        
        print("\n" + "="*60)
        print("🏆 MODEL COMPARISON SUMMARY")
        print("="*60)
        
        df = self.get_comparison_table()
        print(df.to_string())
        
        best_name, best_score = self.get_best_model()
        
        print("\n" + "-"*60)
        print(f"🥇 BEST MODEL: {best_name}")
        print(f"   Accuracy: {best_score:.4f} ({best_score*100:.2f}%)")
        print("-"*60)
        
        return df
    
    def save_results(self, filepath):
        """
        Save results to CSV file.
        
        Parameters:
        -----------
        filepath : str
            Path to save the results
        """
        df = self.get_comparison_table()
        if df is not None:
            df.to_csv(filepath)
            print(f"✓ Results saved to {filepath}")
    
    def get_confusion_matrix(self, model_name):
        """
        Get confusion matrix for a model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model
            
        Returns:
        --------
        np.array : Confusion matrix
        """
        return self.confusion_matrices.get(model_name)


class KFoldEvaluator:
    """
    Stratified K-Fold Cross-Validation Evaluator.
    
    Applies SMOTE inside each fold to prevent data leakage.
    Collects per-fold metrics required for Friedman statistical test.
    """
    
    def __init__(self, n_splits=10, random_state=42):
        """
        Parameters
        ----------
        n_splits : int
            Number of cross-validation folds
        random_state : int
            Random state for reproducibility
        """
        self.n_splits = n_splits
        self.random_state = random_state
        self.fold_results = None  # DataFrame: rows=folds, cols=models
        self.mean_results = None
        self.std_results = None
    
    def evaluate_kfold(self, models_dict, X, y, sampling_method='smote'):
        """
        Run stratified k-fold cross-validation for all models.
        
        SMOTE is applied INSIDE each fold to prevent data leakage.
        
        Parameters
        ----------
        models_dict : dict
            Dictionary of {model_name: model_instance}
        X : array-like
            Feature matrix
        y : array-like
            Target vector
        sampling_method : str
            Sampling method: 'smote', 'adasyn', 'borderline'
            
        Returns
        -------
        fold_accuracy_df : pd.DataFrame
            Per-fold accuracy for each model (needed for Friedman test)
        summary_df : pd.DataFrame
            Mean ± std for all metrics
        """
        from sklearn.model_selection import StratifiedKFold
        from sklearn.preprocessing import StandardScaler
        from sklearn.base import clone
        
        # Try importing SMOTE
        try:
            from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
            smote_available = True
        except ImportError:
            smote_available = False
        
        skf = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )
        
        print("\n" + "="*60)
        print(f"📊 STRATIFIED {self.n_splits}-FOLD CROSS-VALIDATION")
        print("="*60)
        print(f"  Sampling method: {sampling_method.upper()}")
        print(f"  SMOTE applied INSIDE each fold (no data leakage)")
        
        # Ensure X and y are numpy arrays
        if isinstance(X, pd.DataFrame):
            X = X.values
        if isinstance(y, pd.Series):
            y = y.values
        y = np.array(y)
        
        # Storage for per-fold metrics
        model_names = list(models_dict.keys())
        fold_accuracy = {name: [] for name in model_names}
        fold_precision = {name: [] for name in model_names}
        fold_recall = {name: [] for name in model_names}
        fold_f1 = {name: [] for name in model_names}
        fold_roc_auc = {name: [] for name in model_names}
        
        for fold_idx, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            print(f"\n  --- Fold {fold_idx + 1}/{self.n_splits} ---")
            
            X_train_fold, X_test_fold = X[train_idx], X[test_idx]
            y_train_fold, y_test_fold = y[train_idx], y[test_idx]
            
            # Scale features inside fold
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_fold)
            X_test_scaled = scaler.transform(X_test_fold)
            
            # Apply SMOTE inside fold
            if smote_available:
                try:
                    if sampling_method == 'smote':
                        sampler = SMOTE(random_state=self.random_state)
                    elif sampling_method == 'adasyn':
                        sampler = ADASYN(random_state=self.random_state)
                    elif sampling_method == 'borderline':
                        sampler = BorderlineSMOTE(random_state=self.random_state)
                    else:
                        sampler = SMOTE(random_state=self.random_state)
                    
                    X_train_resampled, y_train_resampled = sampler.fit_resample(
                        X_train_scaled, y_train_fold
                    )
                except Exception:
                    X_train_resampled, y_train_resampled = X_train_scaled, y_train_fold
            else:
                X_train_resampled, y_train_resampled = X_train_scaled, y_train_fold
            
            # Train and evaluate each model on this fold
            for name in model_names:
                try:
                    model = clone(models_dict[name])
                    model.fit(X_train_resampled, y_train_resampled)
                    
                    y_pred = model.predict(X_test_scaled)
                    
                    acc = accuracy_score(y_test_fold, y_pred)
                    prec = precision_score(y_test_fold, y_pred, average='weighted', zero_division=0)
                    rec = recall_score(y_test_fold, y_pred, average='weighted', zero_division=0)
                    f1 = f1_score(y_test_fold, y_pred, average='weighted', zero_division=0)
                    
                    fold_accuracy[name].append(acc)
                    fold_precision[name].append(prec)
                    fold_recall[name].append(rec)
                    fold_f1[name].append(f1)
                    
                    # ROC-AUC
                    try:
                        if hasattr(model, 'predict_proba'):
                            y_proba = model.predict_proba(X_test_scaled)
                            n_classes = len(np.unique(y_test_fold))
                            if n_classes == 2:
                                roc = roc_auc_score(y_test_fold, y_proba[:, 1])
                            else:
                                from sklearn.preprocessing import label_binarize
                                y_bin = label_binarize(y_test_fold, classes=np.unique(y))
                                roc = roc_auc_score(y_bin, y_proba, multi_class='ovr', average='weighted')
                            fold_roc_auc[name].append(roc)
                        else:
                            fold_roc_auc[name].append(None)
                    except Exception:
                        fold_roc_auc[name].append(None)
                    
                    print(f"    {name}: Acc={acc:.4f}")
                    
                except Exception as e:
                    print(f"    {name}: ERROR - {e}")
                    fold_accuracy[name].append(0)
                    fold_precision[name].append(0)
                    fold_recall[name].append(0)
                    fold_f1[name].append(0)
                    fold_roc_auc[name].append(None)
        
        # Create per-fold accuracy DataFrame (for Friedman test)
        self.fold_results = pd.DataFrame(fold_accuracy)
        
        # Calculate mean ± std for all metrics
        summary_data = {}
        for name in model_names:
            acc_arr = np.array(fold_accuracy[name])
            prec_arr = np.array(fold_precision[name])
            rec_arr = np.array(fold_recall[name])
            f1_arr = np.array(fold_f1[name])
            roc_arr = [v for v in fold_roc_auc[name] if v is not None]
            
            summary_data[name] = {
                'Accuracy': f"{acc_arr.mean():.4f} ± {acc_arr.std():.4f}",
                'Accuracy_mean': acc_arr.mean(),
                'Accuracy_std': acc_arr.std(),
                'Precision': f"{prec_arr.mean():.4f} ± {prec_arr.std():.4f}",
                'Recall': f"{rec_arr.mean():.4f} ± {rec_arr.std():.4f}",
                'F1-Score': f"{f1_arr.mean():.4f} ± {f1_arr.std():.4f}",
                'ROC-AUC': f"{np.mean(roc_arr):.4f} ± {np.std(roc_arr):.4f}" if roc_arr else "N/A"
            }
        
        self.mean_results = summary_data
        
        # Print summary
        print("\n" + "="*60)
        print("🏆 K-FOLD CROSS-VALIDATION SUMMARY")
        print("="*60)
        
        # Sort by mean accuracy
        sorted_models = sorted(
            summary_data.items(), 
            key=lambda x: x[1]['Accuracy_mean'], 
            reverse=True
        )
        
        print(f"\n  {'Model':<25} {'Accuracy':<20} {'F1-Score':<20} {'ROC-AUC':<20}")
        print(f"  {'-'*85}")
        for name, metrics in sorted_models:
            print(f"  {name:<25} {metrics['Accuracy']:<20} {metrics['F1-Score']:<20} {metrics['ROC-AUC']:<20}")
        
        best_name = sorted_models[0][0]
        best_acc = sorted_models[0][1]['Accuracy_mean']
        print(f"\n  🥇 BEST: {best_name} with {best_acc:.4f} mean accuracy")
        
        return self.fold_results, summary_data
    
    def get_fold_results(self):
        """Get the per-fold accuracy DataFrame."""
        return self.fold_results
    
    def save_fold_results(self, filepath='outputs/results/kfold_results.csv'):
        """Save per-fold results to CSV."""
        if self.fold_results is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            self.fold_results.to_csv(filepath, index_label='Fold')
            print(f"  ✓ K-fold results saved to {filepath}")
    
    def save_summary(self, filepath='outputs/results/kfold_summary.csv'):
        """Save summary results to CSV."""
        if self.mean_results is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            summary_rows = []
            for name, metrics in self.mean_results.items():
                summary_rows.append({
                    'Model': name,
                    'Accuracy': metrics['Accuracy'],
                    'Precision': metrics['Precision'],
                    'Recall': metrics['Recall'],
                    'F1-Score': metrics['F1-Score'],
                    'ROC-AUC': metrics['ROC-AUC']
                })
            df = pd.DataFrame(summary_rows)
            df.to_csv(filepath, index=False)
            print(f"  ✓ Summary saved to {filepath}")


def compare_sampling_methods(X_train, y_train, X_test, y_test, preprocessor, classifiers):
    """
    Compare different sampling methods.
    
    Parameters:
    -----------
    X_train, y_train : Training data
    X_test, y_test : Test data
    preprocessor : DataPreprocessor instance
    classifiers : DropoutClassifiers instance
    
    Returns:
    --------
    pd.DataFrame : Comparison of sampling methods
    """
    sampling_methods = ['smote', 'adasyn', 'borderline']
    results = {}
    
    print("\n" + "="*60)
    print("📊 COMPARING SAMPLING METHODS")
    print("="*60)
    
    for method in sampling_methods:
        print(f"\n--- Testing {method.upper()} ---")
        
        try:
            # Apply sampling
            X_resampled, y_resampled = preprocessor.apply_sampling(X_train, y_train, method)
            
            # Train XGBoost (representative model)
            model = classifiers.get_model('XGBoost')
            model.fit(X_resampled, y_resampled)
            
            # Evaluate
            y_pred = model.predict(X_test)
            
            results[method.upper()] = {
                'Accuracy': accuracy_score(y_test, y_pred),
                'F1-Score': f1_score(y_test, y_pred, average='weighted'),
                'Precision': precision_score(y_test, y_pred, average='weighted'),
                'Recall': recall_score(y_test, y_pred, average='weighted')
            }
            
            print(f"  Accuracy: {results[method.upper()]['Accuracy']:.4f}")
            
        except Exception as e:
            print(f"  Error with {method}: {e}")
    
    df = pd.DataFrame(results).T.round(4)
    print("\n" + df.to_string())
    
    return df


if __name__ == "__main__":
    # Test the module
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    
    # Create dummy data
    X, y = make_classification(
        n_samples=500, n_features=20, n_informative=10,
        n_classes=3, random_state=42
    )
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train models
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42).fit(X_train, y_train)
    }
    
    # Evaluate
    evaluator = ModelEvaluator()
    comparison = evaluator.evaluate_all_models(models, X_test, y_test)
    
    # Print summary
    evaluator.print_summary()
    
    print("\n✓ Evaluation module test complete!")
