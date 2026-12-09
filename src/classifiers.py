"""
Classification Models Module
Implements all ML classifiers for dropout prediction.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
import warnings
warnings.filterwarnings('ignore')

# Try importing optional libraries
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except Exception as _e:
    XGBOOST_AVAILABLE = False
    print(f"⚠ XGBoost not available (reason: {type(_e).__name__}). Using GradientBoosting as fallback.")
    print("  → To fix on macOS: brew install libomp")

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except Exception as _e:
    LIGHTGBM_AVAILABLE = False
    print(f"⚠ LightGBM not available (reason: {type(_e).__name__}). Using GradientBoosting as fallback.")
    print("  → To fix on macOS: brew install libomp")


class DropoutClassifiers:
    """Factory class for all classification models."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all classification models."""
        
        # 1. Logistic Regression
        self.models['Logistic Regression'] = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000
        )
        
        # 2. Decision Tree
        self.models['Decision Tree'] = DecisionTreeClassifier(
            random_state=self.random_state,
            max_depth=10,
            min_samples_split=5
        )
        
        # 3. Random Forest
        self.models['Random Forest'] = RandomForestClassifier(
            n_estimators=100,
            random_state=self.random_state,
            max_depth=15,
            n_jobs=-1
        )
        
        # 4. Support Vector Machine
        self.models['SVM'] = SVC(
            random_state=self.random_state,
            kernel='rbf',
            probability=True,
            C=1.0
        )
        
        # 5. Naive Bayes
        self.models['Naive Bayes'] = GaussianNB()
        
        # 6. K-Nearest Neighbors
        self.models['KNN'] = KNeighborsClassifier(
            n_neighbors=5,
            n_jobs=-1
        )
        
        # 7. XGBoost
        if XGBOOST_AVAILABLE:
            self.models['XGBoost'] = XGBClassifier(
                n_estimators=100,
                random_state=self.random_state,
                learning_rate=0.1,
                max_depth=6,
                eval_metric='mlogloss',
                verbosity=0
            )
        else:
            self.models['XGBoost'] = GradientBoostingClassifier(
                n_estimators=100,
                random_state=self.random_state,
                learning_rate=0.1,
                max_depth=6
            )
        
        # 8. LightGBM
        if LIGHTGBM_AVAILABLE:
            self.models['LightGBM'] = LGBMClassifier(
                n_estimators=100,
                random_state=self.random_state,
                learning_rate=0.1,
                max_depth=6,
                verbose=-1
            )
        else:
            self.models['LightGBM'] = GradientBoostingClassifier(
                n_estimators=100,
                random_state=self.random_state,
                learning_rate=0.1,
                max_depth=6
            )
        
        # 9. Stacking Ensemble
        base_estimators = [
            ('rf', RandomForestClassifier(n_estimators=50, random_state=self.random_state)),
            ('dt', DecisionTreeClassifier(random_state=self.random_state, max_depth=8)),
            ('nb', GaussianNB())
        ]
        
        self.models['Stacking Ensemble'] = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(max_iter=1000),
            cv=5,
            n_jobs=-1
        )
        
        print(f"✓ Initialized {len(self.models)} classification models")
    
    def get_model(self, name):
        """
        Get a specific model by name.
        
        Parameters:
        -----------
        name : str
            Name of the model
            
        Returns:
        --------
        estimator : sklearn estimator
        """
        if name in self.models:
            return self.models[name]
        else:
            raise ValueError(f"Model '{name}' not found. Available: {list(self.models.keys())}")
    
    def get_all_models(self):
        """
        Get all models.
        
        Returns:
        --------
        dict : Dictionary of model name -> estimator
        """
        return self.models
    
    def train_model(self, model_name, X_train, y_train):
        """
        Train a specific model.
        
        Parameters:
        -----------
        model_name : str
            Name of the model to train
        X_train : array-like
            Training features
        y_train : array-like
            Training target
            
        Returns:
        --------
        trained_model : sklearn estimator
        """
        model = self.get_model(model_name)
        model.fit(X_train, y_train)
        return model
    
    def train_all_models(self, X_train, y_train):
        """
        Train all models.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training target
            
        Returns:
        --------
        dict : Dictionary of model name -> trained estimator
        """
        trained_models = {}
        
        print("\n" + "="*50)
        print("🎯 TRAINING ALL MODELS")
        print("="*50)
        
        for name, model in self.models.items():
            try:
                print(f"Training {name}...", end=" ")
                model.fit(X_train, y_train)
                trained_models[name] = model
                print("✓")
            except Exception as e:
                print(f"✗ Error: {e}")
        
        print(f"\n✓ Successfully trained {len(trained_models)}/{len(self.models)} models")
        
        return trained_models


def get_model_info():
    """
    Get information about all available models.
    
    Returns:
    --------
    dict : Model information
    """
    info = {
        'Logistic Regression': {
            'type': 'Linear',
            'description': 'Probabilistic classifier using logistic function',
            'pros': ['Interpretable', 'Fast training', 'Good baseline'],
            'cons': ['Assumes linear decision boundary']
        },
        'Decision Tree': {
            'type': 'Tree-based',
            'description': 'Creates a tree of decisions based on feature splits',
            'pros': ['Interpretable', 'Handles non-linear data', 'No scaling needed'],
            'cons': ['Prone to overfitting']
        },
        'Random Forest': {
            'type': 'Ensemble',
            'description': 'Ensemble of decision trees with bagging',
            'pros': ['Robust', 'Handles high dimensionality', 'Feature importance'],
            'cons': ['Less interpretable', 'Slower prediction']
        },
        'SVM': {
            'type': 'Kernel-based',
            'description': 'Finds optimal hyperplane for classification',
            'pros': ['Effective in high dimensions', 'Memory efficient'],
            'cons': ['Slow on large datasets', 'Sensitive to scaling']
        },
        'Naive Bayes': {
            'type': 'Probabilistic',
            'description': 'Based on Bayes theorem with feature independence',
            'pros': ['Fast', 'Works well with small data', 'Simple'],
            'cons': ['Assumes feature independence']
        },
        'KNN': {
            'type': 'Instance-based',
            'description': 'Classifies based on nearest neighbors',
            'pros': ['Simple', 'No training phase', 'Adapts easily'],
            'cons': ['Slow prediction', 'Sensitive to scaling']
        },
        'XGBoost': {
            'type': 'Gradient Boosting',
            'description': 'Extreme Gradient Boosting with regularization',
            'pros': ['State-of-the-art performance', 'Handles missing values', 'Feature importance'],
            'cons': ['Many hyperparameters', 'Can overfit']
        },
        'LightGBM': {
            'type': 'Gradient Boosting',
            'description': 'Light Gradient Boosting Machine',
            'pros': ['Faster than XGBoost', 'Lower memory', 'Good for large data'],
            'cons': ['May overfit on small data']
        },
        'Stacking Ensemble': {
            'type': 'Meta-Ensemble',
            'description': 'Combines multiple models with a meta-learner',
            'pros': ['Often best performance', 'Combines model strengths'],
            'cons': ['Complex', 'Slow training']
        }
    }
    return info


if __name__ == "__main__":
    # Test the module
    from sklearn.datasets import make_classification
    
    # Create dummy data
    X, y = make_classification(
        n_samples=500, n_features=20, n_informative=10,
        n_classes=3, random_state=42
    )
    
    # Initialize classifiers
    classifiers = DropoutClassifiers()
    
    # Train all models
    trained = classifiers.train_all_models(X, y)
    
    # Print model info
    info = get_model_info()
    print("\n" + "="*50)
    print("📚 MODEL INFORMATION")
    print("="*50)
    for name, details in info.items():
        print(f"\n{name} ({details['type']})")
        print(f"  {details['description']}")
    
    print("\n✓ Classifiers module test complete!")
