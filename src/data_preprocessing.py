"""
Data Preprocessing Module
Handles data loading, cleaning, and transformation for dropout prediction.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')

# Try importing imbalanced-learn (may have compatibility issues)
try:
    from imblearn.over_sampling import SMOTE, ADASYN, BorderlineSMOTE
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False
    print("[WARNING] imbalanced-learn not available. Running without SMOTE.")


class DataPreprocessor:
    """Handles all data preprocessing operations."""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        
    def load_data(self, filepath):
        """
        Load dataset from CSV file.
        
        Parameters:
        -----------
        filepath : str
            Path to the CSV file
            
        Returns:
        --------
        pd.DataFrame : Loaded dataset
        """
        try:
            # Try with semicolon separator first (common in UCI datasets)
            df = pd.read_csv(filepath, sep=';', encoding='utf-8-sig')  # utf-8-sig handles BOM
            if df.shape[1] == 1:
                # Try comma separator
                df = pd.read_csv(filepath, sep=',', encoding='utf-8-sig')
            
            # Clean column names: strip whitespace, tabs, and normalize
            df.columns = (
                df.columns
                .str.strip()
                .str.replace(r'\t', '', regex=True)
                .str.replace(r'\s+', ' ', regex=True)
                .str.replace("'", '', regex=False)
                .str.replace('(', '_', regex=False)
                .str.replace(')', '', regex=False)
                .str.replace('/', '_', regex=False)
                .str.replace(' ', '_', regex=False)
            )
            
            print(f"✓ Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
            return df
        except Exception as e:
            print(f"✗ Error loading data: {e}")
            return None
    
    def explore_data(self, df):
        """
        Perform basic exploratory data analysis.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
            
        Returns:
        --------
        dict : Summary statistics
        """
        summary = {
            'shape': df.shape,
            'columns': list(df.columns),
            'dtypes': df.dtypes.value_counts().to_dict(),
            'missing_values': df.isnull().sum().sum(),
            'duplicates': df.duplicated().sum()
        }
        
        print("\n" + "="*50)
        print("📊 DATA EXPLORATION SUMMARY")
        print("="*50)
        print(f"Shape: {summary['shape']}")
        print(f"Missing Values: {summary['missing_values']}")
        print(f"Duplicates: {summary['duplicates']}")
        
        if 'Target' in df.columns:
            print(f"\nTarget Distribution:")
            print(df['Target'].value_counts())
        
        return summary
    
    def preprocess(self, df, target_column='Target'):
        """
        Preprocess the dataset for ML modeling.
        
        Parameters:
        -----------
        df : pd.DataFrame
            Input dataframe
        target_column : str
            Name of target column
            
        Returns:
        --------
        tuple : (X, y, feature_names)
        """
        df_clean = df.copy()
        
        # Handle missing values
        df_clean = df_clean.dropna()
        
        # Remove duplicates
        df_clean = df_clean.drop_duplicates()
        
        # Separate features and target
        if target_column in df_clean.columns:
            y = df_clean[target_column]
            X = df_clean.drop(columns=[target_column])
        else:
            # Assume last column is target
            y = df_clean.iloc[:, -1]
            X = df_clean.iloc[:, :-1]
        
        # Encode target if categorical
        if not pd.api.types.is_numeric_dtype(y):  # works for object and pandas>=3 string dtypes
            y = self.label_encoder.fit_transform(y)
        
        # Handle categorical features
        categorical_cols = X.select_dtypes(exclude=['number', 'bool']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
        
        self.feature_names = list(X.columns)
        
        print(f"✓ Preprocessing complete: {X.shape[0]} samples, {X.shape[1]} features")
        
        return X, y, self.feature_names
    
    def split_data(self, X, y, test_size=0.2):
        """
        Split data into training and testing sets.
        
        Parameters:
        -----------
        X : array-like
            Features
        y : array-like
            Target
        test_size : float
            Proportion of test set
            
        Returns:
        --------
        tuple : (X_train, X_test, y_train, y_test)
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        print(f"✓ Data split: Train={len(X_train)}, Test={len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def scale_features(self, X_train, X_test):
        """
        Scale features using StandardScaler.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        X_test : array-like
            Testing features
            
        Returns:
        --------
        tuple : (X_train_scaled, X_test_scaled)
        """
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("✓ Features scaled using StandardScaler")
        
        return X_train_scaled, X_test_scaled
    
    def apply_sampling(self, X_train, y_train, method='smote'):
        """
        Apply oversampling to handle class imbalance.
        
        Parameters:
        -----------
        X_train : array-like
            Training features
        y_train : array-like
            Training target
        method : str
            Sampling method: 'smote', 'adasyn', 'borderline'
            
        Returns:
        --------
        tuple : (X_resampled, y_resampled)
        """
        print(f"\n📊 Original class distribution: {np.bincount(y_train)}")
        
        # Check if imbalanced-learn is available
        if not IMBLEARN_AVAILABLE:
            print("⚠ imbalanced-learn not available. Returning original data.")
            return X_train, y_train
        
        if method == 'smote':
            sampler = SMOTE(random_state=self.random_state)
            method_name = "SMOTE"
        elif method == 'adasyn':
            sampler = ADASYN(random_state=self.random_state)
            method_name = "ADASYN"
        elif method == 'borderline':
            sampler = BorderlineSMOTE(random_state=self.random_state)
            method_name = "BorderlineSMOTE"
        else:
            print("⚠ Unknown method, using SMOTE")
            sampler = SMOTE(random_state=self.random_state)
            method_name = "SMOTE"
        
        try:
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
            print(f"✓ {method_name} applied: {np.bincount(y_resampled)}")
            return X_resampled, y_resampled
        except Exception as e:
            print(f"⚠ Sampling failed: {e}. Returning original data.")
            return X_train, y_train


def create_sample_dataset():
    """
    Create a sample dataset for testing when UCI dataset is not available.
    Based on typical student dropout features.
    """
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'Marital_status': np.random.randint(1, 6, n_samples),
        'Application_mode': np.random.randint(1, 18, n_samples),
        'Application_order': np.random.randint(0, 10, n_samples),
        'Course': np.random.randint(1, 18, n_samples),
        'Daytime_evening_attendance': np.random.randint(0, 2, n_samples),
        'Previous_qualification': np.random.randint(1, 18, n_samples),
        'Previous_qualification_grade': np.random.uniform(90, 190, n_samples),
        'Nacionality': np.random.randint(1, 22, n_samples),
        'Mothers_qualification': np.random.randint(1, 35, n_samples),
        'Fathers_qualification': np.random.randint(1, 35, n_samples),
        'Mothers_occupation': np.random.randint(0, 195, n_samples),
        'Fathers_occupation': np.random.randint(0, 195, n_samples),
        'Admission_grade': np.random.uniform(90, 190, n_samples),
        'Displaced': np.random.randint(0, 2, n_samples),
        'Educational_special_needs': np.random.randint(0, 2, n_samples),
        'Debtor': np.random.randint(0, 2, n_samples),
        'Tuition_fees_up_to_date': np.random.randint(0, 2, n_samples),
        'Gender': np.random.randint(0, 2, n_samples),
        'Scholarship_holder': np.random.randint(0, 2, n_samples),
        'Age_at_enrollment': np.random.randint(17, 60, n_samples),
        'International': np.random.randint(0, 2, n_samples),
        'Curricular_units_1st_sem_credited': np.random.randint(0, 20, n_samples),
        'Curricular_units_1st_sem_enrolled': np.random.randint(0, 26, n_samples),
        'Curricular_units_1st_sem_evaluations': np.random.randint(0, 45, n_samples),
        'Curricular_units_1st_sem_approved': np.random.randint(0, 26, n_samples),
        'Curricular_units_1st_sem_grade': np.random.uniform(0, 18, n_samples),
        'Curricular_units_2nd_sem_credited': np.random.randint(0, 20, n_samples),
        'Curricular_units_2nd_sem_enrolled': np.random.randint(0, 23, n_samples),
        'Curricular_units_2nd_sem_evaluations': np.random.randint(0, 33, n_samples),
        'Curricular_units_2nd_sem_approved': np.random.randint(0, 20, n_samples),
        'Curricular_units_2nd_sem_grade': np.random.uniform(0, 18, n_samples),
        'Unemployment_rate': np.random.uniform(7, 16, n_samples),
        'Inflation_rate': np.random.uniform(-0.8, 3.7, n_samples),
        'GDP': np.random.uniform(-4, 3, n_samples),
    }
    
    # Create target based on features (simplified logic)
    # Students with low grades and high debt are more likely to dropout
    dropout_prob = (
        (data['Curricular_units_1st_sem_approved'] < 5).astype(int) * 0.3 +
        (data['Curricular_units_2nd_sem_approved'] < 5).astype(int) * 0.3 +
        (data['Debtor'] == 1).astype(int) * 0.2 +
        (data['Tuition_fees_up_to_date'] == 0).astype(int) * 0.2
    )
    
    # Generate target: 0=Dropout, 1=Enrolled, 2=Graduate
    target = np.where(
        dropout_prob > 0.5, 0,
        np.where(np.random.random(n_samples) > 0.5, 2, 1)
    )
    
    data['Target'] = target
    
    df = pd.DataFrame(data)
    
    # Map target to string labels
    target_map = {0: 'Dropout', 1: 'Enrolled', 2: 'Graduate'}
    df['Target'] = df['Target'].map(target_map)
    
    return df


if __name__ == "__main__":
    # Test the module
    preprocessor = DataPreprocessor()
    
    # Create sample data
    print("Creating sample dataset...")
    df = create_sample_dataset()
    
    # Explore
    preprocessor.explore_data(df)
    
    # Preprocess
    X, y, features = preprocessor.preprocess(df)
    
    # Split
    X_train, X_test, y_train, y_test = preprocessor.split_data(X, y)
    
    # Scale
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # Apply SMOTE
    X_resampled, y_resampled = preprocessor.apply_sampling(X_train_scaled, y_train, method='smote')
    
    print("\n✓ Data preprocessing module test complete!")
