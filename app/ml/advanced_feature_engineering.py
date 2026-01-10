"""
Advanced Feature Engineering & Automated Feature Selection
Includes encoding, scaling, interaction detection, and importance analysis
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression, f_classif, mutual_info_classif
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from app.config import settings, get_logger
import joblib

logger = get_logger(__name__)


class AdvancedFeatureEngineering:
    """Advanced feature engineering with automated selection and importance analysis."""

    @staticmethod
    def automated_feature_engineering(
        X: pd.DataFrame,
        y: pd.Series = None,
        task_type: str = "regression",
        target_encoding_cols: List[str] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Automated feature engineering pipeline.
        
        Args:
            X: Feature DataFrame
            y: Target variable (optional)
            task_type: 'regression' or 'classification'
            target_encoding_cols: Columns to apply target encoding
            
        Returns:
            Engineered feature DataFrame and transformation metadata
        """
        X_engineered = X.copy()
        metadata = {
            "original_features": list(X.columns),
            "transformations": [],
            "new_features": [],
            "removed_features": [],
        }
        
        # 1. Handle missing values
        numeric_cols = X_engineered.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if X_engineered[col].isna().sum() > 0:
                X_engineered[col].fillna(X_engineered[col].median(), inplace=True)
                metadata["transformations"].append(f"Imputed {col} with median")
        
        categorical_cols = X_engineered.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            if X_engineered[col].isna().sum() > 0:
                X_engineered[col].fillna(X_engineered[col].mode()[0] if not X_engineered[col].mode().empty else "Unknown", inplace=True)
                metadata["transformations"].append(f"Imputed {col} with mode")
        
        # 2. One-Hot Encoding for low-cardinality categoricals
        if len(categorical_cols) > 0:
            for col in categorical_cols:
                if X_engineered[col].nunique() <= 10:
                    dummies = pd.get_dummies(X_engineered[col], prefix=col, drop_first=True)
                    X_engineered = pd.concat([X_engineered.drop(col, axis=1), dummies], axis=1)
                    metadata["transformations"].append(f"One-hot encoded {col}")
                    metadata["removed_features"].append(col)
                    metadata["new_features"].extend(dummies.columns.tolist())
        
        # 3. Polynomial features for top numerical features
        if y is not None and len(numeric_cols) > 1:
            top_features = AdvancedFeatureEngineering._get_top_features(X_engineered[numeric_cols], y, top_k=3)
            for feat in top_features:
                if feat in X_engineered.columns:
                    X_engineered[f"{feat}_squared"] = X_engineered[feat] ** 2
                    X_engineered[f"{feat}_sqrt"] = np.sqrt(np.abs(X_engineered[feat]))
                    metadata["new_features"].extend([f"{feat}_squared", f"{feat}_sqrt"])
                    metadata["transformations"].append(f"Added polynomial features for {feat}")
        
        # 4. Interaction features for correlated variables
        numeric_engineered = X_engineered.select_dtypes(include=[np.number]).columns
        if len(numeric_engineered) > 2:
            # Find top correlations
            corr_matrix = X_engineered[numeric_engineered].corr().abs()
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    if 0.5 < corr_matrix.iloc[i, j] < 0.95:
                        col1, col2 = corr_matrix.columns[i], corr_matrix.columns[j]
                        X_engineered[f"{col1}_X_{col2}"] = X_engineered[col1] * X_engineered[col2]
                        metadata["new_features"].append(f"{col1}_X_{col2}")
                        metadata["transformations"].append(f"Added interaction: {col1} × {col2}")
                        if len(metadata["new_features"]) >= 5:  # Limit to avoid explosion
                            break
                if len(metadata["new_features"]) >= 5:
                    break
        
        # 5. Domain-specific features (for educational context)
        if "attendance_rate" in X_engineered.columns and "assignment_completion" in X_engineered.columns:
            X_engineered["academic_consistency"] = (
                X_engineered["attendance_rate"] + X_engineered["assignment_completion"]
            ) / 2
            metadata["new_features"].append("academic_consistency")
            metadata["transformations"].append("Added academic_consistency = (attendance + assignment) / 2")
        
        if "class_participation" in X_engineered.columns and "practice_tests_completed" in X_engineered.columns:
            X_engineered["engagement_level"] = (
                X_engineered["class_participation"] + X_engineered["practice_tests_completed"] * 10
            ) / 2
            metadata["new_features"].append("engagement_level")
            metadata["transformations"].append("Added engagement_level feature")
        
        if "sleep_hours" in X_engineered.columns:
            X_engineered["health_factor"] = X_engineered["sleep_hours"].apply(
                lambda x: 100 if 7 <= x <= 9 else 80 if 6 <= x < 7 or 9 < x <= 10 else 50
            )
            metadata["new_features"].append("health_factor")
            metadata["transformations"].append("Added health_factor based on sleep hours")
        
        logger.info(f"Feature engineering complete: {X.shape[1]} → {X_engineered.shape[1]} features")
        return X_engineered, metadata

    @staticmethod
    def automated_feature_selection(
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str = "regression",
        n_features: int = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Automated feature selection using statistical and model-based methods.
        
        Args:
            X: Feature DataFrame
            y: Target variable
            task_type: 'regression' or 'classification'
            n_features: Number of features to select (auto if None)
            
        Returns:
            Selected features DataFrame and selection metadata
        """
        if n_features is None:
            n_features = max(5, int(X.shape[1] * 0.7))  # Keep 70% or min 5 features
        
        selection_metadata = {
            "original_n_features": X.shape[1],
            "selected_n_features": n_features,
            "selected_features": [],
            "feature_importance": {},
            "selection_methods": [],
        }
        
        numeric_X = X.select_dtypes(include=[np.number])
        
        # Method 1: Statistical significance (SelectKBest)
        if task_type == "regression":
            selector = SelectKBest(score_func=f_regression, k=min(n_features, numeric_X.shape[1]))
        else:
            selector = SelectKBest(score_func=f_classif, k=min(n_features, numeric_X.shape[1]))
        
        X_selected = selector.fit_transform(numeric_X, y)
        selected_cols_statistical = numeric_X.columns[selector.get_support()].tolist()
        
        # Method 2: Model-based (Tree feature importance)
        if task_type == "regression":
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        
        model.fit(numeric_X, y)
        feature_importance = pd.Series(model.feature_importances_, index=numeric_X.columns)
        feature_importance_sorted = feature_importance.sort_values(ascending=False)
        selected_cols_model = feature_importance_sorted.head(n_features).index.tolist()
        
        selection_metadata["feature_importance"] = feature_importance_sorted.to_dict()
        selection_metadata["selection_methods"] = [
            "Statistical (f-test/f-classif)",
            "Model-based (Random Forest importance)",
        ]
        
        # Combine both methods (intersection + union with voting)
        combined_features = list(set(selected_cols_statistical) | set(selected_cols_model))
        if len(combined_features) > n_features:
            # Vote: features appearing in both methods rank higher
            combined_features = sorted(
                combined_features,
                key=lambda x: (x in selected_cols_statistical) + (x in selected_cols_model) + feature_importance.get(x, 0),
                reverse=True
            )[:n_features]
        
        selection_metadata["selected_features"] = combined_features
        
        # Return selected features (only numeric for simplicity)
        X_selected_df = numeric_X[combined_features]
        
        logger.info(f"Feature selection: {X.shape[1]} → {len(combined_features)} features")
        return X_selected_df, selection_metadata

    @staticmethod
    def compute_feature_importance(
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str = "regression",
    ) -> Dict[str, Any]:
        """
        Compute comprehensive feature importance using multiple methods.
        
        Args:
            X: Feature DataFrame
            y: Target variable
            task_type: 'regression' or 'classification'
            
        Returns:
            Dictionary with importance scores from different methods
        """
        numeric_X = X.select_dtypes(include=[np.number])
        
        importance_dict = {}
        
        # 1. Tree-based importance
        if task_type == "regression":
            model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        
        model.fit(numeric_X, y)
        tree_importance = pd.Series(model.feature_importances_, index=numeric_X.columns)
        importance_dict["tree_based"] = tree_importance.to_dict()
        
        # 2. Permutation importance (simplified)
        base_score = model.score(numeric_X, y)
        perm_importance = {}
        for col in numeric_X.columns:
            X_permuted = numeric_X.copy()
            X_permuted[col] = np.random.permutation(X_permuted[col].values)
            perm_score = model.score(X_permuted, y)
            perm_importance[col] = float(base_score - perm_score)
        
        importance_dict["permutation_based"] = perm_importance
        
        # 3. Correlation with target (for regression)
        if task_type == "regression":
            correlation_importance = numeric_X.corrwith(y).abs().to_dict()
            importance_dict["correlation_based"] = correlation_importance
        
        # 4. Mutual information (for classification)
        if task_type == "classification":
            mi_scores = mutual_info_classif(numeric_X, y, random_state=42)
            mi_importance = pd.Series(mi_scores, index=numeric_X.columns).to_dict()
            importance_dict["mutual_information"] = mi_importance
        
        # Aggregate importance (average across methods)
        all_importances = []
        for method_dict in importance_dict.values():
            all_importances.append(pd.Series(method_dict))
        
        avg_importance = pd.concat(all_importances, axis=1).mean(axis=1).to_dict()
        importance_dict["aggregate_importance"] = avg_importance
        
        return importance_dict

    @staticmethod
    def _get_top_features(X: pd.DataFrame, y: pd.Series, top_k: int = 3) -> List[str]:
        """Get top K features by correlation with target."""
        correlations = X.corrwith(y).abs().sort_values(ascending=False)
        return correlations.head(top_k).index.tolist()

    @staticmethod
    def create_preprocessing_pipeline(
        X_train: pd.DataFrame,
        y_train: pd.Series = None,
        task_type: str = "regression",
        scaler_type: str = "standard",
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Create complete preprocessing pipeline.
        
        Args:
            X_train: Training features
            y_train: Training target (optional)
            task_type: 'regression' or 'classification'
            scaler_type: 'standard' or 'minmax'
            
        Returns:
            Preprocessed DataFrame and pipeline metadata
        """
        pipeline_metadata = {
            "scaler_type": scaler_type,
            "feature_engineering_applied": False,
            "feature_selection_applied": False,
            "scaling_applied": False,
            "transformations": [],
        }
        
        X_processed = X_train.copy()
        
        # Step 1: Feature Engineering
        if y_train is not None:
            X_processed, eng_metadata = AdvancedFeatureEngineering.automated_feature_engineering(
                X_processed, y_train, task_type=task_type
            )
            pipeline_metadata["feature_engineering_applied"] = True
            pipeline_metadata["transformations"].extend(eng_metadata["transformations"])
        
        # Step 2: Feature Selection
        numeric_cols = X_processed.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 10 and y_train is not None:
            X_processed, sel_metadata = AdvancedFeatureEngineering.automated_feature_selection(
                X_processed, y_train, task_type=task_type
            )
            pipeline_metadata["feature_selection_applied"] = True
            pipeline_metadata["selected_features"] = sel_metadata["selected_features"]
        
        # Step 3: Scaling
        numeric_cols = X_processed.select_dtypes(include=[np.number]).columns
        if scaler_type == "standard":
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
        
        X_scaled_values = scaler.fit_transform(X_processed[numeric_cols])
        X_processed[numeric_cols] = X_scaled_values
        pipeline_metadata["scaling_applied"] = True
        pipeline_metadata["scaler"] = scaler
        
        return X_processed, pipeline_metadata
