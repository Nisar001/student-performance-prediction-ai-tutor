import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import LabelEncoder
import joblib
import os
from app.config import settings, get_logger
from app.ml.feature_engineering import feature_engineer
from typing import Tuple, Dict, Any, Optional

logger = get_logger(__name__)


class ModelTrainer:
    """Train ML models for performance prediction."""
    
    def __init__(self):
        """Initialize model trainer."""
        self.regression_model = None
        self.classification_model = None
        self.pass_fail_model = None
        self.improvement_model = None
        self.label_encoder = None
        self.feature_names = settings.feature_names
        self.random_seed = settings.random_seed
    
    def create_synthetic_training_data(self, n_samples: int = 500) -> pd.DataFrame:
        """Create synthetic training data for demonstration."""
        np.random.seed(self.random_seed)
        
        # Create synthetic features
        data = pd.DataFrame({
            "attendance_rate": np.random.uniform(60, 100, n_samples),
            "study_hours_per_week": np.random.uniform(5, 50, n_samples),
            "previous_score": np.random.uniform(40, 95, n_samples),
            "class_participation": np.random.uniform(30, 100, n_samples),
            "assignment_completion": np.random.uniform(50, 100, n_samples),
            "behavioral_score": np.random.uniform(40, 100, n_samples),
            "sleep_hours": np.random.uniform(4, 10, n_samples),
            "practice_tests_completed": np.random.randint(0, 50, n_samples),
        })
        
        # Create target: predicted score (continuous)
        data["final_score"] = (
            0.3 * data["attendance_rate"] +
            0.2 * data["study_hours_per_week"] * 2 +
            0.25 * data["previous_score"] +
            0.1 * data["class_participation"] +
            0.1 * data["assignment_completion"] +
            0.05 * data["behavioral_score"] +
            np.random.normal(0, 5, n_samples)
        )
        data["final_score"] = data["final_score"].clip(30, 100)

        data["risk_label"] = np.where(
            data["final_score"] >= 75, "low",
            np.where(data["final_score"] >= 50, "medium", "high")
        )
        data["pass_fail"] = np.where(data["final_score"] >= settings.pass_fail_threshold, 1, 0)
        data["improvement_target"] = data["previous_score"] + settings.improvement_target_delta
        data["improvement_label"] = np.where(data["final_score"] >= data["improvement_target"], 1, 0)

        logger.info(f"Created synthetic training data: {data.shape}")
        logger.info(
            "Score distribution - Min: %.2f, Max: %.2f, Mean: %.2f",
            data["final_score"].min(), data["final_score"].max(), data["final_score"].mean()
        )

        return data

    def _prepare_training_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        """Ensure required columns and fill missing values."""
        working_df = df.copy()
        for feature in self.feature_names:
            if feature not in working_df.columns:
                working_df[feature] = 0.0
        # Fill numeric columns with median
        for col in working_df.columns:
            if pd.api.types.is_numeric_dtype(working_df[col]):
                working_df[col] = working_df[col].fillna(working_df[col].median())
            else:
                working_df[col] = working_df[col].fillna(working_df[col].mode().iloc[0] if not working_df[col].mode().empty else "")
        return working_df
    
    def train(self, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """Train regression, risk, pass/fail, and improvement models."""
        logger.info("Starting model training...")

        data = df if df is not None else self.create_synthetic_training_data(n_samples=500)
        data = self._prepare_training_frame(data)

        # Derive targets if missing
        if "final_score" not in data.columns:
            data["final_score"] = data[self.feature_names].mean(axis=1)
        if "risk_label" not in data.columns:
            data["risk_label"] = np.where(
                data["final_score"] >= 75, "low",
                np.where(data["final_score"] >= 50, "medium", "high")
            )
        if "pass_fail" not in data.columns:
            data["pass_fail"] = np.where(data["final_score"] >= settings.pass_fail_threshold, 1, 0)
        if "improvement_label" not in data.columns:
            data["improvement_label"] = np.where(
                data["final_score"] >= data.get("previous_score", 0) + settings.improvement_target_delta,
                1,
                0,
            )

        X = data[self.feature_names].values

        # Fit scaler
        feature_engineer.fit_scaler(X)
        X_scaled = feature_engineer.scale_features(X)

        # Split data for each target
        X_train, X_test, y_reg_train, y_reg_test = train_test_split(
            X_scaled, data["final_score"].values, test_size=settings.test_size, random_state=self.random_seed
        )
        _, _, y_risk_train, y_risk_test = train_test_split(
            X_scaled, data["risk_label"].values, test_size=settings.test_size, random_state=self.random_seed
        )
        _, _, y_pf_train, y_pf_test = train_test_split(
            X_scaled, data["pass_fail"].values, test_size=settings.test_size, random_state=self.random_seed
        )
        _, _, y_imp_train, y_imp_test = train_test_split(
            X_scaled, data["improvement_label"].values, test_size=settings.test_size, random_state=self.random_seed
        )

        # Train regression model
        logger.info("Training regression model...")
        self.regression_model = RandomForestRegressor(
            n_estimators=120,
            max_depth=18,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=self.random_seed,
            n_jobs=-1
        )
        self.regression_model.fit(X_train, y_reg_train)

        y_pred_reg = self.regression_model.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_reg_test, y_pred_reg)))
        r2 = float(r2_score(y_reg_test, y_pred_reg))
        mae = float(mean_absolute_error(y_reg_test, y_pred_reg))
        logger.info("Regression Model - RMSE: %.4f, MAE: %.4f, R2: %.4f", rmse, mae, r2)

        # Train risk classifier
        logger.info("Training risk classifier...")
        self.classification_model = RandomForestClassifier(
            n_estimators=150,
            max_depth=18,
            min_samples_split=4,
            min_samples_leaf=1,
            random_state=self.random_seed,
            n_jobs=-1
        )
        self.label_encoder = LabelEncoder()
        y_risk_train_enc = self.label_encoder.fit_transform(y_risk_train)
        y_risk_test_enc = self.label_encoder.transform(y_risk_test)
        self.classification_model.fit(X_train, y_risk_train_enc)

        y_pred_risk = self.classification_model.predict(X_test)
        risk_accuracy = float(accuracy_score(y_risk_test_enc, y_pred_risk))
        risk_precision = float(precision_score(y_risk_test_enc, y_pred_risk, average="weighted", zero_division=0))
        risk_recall = float(recall_score(y_risk_test_enc, y_pred_risk, average="weighted", zero_division=0))
        risk_f1 = float(f1_score(y_risk_test_enc, y_pred_risk, average="weighted", zero_division=0))

        # Train pass/fail classifier
        logger.info("Training pass/fail classifier...")
        self.pass_fail_model = RandomForestClassifier(
            n_estimators=120,
            max_depth=16,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=self.random_seed,
            n_jobs=-1
        )
        self.pass_fail_model.fit(X_train, y_pf_train)
        y_pf_pred = self.pass_fail_model.predict(X_test)
        pf_accuracy = float(accuracy_score(y_pf_test, y_pf_pred))
        pf_precision = float(precision_score(y_pf_test, y_pf_pred, zero_division=0))
        pf_recall = float(recall_score(y_pf_test, y_pf_pred, zero_division=0))
        pf_f1 = float(f1_score(y_pf_test, y_pf_pred, zero_division=0))

        # Train improvement probability classifier
        logger.info("Training improvement probability model...")
        self.improvement_model = GradientBoostingClassifier(random_state=self.random_seed)
        self.improvement_model.fit(X_train, y_imp_train)
        y_imp_pred = self.improvement_model.predict(X_test)
        imp_accuracy = float(accuracy_score(y_imp_test, y_imp_pred))
        imp_precision = float(precision_score(y_imp_test, y_imp_pred, zero_division=0))
        imp_recall = float(recall_score(y_imp_test, y_imp_pred, zero_division=0))
        imp_f1 = float(f1_score(y_imp_test, y_imp_pred, zero_division=0))

        # Save models
        self.save_models()
        feature_engineer.save_scaler()

        metrics = {
            "version": settings.api_version if hasattr(settings, "api_version") else "1.0.0",
            "regression": {"rmse": rmse, "mae": mae, "r2": r2},
            "classification": {
                "accuracy": risk_accuracy,
                "precision": risk_precision,
                "recall": risk_recall,
                "f1": risk_f1,
            },
            "pass_fail": {
                "accuracy": pf_accuracy,
                "precision": pf_precision,
                "recall": pf_recall,
                "f1": pf_f1,
            },
            "improvement": {
                "accuracy": imp_accuracy,
                "precision": imp_precision,
                "recall": imp_recall,
                "f1": imp_f1,
            },
        }

        logger.info("Training complete with metrics: %s", metrics)
        return metrics
    
    def save_models(self):
        """Save trained models to disk."""
        os.makedirs(settings.ml_model_path, exist_ok=True)

        joblib.dump(self.regression_model, settings.model_regression_path)
        logger.info("Regression model saved to %s", settings.model_regression_path)

        joblib.dump(self.classification_model, settings.model_classification_path)
        logger.info("Classification model saved to %s", settings.model_classification_path)

        if self.pass_fail_model is not None:
            joblib.dump(self.pass_fail_model, settings.model_pass_fail_path)
            logger.info("Pass/fail model saved to %s", settings.model_pass_fail_path)

        if self.improvement_model is not None:
            joblib.dump(self.improvement_model, settings.model_improvement_path)
            logger.info("Improvement model saved to %s", settings.model_improvement_path)

        joblib.dump(self.label_encoder, settings.encoder_path)
        logger.info("Label encoder saved to %s", settings.encoder_path)
    
    def load_models(self):
        """Load trained models from disk."""
        if os.path.exists(settings.model_regression_path):
            self.regression_model = joblib.load(settings.model_regression_path)
            logger.info("Loaded regression model from %s", settings.model_regression_path)

        if os.path.exists(settings.model_classification_path):
            self.classification_model = joblib.load(settings.model_classification_path)
            logger.info("Loaded classification model from %s", settings.model_classification_path)

        if os.path.exists(settings.model_pass_fail_path):
            try:
                self.pass_fail_model = joblib.load(settings.model_pass_fail_path)
                logger.info("Loaded pass/fail model from %s", settings.model_pass_fail_path)
            except Exception as exc:
                logger.warning("Could not load pass/fail model: %s", exc)

        if os.path.exists(settings.model_improvement_path):
            try:
                self.improvement_model = joblib.load(settings.model_improvement_path)
                logger.info("Loaded improvement model from %s", settings.model_improvement_path)
            except Exception as exc:
                logger.warning("Could not load improvement model: %s", exc)

        if os.path.exists(settings.encoder_path):
            self.label_encoder = joblib.load(settings.encoder_path)
            logger.info("Loaded label encoder from %s", settings.encoder_path)


# Global instance
model_trainer = ModelTrainer()
