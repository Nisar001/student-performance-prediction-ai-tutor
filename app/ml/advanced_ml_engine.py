"""
Advanced ML Modeling Engine
Includes ensemble methods, cross-validation, hyperparameter tuning, and model comparison
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
import joblib
import json
from datetime import datetime
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold, KFold
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier, VotingRegressor, VotingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR, SVC
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score
from app.config import settings, get_logger
from app.ml.advanced_feature_engineering import AdvancedFeatureEngineering

logger = get_logger(__name__)


class AdvancedMLEngine:
    """Advanced ML modeling with ensemble, tuning, and comparison."""

    @staticmethod
    def train_with_cross_validation(
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str = "regression",
        cv_folds: int = 5,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Train models with cross-validation and return detailed results.
        
        Args:
            X: Feature DataFrame
            y: Target variable
            task_type: 'regression' or 'classification'
            cv_folds: Number of CV folds
            verbose: Print detailed logs
            
        Returns:
            Dictionary with CV results for multiple models
        """
        cv_results = {
            "task_type": task_type,
            "timestamp": datetime.now().isoformat(),
            "cv_folds": cv_folds,
            "dataset_shape": {"rows": X.shape[0], "columns": X.shape[1]},
            "models": {},
        }
        
        numeric_X = X.select_dtypes(include=[np.number])
        
        if task_type == "regression":
            models = AdvancedMLEngine._get_regression_models()
            cv_strategy = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
            scoring_metric = "neg_mean_squared_error"
        else:
            models = AdvancedMLEngine._get_classification_models()
            cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
            scoring_metric = "f1"
        
        for model_name, model in models.items():
            try:
                # Cross-validation
                cv_scores = cross_val_score(model, numeric_X, y, cv=cv_strategy, scoring=scoring_metric, n_jobs=-1)
                
                # Train on full data for metrics
                model.fit(numeric_X, y)
                y_pred = model.predict(numeric_X)
                
                if task_type == "regression":
                    metrics = {
                        "cv_mean_score": float(-cv_scores.mean()),  # Convert back from negative
                        "cv_std_dev": float(cv_scores.std()),
                        "train_rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
                        "train_r2": float(r2_score(y, y_pred)),
                        "train_mae": float(mean_absolute_error(y, y_pred)),
                    }
                else:
                    metrics = {
                        "cv_f1_score": float(cv_scores.mean()),
                        "cv_std_dev": float(cv_scores.std()),
                        "train_accuracy": float(accuracy_score(y, y_pred)),
                        "train_precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
                        "train_recall": float(recall_score(y, y_pred, average="weighted", zero_division=0)),
                        "train_f1": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
                    }
                
                cv_results["models"][model_name] = metrics
                
                if verbose:
                    logger.info(f"{model_name} CV Score: {metrics.get('cv_mean_score', metrics.get('cv_f1_score')):.4f}")
                
            except Exception as e:
                logger.warning(f"Error training {model_name}: {e}")
                cv_results["models"][model_name] = {"error": str(e)}
        
        return cv_results

    @staticmethod
    def hyperparameter_tuning(
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str = "regression",
        model_name: str = "RandomForest",
        cv_folds: int = 3,
    ) -> Dict[str, Any]:
        """
        Perform hyperparameter tuning using GridSearchCV.
        
        Args:
            X: Feature DataFrame
            y: Target variable
            task_type: 'regression' or 'classification'
            model_name: Model to tune
            cv_folds: CV folds
            
        Returns:
            Tuning results with best parameters
        """
        numeric_X = X.select_dtypes(include=[np.number])
        
        tuning_results = {
            "model": model_name,
            "task_type": task_type,
            "best_parameters": {},
            "best_score": None,
            "param_grid_tested": {},
        }
        
        # Define parameter grids
        param_grids = {
            "RandomForest": {
                "n_estimators": [50, 100, 200],
                "max_depth": [5, 10, 15, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 4],
            },
            "GradientBoosting": {
                "n_estimators": [50, 100, 200],
                "learning_rate": [0.01, 0.05, 0.1],
                "max_depth": [3, 5, 7],
                "subsample": [0.8, 0.9, 1.0],
            },
            "Ridge": {
                "alpha": [0.001, 0.01, 0.1, 1, 10, 100],
            },
        }
        
        if model_name not in param_grids:
            logger.warning(f"No tuning parameters defined for {model_name}")
            return tuning_results
        
        param_grid = param_grids[model_name]
        tuning_results["param_grid_tested"] = param_grid
        
        # Get base model
        if task_type == "regression":
            if model_name == "RandomForest":
                base_model = RandomForestRegressor(random_state=42)
            elif model_name == "GradientBoosting":
                base_model = GradientBoostingRegressor(random_state=42)
            elif model_name == "Ridge":
                base_model = Ridge()
            else:
                return tuning_results
            
            scoring = "neg_mean_squared_error"
        else:
            if model_name == "RandomForest":
                base_model = RandomForestClassifier(random_state=42)
            elif model_name == "GradientBoosting":
                base_model = GradientBoostingClassifier(random_state=42)
            elif model_name == "LogisticRegression":
                base_model = LogisticRegression(random_state=42, max_iter=1000)
            else:
                return tuning_results
            
            scoring = "f1_weighted"
        
        # GridSearch
        try:
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1,
                verbose=1,
            )
            grid_search.fit(numeric_X, y)
            
            tuning_results["best_parameters"] = grid_search.best_params_
            tuning_results["best_score"] = float(grid_search.best_score_)
            tuning_results["best_model_object"] = grid_search.best_estimator_
            
            logger.info(f"Tuning complete. Best score: {grid_search.best_score_:.4f}")
            
        except Exception as e:
            logger.error(f"Tuning error: {e}")
            tuning_results["error"] = str(e)
        
        return tuning_results

    @staticmethod
    def train_ensemble_model(
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str = "regression",
        n_estimators: int = 100,
    ) -> Tuple[Any, Dict[str, Any]]:
        """
        Train ensemble model (Voting classifier/regressor).
        
        Args:
            X: Feature DataFrame
            y: Target variable
            task_type: 'regression' or 'classification'
            n_estimators: Base estimator n_estimators
            
        Returns:
            Trained ensemble model and metadata
        """
        numeric_X = X.select_dtypes(include=[np.number])
        
        ensemble_metadata = {
            "ensemble_type": "Voting",
            "task_type": task_type,
            "base_estimators": [],
        }
        
        if task_type == "regression":
            estimators = [
                ("rf", RandomForestRegressor(n_estimators=n_estimators, random_state=42)),
                ("gb", GradientBoostingRegressor(n_estimators=n_estimators, random_state=42)),
                ("ridge", Ridge(alpha=1.0)),
            ]
            ensemble = VotingRegressor(estimators=estimators)
        else:
            estimators = [
                ("rf", RandomForestClassifier(n_estimators=n_estimators, random_state=42)),
                ("gb", GradientBoostingClassifier(n_estimators=n_estimators, random_state=42)),
                ("lr", LogisticRegression(random_state=42, max_iter=1000)),
            ]
            ensemble = VotingClassifier(estimators=estimators)
        
        ensemble.fit(numeric_X, y)
        
        # Get predictions for metrics
        y_pred = ensemble.predict(numeric_X)
        
        if task_type == "regression":
            ensemble_metadata["metrics"] = {
                "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
                "r2": float(r2_score(y, y_pred)),
                "mae": float(mean_absolute_error(y, y_pred)),
            }
        else:
            ensemble_metadata["metrics"] = {
                "accuracy": float(accuracy_score(y, y_pred)),
                "precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
                "recall": float(recall_score(y, y_pred, average="weighted", zero_division=0)),
                "f1": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
            }
        
        ensemble_metadata["base_estimators"] = [name for name, _ in estimators]
        
        return ensemble, ensemble_metadata

    @staticmethod
    def model_comparison(
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str = "regression",
    ) -> Dict[str, Any]:
        """
        Compare performance of multiple models.
        
        Args:
            X: Feature DataFrame
            y: Target variable
            task_type: 'regression' or 'classification'
            
        Returns:
            Comprehensive model comparison results
        """
        numeric_X = X.select_dtypes(include=[np.number])
        
        if task_type == "regression":
            models = AdvancedMLEngine._get_regression_models()
            metric_names = ["rmse", "r2", "mae"]
        else:
            models = AdvancedMLEngine._get_classification_models()
            metric_names = ["accuracy", "precision", "recall", "f1"]
        
        comparison = {
            "task_type": task_type,
            "timestamp": datetime.now().isoformat(),
            "model_comparison": {},
            "best_model": None,
            "best_score": -np.inf,
        }
        
        for model_name, model in models.items():
            try:
                model.fit(numeric_X, y)
                y_pred = model.predict(numeric_X)
                
                if task_type == "regression":
                    metrics = {
                        "rmse": float(np.sqrt(mean_squared_error(y, y_pred))),
                        "r2": float(r2_score(y, y_pred)),
                        "mae": float(mean_absolute_error(y, y_pred)),
                    }
                    primary_score = metrics["r2"]
                else:
                    metrics = {
                        "accuracy": float(accuracy_score(y, y_pred)),
                        "precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
                        "recall": float(recall_score(y, y_pred, average="weighted", zero_division=0)),
                        "f1": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
                    }
                    primary_score = metrics["f1"]
                
                comparison["model_comparison"][model_name] = metrics
                
                if primary_score > comparison["best_score"]:
                    comparison["best_score"] = primary_score
                    comparison["best_model"] = model_name
                
                logger.info(f"{model_name}: {primary_score:.4f}")
                
            except Exception as e:
                logger.warning(f"Error comparing {model_name}: {e}")
                comparison["model_comparison"][model_name] = {"error": str(e)}
        
        return comparison

    @staticmethod
    def _get_regression_models() -> Dict[str, Any]:
        """Get dictionary of regression models."""
        return {
            "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
            "GradientBoosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
            "Ridge": Ridge(alpha=1.0),
            "SVR": SVR(kernel="rbf"),
        }

    @staticmethod
    def _get_classification_models() -> Dict[str, Any]:
        """Get dictionary of classification models."""
        return {
            "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
            "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
            "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000),
            "SVC": SVC(kernel="rbf", probability=True),
        }

    @staticmethod
    def experiment_tracking(
        experiment_name: str,
        dataset_id: str,
        cv_results: Dict[str, Any],
        tuning_results: Dict[str, Any],
        comparison_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Track ML experiment results for reproducibility and comparison.
        
        Args:
            experiment_name: Name of experiment
            dataset_id: Dataset used
            cv_results: Cross-validation results
            tuning_results: Hyperparameter tuning results
            comparison_results: Model comparison results
            
        Returns:
            Consolidated experiment record
        """
        experiment_record = {
            "experiment_name": experiment_name,
            "timestamp": datetime.now().isoformat(),
            "dataset_id": dataset_id,
            "cross_validation": cv_results,
            "hyperparameter_tuning": tuning_results,
            "model_comparison": comparison_results,
            "summary": {
                "best_cv_model": max(cv_results["models"], key=lambda x: cv_results["models"][x].get("cv_mean_score", cv_results["models"][x].get("cv_f1_score", -np.inf))),
                "best_tuned_model": tuning_results.get("model"),
                "best_comparison_model": comparison_results.get("best_model"),
                "overall_best_model": comparison_results.get("best_model"),
                "overall_best_score": comparison_results.get("best_score"),
            }
        }
        
        logger.info(f"Experiment '{experiment_name}' tracked successfully")
        return experiment_record
