"""
Advanced Exploratory Data Analysis (EDA) Engine
Provides statistical, distributional, and educational analytics
"""

import json
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Tuple
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.cluster import KMeans
from app.config import get_logger

logger = get_logger(__name__)


class EDAService:
    """Advanced EDA with statistical, educational, and risk analytics."""

    NUMERIC_THRESHOLD = 0.05
    OUTLIER_IQR_MULTIPLIER = 1.5
    RISK_SCORE_THRESHOLD = 0.4
    DROPOUT_RISK_THRESHOLD = 0.6

    @staticmethod
    def run_full_eda(df: pd.DataFrame, dataset_id: str = None) -> Dict[str, Any]:
        """
        Execute comprehensive EDA pipeline.
        
        Args:
            df: Input DataFrame
            dataset_id: Optional dataset identifier for logging
            
        Returns:
            Dictionary with all EDA results
        """
        eda_results = {
            "dataset_id": dataset_id,
            "dataset_shape": {"rows": df.shape[0], "columns": df.shape[1]},
            "descriptive_stats": EDAService._descriptive_statistics(df),
            "distribution_analysis": EDAService._distribution_analysis(df),
            "correlation_analysis": EDAService._correlation_analysis(df),
            "outlier_analysis": EDAService._outlier_detection(df),
            "missing_value_analysis": EDAService._missing_value_analysis(df),
            "student_segmentation": EDAService._student_clustering(df),
            "risk_group_analysis": EDAService._risk_group_analysis(df),
            "educational_insights": EDAService._educational_analytics(df),
            "data_quality_score": EDAService._data_quality_assessment(df),
        }
        
        logger.info(f"EDA completed for dataset {dataset_id}: {df.shape[0]} rows, {df.shape[1]} columns")
        return eda_results

    @staticmethod
    def _descriptive_statistics(df: pd.DataFrame) -> Dict[str, Any]:
        """Compute descriptive statistics for all numeric columns."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        stats_dict = {}
        
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) > 0:
                stats_dict[col] = {
                    "count": int(series.count()),
                    "mean": float(series.mean()),
                    "median": float(series.median()),
                    "std": float(series.std()),
                    "min": float(series.min()),
                    "max": float(series.max()),
                    "q25": float(series.quantile(0.25)),
                    "q75": float(series.quantile(0.75)),
                    "range": float(series.max() - series.min()),
                    "cv": float((series.std() / series.mean()) if series.mean() != 0 else 0),  # Coefficient of variation
                }
        
        return stats_dict

    @staticmethod
    def _distribution_analysis(df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze distribution shape (skewness, kurtosis, normality)."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        distribution = {}
        
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) > 2:
                skewness = float(stats.skew(series))
                kurtosis = float(stats.kurtosis(series))
                # Shapiro-Wilk normality test (n < 5000)
                if len(series) < 5000:
                    _, normality_pvalue = stats.shapiro(series)
                else:
                    normality_pvalue = None
                
                distribution[col] = {
                    "skewness": skewness,
                    "kurtosis": kurtosis,
                    "is_skewed": abs(skewness) > 1.0,
                    "is_heavy_tailed": abs(kurtosis) > 3.0,
                    "normality_pvalue": float(normality_pvalue) if normality_pvalue else None,
                    "is_normal": normality_pvalue > 0.05 if normality_pvalue else None,
                }
        
        return distribution

    @staticmethod
    def _correlation_analysis(df: pd.DataFrame) -> Dict[str, Any]:
        """Compute pairwise correlations and multicollinearity."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.shape[1] < 2:
            return {"status": "insufficient_numeric_columns"}
        
        corr_matrix = numeric_df.corr().to_dict()
        
        # High correlations (potential multicollinearity)
        high_corr_pairs = []
        for i, col1 in enumerate(numeric_df.columns):
            for j, col2 in enumerate(numeric_df.columns):
                if i < j:
                    corr_val = numeric_df[col1].corr(numeric_df[col2])
                    if abs(corr_val) > 0.8:
                        high_corr_pairs.append({
                            "var1": col1,
                            "var2": col2,
                            "correlation": float(corr_val),
                        })
        
        # VIF approximation (simplified)
        vif_info = {}
        scaler = StandardScaler()
        scaled_df = pd.DataFrame(scaler.fit_transform(numeric_df), columns=numeric_df.columns)
        for col in scaled_df.columns:
            X = scaled_df.drop(col, axis=1)
            y = scaled_df[col]
            r_squared = 1 - (np.sum((y - X.mean()) ** 2) / np.sum((y - y.mean()) ** 2)) if np.sum((y - y.mean()) ** 2) > 0 else 0
            vif = 1 / (1 - r_squared) if r_squared < 1 else np.inf
            vif_info[col] = float(vif) if not np.isinf(vif) else 999.0
        
        return {
            "correlation_matrix": corr_matrix,
            "high_correlation_pairs": high_corr_pairs,
            "vif_estimates": vif_info,
            "multicollinearity_risk": len(high_corr_pairs) > 0,
        }

    @staticmethod
    def _outlier_detection(df: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers using IQR, Z-score, and Isolation Forest."""
        numeric_df = df.select_dtypes(include=[np.number])
        outlier_summary = {}
        all_outliers = set()
        
        for col in numeric_df.columns:
            series = df[col].dropna()
            if len(series) > 0:
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                
                lower_bound = q1 - EDAService.OUTLIER_IQR_MULTIPLIER * iqr
                upper_bound = q3 + EDAService.OUTLIER_IQR_MULTIPLIER * iqr
                
                iqr_outliers = series[(series < lower_bound) | (series > upper_bound)].index.tolist()
                
                z_scores = np.abs(stats.zscore(series))
                z_outliers = series[z_scores > 3].index.tolist()
                
                outlier_summary[col] = {
                    "iqr_outlier_count": len(iqr_outliers),
                    "z_score_outlier_count": len(z_outliers),
                    "outlier_percentage": float(len(iqr_outliers) / len(series) * 100),
                }
                
                all_outliers.update(iqr_outliers)
        
        # Isolation Forest for multivariate outliers
        if numeric_df.shape[0] > 10:
            iso_forest = IsolationForest(contamination=0.1, random_state=42)
            outlier_predictions = iso_forest.fit_predict(numeric_df.fillna(numeric_df.mean()))
            multivariate_outlier_count = int((outlier_predictions == -1).sum())
        else:
            multivariate_outlier_count = 0
        
        return {
            "column_outlier_summary": outlier_summary,
            "total_outlier_rows": len(all_outliers),
            "multivariate_outlier_count": multivariate_outlier_count,
            "overall_outlier_percentage": float(len(all_outliers) / df.shape[0] * 100),
        }

    @staticmethod
    def _missing_value_analysis(df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze missing values and patterns."""
        missing_summary = {}
        total_cells = df.shape[0] * df.shape[1]
        missing_cells = df.isna().sum().sum()
        
        for col in df.columns:
            missing_count = df[col].isna().sum()
            missing_pct = float(missing_count / df.shape[0] * 100)
            missing_summary[col] = {
                "missing_count": int(missing_count),
                "missing_percentage": missing_pct,
                "is_problematic": missing_pct > 30,  # >30% is problematic
            }
        
        return {
            "column_missing_summary": missing_summary,
            "total_missing_cells": int(missing_cells),
            "total_sparsity_percentage": float(missing_cells / total_cells * 100),
            "columns_with_high_missing": [col for col, info in missing_summary.items() if info["is_problematic"]],
        }

    @staticmethod
    def _student_clustering(df: pd.DataFrame, n_clusters: int = 4) -> Dict[str, Any]:
        """Segment students into clusters (unsupervised learning)."""
        numeric_df = df.select_dtypes(include=[np.number]).fillna(df.mean())
        
        if numeric_df.shape[0] < n_clusters:
            return {"status": "insufficient_samples"}
        
        scaler = StandardScaler()
        scaled_df = scaler.fit_transform(numeric_df)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(scaled_df)
        
        cluster_summary = {}
        for cluster_id in range(n_clusters):
            cluster_mask = clusters == cluster_id
            cluster_data = df[cluster_mask]
            
            cluster_summary[f"cluster_{cluster_id}"] = {
                "size": int(cluster_mask.sum()),
                "percentage": float(cluster_mask.sum() / len(df) * 100),
                "centroid": kmeans.cluster_centers_[cluster_id].tolist(),
                "mean_values": cluster_data.select_dtypes(include=[np.number]).mean().to_dict(),
            }
        
        return {
            "n_clusters": n_clusters,
            "cluster_summary": cluster_summary,
            "inertia": float(kmeans.inertia_),
        }

    @staticmethod
    def _risk_group_analysis(df: pd.DataFrame) -> Dict[str, Any]:
        """Identify at-risk student groups based on academic metrics."""
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.shape[0] == 0:
            return {"status": "no_numeric_data"}
        
        # Define risk score based on key metrics
        risk_scores = []
        for idx, row in df.iterrows():
            score_components = []
            
            # Low attendance risk
            if "attendance_rate" in df.columns:
                attendance = row["attendance_rate"]
                if pd.notna(attendance):
                    score_components.append(1 - (attendance / 100))
            
            # Low previous score risk
            if "previous_score" in df.columns:
                prev_score = row["previous_score"]
                if pd.notna(prev_score):
                    score_components.append(1 - (prev_score / 100))
            
            # Low study hours risk
            if "study_hours_per_week" in df.columns:
                study_hrs = row["study_hours_per_week"]
                if pd.notna(study_hrs):
                    score_components.append(1 - (study_hrs / 30))  # Assume 30 hrs is max
            
            # Low participation risk
            if "class_participation" in df.columns:
                participation = row["class_participation"]
                if pd.notna(participation):
                    score_components.append(1 - (participation / 100))
            
            # Low assignment completion risk
            if "assignment_completion" in df.columns:
                assignments = row["assignment_completion"]
                if pd.notna(assignments):
                    score_components.append(1 - (assignments / 100))
            
            if score_components:
                risk_score = float(np.mean(score_components))
                risk_scores.append(risk_score)
        
        risk_scores = np.array(risk_scores)
        
        low_risk = int((risk_scores < 0.3).sum())
        medium_risk = int(((risk_scores >= 0.3) & (risk_scores < EDAService.RISK_SCORE_THRESHOLD)).sum())
        high_risk = int((risk_scores >= EDAService.RISK_SCORE_THRESHOLD).sum())
        
        return {
            "risk_distribution": {
                "low_risk_count": low_risk,
                "medium_risk_count": medium_risk,
                "high_risk_count": high_risk,
                "low_risk_percentage": float(low_risk / len(risk_scores) * 100),
                "medium_risk_percentage": float(medium_risk / len(risk_scores) * 100),
                "high_risk_percentage": float(high_risk / len(risk_scores) * 100),
            },
            "at_risk_students": int(high_risk),
            "risk_score_distribution": {
                "mean": float(risk_scores.mean()),
                "std": float(risk_scores.std()),
                "min": float(risk_scores.min()),
                "max": float(risk_scores.max()),
            }
        }

    @staticmethod
    def _educational_analytics(df: pd.DataFrame) -> Dict[str, Any]:
        """Educational-specific analytics."""
        analytics = {}
        
        # Attendance vs Performance
        if "attendance_rate" in df.columns and "previous_score" in df.columns:
            valid_mask = df["attendance_rate"].notna() & df["previous_score"].notna()
            if valid_mask.sum() > 2:
                corr = df.loc[valid_mask, "attendance_rate"].corr(df.loc[valid_mask, "previous_score"])
                analytics["attendance_performance_correlation"] = float(corr)
        
        # Study hours vs Performance
        if "study_hours_per_week" in df.columns and "previous_score" in df.columns:
            valid_mask = df["study_hours_per_week"].notna() & df["previous_score"].notna()
            if valid_mask.sum() > 2:
                corr = df.loc[valid_mask, "study_hours_per_week"].corr(df.loc[valid_mask, "previous_score"])
                analytics["study_hours_performance_correlation"] = float(corr)
        
        # Sleep quality vs Performance
        if "sleep_hours" in df.columns and "previous_score" in df.columns:
            valid_mask = df["sleep_hours"].notna() & df["previous_score"].notna()
            if valid_mask.sum() > 2:
                corr = df.loc[valid_mask, "sleep_hours"].corr(df.loc[valid_mask, "previous_score"])
                analytics["sleep_performance_correlation"] = float(corr)
        
        # Assignment completion insight
        if "assignment_completion" in df.columns:
            avg_completion = df["assignment_completion"].mean()
            analytics["average_assignment_completion_rate"] = float(avg_completion) if pd.notna(avg_completion) else 0
        
        # Behavior insight
        if "behavioral_score" in df.columns:
            avg_behavior = df["behavioral_score"].mean()
            analytics["average_behavioral_score"] = float(avg_behavior) if pd.notna(avg_behavior) else 0
        
        return analytics

    @staticmethod
    def _data_quality_assessment(df: pd.DataFrame) -> float:
        """Calculate overall data quality score (0-100)."""
        quality_factors = []
        
        # Completeness (inverse of missing %)
        total_missing = df.isna().sum().sum()
        total_cells = df.shape[0] * df.shape[1]
        completeness = max(0, 100 - (total_missing / total_cells * 100))
        quality_factors.append(completeness)
        
        # Outlier score (fewer outliers = better)
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] > 0:
            outlier_count = 0
            for col in numeric_df.columns:
                q1 = numeric_df[col].quantile(0.25)
                q3 = numeric_df[col].quantile(0.75)
                iqr = q3 - q1
                outliers = ((numeric_df[col] < q1 - 1.5*iqr) | (numeric_df[col] > q3 + 1.5*iqr)).sum()
                outlier_count += outliers
            outlier_score = max(0, 100 - (outlier_count / len(numeric_df) * 20))
            quality_factors.append(outlier_score)
        
        # Consistency (low coefficient of variation)
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] > 0:
            cv_scores = []
            for col in numeric_df.columns:
                mean_val = numeric_df[col].mean()
                std_val = numeric_df[col].std()
                if mean_val != 0:
                    cv = std_val / mean_val
                    cv_scores.append(min(100, 100 / (1 + cv)))
            if cv_scores:
                consistency = float(np.mean(cv_scores))
                quality_factors.append(consistency)
        
        overall_quality = float(np.mean(quality_factors)) if quality_factors else 0
        return min(100, max(0, overall_quality))
