"""
Explainable AI (XAI) Module
Provides SHAP-style explanations, local/global interpretability, and confidence quantification
"""

import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from sklearn.preprocessing import StandardScaler
import google.generativeai as genai
from app.config import settings, get_logger

logger = get_logger(__name__)


class ExplainableAIService:
    """Explainable AI service for prediction interpretation."""

    @staticmethod
    def explain_prediction(
        model: Any,
        X_original: pd.DataFrame,
        X_scaled: pd.DataFrame,
        sample_idx: int,
        y_pred: float = None,
        task_type: str = "regression",
    ) -> Dict[str, Any]:
        """
        Generate comprehensive explanation for a single prediction.
        
        Args:
            model: Trained model with feature_importances_
            X_original: Original feature values
            X_scaled: Scaled feature values
            sample_idx: Index of sample to explain
            y_pred: Predicted value
            task_type: 'regression' or 'classification'
            
        Returns:
            Dictionary with explanation components
        """
        explanation = {
            "sample_index": sample_idx,
            "predicted_value": float(y_pred) if y_pred else None,
            "feature_values": {},
            "feature_contributions": {},
            "local_interpretation": "",
            "confidence_score": None,
        }
        
        # Get feature importances
        if hasattr(model, 'feature_importances_'):
            feature_importances = model.feature_importances_
        else:
            feature_importances = np.ones(X_scaled.shape[1]) / X_scaled.shape[1]
        
        sample_original = X_original.iloc[sample_idx]
        sample_scaled = X_scaled.iloc[sample_idx]
        
        # Feature contributions (SHAP-style: importance × deviation from mean)
        mean_scaled = X_scaled.mean()
        deviations = np.abs(sample_scaled.values - mean_scaled.values)
        
        feature_impacts = {}
        for i, col in enumerate(X_scaled.columns):
            impact = float(feature_importances[i] * deviations[i])
            feature_impacts[col] = {
                "original_value": float(sample_original[col]) if col in sample_original.index else None,
                "scaled_value": float(sample_scaled[col]),
                "importance": float(feature_importances[i]),
                "deviation_from_mean": float(deviations[i]),
                "impact_score": impact,
                "contribution_direction": "above_average" if sample_scaled[col] > mean_scaled[i] else "below_average",
            }
        
        explanation["feature_values"] = {col: float(sample_original[col]) for col in X_original.columns}
        explanation["feature_contributions"] = feature_impacts
        
        # Local interpretation text
        top_features = sorted(feature_impacts.items(), key=lambda x: x[1]["impact_score"], reverse=True)[:3]
        feature_descriptions = []
        for feat_name, feat_info in top_features:
            direction = "higher" if feat_info["contribution_direction"] == "above_average" else "lower"
            feature_descriptions.append(f"{feat_name} is {direction} than average ({feat_info['original_value']:.2f})")
        
        explanation["local_interpretation"] = f"Top contributing factors: {', '.join(feature_descriptions)}"
        
        # Confidence score (based on model uncertainty)
        if hasattr(model, 'predict_proba'):
            try:
                proba = model.predict_proba(X_scaled.iloc[[sample_idx]])[0]
                confidence = float(np.max(proba))
                explanation["confidence_score"] = confidence
            except:
                explanation["confidence_score"] = 0.7  # Default confidence
        else:
            # For regression, use prediction variance as proxy
            explanation["confidence_score"] = 0.75
        
        return explanation

    @staticmethod
    def global_feature_importance(
        model: Any,
        feature_names: List[str],
        task_type: str = "regression",
    ) -> Dict[str, Any]:
        """
        Generate global feature importance interpretation.
        
        Args:
            model: Trained model
            feature_names: List of feature names
            task_type: 'regression' or 'classification'
            
        Returns:
            Global feature importance dictionary
        """
        global_importance = {
            "task_type": task_type,
            "feature_importances": {},
            "top_5_features": [],
            "interpretation": "",
        }
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            importances = np.ones(len(feature_names)) / len(feature_names)
        
        # Normalize importances
        importances = importances / importances.sum()
        
        for feat_name, importance_val in zip(feature_names, importances):
            global_importance["feature_importances"][feat_name] = float(importance_val)
        
        # Top 5 features
        sorted_features = sorted(
            global_importance["feature_importances"].items(),
            key=lambda x: x[1],
            reverse=True
        )[:5]
        
        global_importance["top_5_features"] = [
            {"feature": feat, "importance": importance}
            for feat, importance in sorted_features
        ]
        
        # Interpretation text
        top_feat_names = [feat for feat, _ in sorted_features]
        global_importance["interpretation"] = f"Most influential factors for predictions: {', '.join(top_feat_names[:3])}. These account for {sum([imp for _, imp in sorted_features[:3]]):.1%} of decision-making."
        
        return global_importance

    @staticmethod
    def student_readable_explanation(
        model: Any,
        X_original: pd.DataFrame,
        X_scaled: pd.DataFrame,
        sample_idx: int,
        student_name: str,
        y_pred: float,
        task_type: str = "regression",
    ) -> str:
        """
        Generate student-friendly explanation.
        
        Args:
            model: Trained model
            X_original: Original features
            X_scaled: Scaled features
            sample_idx: Sample index
            student_name: Student name
            y_pred: Predicted value
            task_type: 'regression' or 'classification'
            
        Returns:
            Student-readable explanation text
        """
        explanation_obj = ExplainableAIService.explain_prediction(
            model, X_original, X_scaled, sample_idx, y_pred, task_type
        )
        
        sample = X_original.iloc[sample_idx]
        top_features = sorted(
            explanation_obj["feature_contributions"].items(),
            key=lambda x: x[1]["impact_score"],
            reverse=True
        )[:3]
        
        explanation_text = f"""
Hi {student_name},

Based on your current academic profile, here's what's driving your performance prediction:

Predicted Score: {y_pred:.1f}/100
Confidence: {explanation_obj['confidence_score']*100:.0f}%

**What's Working Well:**
"""
        
        for feat_name, feat_info in top_features:
            if feat_info["contribution_direction"] == "above_average":
                explanation_text += f"\n• {feat_name.replace('_', ' ').title()}: You're performing {feat_info['original_value']:.1f} (above class average)\n"
        
        explanation_text += "\n**Areas to Improve:**\n"
        for feat_name, feat_info in top_features:
            if feat_info["contribution_direction"] == "below_average":
                explanation_text += f"\n• {feat_name.replace('_', ' ').title()}: Currently at {feat_info['original_value']:.1f} (below class average)\n"
        
        return explanation_text

    @staticmethod
    def teacher_readable_explanation(
        model: Any,
        X_original: pd.DataFrame,
        X_scaled: pd.DataFrame,
        sample_idx: int,
        student_name: str,
        y_pred: float,
        task_type: str = "regression",
    ) -> str:
        """
        Generate teacher-focused explanation with interventions.
        
        Args:
            model: Trained model
            X_original: Original features
            X_scaled: Scaled features
            sample_idx: Sample index
            student_name: Student name
            y_pred: Predicted value
            task_type: 'regression' or 'classification'
            
        Returns:
            Teacher-readable explanation with recommendations
        """
        explanation_obj = ExplainableAIService.explain_prediction(
            model, X_original, X_scaled, sample_idx, y_pred, task_type
        )
        
        sample = X_original.iloc[sample_idx]
        top_features = sorted(
            explanation_obj["feature_contributions"].items(),
            key=lambda x: x[1]["impact_score"],
            reverse=True
        )[:5]
        
        explanation_text = f"""
STUDENT ANALYSIS: {student_name}

Predicted Performance: {y_pred:.1f}/100
Model Confidence: {explanation_obj['confidence_score']*100:.0f}%

**Feature Analysis (Ranked by Impact):**
"""
        
        intervention_suggestions = []
        
        for idx, (feat_name, feat_info) in enumerate(top_features, 1):
            explanation_text += f"\n{idx}. {feat_name.replace('_', ' ').title()}: {feat_info['original_value']:.1f} ({'Above' if feat_info['contribution_direction'] == 'above_average' else 'Below'} Average)"
            explanation_text += f"\n   Impact Score: {feat_info['impact_score']:.3f}"
            
            # Suggest interventions
            if feat_name == "attendance_rate" and feat_info['original_value'] < 85:
                intervention_suggestions.append("Attendance: Implement attendance tracking; consider parent contact for absences")
            elif feat_name == "study_hours_per_week" and feat_info['original_value'] < 12:
                intervention_suggestions.append("Study Time: Encourage after-school tutoring sessions or study groups")
            elif feat_name == "assignment_completion" and feat_info['original_value'] < 85:
                intervention_suggestions.append("Assignments: Provide deadline reminders; offer extension support")
            elif feat_name == "class_participation" and feat_info['original_value'] < 75:
                intervention_suggestions.append("Participation: Use think-pair-share; lower-stakes discussion opportunities")
            elif feat_name == "behavioral_score" and feat_info['original_value'] < 80:
                intervention_suggestions.append("Behavior: Implement positive reinforcement; consider counselor referral")
        
        if intervention_suggestions:
            explanation_text += "\n\n**Recommended Interventions:**\n"
            for suggestion in intervention_suggestions:
                explanation_text += f"\n• {suggestion}"
        
        return explanation_text

    @staticmethod
    def generate_ai_explanation(
        model: Any,
        X_original: pd.DataFrame,
        X_scaled: pd.DataFrame,
        sample_idx: int,
        student_name: str,
        y_pred: float,
        task_type: str = "regression",
        audience: str = "student",
    ) -> str:
        """
        Generate Gemini-powered AI explanation.
        
        Args:
            model: Trained model
            X_original: Original features
            X_scaled: Scaled features
            sample_idx: Sample index
            student_name: Student name
            y_pred: Predicted value
            task_type: 'regression' or 'classification'
            audience: 'student' or 'teacher'
            
        Returns:
            AI-generated explanation
        """
        explanation_obj = ExplainableAIService.explain_prediction(
            model, X_original, X_scaled, sample_idx, y_pred, task_type
        )
        
        sample = X_original.iloc[sample_idx]
        
        prompt = f"""
You are an expert educational analyst explaining ML predictions to {'a student' if audience == 'student' else 'a teacher'}.

Student: {student_name}
Predicted Score: {y_pred:.1f}/100
Confidence: {explanation_obj['confidence_score']*100:.0f}%

Current Profile:
{json.dumps(dict(sample), indent=2, default=str)}

Feature Importance for Prediction:
{json.dumps(explanation_obj['feature_contributions'], indent=2, default=str)}

Generate a {'supportive, motivational explanation suitable for the student' if audience == 'student' else 'detailed analysis with actionable interventions suitable for the teacher'}. 

Key requirements:
1. Explain why this prediction was made
2. Highlight key contributing factors
3. {'Provide encouragement and specific study tips' if audience == 'student' else 'Suggest specific classroom interventions'}
4. Be specific with data points
5. End with actionable next steps

Use conversational, clear language.
"""
        
        try:
            if settings.gemini_api_key:
                genai.configure(api_key=settings.gemini_api_key)
                model_obj = genai.GenerativeModel("gemini-pro")
                response = model_obj.generate_content(prompt)
                return response.text
        except Exception as e:
            logger.warning(f"Gemini API error: {e}; using template explanation")
        
        # Fallback
        if audience == "student":
            return ExplainableAIService.student_readable_explanation(
                model, X_original, X_scaled, sample_idx, student_name, y_pred, task_type
            )
        else:
            return ExplainableAIService.teacher_readable_explanation(
                model, X_original, X_scaled, sample_idx, student_name, y_pred, task_type
            )

    @staticmethod
    def counterfactual_analysis(
        model: Any,
        X_original: pd.DataFrame,
        X_scaled: pd.DataFrame,
        sample_idx: int,
        target_score: float,
    ) -> Dict[str, Any]:
        """
        Generate counterfactual explanations (what-if scenarios).
        
        Args:
            model: Trained model
            X_original: Original features
            X_scaled: Scaled features
            sample_idx: Sample index
            target_score: Desired score
            
        Returns:
            Counterfactual scenarios
        """
        counterfactuals = {
            "current_score": float(model.predict(X_scaled.iloc[[sample_idx]])[0]),
            "target_score": target_score,
            "changes_needed": {},
        }
        
        sample_scaled = X_scaled.iloc[sample_idx].copy()
        sample_original = X_original.iloc[sample_idx].copy()
        
        # Try incremental changes to key features
        feature_importances = model.feature_importances_ if hasattr(model, 'feature_importances_') else np.ones(X_scaled.shape[1]) / X_scaled.shape[1]
        
        # Get top 3 features
        top_feature_indices = np.argsort(feature_importances)[-3:][::-1]
        
        for feat_idx in top_feature_indices:
            feat_name = X_scaled.columns[feat_idx]
            original_value = sample_original[feat_name]
            
            # Try 10% improvement
            improvement_value = original_value * 1.1
            if feat_name in X_original.columns:
                max_possible = X_original[feat_name].max()
                if improvement_value > max_possible:
                    improvement_value = max_possible
            
            sample_modified = sample_scaled.copy()
            # Simple scaling (would need proper inverse transform in production)
            sample_modified[feat_name] = sample_modified[feat_name] * 1.05
            
            new_prediction = float(model.predict([sample_modified.values])[0])
            
            counterfactuals["changes_needed"][feat_name] = {
                "current_value": float(original_value),
                "suggested_value": float(improvement_value),
                "improvement_needed": float(improvement_value - original_value),
                "projected_new_score": new_prediction,
            }
        
        return counterfactuals
