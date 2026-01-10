import numpy as np
from app.ml.training import model_trainer
from app.ml.feature_engineering import feature_engineer
from app.config import get_logger, settings
from typing import Tuple, Dict, Any

logger = get_logger(__name__)


class ModelInference:
    """Handle model inference for predictions."""
    
    def __init__(self):
        """Initialize inference engine."""
        self.regression_model = None
        self.classification_model = None
        self.label_encoder = None
        self._load_models()
    
    def _load_models(self):
        """Load trained models."""
        model_trainer.load_models()
        self.regression_model = model_trainer.regression_model
        self.classification_model = model_trainer.classification_model
        self.pass_fail_model = model_trainer.pass_fail_model
        self.improvement_model = model_trainer.improvement_model
        self.label_encoder = model_trainer.label_encoder
        
        if self.regression_model is None or self.classification_model is None:
            logger.warning("Models not found. Training new models...")
            model_trainer.train()
            self.regression_model = model_trainer.regression_model
            self.classification_model = model_trainer.classification_model
            self.pass_fail_model = model_trainer.pass_fail_model
            self.improvement_model = model_trainer.improvement_model
            self.label_encoder = model_trainer.label_encoder
    
    def predict_score(self, student_data: Dict[str, Any]) -> Tuple[float, float]:
        """
        Predict student's score.
        
        Returns:
            Tuple of (predicted_score, confidence)
        """
        # Create feature vector
        X = feature_engineer.create_feature_vector(student_data)
        
        # Scale features
        X_scaled = feature_engineer.scale_features(X)
        
        # Predict
        predicted_score = self.regression_model.predict(X_scaled)[0]
        predicted_score = float(np.clip(predicted_score, 0, 100))
        
        # Get confidence from model (use prediction variance)
        tree_predictions = np.array([
            tree.predict(X_scaled)[0] for tree in self.regression_model.estimators_
        ])
        confidence = 1.0 - (np.std(tree_predictions) / 100.0)
        confidence = float(np.clip(confidence, 0, 1))
        
        return predicted_score, confidence
    
    def predict_risk_level(self, X_scaled: np.ndarray, predicted_score: float) -> str:
        """Determine risk level using classifier with score fallback."""
        if self.classification_model and self.label_encoder:
            try:
                pred = self.classification_model.predict(X_scaled)[0]
                return str(self.label_encoder.inverse_transform([pred])[0])
            except Exception:
                pass
        if predicted_score >= 75:
            return "low"
        if predicted_score >= 50:
            return "medium"
        return "high"
    
    def predict(self, student_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Make complete prediction for student.
        
        Returns:
            Dictionary with predicted_score, risk_level, and confidence
        """
        predicted_score, confidence = self.predict_score(student_data)

        # Reuse scaled features to avoid recompute
        X = feature_engineer.create_feature_vector(student_data)
        X_scaled = feature_engineer.scale_features(X)

        risk_level = self.predict_risk_level(X_scaled, predicted_score)

        pass_fail_probability = None
        pass_fail_label = None
        if self.pass_fail_model is not None:
            try:
                proba = self.pass_fail_model.predict_proba(X_scaled)[0][1]
                pass_fail_probability = float(np.clip(proba, 0, 1))
                pass_fail_label = "pass" if pass_fail_probability >= 0.5 else "fail"
            except Exception:
                pass

        improvement_probability = None
        if self.improvement_model is not None:
            try:
                proba_imp = self.improvement_model.predict_proba(X_scaled)[0][1]
                improvement_probability = float(np.clip(proba_imp, 0, 1))
            except Exception:
                pass

        return {
            "predicted_score": predicted_score,
            "predicted_risk_level": risk_level,
            "confidence_score": confidence,
            "pass_fail": pass_fail_label,
            "pass_fail_probability": pass_fail_probability,
            "improvement_probability": improvement_probability,
        }


# Global instance
model_inference = ModelInference()
