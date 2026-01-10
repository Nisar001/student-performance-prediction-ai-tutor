import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from app.config import settings, get_logger
from typing import Tuple, Dict, Any
import joblib
import os

logger = get_logger(__name__)


class FeatureEngineer:
    """Handle feature engineering for student data."""
    
    def __init__(self):
        """Initialize feature engineer."""
        self.scaler = None
        self.feature_names = settings.feature_names
        self.scaler_type = settings.feature_scaler_type
        self._load_or_create_scaler()
    
    def _load_or_create_scaler(self):
        """Load existing scaler or create new one."""
        scaler_path = settings.scaler_path
        
        if os.path.exists(scaler_path):
            try:
                self.scaler = joblib.load(scaler_path)
                logger.info(f"Loaded scaler from {scaler_path}")
                return
            except Exception as e:
                logger.warning(f"Could not load scaler: {e}. Creating new one.")
        
        # Create new scaler
        if self.scaler_type.lower() == "minmax":
            self.scaler = MinMaxScaler()
        else:
            self.scaler = StandardScaler()
        
        logger.info(f"Created new {self.scaler_type} scaler")
    
    def extract_features(self, student_data: Dict[str, Any]) -> Dict[str, float]:
        """Extract features from student data."""
        features = {}
        
        for feature_name in self.feature_names:
            if feature_name in student_data:
                features[feature_name] = student_data[feature_name]
            else:
                # Default value if missing
                features[feature_name] = 0.0
        
        return features
    
    def create_feature_vector(self, student_data: Dict[str, Any]) -> np.ndarray:
        """Create feature vector from student data."""
        features = self.extract_features(student_data)
        values = [features.get(name, 0.0) for name in self.feature_names]
        return np.array(values).reshape(1, -1)
    
    def fit_scaler(self, X: np.ndarray):
        """Fit scaler on data."""
        self.scaler.fit(X)
        logger.info(f"Scaler fitted on {X.shape[0]} samples")
    
    def scale_features(self, X: np.ndarray) -> np.ndarray:
        """Scale features using fitted scaler."""
        return self.scaler.transform(X)
    
    def save_scaler(self):
        """Save scaler to disk."""
        os.makedirs(settings.ml_model_path, exist_ok=True)
        scaler_path = settings.scaler_path
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"Scaler saved to {scaler_path}")
    
    def create_advanced_features(self, student_data: Dict[str, Any]) -> Dict[str, float]:
        """Create advanced/engineered features."""
        features = self.extract_features(student_data)
        
        # Academic performance ratio
        features["academic_consistency"] = (
            (features.get("attendance_rate", 0) + 
             features.get("assignment_completion", 0)) / 2
        )
        
        # Learning engagement
        features["engagement_level"] = (
            (features.get("class_participation", 0) +
             features.get("practice_tests_completed", 0) / 10) / 2
        )
        
        # Health factor (sleep-based)
        features["health_factor"] = min(features.get("sleep_hours", 0) / 8.0 * 100, 100)
        
        return features


# Global instance
feature_engineer = FeatureEngineer()
