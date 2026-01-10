"""
AI-Generated EDA Insights using Google Gemini
Converts raw EDA results into human-readable, actionable insights
"""

import json
from typing import Dict, Any
import google.generativeai as genai
from app.config import settings, get_logger

logger = get_logger(__name__)


class EDAInsightsService:
    """Generate AI-powered EDA insights using Gemini LLM."""

    @staticmethod
    def initialize_gemini():
        """Initialize Gemini API."""
        if settings.gemini_api_key:
            genai.configure(api_key=settings.gemini_api_key)
        else:
            logger.warning("GEMINI_API_KEY not set; using fallback templates")

    @staticmethod
    def generate_executive_summary(eda_results: Dict[str, Any], dataset_name: str = "Dataset") -> str:
        """
        Generate executive-level summary for management.
        
        Args:
            eda_results: EDA results dictionary
            dataset_name: Name of the dataset
            
        Returns:
            AI-generated executive summary
        """
        prompt = EDAInsightsService._build_executive_prompt(eda_results, dataset_name)
        
        try:
            model = genai.GenerativeModel("gemini-pro")
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            logger.warning(f"Gemini API error: {e}; using fallback template")
            return EDAInsightsService._fallback_executive_summary(eda_results, dataset_name)

    @staticmethod
    def generate_teacher_insights(eda_results: Dict[str, Any], dataset_name: str = "Dataset") -> str:
        """
        Generate teacher-level insights for classroom action.
        
        Args:
            eda_results: EDA results dictionary
            dataset_name: Name of the dataset
            
        Returns:
            AI-generated teacher insights
        """
        prompt = EDAInsightsService._build_teacher_prompt(eda_results, dataset_name)
        
        try:
            model = genai.GenerativeModel("gemini-pro")
            response = model.generate_content(prompt)
            return response.text
        except Exception as e:
            logger.warning(f"Gemini API error: {e}; using fallback template")
            return EDAInsightsService._fallback_teacher_insights(eda_results, dataset_name)

    @staticmethod
    def detect_data_quality_alerts(eda_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect and alert on data quality issues.
        
        Args:
            eda_results: EDA results dictionary
            
        Returns:
            Dictionary with alerts and severity levels
        """
        alerts = {
            "critical": [],
            "warning": [],
            "info": [],
        }
        
        # Data quality score check
        quality_score = eda_results.get("data_quality_score", 0)
        if quality_score < 50:
            alerts["critical"].append(f"Low data quality score ({quality_score:.1f}). Data may need cleaning before modeling.")
        elif quality_score < 70:
            alerts["warning"].append(f"Moderate data quality ({quality_score:.1f}). Review data for issues.")
        
        # Missing value check
        missing_analysis = eda_results.get("missing_value_analysis", {})
        cols_with_high_missing = missing_analysis.get("columns_with_high_missing", [])
        if cols_with_high_missing:
            alerts["critical"].append(f"Columns with >30% missing: {', '.join(cols_with_high_missing)}")
        
        # Outlier check
        outlier_analysis = eda_results.get("outlier_analysis", {})
        outlier_pct = outlier_analysis.get("overall_outlier_percentage", 0)
        if outlier_pct > 20:
            alerts["warning"].append(f"High outlier percentage ({outlier_pct:.1f}%). Consider robust scaling.")
        
        # Multicollinearity check
        corr_analysis = eda_results.get("correlation_analysis", {})
        high_corr_pairs = corr_analysis.get("high_correlation_pairs", [])
        if high_corr_pairs:
            pair_strs = [f"{p['var1']}-{p['var2']} ({p['correlation']:.2f})" for p in high_corr_pairs[:3]]
            alerts["warning"].append(f"Multicollinearity detected: {', '.join(pair_strs)}")
        
        # Risk group check
        risk_analysis = eda_results.get("risk_group_analysis", {})
        risk_dist = risk_analysis.get("risk_distribution", {})
        high_risk_pct = risk_dist.get("high_risk_percentage", 0)
        if high_risk_pct > 25:
            alerts["critical"].append(f"High percentage of at-risk students ({high_risk_pct:.1f}%). Intervention needed.")
        
        # Normality check
        dist_analysis = eda_results.get("distribution_analysis", {})
        skewed_cols = [col for col, info in dist_analysis.items() if info.get("is_skewed")]
        if skewed_cols:
            alerts["info"].append(f"Skewed distributions: {', '.join(skewed_cols[:3])}. Consider transformation.")
        
        return alerts

    @staticmethod
    def detect_hidden_patterns(eda_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        AI-driven pattern detection and anomaly identification.
        
        Args:
            eda_results: EDA results dictionary
            
        Returns:
            Dictionary with detected patterns
        """
        patterns = {
            "strong_correlations": [],
            "weak_correlations": [],
            "unexpected_findings": [],
            "data_anomalies": [],
        }
        
        # Extract strong correlations
        corr_analysis = eda_results.get("correlation_analysis", {})
        high_corr_pairs = corr_analysis.get("high_correlation_pairs", [])
        for pair in high_corr_pairs:
            patterns["strong_correlations"].append({
                "var1": pair["var1"],
                "var2": pair["var2"],
                "correlation": pair["correlation"],
                "interpretation": f"{pair['var1']} and {pair['var2']} are highly related ({abs(pair['correlation']):.2f})",
            })
        
        # Attendance-Performance correlation
        edu_analytics = eda_results.get("educational_insights", {})
        attendance_corr = edu_analytics.get("attendance_performance_correlation", 0)
        if abs(attendance_corr) > 0.5:
            patterns["strong_correlations"].append({
                "var1": "attendance_rate",
                "var2": "previous_score",
                "correlation": attendance_corr,
                "interpretation": f"Strong {'positive' if attendance_corr > 0 else 'negative'} relationship between attendance and performance",
            })
        
        # Sleep-Performance correlation
        sleep_corr = edu_analytics.get("sleep_performance_correlation", 0)
        if abs(sleep_corr) < 0.2:
            patterns["weak_correlations"].append({
                "vars": ["sleep_hours", "previous_score"],
                "correlation": sleep_corr,
                "note": "Weak sleep-performance relationship; other factors may be more important",
            })
        
        # Risk group anomalies
        risk_analysis = eda_results.get("risk_group_analysis", {})
        risk_dist = risk_analysis.get("risk_distribution", {})
        if risk_dist.get("high_risk_percentage", 0) > 30:
            patterns["data_anomalies"].append({
                "type": "high_at_risk_rate",
                "severity": "critical",
                "description": f"{risk_dist.get('high_risk_percentage', 0):.1f}% of students are at high risk",
            })
        
        # Outlier anomalies
        outlier_analysis = eda_results.get("outlier_analysis", {})
        if outlier_analysis.get("overall_outlier_percentage", 0) > 15:
            patterns["data_anomalies"].append({
                "type": "high_outlier_rate",
                "severity": "warning",
                "description": f"{outlier_analysis.get('overall_outlier_percentage', 0):.1f}% of records are outliers",
            })
        
        return patterns

    @staticmethod
    def generate_bias_analysis(eda_results: Dict[str, Any]) -> Dict[str, Any]:
        """
        Detect potential biases in the dataset.
        
        Args:
            eda_results: EDA results dictionary
            
        Returns:
            Dictionary with bias analysis
        """
        bias_findings = {
            "sampling_bias": [],
            "measurement_bias": [],
            "processing_bias": [],
            "recommendations": [],
        }
        
        # Check for imbalanced risk distribution
        risk_analysis = eda_results.get("risk_group_analysis", {})
        risk_dist = risk_analysis.get("risk_distribution", {})
        low_risk_pct = risk_dist.get("low_risk_percentage", 0)
        high_risk_pct = risk_dist.get("high_risk_percentage", 0)
        
        if high_risk_pct > 40 or low_risk_pct < 20:
            bias_findings["sampling_bias"].append({
                "type": "imbalanced_class_distribution",
                "severity": "high",
                "description": f"Risk distribution skewed: {low_risk_pct:.1f}% low-risk, {high_risk_pct:.1f}% high-risk",
                "impact": "Models may favor majority class; consider stratified sampling",
            })
        
        # Check for missing value patterns (potential MCAR/MAR)
        missing_analysis = eda_results.get("missing_value_analysis", {})
        cols_with_missing = {k: v for k, v in missing_analysis.get("column_missing_summary", {}).items() 
                            if v.get("missing_percentage", 0) > 0}
        if cols_with_missing:
            bias_findings["measurement_bias"].append({
                "type": "missing_data_pattern",
                "severity": "medium",
                "description": f"{len(cols_with_missing)} columns have missing values",
                "impact": "Could introduce bias if missing not random (MCAR)",
            })
        
        # Check for high variance (measurement noise)
        desc_stats = eda_results.get("descriptive_stats", {})
        high_cv_cols = []
        for col, stats_info in desc_stats.items():
            cv = stats_info.get("cv", 0)
            if cv > 0.5:
                high_cv_cols.append(col)
        
        if high_cv_cols:
            bias_findings["measurement_bias"].append({
                "type": "high_variance_features",
                "severity": "medium",
                "features": high_cv_cols,
                "description": "High variance in features may indicate measurement noise",
            })
        
        # Recommendations
        if bias_findings["sampling_bias"] or bias_findings["measurement_bias"]:
            bias_findings["recommendations"].append("Consider stratified cross-validation to account for class imbalance")
            bias_findings["recommendations"].append("Apply robust imputation for missing values")
            bias_findings["recommendations"].append("Use regularization to reduce overfitting to noisy features")
        
        return bias_findings

    @staticmethod
    def _build_executive_prompt(eda_results: Dict[str, Any], dataset_name: str) -> str:
        """Build executive summary prompt."""
        quality_score = eda_results.get("data_quality_score", 0)
        dataset_shape = eda_results.get("dataset_shape", {})
        risk_analysis = eda_results.get("risk_group_analysis", {})
        risk_dist = risk_analysis.get("risk_distribution", {})
        
        prompt = f"""
You are an experienced educational data analyst and school administrator advisor.

Analyze the following EDA results and produce a concise EXECUTIVE SUMMARY (150-200 words) suitable for school leadership and board members.

Dataset: {dataset_name}
- Rows: {dataset_shape.get('rows', 'N/A')}
- Columns: {dataset_shape.get('columns', 'N/A')}
- Data Quality Score: {quality_score:.1f}/100
- At-Risk Students: {risk_dist.get('high_risk_percentage', 0):.1f}%

Full EDA Results:
{json.dumps(eda_results, indent=2, default=str)}

REQUIREMENTS:
1. Start with key finding about student performance or risk
2. Highlight data quality level
3. Mention specific actionable insights
4. Include at-risk student percentage and implications
5. End with 1-2 top recommendations for action

Use professional language. Be specific with percentages and metrics.
"""
        return prompt

    @staticmethod
    def _build_teacher_prompt(eda_results: Dict[str, Any], dataset_name: str) -> str:
        """Build teacher insights prompt."""
        edu_analytics = eda_results.get("educational_insights", {})
        risk_analysis = eda_results.get("risk_group_analysis", {})
        
        prompt = f"""
You are an expert educational consultant helping teachers improve student outcomes.

Analyze the following EDA results and produce ACTIONABLE INSIGHTS (250-300 words) that a teacher can use immediately in their classroom.

Dataset: {dataset_name}
Key Metrics:
- Attendance-Performance Correlation: {edu_analytics.get('attendance_performance_correlation', 0):.2f}
- Study Hours-Performance Correlation: {edu_analytics.get('study_hours_performance_correlation', 0):.2f}
- Average Assignment Completion: {edu_analytics.get('average_assignment_completion_rate', 0):.1f}%

Full EDA Results:
{json.dumps(eda_results, indent=2, default=str)}

REQUIREMENTS:
1. Identify top 3 factors influencing student performance
2. Highlight specific at-risk student groups
3. Provide 3-5 concrete classroom interventions
4. Include data on which behaviors correlate with success
5. Address assignment completion and participation patterns

Use conversational, actionable language. Be specific with numbers.
"""
        return prompt

    @staticmethod
    def _fallback_executive_summary(eda_results: Dict[str, Any], dataset_name: str) -> str:
        """Fallback executive summary when Gemini unavailable."""
        quality_score = eda_results.get("data_quality_score", 0)
        dataset_shape = eda_results.get("dataset_shape", {})
        risk_analysis = eda_results.get("risk_group_analysis", {})
        risk_dist = risk_analysis.get("risk_distribution", {})
        
        summary = f"""
EXECUTIVE SUMMARY: {dataset_name}

Dataset Overview:
- Total Students: {dataset_shape.get('rows', 'N/A')}
- Data Quality Score: {quality_score:.1f}/100
- Data Completeness: {'Good' if quality_score > 80 else 'Adequate' if quality_score > 60 else 'Poor'}

Key Findings:
- At-Risk Students: {risk_dist.get('high_risk_percentage', 0):.1f}% ({risk_dist.get('high_risk_count', 0)} students)
- Medium Risk: {risk_dist.get('medium_risk_percentage', 0):.1f}%
- Low Risk: {risk_dist.get('low_risk_percentage', 0):.1f}%

Data Quality Issues:
- Missing Data: {eda_results.get('missing_value_analysis', {}).get('total_sparsity_percentage', 0):.2f}%
- Outliers Detected: {eda_results.get('outlier_analysis', {}).get('overall_outlier_percentage', 0):.1f}%

Recommendation: Focus intervention efforts on the {risk_dist.get('high_risk_count', 0)} high-risk students identified in analysis.
"""
        return summary

    @staticmethod
    def _fallback_teacher_insights(eda_results: Dict[str, Any], dataset_name: str) -> str:
        """Fallback teacher insights when Gemini unavailable."""
        edu_analytics = eda_results.get("educational_insights", {})
        
        attendance_corr = edu_analytics.get("attendance_performance_correlation", 0)
        study_corr = edu_analytics.get("study_hours_performance_correlation", 0)
        
        insights = f"""
CLASSROOM INSIGHTS: {dataset_name}

Performance Drivers:
1. Attendance Impact: {'Strong' if abs(attendance_corr) > 0.5 else 'Moderate' if abs(attendance_corr) > 0.3 else 'Weak'} correlation ({attendance_corr:.2f})
2. Study Hours Impact: {'Strong' if abs(study_corr) > 0.5 else 'Moderate' if abs(study_corr) > 0.3 else 'Weak'} correlation ({study_corr:.2f})
3. Assignment Completion: {edu_analytics.get('average_assignment_completion_rate', 0):.1f}% average

Recommended Actions:
1. Monitor attendance closely - it's a key predictor of performance
2. Encourage increased study hours outside of class
3. Improve assignment completion support programs
4. Provide extra tutoring to the {eda_results.get('risk_group_analysis', {}).get('risk_distribution', {}).get('high_risk_count', 0)} identified at-risk students
5. Track behavioral patterns - behavioral scores influence outcomes
"""
        return insights
