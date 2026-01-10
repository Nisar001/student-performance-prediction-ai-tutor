"""
Advanced Reporting & Insights Module
Generates comprehensive multi-format reports, institutional analytics, and risk alerts.
"""

import json
import pandas as pd
from datetime import datetime
from typing import Dict, List, Any, Optional
from enum import Enum
import google.generativeai as genai
from app.config import settings, get_logger

logger = get_logger(__name__)


class ReportFormat(str, Enum):
    """Supported report formats."""
    JSON = "json"
    HTML = "html"
    PDF_READY = "pdf_ready"
    EXCEL_COMPATIBLE = "excel_compatible"


class ReportingService:
    """Advanced reporting and institutional analytics."""

    @staticmethod
    def generate_student_report(
        student_name: str,
        current_score: float,
        predicted_score: float,
        eda_insights: Dict[str, Any],
        explanations: Dict[str, Any],
        study_plan: Dict[str, Any],
        weak_areas: List[str],
        strong_areas: List[str],
        format: ReportFormat = ReportFormat.JSON,
    ) -> Dict[str, Any]:
        """
        Generate comprehensive individual student report.
        
        Args:
            student_name: Student's name
            current_score: Current/recent score
            predicted_score: ML predicted score
            eda_insights: EDA insights from EDAInsightsService
            explanations: XAI explanations from ExplainableAIService
            study_plan: Study plan from EnhancedAITutorService
            weak_areas: List of weak areas
            strong_areas: List of strong areas
            format: Report format
            
        Returns:
            Comprehensive student report
        """
        report = {
            "report_type": "INDIVIDUAL_STUDENT_ANALYSIS",
            "generated_at": datetime.now().isoformat(),
            "student_name": student_name,
            "report_period": "Current Academic Term",
            
            # Executive Summary
            "executive_summary": {
                "current_performance": {
                    "latest_score": float(current_score),
                    "predicted_score": float(predicted_score),
                    "score_trend": "Improving" if predicted_score > current_score else "Declining" if predicted_score < current_score else "Stable",
                    "projection_confidence": "High" if 75 <= predicted_score <= 85 else "Medium" if 60 <= predicted_score <= 90 else "Low",
                },
                "key_findings": [
                    f"Student's predicted score is {predicted_score:.0f}/100",
                    f"Current trajectory shows {'improvement' if predicted_score > current_score + 2 else 'decline' if predicted_score < current_score - 2 else 'stability'}",
                    f"Top priority: Improve {weak_areas[0] if weak_areas else 'core concepts'}",
                    f"Strengths to build on: {strong_areas[0] if strong_areas else 'consistent effort'}",
                ],
                "overall_assessment": {
                    "risk_level": "High" if predicted_score < 60 else "Medium" if predicted_score < 75 else "Low",
                    "intervention_needed": predicted_score < 75,
                    "interventions": [],
                }
            },
            
            # Performance Analysis
            "performance_analysis": {
                "academic_metrics": {
                    "predicted_score": float(predicted_score),
                    "current_score": float(current_score),
                    "score_gap": float(predicted_score - current_score),
                    "performance_category": "Advanced" if predicted_score >= 85 else "Proficient" if predicted_score >= 75 else "Developing" if predicted_score >= 60 else "Beginning",
                },
                "area_breakdown": {
                    "weak_areas": weak_areas,
                    "strong_areas": strong_areas,
                    "areas_needing_attention": weak_areas[:3],
                },
            },
            
            # Learning Path
            "recommended_learning_path": study_plan,
            
            # Explanations
            "prediction_explanation": {
                "what_drives_performance": explanations.get("feature_contributions", {}) if explanations else {},
                "key_factors": explanations.get("local_interpretation", "") if explanations else "See study plan",
                "confidence_score": explanations.get("confidence_score", 0.75) if explanations else 0.75,
            },
            
            # Action Items
            "action_items": {
                "immediate": [
                    f"Focus on {weak_areas[0] if weak_areas else 'core concepts'} - highest impact on score",
                    "Complete all pending assignments",
                    "Establish consistent study schedule (10+ hours/week)",
                ],
                "short_term": [
                    f"Improve {weak_areas[1] if len(weak_areas) > 1 else 'foundational understanding'}",
                    "Achieve 90%+ attendance",
                    "Participate actively in class",
                ],
                "medium_term": [
                    f"Master all weak areas (target: >80% proficiency)",
                    "Build study habits and independence",
                    f"Reach target score of {min(predicted_score + 15, 100):.0f}/100",
                ],
            },
            
            # Resources
            "recommended_resources": study_plan.get("resources", []),
            
            # Progress Tracking
            "progress_tracking": {
                "baseline": {"score": float(current_score), "date": datetime.now().isoformat()},
                "milestones": study_plan.get("milestones", []),
                "success_metrics": [
                    "Weekly quiz scores track upward trend",
                    "Assignment completion reaches 100%",
                    "Attendance consistency at 95%+",
                    "Predicted score reaches target within 4 weeks",
                ],
            },
        }
        
        # Add risk-based interventions
        if predicted_score < 60:
            report["executive_summary"]["overall_assessment"]["interventions"] = [
                "Immediate tutoring in priority areas",
                "Weekly check-ins with teacher",
                "Parent/guardian communication",
                "Peer study group participation",
            ]
        elif predicted_score < 75:
            report["executive_summary"]["overall_assessment"]["interventions"] = [
                "Targeted tutoring in weak areas",
                "Additional practice problems",
                "Office hours attendance",
                "Study group participation",
            ]
        
        return report

    @staticmethod
    def generate_class_analytics_report(
        class_data: pd.DataFrame,
        class_name: str,
        eda_results: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Generate class-wide analytics and institutional insights.
        
        Args:
            class_data: DataFrame with all student data in class
            class_name: Name of the class
            eda_results: EDA results from EDAService
            
        Returns:
            Class analytics report
        """
        report = {
            "report_type": "CLASS_ANALYTICS",
            "generated_at": datetime.now().isoformat(),
            "class_name": class_name,
            "class_size": len(class_data),
            
            # Class Overview
            "class_overview": {
                "total_students": len(class_data),
                "average_score": float(class_data["estimated_score"].mean()) if "estimated_score" in class_data.columns else None,
                "median_score": float(class_data["estimated_score"].median()) if "estimated_score" in class_data.columns else None,
                "score_std_dev": float(class_data["estimated_score"].std()) if "estimated_score" in class_data.columns else None,
                "score_range": {
                    "min": float(class_data["estimated_score"].min()) if "estimated_score" in class_data.columns else None,
                    "max": float(class_data["estimated_score"].max()) if "estimated_score" in class_data.columns else None,
                },
            },
            
            # Performance Distribution
            "performance_distribution": {
                "advanced": int(len(class_data[class_data.get("estimated_score", 0) >= 85]) if "estimated_score" in class_data.columns else 0),
                "proficient": int(len(class_data[(class_data.get("estimated_score", 0) >= 75) & (class_data.get("estimated_score", 0) < 85)]) if "estimated_score" in class_data.columns else 0),
                "developing": int(len(class_data[(class_data.get("estimated_score", 0) >= 60) & (class_data.get("estimated_score", 0) < 75)]) if "estimated_score" in class_data.columns else 0),
                "beginning": int(len(class_data[class_data.get("estimated_score", 0) < 60]) if "estimated_score" in class_data.columns else 0),
            },
            
            # Key Metrics
            "class_metrics": {
                "average_attendance": float(class_data["attendance_rate"].mean()) if "attendance_rate" in class_data.columns else None,
                "average_participation": float(class_data["class_participation"].mean()) if "class_participation" in class_data.columns else None,
                "average_assignment_completion": float(class_data["assignment_completion"].mean()) if "assignment_completion" in class_data.columns else None,
                "average_study_hours": float(class_data["study_hours_per_week"].mean()) if "study_hours_per_week" in class_data.columns else None,
            },
            
            # Risk Analysis
            "risk_analysis": {
                "at_risk_students": int(len(class_data[class_data.get("estimated_score", 0) < 70]) if "estimated_score" in class_data.columns else 0),
                "high_risk_count": int(len(class_data[class_data.get("estimated_score", 0) < 60]) if "estimated_score" in class_data.columns else 0),
                "risk_percentage": float(len(class_data[class_data.get("estimated_score", 0) < 70]) / len(class_data) * 100) if len(class_data) > 0 and "estimated_score" in class_data.columns else 0,
                "priority_interventions": [
                    f"Support {len(class_data[class_data.get('estimated_score', 0) < 60])} students at critical risk level",
                    f"Provide targeted help to {len(class_data[class_data.get('estimated_score', 0) < 70])} students at risk",
                    "Review teaching strategies for challenging topics",
                    "Increase check-in frequency with struggling students",
                ],
            },
            
            # Trend Analysis
            "trend_analysis": {
                "strongest_area": "Attendance and Participation" if class_data["attendance_rate"].mean() > 85 else "Assignment Completion",
                "weakest_area": "Study Hours" if class_data.get("study_hours_per_week", pd.Series([0])).mean() < 10 else "Participation",
                "overall_trend": "Positive" if class_data.get("estimated_score", pd.Series([0])).mean() > 75 else "Needs Improvement",
            },
            
            # Recommendations for Teacher
            "teacher_recommendations": [
                "Identify and support 2-3 highest-risk students with intensive intervention",
                "Consider re-teaching challenging topics using varied instructional methods",
                "Increase low-stakes formative assessments to monitor understanding",
                "Create peer tutoring opportunities to leverage strong students",
                "Communicate progress and concerns with parents/guardians",
            ],
        }
        
        return report

    @staticmethod
    def generate_institutional_summary(
        all_students_data: pd.DataFrame,
        all_classes: List[str],
    ) -> Dict[str, Any]:
        """
        Generate institution-wide summary and strategic insights.
        
        Args:
            all_students_data: DataFrame with all institution students
            all_classes: List of class names
            
        Returns:
            Institutional summary report
        """
        report = {
            "report_type": "INSTITUTIONAL_SUMMARY",
            "generated_at": datetime.now().isoformat(),
            "institution_overview": {
                "total_students": len(all_students_data),
                "total_classes": len(all_classes),
                "classes": all_classes,
            },
            
            # Institution-wide Performance
            "performance_summary": {
                "average_score": float(all_students_data.get("estimated_score", pd.Series([0])).mean()),
                "median_score": float(all_students_data.get("estimated_score", pd.Series([0])).median()),
                "performance_distribution": {
                    "advanced": int(len(all_students_data[all_students_data.get("estimated_score", 0) >= 85])),
                    "proficient": int(len(all_students_data[(all_students_data.get("estimated_score", 0) >= 75) & (all_students_data.get("estimated_score", 0) < 85)])),
                    "developing": int(len(all_students_data[(all_students_data.get("estimated_score", 0) >= 60) & (all_students_data.get("estimated_score", 0) < 75)])),
                    "beginning": int(len(all_students_data[all_students_data.get("estimated_score", 0) < 60])),
                },
            },
            
            # Risk Summary
            "risk_summary": {
                "total_at_risk": int(len(all_students_data[all_students_data.get("estimated_score", 0) < 70])),
                "critical_risk": int(len(all_students_data[all_students_data.get("estimated_score", 0) < 60])),
                "at_risk_percentage": float(len(all_students_data[all_students_data.get("estimated_score", 0) < 70]) / len(all_students_data) * 100) if len(all_students_data) > 0 else 0,
            },
            
            # Key Indicators
            "key_indicators": {
                "avg_attendance": float(all_students_data.get("attendance_rate", pd.Series([0])).mean()),
                "avg_participation": float(all_students_data.get("class_participation", pd.Series([0])).mean()),
                "avg_assignment_completion": float(all_students_data.get("assignment_completion", pd.Series([0])).mean()),
                "avg_study_hours": float(all_students_data.get("study_hours_per_week", pd.Series([0])).mean()),
            },
            
            # Strategic Priorities
            "strategic_priorities": [
                "Implement early warning system for at-risk students",
                "Develop targeted intervention programs for lowest-performing cohort",
                "Increase student engagement through varied teaching methods",
                "Strengthen study skills support across curriculum",
                "Enhance parental communication and involvement",
            ],
            
            # Resource Allocation
            "resource_allocation_recommendations": {
                "tutoring": f"Allocate resources to support {int(len(all_students_data[all_students_data.get('estimated_score', 0) < 70]))} at-risk students",
                "professional_development": "Train teachers in differentiated instruction and intervention strategies",
                "technology": "Implement learning analytics platform for ongoing monitoring",
                "student_support": "Expand counseling and study skills services",
            },
            
            # Success Metrics
            "success_metrics": [
                "Reduce at-risk student percentage by 15% within semester",
                "Increase average class participation score to 80+",
                "Improve assignment completion rate to 95%+",
                "Achieve 90%+ attendance across institution",
                "Move 20% of developing students to proficient category",
            ],
        }
        
        return report

    @staticmethod
    def generate_improvement_roadmap(
        student_profile: Dict[str, Any],
        current_score: float,
        predicted_score: float,
        weak_areas: List[str],
        study_plan: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Generate detailed improvement roadmap with milestones.
        
        Args:
            student_profile: Student profile
            current_score: Current score
            predicted_score: Predicted score
            weak_areas: List of weak areas
            study_plan: Study plan
            
        Returns:
            Improvement roadmap
        """
        roadmap = {
            "student_name": student_profile.get("name", "Student"),
            "roadmap_created": datetime.now().isoformat(),
            "current_baseline": float(current_score),
            "target_score": min(predicted_score + 15, 100),
            "total_improvement_needed": min(predicted_score + 15, 100) - current_score,
            
            # Phase-based roadmap
            "phases": {
                "phase_1_foundation": {
                    "duration": "Weeks 1-2",
                    "focus": "Build foundational understanding",
                    "objectives": [
                        f"Review and master basics of {weak_areas[0] if weak_areas else 'core concepts'}",
                        "Establish consistent study routine",
                        "Complete all missed assignments",
                    ],
                    "target_score": current_score + 5,
                    "success_indicators": [
                        "70%+ on diagnostic quiz",
                        "100% assignment completion",
                        "Daily 1-2 hour study sessions",
                    ],
                    "resources": ["Textbook fundamentals", "Instructional videos", "Guided practice"],
                },
                "phase_2_skill_building": {
                    "duration": "Weeks 3-4",
                    "focus": "Develop problem-solving skills",
                    "objectives": [
                        f"Apply concepts from {weak_areas[0]} to problem-solving",
                        f"Begin work on {weak_areas[1] if len(weak_areas) > 1 else 'secondary area'}",
                        "Increase study efficiency",
                    ],
                    "target_score": current_score + 10,
                    "success_indicators": [
                        "80%+ on practice problems",
                        "Improved test-taking speed",
                        "Strong homework performance",
                    ],
                    "resources": ["Problem sets", "Worked examples", "Peer study groups"],
                },
                "phase_3_integration": {
                    "duration": "Weeks 5-6",
                    "focus": "Connect concepts and build fluency",
                    "objectives": [
                        "Integrate knowledge across topics",
                        "Build exam-level proficiency",
                        "Develop independent learning",
                    ],
                    "target_score": current_score + 15,
                    "success_indicators": [
                        "85%+ on full-length practice test",
                        "Reduced reliance on notes",
                        "Teaching concepts to peers",
                    ],
                    "resources": ["Comprehensive practice tests", "Advanced problems", "Review sessions"],
                },
                "phase_4_mastery": {
                    "duration": "Weeks 7-8+",
                    "focus": "Achieve mastery and maintenance",
                    "objectives": [
                        "Reach target score performance",
                        "Build long-term retention",
                        "Develop expertise",
                    ],
                    "target_score": min(predicted_score + 15, 100),
                    "success_indicators": [
                        "Target score achieved on assessments",
                        "Confident in all weak areas",
                        "Can teach and explain concepts",
                    ],
                    "resources": ["Advanced topics", "Real-world applications", "Independent projects"],
                },
            },
            
            # Key metrics to track
            "tracking_metrics": {
                "academic": [
                    "Quiz scores (should improve 2-3 points/week)",
                    "Assignment quality (should reach 95%+ completion)",
                    "Test scores (should show consistent growth)",
                ],
                "engagement": [
                    "Study hours per week (target: 12+)",
                    "Class attendance (target: 95%+)",
                    "Participation rate (target: 80%+)",
                ],
                "progress": [
                    "Mastery of weak areas (80%+ proficiency)",
                    "Confidence level (self-reported)",
                    "Exam readiness (practice test scores)",
                ],
            },
            
            # Contingency planning
            "contingency_plans": {
                "if_falling_behind": [
                    "Increase tutoring hours",
                    "Simplify weak area focus to 1 topic at a time",
                    "Add peer study group support",
                    "Adjust timeline to 12 weeks instead of 8",
                ],
                "if_exceeding_targets": [
                    "Advance to additional topics",
                    "Challenge with real-world applications",
                    "Consider honors/AP track",
                    "Become peer tutor",
                ],
                "if_motivation_drops": [
                    "Set smaller weekly milestones",
                    "Celebrate small wins publicly",
                    "Connect learning to student interests",
                    "Discuss future goals and relevance",
                ],
            },
        }
        
        return roadmap

    @staticmethod
    def generate_ai_insights_summary(
        student_name: str,
        report_data: Dict[str, Any],
        use_gemini: bool = True,
    ) -> str:
        """
        Generate AI-powered narrative summary of report.
        
        Args:
            student_name: Student name
            report_data: Complete report data
            use_gemini: Whether to use Gemini API
            
        Returns:
            AI-generated narrative summary
        """
        prompt = f"""
You are an educational analyst writing a professional summary report for a student, teacher, and parent.

Student Name: {student_name}
Predicted Score: {report_data.get('performance_analysis', {}).get('academic_metrics', {}).get('predicted_score', 'N/A')}/100
Current Score: {report_data.get('performance_analysis', {}).get('academic_metrics', {}).get('current_score', 'N/A')}/100
Risk Level: {report_data.get('executive_summary', {}).get('overall_assessment', {}).get('risk_level', 'N/A')}
Weak Areas: {', '.join(report_data.get('performance_analysis', {}).get('area_breakdown', {}).get('weak_areas', []))}

Write a 300-400 word professional summary that:
1. Describes the student's current academic standing clearly
2. Explains the prediction and what it means
3. Identifies key areas for improvement
4. Provides encouragement and actionable next steps
5. Emphasizes the student's potential and agency

Use professional yet accessible language suitable for all audiences.
"""
        
        try:
            if use_gemini and settings.gemini_api_key:
                genai.configure(api_key=settings.gemini_api_key)
                model = genai.GenerativeModel("gemini-pro")
                response = model.generate_content(prompt)
                return response.text
        except Exception as e:
            logger.warning(f"Gemini API error: {e}; using template summary")
        
        # Fallback template
        predicted_score = report_data.get('performance_analysis', {}).get('academic_metrics', {}).get('predicted_score', 75)
        risk_level = report_data.get('executive_summary', {}).get('overall_assessment', {}).get('risk_level', 'Medium')
        weak_areas = report_data.get('performance_analysis', {}).get('area_breakdown', {}).get('weak_areas', ['core concepts'])
        
        template = f"""
**Academic Performance Summary for {student_name}**

Based on comprehensive analysis of {student_name}'s academic profile, current performance, and behavioral patterns, we project a score of {predicted_score:.0f}/100. This represents {predicted_score - report_data.get('performance_analysis', {}).get('academic_metrics', {}).get('current_score', 0):.0f} points {'improvement' if predicted_score > report_data.get('performance_analysis', {}).get('academic_metrics', {}).get('current_score', 0) else 'decline'} from current levels.

**Current Standing:**
{student_name} is currently performing at a {risk_level} risk level. The analysis identifies {weak_areas[0]} as the primary area requiring focused attention, followed by {weak_areas[1] if len(weak_areas) > 1 else 'foundational strengthening'}.

**Key Findings:**
- Predicted performance suggests {'advanced' if predicted_score >= 85 else 'proficient' if predicted_score >= 75 else 'developing' if predicted_score >= 60 else 'beginning'} level mastery
- Critical success factors include {weak_areas[0]} and consistent study habits
- Immediate intervention can improve predicted score by 10-15 points within 4 weeks

**Recommended Path Forward:**
We recommend a structured 8-week improvement plan focusing on {weak_areas[0]}, with 10-12 hours of weekly study time, consistent attendance, and active participation. With targeted support and dedicated effort, {student_name} can reach the goal score and build lasting academic success.

**Call to Action:**
Begin immediately with the personalized study plan. Regular progress check-ins and adaptation based on results will ensure {student_name} stays on track.
"""
        
        return template
