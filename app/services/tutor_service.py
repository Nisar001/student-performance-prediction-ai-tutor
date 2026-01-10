"""
Enhanced AI Tutor Module
Generates personalized study plans, behavior analysis, and adaptive learning recommendations.
"""

import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
import google.generativeai as genai
from app.config import settings, get_logger

logger = get_logger(__name__)


class EnhancedAITutorService:
    """Advanced AI tutor for personalized learning paths."""

    @staticmethod
    def generate_personalized_study_plan(
        student_data: Dict[str, Any],
        predicted_score: float,
        weak_areas: List[str],
        strong_areas: List[str],
        time_available_hours: float = 10,
    ) -> Dict[str, Any]:
        """
        Generate personalized study plan based on student profile.
        
        Args:
            student_data: Student profile dictionary
            predicted_score: ML model predicted score
            weak_areas: List of weak subjects/topics
            strong_areas: List of strong subjects/topics
            time_available_hours: Weekly hours available
            
        Returns:
            Study plan with daily schedule, resources, milestones
        """
        study_plan = {
            "student_name": student_data.get("name", "Student"),
            "created_at": datetime.now().isoformat(),
            "duration_weeks": 4,
            "weekly_hours": time_available_hours,
            "target_score": min(predicted_score + 15, 100),
            "current_estimated_score": predicted_score,
            "improvement_goal": min(predicted_score + 15, 100) - predicted_score,
            "weak_areas": weak_areas,
            "strong_areas": strong_areas,
            "weekly_schedule": {},
            "daily_breakdown": [],
            "resources": [],
            "milestones": [],
            "study_techniques": [],
        }
        
        # Allocate time: 70% on weak areas, 30% on strong areas (maintenance)
        weak_hours = time_available_hours * 0.7
        strong_hours = time_available_hours * 0.3
        
        # Weekly schedule
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        daily_hours = time_available_hours / 7
        
        for day in days:
            study_plan["weekly_schedule"][day] = {
                "session_duration_minutes": int(daily_hours * 60),
                "primary_focus": weak_areas[0] if weak_areas else "General Review",
                "secondary_focus": weak_areas[1] if len(weak_areas) > 1 else strong_areas[0] if strong_areas else "Practice",
            }
        
        # Daily breakdown (4-week cycle)
        for week in range(1, 5):
            for day_idx, day in enumerate(days):
                daily_plan = {
                    "week": week,
                    "day": day,
                    "date": (datetime.now() + timedelta(days=week*7 + day_idx)).date().isoformat(),
                    "sessions": [],
                }
                
                # Morning session (focus on weak areas)
                daily_plan["sessions"].append({
                    "time": "7:00-8:30 AM",
                    "duration_minutes": 90,
                    "topic": weak_areas[week % len(weak_areas)] if weak_areas else "Core Concepts",
                    "type": "Active Learning",
                    "resources": ["Textbook Chapter", "Practice Problems", "Video Tutorial"],
                })
                
                # Evening session (varied)
                if day_idx < 5:  # Weekday
                    daily_plan["sessions"].append({
                        "time": "6:00-7:00 PM",
                        "duration_minutes": 60,
                        "topic": weak_areas[(week + 1) % len(weak_areas)] if weak_areas else "Problem Solving",
                        "type": "Guided Practice",
                        "resources": ["Worked Examples", "Group Discussion", "Q&A Forum"],
                    })
                else:  # Weekend
                    daily_plan["sessions"].append({
                        "time": "10:00-11:30 AM",
                        "duration_minutes": 90,
                        "topic": "Comprehensive Review",
                        "type": "Active Recall & Testing",
                        "resources": ["Practice Exam", "Error Analysis", "Concept Mapping"],
                    })
                
                study_plan["daily_breakdown"].append(daily_plan)
        
        # Study techniques
        study_plan["study_techniques"] = [
            {
                "name": "Spaced Repetition",
                "description": "Review weak areas at increasing intervals",
                "how_to": "Day 1, Day 3, Day 7, Day 14 - review same topic",
                "effectiveness": "90%",
            },
            {
                "name": "Active Recall",
                "description": "Test yourself without looking at notes",
                "how_to": "Use practice problems and self-quizzes daily",
                "effectiveness": "85%",
            },
            {
                "name": "Interleaving",
                "description": "Mix topics instead of blocking by subject",
                "how_to": "In each session, cover 2-3 different weak areas",
                "effectiveness": "80%",
            },
            {
                "name": "Elaboration",
                "description": "Explain concepts in your own words",
                "how_to": "Write summaries, teach a friend, create mind maps",
                "effectiveness": "75%",
            },
        ]
        
        # Milestones
        study_plan["milestones"] = [
            {
                "week": 1,
                "goal": "Establish routine and review fundamentals",
                "target_score": predicted_score + 3,
                "checkpoint": "Quiz on basic concepts",
            },
            {
                "week": 2,
                "goal": "Deep dive into weak areas",
                "target_score": predicted_score + 8,
                "checkpoint": "Problem-solving assessment",
            },
            {
                "week": 3,
                "goal": "Integration and application",
                "target_score": predicted_score + 12,
                "checkpoint": "Full-length practice test",
            },
            {
                "week": 4,
                "goal": "Final review and exam preparation",
                "target_score": predicted_score + 15,
                "checkpoint": "Timed mock exam",
            },
        ]
        
        # Resources
        study_plan["resources"] = [
            {
                "type": "Textbook Sections",
                "topics": weak_areas,
                "time_required_hours": 8,
            },
            {
                "type": "Online Videos (Khan Academy, Coursera)",
                "topics": weak_areas,
                "time_required_hours": 4,
            },
            {
                "type": "Practice Problem Sets",
                "topics": weak_areas + strong_areas,
                "time_required_hours": 12,
            },
            {
                "type": "Peer Study Groups",
                "topics": weak_areas,
                "time_required_hours": 3,
            },
            {
                "type": "Tutor/Office Hours",
                "topics": weak_areas[:1],
                "time_required_hours": 2,
            },
        ]
        
        return study_plan

    @staticmethod
    def analyze_learning_behavior(
        student_data: Dict[str, Any],
        historical_data: pd.DataFrame = None,
    ) -> Dict[str, Any]:
        """
        Analyze student's learning behavior patterns.
        
        Args:
            student_data: Current student profile
            historical_data: Historical performance data
            
        Returns:
            Behavior analysis with patterns and recommendations
        """
        behavior_analysis = {
            "student_name": student_data.get("name", "Student"),
            "analysis_date": datetime.now().isoformat(),
            "behavior_profiles": {},
            "learning_style": None,
            "pacing_recommendation": None,
            "motivation_level": None,
            "risk_factors": [],
            "strengths": [],
            "improvement_areas": [],
        }
        
        # Engagement analysis
        attendance = student_data.get("attendance_rate", 0)
        participation = student_data.get("class_participation", 0)
        assignments = student_data.get("assignment_completion", 0)
        study_hours = student_data.get("study_hours_per_week", 0)
        
        # Behavior profiles
        behavior_analysis["behavior_profiles"] = {
            "engagement_level": {
                "attendance": float(attendance),
                "participation": float(participation),
                "assignment_completion": float(assignments),
                "composite_engagement": float((attendance + participation + assignments) / 3),
            },
            "study_commitment": {
                "weekly_study_hours": float(study_hours),
                "commitment_level": "High" if study_hours >= 12 else "Moderate" if study_hours >= 6 else "Low",
                "consistency_trend": "Improving" if attendance > 85 else "Needs Improvement",
            },
        }
        
        # Learning style inference
        if participation > 80 and assignments > 90:
            learning_style = "Active Learner - Thrives with interactive activities and hands-on projects"
        elif study_hours > 15:
            learning_style = "Self-Directed Learner - Prefers independent study and self-paced learning"
        elif attendance > 95:
            learning_style = "Class-Focused Learner - Benefits most from in-class instruction"
        else:
            learning_style = "Balanced Learner - Needs mix of classroom and independent work"
        
        behavior_analysis["learning_style"] = learning_style
        
        # Pacing recommendation
        if assignments > 85 and study_hours > 10:
            pacing = "Advanced Learner - Can accelerate pace, consider AP/honors track"
        elif assignments > 70 and study_hours > 6:
            pacing = "Normal Pace - Standard curriculum matches pace well"
        elif attendance > 80:
            pacing = "Slower Pace - Needs more time per concept, additional support recommended"
        else:
            pacing = "Customized Pace - May need differentiated instruction and tutoring"
        
        behavior_analysis["pacing_recommendation"] = pacing
        
        # Motivation assessment
        if participation > 80 and assignments > 90:
            motivation = {
                "level": "Highly Motivated",
                "intrinsic_factors": ["Enjoys learning", "Sets personal goals", "Seeks challenge"],
                "extrinsic_factors": ["Grade conscious", "Competition-driven"],
            }
        elif attendance < 75 or assignments < 70:
            motivation = {
                "level": "Needs Motivation Boost",
                "intrinsic_factors": ["Limited goal clarity"],
                "extrinsic_factors": ["Requires external incentives"],
            }
        else:
            motivation = {
                "level": "Adequately Motivated",
                "intrinsic_factors": ["Moderate self-direction"],
                "extrinsic_factors": ["Responds to grades/recognition"],
            }
        
        behavior_analysis["motivation_level"] = motivation
        
        # Risk factors
        if attendance < 80:
            behavior_analysis["risk_factors"].append("Low attendance rate - correlates with lower performance")
        if assignments < 70:
            behavior_analysis["risk_factors"].append("Incomplete assignments - indicates disengagement or difficulty")
        if study_hours < 6:
            behavior_analysis["risk_factors"].append("Insufficient study time - needs more independent work")
        if participation < 60:
            behavior_analysis["risk_factors"].append("Low participation - may indicate anxiety or lack of understanding")
        
        # Strengths
        if attendance > 90:
            behavior_analysis["strengths"].append("Excellent attendance - shows commitment and reliability")
        if assignments > 85:
            behavior_analysis["strengths"].append("Strong assignment completion - demonstrates responsibility")
        if study_hours > 12:
            behavior_analysis["strengths"].append("Dedicated study time - indicates intrinsic motivation")
        if participation > 75:
            behavior_analysis["strengths"].append("Good class participation - engages actively with material")
        
        # Improvement areas
        if attendance < 85:
            behavior_analysis["improvement_areas"].append("Attendance consistency (target: 95%+)")
        if assignments < 90:
            behavior_analysis["improvement_areas"].append("Assignment completion rate (target: 100%)")
        if participation < 80:
            behavior_analysis["improvement_areas"].append("Active participation in class")
        if study_hours < 10:
            behavior_analysis["improvement_areas"].append("Independent study time (target: 12+ hours/week)")
        
        return behavior_analysis

    @staticmethod
    def generate_adaptive_recommendations(
        student_profile: Dict[str, Any],
        behavior_analysis: Dict[str, Any],
        predicted_score: float,
        weak_areas: List[str],
    ) -> Dict[str, Any]:
        """
        Generate adaptive, personalized recommendations.
        
        Args:
            student_profile: Student profile data
            behavior_analysis: Behavior analysis results
            predicted_score: ML predicted score
            weak_areas: Identified weak areas
            
        Returns:
            Adaptive recommendations dictionary
        """
        recommendations = {
            "generated_at": datetime.now().isoformat(),
            "student_name": student_profile.get("name", "Student"),
            "immediate_actions": [],
            "weekly_goals": [],
            "monthly_goals": [],
            "resource_suggestions": [],
            "teacher_suggestions": [],
            "parent_suggestions": [],
        }
        
        # Immediate actions (this week)
        if predicted_score < 70:
            recommendations["immediate_actions"].append({
                "priority": "Critical",
                "action": "Schedule tutoring session for " + (weak_areas[0] if weak_areas else "main topic"),
                "rationale": f"Predicted score ({predicted_score:.0f}) is below acceptable; needs intervention",
                "by_when": "Within 2 days",
            })
        
        if student_profile.get("assignment_completion", 100) < 85:
            recommendations["immediate_actions"].append({
                "priority": "High",
                "action": "Complete all pending assignments",
                "rationale": "Missing assignments significantly impact GPA and understanding",
                "by_when": "By end of this week",
            })
        
        if student_profile.get("attendance_rate", 100) < 85:
            recommendations["immediate_actions"].append({
                "priority": "High",
                "action": "Establish consistent attendance routine",
                "rationale": f"Current attendance ({student_profile.get('attendance_rate', 0):.0f}%) is below target",
                "by_when": "Starting next class",
            })
        
        # Weekly goals (4-week horizon)
        week_1_goal = {
            "week": 1,
            "focus": weak_areas[0] if weak_areas else "Core Concepts",
            "target": f"Review and understand key concepts in {weak_areas[0] if weak_areas else 'main topic'}",
            "success_metric": "Score 80% on practice quiz",
            "time_commitment": "8 hours",
        }
        recommendations["weekly_goals"].append(week_1_goal)
        
        week_2_goal = {
            "week": 2,
            "focus": weak_areas[1] if len(weak_areas) > 1 else weak_areas[0] if weak_areas else "Problem Solving",
            "target": "Apply concepts to problem-solving",
            "success_metric": "Solve 10 practice problems with >80% accuracy",
            "time_commitment": "10 hours",
        }
        recommendations["weekly_goals"].append(week_2_goal)
        
        week_3_goal = {
            "week": 3,
            "focus": "Integration",
            "target": "Connect concepts across topics",
            "success_metric": "Complete comprehensive practice test scoring >80%",
            "time_commitment": "12 hours",
        }
        recommendations["weekly_goals"].append(week_3_goal)
        
        week_4_goal = {
            "week": 4,
            "focus": "Consolidation",
            "target": "Final review and exam readiness",
            "success_metric": "Mock exam score within 5% of target",
            "time_commitment": "10 hours",
        }
        recommendations["weekly_goals"].append(week_4_goal)
        
        # Monthly goals
        recommendations["monthly_goals"].append({
            "timeline": "1 Month",
            "goal": f"Improve predicted score from {predicted_score:.0f} to {min(predicted_score + 15, 100):.0f}",
            "breakdown": [
                f"Week 1: Reach {predicted_score + 3:.0f}",
                f"Week 2: Reach {predicted_score + 8:.0f}",
                f"Week 3: Reach {predicted_score + 12:.0f}",
                f"Week 4: Reach {predicted_score + 15:.0f}",
            ],
            "success_metric": "Actual exam score validates prediction improvement",
        })
        
        # Resource suggestions
        recommendations["resource_suggestions"] = [
            {
                "type": "Online Learning",
                "resources": ["Khan Academy", "Coursera", "YouTube tutorials"],
                "rationale": "Self-paced learning for weak areas",
                "time": "4-5 hours/week",
            },
            {
                "type": "Practice Problems",
                "resources": ["Textbook exercises", "Online problem banks", "Past exams"],
                "rationale": "Active retrieval practice improves retention",
                "time": "5-6 hours/week",
            },
            {
                "type": "Tutoring",
                "resources": ["Peer tutors", "Teacher office hours", "Tutoring center"],
                "rationale": "One-on-one guidance for difficult concepts",
                "time": "2-3 hours/week",
            },
        ]
        
        # Teacher suggestions
        recommendations["teacher_suggestions"] = []
        if predicted_score < 70:
            recommendations["teacher_suggestions"].append(
                "Provide extra help/review sessions; consider differentiated instruction"
            )
        if student_profile.get("class_participation", 0) < 70:
            recommendations["teacher_suggestions"].append(
                "Create low-pressure opportunities for participation (think-pair-share, written responses)"
            )
        if student_profile.get("study_hours_per_week", 0) < 6:
            recommendations["teacher_suggestions"].append(
                "Assign structured homework to build independent study habits"
            )
        
        # Parent suggestions
        recommendations["parent_suggestions"] = []
        if predicted_score < 70:
            recommendations["parent_suggestions"].append(
                f"Your child's predicted score ({predicted_score:.0f}/100) suggests they need academic support. Consider tutoring."
            )
        if student_profile.get("attendance_rate", 0) < 90:
            recommendations["parent_suggestions"].append(
                "Consistent attendance is critical. Help establish a reliable school routine."
            )
        if student_profile.get("study_hours_per_week", 0) < 10:
            recommendations["parent_suggestions"].append(
                "Encourage 10-12 hours of independent study per week with a consistent schedule."
            )
        recommendations["parent_suggestions"].append(
            "Regular check-ins with the school and tutors will help monitor progress."
        )
        
        return recommendations

    @staticmethod
    def generate_ai_tutor_message(
        student_name: str,
        current_topic: str,
        student_profile: Dict[str, Any],
        study_plan: Dict[str, Any],
        use_gemini: bool = True,
    ) -> str:
        """
        Generate personalized AI tutor message.
        
        Args:
            student_name: Student's name
            current_topic: Topic being studied
            student_profile: Student profile data
            study_plan: Generated study plan
            use_gemini: Whether to use Gemini API
            
        Returns:
            Personalized tutor message
        """
        prompt = f"""
You are a supportive, knowledgeable AI tutor for a student named {student_name}.

Current Context:
- Topic: {current_topic}
- Student's Current Estimated Score: {student_profile.get('estimated_score', 'Unknown')}
- Weak Areas: {', '.join(study_plan.get('weak_areas', ['General Review']))}
- Strong Areas: {', '.join(study_plan.get('strong_areas', ['Core Concepts']))}
- Weekly Study Time: {student_profile.get('study_hours_per_week', 'Unknown')} hours

Generate a personalized, encouraging message that:
1. Acknowledges the student's current effort and progress
2. Explains why {current_topic} is important
3. Connects it to their weak areas and goals
4. Provides 2-3 specific tips for mastering this topic
5. Offers encouragement for their journey

Keep it conversational, warm, and motivating. 200-300 words.
"""
        
        try:
            if use_gemini and settings.gemini_api_key:
                genai.configure(api_key=settings.gemini_api_key)
                model = genai.GenerativeModel("gemini-pro")
                response = model.generate_content(prompt)
                return response.text
        except Exception as e:
            logger.warning(f"Gemini API error: {e}; using template message")
        
        # Fallback template
        weak_area = study_plan.get("weak_areas", ["this topic"])[0]
        template = f"""
Hello {student_name}! 👋

Great to see you working on {current_topic} today! This is one of the key areas where you can make the most improvement.

Here's why it matters: {current_topic} is foundational - mastering it will help you tackle more complex problems and boost your overall score.

**3 Tips to Master This Topic:**
1. **Active Recall**: Try solving problems without looking at examples first. This strengthens your memory.
2. **Explain Out Loud**: Teach the concept to someone else (or yourself!) in your own words. It reveals gaps in understanding.
3. **Spaced Practice**: Review this topic again on Day 3, Day 7, and Day 14 to lock it into long-term memory.

You're on track to improve from your current estimated score to your target. Keep up the great work! 💪

What questions do you have about {current_topic}?
"""
        return template
