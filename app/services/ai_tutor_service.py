# Prefer the new google.genai package; fallback to generativeai with warnings suppressed
try:
    import google.genai as genai
except Exception:
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    import google.generativeai as genai
from app.config import settings, get_logger
from sqlalchemy.orm import Session
from app.database.repositories import StudentRepository, AIChatHistoryRepository
from typing import Dict, Any
import json

logger = get_logger(__name__)


class AITutorService:
    """Service for AI-powered tutoring using Google Gemini."""
    
    def __init__(self):
        """Initialize AI Tutor Service."""
        self.client = None
        self.model = None
        self._initialize_gemini()
    
    def _initialize_gemini(self):
        """Initialize Google Gemini API."""
        if not settings.gemini_api_key:
            logger.warning("GEMINI_API_KEY not set. AI Tutor will be unavailable.")
            return
        
        try:
            genai.configure(api_key=settings.gemini_api_key)
            self.model = genai.GenerativeModel("gemini-pro")
            logger.info("Google Gemini API initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize Gemini API: {e}")
    
    def generate_personalized_feedback(
        self, 
        db: Session,
        student_id: str, 
        predicted_score: float,
        risk_level: str,
        weak_subjects: list = None
    ) -> str:
        """
        Generate personalized feedback using Gemini AI.
        
        Args:
            db: Database session
            student_id: Student ID
            predicted_score: Predicted score
            risk_level: Risk level (low, medium, high)
            weak_subjects: List of weak areas
            
        Returns:
            AI-generated personalized feedback
        """
        if not self.model:
            return self._fallback_feedback(predicted_score, risk_level)
        
        # Get student data
        student = StudentRepository.get_by_id(db, student_id)
        if not student:
            raise ValueError(f"Student {student_id} not found")
        
        # Build context for AI
        context = {
            "name": student.name,
            "grade_level": student.grade_level,
            "predicted_score": round(predicted_score, 2),
            "risk_level": risk_level,
            "attendance_rate": student.attendance_rate,
            "study_hours_per_week": student.study_hours_per_week,
            "previous_score": student.previous_score,
            "class_participation": student.class_participation,
            "assignment_completion": student.assignment_completion,
            "behavioral_score": student.behavioral_score,
            "sleep_hours": student.sleep_hours,
            "practice_tests_completed": student.practice_tests_completed,
            "weak_subjects": weak_subjects or []
        }
        
        # Create dynamic prompt
        prompt = self._create_dynamic_prompt(context)
        
        try:
            # Call Gemini API
            response = self.model.generate_content(prompt)
            feedback = response.text
            
            logger.info(f"AI feedback generated for student {student_id}")
            return feedback
        
        except Exception as e:
            logger.error(f"Error calling Gemini API: {e}")
            return self._fallback_feedback(predicted_score, risk_level)
    
    def _create_dynamic_prompt(self, context: Dict[str, Any]) -> str:
        """Create dynamic prompt based on student context."""
        prompt = f"""You are an experienced educational advisor and tutor. Based on the following student data, provide personalized, actionable feedback.

Student Information:
- Name: {context['name']}
- Grade Level: {context['grade_level']}
- Predicted Performance Score: {context['predicted_score']}/100
- Risk Level: {context['risk_level']}

Current Metrics:
- Attendance Rate: {context['attendance_rate']:.1f}%
- Weekly Study Hours: {context['study_hours_per_week']:.1f}
- Previous Score: {context['previous_score']:.1f}
- Class Participation: {context['class_participation']:.1f}%
- Assignment Completion: {context['assignment_completion']:.1f}%
- Behavioral Score: {context['behavioral_score']:.1f}
- Sleep Hours per Night: {context['sleep_hours']:.1f}
- Practice Tests Completed: {context['practice_tests_completed']}
- Weak Areas: {', '.join(context['weak_subjects']) if context['weak_subjects'] else 'None identified'}

Based on this data, provide:
1. Assessment of current performance
2. Specific improvement areas
3. Actionable study plan (concrete steps, timeline)
4. Motivation and encouragement
5. Resources or strategies to leverage strengths

Keep the feedback constructive, supportive, and practical. Use short paragraphs for readability."""
        
        return prompt
    
    def _fallback_feedback(self, predicted_score: float, risk_level: str) -> str:
        """Provide fallback feedback when API is unavailable."""
        if risk_level == "low":
            return f"""Great Performance! Your predicted score is {predicted_score:.1f}/100.
            
You're performing well. To maintain this level:
- Keep up your current study routine
- Continue attending classes regularly
- Stay engaged with assignments
- Take practice tests to reinforce concepts"""
        
        elif risk_level == "medium":
            return f"""Good Effort! Your predicted score is {predicted_score:.1f}/100.
            
You're on the right track but can improve:
- Increase study hours gradually
- Focus on weak areas identified in your performance
- Attend tutoring or study groups
- Complete all assignments thoroughly
- Review class notes regularly"""
        
        else:  # high risk
            return f"""Attention Required! Your predicted score is {predicted_score:.1f}/100.
            
To improve your performance:
- Increase study time significantly
- Attend all classes and participate actively
- Seek help from teachers or tutors immediately
- Create a structured study schedule
- Practice problems daily
- Improve sleep and rest for better focus"""
    
    def chat_with_tutor(
        self,
        db: Session,
        student_id: str,
        user_message: str,
        context_data: Dict[str, Any] = None
    ) -> str:
        """
        Have a conversation with the AI tutor.
        
        Args:
            db: Database session
            student_id: Student ID
            user_message: User's message
            context_data: Additional context (prediction, analytics, etc.)
            
        Returns:
            AI tutor's response
        """
        if not self.model:
            return "AI Tutor is currently unavailable. Please try again later."
        
        try:
            # Build system context
            system_prompt = self._build_system_prompt(student_id, context_data)
            
            # Combine system prompt with user message
            full_prompt = f"{system_prompt}\n\nStudent Question: {user_message}\n\nProvide a helpful, educational response:"
            
            # Get response from Gemini
            response = self.model.generate_content(full_prompt)
            ai_response = response.text
            
            # Store chat history
            AIChatHistoryRepository.create(db, {
                "student_id": student_id,
                "user_message": user_message,
                "ai_response": ai_response,
                "context_data": context_data or {}
            })
            
            logger.info(f"Chat interaction with student {student_id}")
            return ai_response
        
        except Exception as e:
            logger.error(f"Error in chat_with_tutor: {e}")
            return f"Sorry, I encountered an error. Please try again. Error: {str(e)}"
    
    def _build_system_prompt(self, student_id: str, context_data: Dict[str, Any] = None) -> str:
        """Build system context for tutor interactions."""
        prompt = f"""You are a knowledgeable, patient, and supportive educational tutor. 

Your role:
- Help students understand difficult concepts
- Provide step-by-step explanations
- Encourage critical thinking
- Offer study tips and strategies
- Motivate and build confidence

Teaching style:
- Be encouraging and positive
- Break complex topics into simple parts
- Use examples and analogies
- Check understanding regularly
- Adapt to student's pace"""
        
        if context_data:
            if "predicted_score" in context_data:
                prompt += f"\n- This student's predicted score is {context_data.get('predicted_score', 0):.1f}/100"
            if "weak_subjects" in context_data:
                prompt += f"\n- Focus areas for improvement: {', '.join(context_data.get('weak_subjects', []))}"
            if "grade_level" in context_data:
                prompt += f"\n- Student is in grade {context_data.get('grade_level')}"
        
        return prompt
