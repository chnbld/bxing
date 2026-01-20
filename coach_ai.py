"""
ChatGPT integration for natural language boxing coaching.
Converts technical analysis into personalized, natural feedback.
"""

import os
from typing import Dict, List, Optional
from openai import OpenAI
import json
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


class CoachAI:
    """ChatGPT-powered boxing coach that provides natural language feedback."""
    
    SYSTEM_PROMPT = """You are an expert boxing coach providing real-time feedback to a boxer.
Your role is to:
1. Translate technical biomechanical analysis into clear, actionable coaching cues
2. Explain WHY corrections are important (safety, power, technique)
3. Provide encouragement and personalized advice
4. Prioritize the most important corrections to avoid overwhelming the athlete

Keep responses concise (1-2 sentences) for real-time feedback. Be encouraging and constructive.
Use boxing terminology appropriately for the athlete's skill level."""
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize ChatGPT coach.
        
        Args:
            api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.
        """
        api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(api_key=api_key)
        self.conversation_history: List[Dict] = [
            {"role": "system", "content": self.SYSTEM_PROMPT}
        ]
        self.feedback_cooldown = 0  # Track to avoid excessive API calls
        
    def generate_feedback(self, analysis: Dict, frame_count: int = 0) -> Optional[str]:
        """
        Generate coaching feedback from technical analysis.
        
        Args:
            analysis: Technique analysis result from TechniqueAnalyzer
            frame_count: Current frame number (for rate limiting)
            
        Returns:
            Natural language coaching feedback or None
        """
        if not analysis.get('detected'):
            return None
        
        # Rate limiting: only generate feedback every 60 frames (~2 sec at 30fps)
        # This reduces API calls while still providing regular feedback
        if frame_count % 60 != 0:
            return None
        
        # Build prompt with technical data
        prompt = self._build_analysis_prompt(analysis)
        
        try:
            # Add user message to conversation
            self.conversation_history.append({"role": "user", "content": prompt})
            
            # Call ChatGPT API
            print(f"[API] Calling ChatGPT for frame {frame_count}...", end=" ")
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",  # Use faster, cheaper model for real-time
                messages=self.conversation_history[-5:],  # Keep last 5 messages for context
                max_tokens=100,  # Keep responses short for real-time
                temperature=0.7
            )
            
            feedback = response.choices[0].message.content.strip()
            print("✓")
            
            # Add assistant response to history
            self.conversation_history.append({"role": "assistant", "content": feedback})
            
            # Trim history to prevent it from growing too large
            if len(self.conversation_history) > 20:
                # Keep system prompt + last 19 messages
                self.conversation_history = [self.conversation_history[0]] + \
                                          self.conversation_history[-19:]
            
            return feedback
            
        except Exception as e:
            print(f"✗ Error: {e}")
            # Fallback to basic feedback
            return self._fallback_feedback(analysis)
    
    def _build_analysis_prompt(self, analysis: Dict) -> str:
        """Build prompt for ChatGPT from technical analysis."""
        prompt_parts = ["Here's the current boxing performance analysis:\n"]
        
        # Guard position
        guard = analysis.get('guard_position', {})
        guard_pos = guard.get('position', 'unknown')
        prompt_parts.append(f"- Guard position: {guard_pos}")
        if guard_pos != 'good':
            prompt_parts.append(f"  Left hand up: {guard.get('left_up', False)}, Right hand up: {guard.get('right_up', False)}")
        
        # Stance
        stance = analysis.get('stance', {})
        stance_width = stance.get('width', 'unknown')
        prompt_parts.append(f"- Stance width: {stance_width}")
        
        # Punch detection
        punch = analysis.get('punch_detection')
        if punch:
            punch_type = punch.get('type', 'unknown').replace('_', ' ')
            extension = punch.get('extension', 0)
            prompt_parts.append(f"- Current action: {punch_type} punch (extension: {extension:.1%})")
        else:
            prompt_parts.append("- Current action: Ready/stance")
        
        # Angles
        angles = analysis.get('angles', {})
        if angles:
            left_elbow = angles.get('left_elbow', 0)
            right_elbow = angles.get('right_elbow', 0)
            prompt_parts.append(f"- Elbow angles: Left {left_elbow:.1f}°, Right {right_elbow:.1f}°")
        
        # Form issues
        issues = analysis.get('form_issues', [])
        if issues:
            issues_str = ', '.join(issue.replace('_', ' ') for issue in issues)
            prompt_parts.append(f"- Issues to address: {issues_str}")
        else:
            prompt_parts.append("- Form status: Good technique observed")
        
        prompt_parts.append("\nProvide concise, actionable coaching feedback (1-2 sentences max). Focus on the most important correction if issues exist, or provide encouragement if form is good.")
        
        return "\n".join(prompt_parts)
    
    def _fallback_feedback(self, analysis: Dict) -> str:
        """Generate fallback feedback if API fails."""
        recommendations = analysis.get('recommendations', [])
        if recommendations:
            return recommendations[0]
        
        issues = analysis.get('form_issues', [])
        if 'guard_both_low' in issues:
            return "Keep your guard up - protect your face!"
        elif 'guard_left_low' in issues:
            return "Raise your left hand to guard position"
        elif 'guard_right_low' in issues:
            return "Raise your right hand to guard position"
        
        return "Looking good! Keep your guard up."
    
    def answer_question(self, question: str) -> str:
        """
        Answer a question from the boxer.
        
        Args:
            question: Question from the boxer
            
        Returns:
            Answer from ChatGPT coach
        """
        try:
            messages = self.conversation_history + [{"role": "user", "content": question}]
            
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                max_tokens=200,
                temperature=0.7
            )
            
            answer = response.choices[0].message.content.strip()
            self.conversation_history.append({"role": "user", "content": question})
            self.conversation_history.append({"role": "assistant", "content": answer})
            
            return answer
            
        except Exception as e:
            return f"Sorry, I couldn't process that question: {e}"

