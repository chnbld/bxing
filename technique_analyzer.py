"""
Biomechanical analysis module for boxing techniques.
Evaluates form, technique, and detects issues.
"""

from typing import Dict, List, Optional, Tuple
from pose_analyzer import PoseAnalyzer
import numpy as np


class TechniqueAnalyzer:
    """Analyzes boxing techniques from pose data."""
    
    # Thresholds for technique evaluation
    GUARD_HEIGHT_THRESHOLD = 0.3  # Wrist should be above this relative to shoulder
    ELBOW_ANGLE_MIN = 90  # Minimum elbow angle for good form (degrees)
    ELBOW_ANGLE_MAX = 160  # Maximum elbow angle
    STANCE_WIDTH_MIN = 0.15  # Minimum hip width relative to frame
    PUNCH_EXTENSION_MIN = 0.4  # Minimum arm extension for punch
    
    def __init__(self, pose_analyzer: PoseAnalyzer):
        """Initialize with pose analyzer."""
        self.pose_analyzer = pose_analyzer
        self.punch_history: List[Dict] = []
        self.max_history = 10
        
    def analyze_frame(self, pose_result: Dict) -> Dict:
        """
        Analyze boxing technique from pose data.
        
        Args:
            pose_result: Result from PoseAnalyzer.analyze_frame()
            
        Returns:
            Dictionary with analysis results
        """
        if not pose_result or not pose_result.get('detected'):
            return {'detected': False}
        
        landmarks = pose_result['landmarks']
        
        # Check visibility
        if not self._check_visibility(landmarks):
            return {'detected': False, 'reason': 'Insufficient visibility'}
        
        analysis = {
            'detected': True,
            'guard_position': self._analyze_guard(landmarks),
            'stance': self._analyze_stance(landmarks),
            'punch_detection': self._detect_punch(landmarks),
            'form_issues': [],
            'angles': {},
            'recommendations': []
        }
        
        # Calculate key angles
        analysis['angles'] = self._calculate_angles(landmarks)
        
        # Detect form issues
        analysis['form_issues'] = self._detect_form_issues(landmarks, analysis)
        
        # Generate technical recommendations
        analysis['recommendations'] = self._generate_technical_recommendations(analysis)
        
        return analysis
    
    def _check_visibility(self, landmarks: Dict) -> bool:
        """Check if key landmarks are visible."""
        required = ['left_shoulder', 'right_shoulder', 'left_wrist', 'right_wrist']
        return all(landmarks.get(k, {}).get('visibility', 0) > 0.5 for k in required)
    
    def _analyze_guard(self, landmarks: Dict) -> Dict:
        """Analyze guard position."""
        left_wrist = landmarks['left_wrist']
        right_wrist = landmarks['right_wrist']
        left_shoulder = landmarks['left_shoulder']
        right_shoulder = landmarks['right_shoulder']
        
        # Check if hands are at guard height
        left_guard_ok = left_wrist['y'] < left_shoulder['y'] + 50
        right_guard_ok = right_wrist['y'] < right_shoulder['y'] + 50
        
        guard_position = 'good'
        if not left_guard_ok and not right_guard_ok:
            guard_position = 'low'
        elif not left_guard_ok:
            guard_position = 'left_low'
        elif not right_guard_ok:
            guard_position = 'right_low'
        
        return {
            'position': guard_position,
            'left_up': left_guard_ok,
            'right_up': right_guard_ok
        }
    
    def _analyze_stance(self, landmarks: Dict) -> Dict:
        """Analyze boxing stance."""
        left_hip = landmarks['left_hip']
        right_hip = landmarks['right_hip']
        left_knee = landmarks.get('left_knee', {})
        right_knee = landmarks.get('right_knee', {})
        
        hip_width = abs(left_hip['x'] - right_hip['x'])
        stance_width = 'narrow' if hip_width < 200 else 'good' if hip_width < 350 else 'wide'
        
        return {
            'width': stance_width,
            'hip_separation': hip_width
        }
    
    def _detect_punch(self, landmarks: Dict) -> Optional[Dict]:
        """Detect if a punch is being thrown."""
        left_wrist = landmarks['left_wrist']
        right_wrist = landmarks['right_wrist']
        left_elbow = landmarks['left_elbow']
        right_elbow = landmarks['right_elbow']
        left_shoulder = landmarks['left_shoulder']
        right_shoulder = landmarks['right_shoulder']
        
        # Calculate arm extension
        left_extension = self.pose_analyzer.calculate_distance(left_wrist, left_shoulder)
        right_extension = self.pose_analyzer.calculate_distance(right_wrist, right_shoulder)
        left_arm_length = self.pose_analyzer.calculate_distance(left_elbow, left_shoulder) + \
                         self.pose_analyzer.calculate_distance(left_wrist, left_elbow)
        right_arm_length = self.pose_analyzer.calculate_distance(right_elbow, right_shoulder) + \
                          self.pose_analyzer.calculate_distance(right_wrist, right_elbow)
        
        punch_type = None
        if left_extension > left_arm_length * 0.8:
            punch_type = 'left_jab' if left_wrist['x'] > left_shoulder['x'] else 'left_cross'
        elif right_extension > right_arm_length * 0.8:
            punch_type = 'right_cross' if right_wrist['x'] > right_shoulder['x'] else 'right_jab'
        
        if punch_type:
            return {
                'type': punch_type,
                'extension': max(left_extension, right_extension) / max(left_arm_length, right_arm_length)
            }
        
        return None
    
    def _calculate_angles(self, landmarks: Dict) -> Dict:
        """Calculate important angles for form analysis."""
        angles = {}
        
        # Left elbow angle
        angles['left_elbow'] = self.pose_analyzer.calculate_angle(
            landmarks['left_shoulder'],
            landmarks['left_elbow'],
            landmarks['left_wrist']
        )
        
        # Right elbow angle
        angles['right_elbow'] = self.pose_analyzer.calculate_angle(
            landmarks['right_shoulder'],
            landmarks['right_elbow'],
            landmarks['right_wrist']
        )
        
        return angles
    
    def _detect_form_issues(self, landmarks: Dict, analysis: Dict) -> List[str]:
        """Detect specific form issues."""
        issues = []
        
        # Guard issues
        guard = analysis['guard_position']
        if guard['position'] == 'low':
            issues.append('guard_both_low')
        elif guard['position'] == 'left_low':
            issues.append('guard_left_low')
        elif guard['position'] == 'right_low':
            issues.append('guard_right_low')
        
        # Elbow angle issues
        angles = analysis['angles']
        if angles.get('left_elbow', 180) < self.ELBOW_ANGLE_MIN:
            issues.append('left_elbow_too_tight')
        if angles.get('right_elbow', 180) < self.ELBOW_ANGLE_MIN:
            issues.append('right_elbow_too_tight')
        
        # Stance issues
        if analysis['stance']['width'] == 'narrow':
            issues.append('stance_too_narrow')
        elif analysis['stance']['width'] == 'wide':
            issues.append('stance_too_wide')
        
        return issues
    
    def _generate_technical_recommendations(self, analysis: Dict) -> List[str]:
        """Generate technical recommendations from analysis."""
        recommendations = []
        
        for issue in analysis['form_issues']:
            if issue == 'guard_both_low':
                recommendations.append('Raise both hands to guard position')
            elif issue == 'guard_left_low':
                recommendations.append('Raise your left hand')
            elif issue == 'guard_right_low':
                recommendations.append('Raise your right hand')
            elif issue == 'stance_too_narrow':
                recommendations.append('Widen your stance for better balance')
            elif issue == 'stance_too_wide':
                recommendations.append('Narrow your stance slightly')
        
        return recommendations

