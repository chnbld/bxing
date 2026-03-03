"""
Pose estimation module using YOLO26 (Ultralytics YOLOv8/v10).
Detects body keypoints for boxing movement analysis.
"""

from ultralytics import YOLO
import numpy as np
from typing import List, Optional, Dict, Tuple
import cv2
import os


class PoseAnalyzer:
    """YOLO26-based pose estimation for boxing analysis."""
    
    # YOLO pose keypoint indices (COCO format - 17 keypoints)
    YOLO_KEYPOINTS = {
        'nose': 0,
        'left_eye': 1,
        'right_eye': 2,
        'left_ear': 3,
        'right_ear': 4,
        'left_shoulder': 5,
        'right_shoulder': 6,
        'left_elbow': 7,
        'right_elbow': 8,
        'left_wrist': 9,
        'right_wrist': 10,
        'left_hip': 11,
        'right_hip': 12,
        'left_knee': 13,
        'right_knee': 14,
        'left_ankle': 15,
        'right_ankle': 16,
    }
    
    # Map YOLO keypoints to expected landmark names (for compatibility)
    LANDMARKS = {
        'left_shoulder': 5,
        'right_shoulder': 6,
        'left_elbow': 7,
        'right_elbow': 8,
        'left_wrist': 9,
        'right_wrist': 10,
        'left_hip': 11,
        'right_hip': 12,
        'left_knee': 13,
        'right_knee': 14,
        'nose': 0,
        'left_eye': 1,
        'right_eye': 2,
    }
    
    # YOLO pose skeleton connections for drawing
    POSE_CONNECTIONS = [
        (0, 1), (0, 2),  # nose to eyes
        (1, 3), (2, 4),  # eyes to ears
        (5, 6),  # shoulders
        (5, 7), (7, 9),  # left arm
        (6, 8), (8, 10),  # right arm
        (5, 11), (6, 12),  # shoulders to hips
        (11, 12),  # hips
        (11, 13), (13, 15),  # left leg
        (12, 14), (14, 16),  # right leg
    ]
    
    def __init__(self, min_detection_confidence: float = 0.5, 
                 min_tracking_confidence: float = 0.5, model_size: str = 'n'):
        """
        Initialize YOLO26 pose estimation.
        
        Args:
            min_detection_confidence: Minimum confidence for detection (not used in YOLO, kept for compatibility)
            min_tracking_confidence: Minimum confidence for tracking (not used in YOLO, kept for compatibility)
            model_size: YOLO model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large), 'x' (xlarge)
        """
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.frame_number = 0
        
        # Initialize YOLO pose model
        try:
            # Use YOLOv8 pose model (yolo8n-pose.pt, yolo8s-pose.pt, etc.)
            model_name = f'yolov8{model_size}-pose.pt'
            self.model = YOLO(model_name)
            print(f"✓ YOLO26 pose model initialized: {model_name}")
        except Exception as e:
            raise ImportError(
                "Could not initialize YOLO. Please ensure ultralytics is installed:\n"
                "  pip install ultralytics>=8.0.0"
            ) from e
        
    def analyze_frame(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Analyze a frame for pose landmarks using YOLO26.
        
        Args:
            frame: Input BGR image frame
            
        Returns:
            Dictionary with landmarks and detection info, or None if no pose detected
        """
        height, width = frame.shape[:2]
        self.frame_number += 1
        
        # Run YOLO pose detection
        results = self.model(frame, verbose=False, conf=self.min_detection_confidence)
        
        if not results or len(results) == 0:
            return None
        
        # Get first result
        result = results[0]
        
        # Check if keypoints are detected
        if result.keypoints is None or len(result.keypoints.data) == 0:
            return None
        
        # Get first person's keypoints (shape: [17, 3] - x, y, confidence)
        keypoints = result.keypoints.data[0].cpu().numpy()  # [17, 3]
        
        # Check if we have valid keypoints (confidence > 0)
        if len(keypoints) == 0 or np.all(keypoints[:, 2] == 0):
            return None
        
        # Extract relevant landmarks
        landmarks = {}
        pose_landmarks_list = []
        
        # Create a simple class for landmark compatibility
        class Landmark:
            def __init__(self, x, y, z, visibility):
                self.x = x
                self.y = y
                self.z = z
                self.visibility = visibility
        
        # First, create all 17 keypoints for pose_landmarks_list
        for idx in range(len(keypoints)):
            kp = keypoints[idx]
            x, y, confidence = float(kp[0]), float(kp[1]), float(kp[2])
            pose_landmarks_list.append(Landmark(x, y, 0.0, confidence))
        
        # Then extract relevant landmarks for compatibility with technique_analyzer
        for name, idx in self.LANDMARKS.items():
            if idx < len(keypoints):
                kp = keypoints[idx]
                x, y, confidence = float(kp[0]), float(kp[1]), float(kp[2])
                
                # YOLO returns pixel coordinates
                # Only include if confidence is above threshold
                if confidence > 0:
                    landmarks[name] = {
                        'x': x,
                        'y': y,
                        'z': 0.0,  # YOLO doesn't provide depth
                        'visibility': confidence
                    }
        
        return {
            'landmarks': landmarks,
            'pose_landmarks': pose_landmarks_list,  # For drawing compatibility
            'detected': True,
            'keypoints': keypoints,  # Store raw keypoints
            'result': result  # Store YOLO result for potential future use
        }
    
    def draw_landmarks(self, frame: np.ndarray, pose_result: Dict) -> np.ndarray:
        """
        Draw pose landmarks on frame.
        
        Args:
            frame: Input frame
            pose_result: Result from analyze_frame()
            
        Returns:
            Frame with landmarks drawn
        """
        if not pose_result or 'pose_landmarks' not in pose_result:
            return frame
        
        annotated_frame = frame.copy()
        pose_landmarks = pose_result['pose_landmarks']
        landmarks = pose_result.get('landmarks', {})
        
        # Draw connections
        if pose_landmarks:
            for connection in self.POSE_CONNECTIONS:
                start_idx, end_idx = connection
                if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                    start = pose_landmarks[start_idx]
                    end = pose_landmarks[end_idx]
                    if hasattr(start, 'visibility') and hasattr(end, 'visibility'):
                        if start.visibility > self.min_tracking_confidence and end.visibility > self.min_tracking_confidence:
                            pt1 = (int(start.x), int(start.y))
                            pt2 = (int(end.x), int(end.y))
                            cv2.line(annotated_frame, pt1, pt2, (0, 255, 0), 2)
        
        # Draw keypoints
        for name, landmark_data in landmarks.items():
            x, y = int(landmark_data['x']), int(landmark_data['y'])
            visibility = landmark_data.get('visibility', 1.0)
            if visibility > self.min_tracking_confidence:
                cv2.circle(annotated_frame, (x, y), 5, (255, 0, 0), -1)
                # Optionally draw label
                # cv2.putText(annotated_frame, name, (x+10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return annotated_frame
    
    def calculate_angle(self, point1: Dict, point2: Dict, point3: Dict) -> float:
        """
        Calculate angle between three points.
        
        Args:
            point1, point2, point3: Dictionaries with 'x' and 'y' coordinates
            
        Returns:
            Angle in degrees
        """
        a = np.array([point1['x'], point1['y']])
        b = np.array([point2['x'], point2['y']])
        c = np.array([point3['x'], point3['y']])
        
        radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def calculate_distance(self, point1: Dict, point2: Dict) -> float:
        """Calculate Euclidean distance between two points."""
        return np.sqrt((point1['x'] - point2['x'])**2 + (point1['y'] - point2['y'])**2)
    
    def __del__(self):
        """Cleanup."""
        # YOLO models don't require explicit cleanup
        pass
