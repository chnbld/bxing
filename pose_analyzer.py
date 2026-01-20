"""
Pose estimation module using MediaPipe.
Detects body keypoints for boxing movement analysis.
Compatible with MediaPipe 0.10+ Tasks API.
"""

import mediapipe as mp
import numpy as np
from typing import List, Optional, Dict, Tuple
import cv2
import os
import urllib.request


class PoseAnalyzer:
    """MediaPipe-based pose estimation for boxing analysis."""
    
    # MediaPipe landmark indices for boxing-relevant points (same across versions)
    LANDMARKS = {
        'left_shoulder': 11,
        'right_shoulder': 12,
        'left_elbow': 13,
        'right_elbow': 14,
        'left_wrist': 15,
        'right_wrist': 16,
        'left_hip': 23,
        'right_hip': 24,
        'left_knee': 25,
        'right_knee': 26,
        'nose': 0,
        'left_eye': 2,
        'right_eye': 5,
    }
    
    # MediaPipe pose connections for drawing
    POSE_CONNECTIONS = [
        (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
        (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
        (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
        (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (27, 29),
        (29, 31), (26, 28), (28, 30), (30, 32)
    ]
    
    def __init__(self, min_detection_confidence: float = 0.5, 
                 min_tracking_confidence: float = 0.5):
        """
        Initialize MediaPipe pose estimation using Tasks API (MediaPipe 0.10+).
        
        Args:
            min_detection_confidence: Minimum confidence for detection
            min_tracking_confidence: Minimum confidence for tracking
        """
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.frame_timestamp = 0
        self.frame_number = 0
        
        # Try to use Tasks API (MediaPipe 0.10+)
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            from mediapipe import Image as MPImage
            from mediapipe import ImageFormat
            
            self.mp_vision = vision
            self.MPImage = MPImage
            self.ImageFormat = ImageFormat
            self.use_tasks_api = True
            
            # Model file path
            model_dir = os.path.join(os.path.dirname(__file__), 'models')
            os.makedirs(model_dir, exist_ok=True)
            model_path = os.path.join(model_dir, 'pose_landmarker.task')
            
            # Download model if not exists
            if not os.path.exists(model_path):
                print("Downloading MediaPipe pose landmarker model...")
                model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
                urllib.request.urlretrieve(model_url, model_path)
                print(f"Model downloaded to {model_path}")
            
            # Initialize PoseLandmarker with VIDEO running mode (for video/camera streams)
            base_options = python.BaseOptions(model_asset_path=model_path)
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                output_segmentation_masks=False,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_tracking_confidence,
                num_poses=1
            )
            self.landmarker = vision.PoseLandmarker.create_from_options(options)
            print("✓ MediaPipe Tasks API initialized (PoseLandmarker) - VIDEO mode")
            
        except (ImportError, AttributeError) as e:
            # Fallback: Try old solutions API (MediaPipe < 0.10)
            try:
                self.mp_pose = mp.solutions.pose
                self.pose = self.mp_pose.Pose(
                    min_detection_confidence=min_detection_confidence,
                    min_tracking_confidence=min_tracking_confidence,
                    model_complexity=1
                )
                self.mp_drawing = mp.solutions.drawing_utils
                self.use_tasks_api = False
                print("✓ MediaPipe Solutions API initialized (legacy)")
            except AttributeError:
                raise ImportError(
                    "Could not initialize MediaPipe. Please ensure MediaPipe is installed:\n"
                    "  pip install mediapipe>=0.10.0"
                ) from e
        
    def analyze_frame(self, frame: np.ndarray) -> Optional[Dict]:
        """
        Analyze a frame for pose landmarks.
        
        Args:
            frame: Input BGR image frame
            
        Returns:
            Dictionary with landmarks and detection info, or None if no pose detected
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width = frame.shape[:2]
        
        if self.use_tasks_api:
            # Use Tasks API (MediaPipe 0.10+)
            mp_image = self.MPImage(image_format=self.ImageFormat.SRGB, data=rgb_frame)
            
            # Convert timestamp to milliseconds (use frame number for video processing)
            timestamp_ms = int(self.frame_number * 33.33)  # Assume ~30 fps (33.33 ms per frame)
            
            # Detect pose
            detection_result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
            self.frame_number += 1
            
            if not detection_result.pose_landmarks or len(detection_result.pose_landmarks) == 0:
                return None
            
            # Get first pose
            pose_landmarks = detection_result.pose_landmarks[0]
            
            # Extract relevant landmarks
            landmarks = {}
            for name, idx in self.LANDMARKS.items():
                if idx < len(pose_landmarks):
                    landmark = pose_landmarks[idx]
                    landmarks[name] = {
                        'x': landmark.x * width,
                        'y': landmark.y * height,
                        'z': landmark.z,
                        'visibility': landmark.visibility
                    }
            
            # Create a simple class for landmark compatibility
            class Landmark:
                def __init__(self, lm, width, height):
                    self.x = lm.x * width
                    self.y = lm.y * height
                    self.z = lm.z
                    self.visibility = lm.visibility
            
            pose_landmarks_list = [Landmark(lm, width, height) for lm in pose_landmarks]
            
            return {
                'landmarks': landmarks,
                'pose_landmarks': pose_landmarks_list,  # For drawing compatibility
                'detected': True,
                'detection_result': detection_result
            }
        else:
            # Use Solutions API (MediaPipe < 0.10)
            rgb_frame.flags.writeable = False
            results = self.pose.process(rgb_frame)
            
            if not results.pose_landmarks:
                return None
            
            # Extract relevant landmarks
            landmarks = {}
            for name, idx in self.LANDMARKS.items():
                landmark = results.pose_landmarks.landmark[idx]
                landmarks[name] = {
                    'x': landmark.x * width,
                    'y': landmark.y * height,
                    'z': landmark.z,
                    'visibility': landmark.visibility
                }
            
            return {
                'landmarks': landmarks,
                'pose_landmarks': results.pose_landmarks,
                'detected': True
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
        
        if self.use_tasks_api:
            # Draw using OpenCV (Tasks API)
            landmarks = pose_result['landmarks']
            height, width = frame.shape[:2]
            
            # Draw connections
            if pose_landmarks:
                for connection in self.POSE_CONNECTIONS:
                    start_idx, end_idx = connection
                    if start_idx < len(pose_landmarks) and end_idx < len(pose_landmarks):
                        start = pose_landmarks[start_idx]
                        end = pose_landmarks[end_idx]
                        if hasattr(start, 'visibility') and hasattr(end, 'visibility'):
                            if start.visibility > 0.5 and end.visibility > 0.5:
                                pt1 = (int(start.x), int(start.y))
                                pt2 = (int(end.x), int(end.y))
                                cv2.line(annotated_frame, pt1, pt2, (0, 255, 0), 2)
            
            # Draw keypoints
            for name, landmark_data in landmarks.items():
                x, y = int(landmark_data['x']), int(landmark_data['y'])
                visibility = landmark_data.get('visibility', 1.0)
                if visibility > 0.5:
                    cv2.circle(annotated_frame, (x, y), 5, (255, 0, 0), -1)
            
        else:
            # Draw using MediaPipe drawing utils (Solutions API)
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                self.mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2)
            )
        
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
        if hasattr(self, 'landmarker') and self.use_tasks_api:
            self.landmarker.close()
        elif hasattr(self, 'pose') and not self.use_tasks_api:
            self.pose.close()
