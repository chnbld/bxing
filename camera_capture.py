"""
Video capture module for real-time video feed.
Handles both camera and video file input with optimal settings.
"""

import cv2
import numpy as np
import os
from typing import Optional, Tuple, Union


class VideoCapture:
    """Handles video capture from camera or video file for boxing analysis."""
    
    def __init__(self, source: Union[int, str] = 0, width: int = 1280, height: int = 720, fps: int = 30, loop_video: bool = False):
        """
        Initialize video capture from camera or video file.
        
        Args:
            source: Camera device ID (int, e.g., 0 for default webcam) or video file path (str)
            width: Frame width (for camera only)
            height: Frame height (for camera only)
            fps: Target frames per second (for camera only)
            loop_video: Whether to loop video file when it ends (default: False)
        """
        self.source = source
        self.width = width
        self.height = height
        self.fps = fps
        self.loop_video = loop_video
        self.is_video_file = isinstance(source, str)
        self.video_path = source if self.is_video_file else None
        self.cap: Optional[cv2.VideoCapture] = None
        self.total_frames: Optional[int] = None
        self.current_frame_num: int = 0
        
    def start(self) -> bool:
        """Start video capture. Returns True if successful."""
        if self.is_video_file:
            # Video file input
            if not os.path.exists(self.video_path):
                print(f"Error: Video file not found: {self.video_path}")
                return False
            
            self.cap = cv2.VideoCapture(self.video_path)
            
            if not self.cap.isOpened():
                print(f"Error: Could not open video file: {self.video_path}")
                return False
            
            # Get video properties
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            print(f"Video file loaded: {os.path.basename(self.video_path)}")
            print(f"  Resolution: {actual_width}x{actual_height}")
            print(f"  FPS: {actual_fps:.2f}")
            print(f"  Total frames: {self.total_frames if self.total_frames else 'Unknown'}")
            
        else:
            # Camera input
            self.cap = cv2.VideoCapture(self.source)
            
            if not self.cap.isOpened():
                print(f"Error: Could not open camera {self.source}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.fps)
            
            # Verify actual settings
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = int(self.cap.get(cv2.CAP_PROP_FPS))
            
            print(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps} fps")
        
        return True
    
    def read_frame(self) -> Optional[Tuple[np.ndarray, bool]]:
        """
        Read a frame from the video source.
        
        Returns:
            Tuple of (frame, success) or None if video source not initialized.
            If video file ends and loop_video is False, returns None.
        """
        if self.cap is None:
            return None
        
        ret, frame = self.cap.read()
        
        if not ret:
            # End of video file
            if self.is_video_file and self.loop_video:
                # Reset to beginning
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.current_frame_num = 0
                ret, frame = self.cap.read()
                if ret:
                    print("Video looped to beginning")
            elif self.is_video_file:
                # End of video, don't loop
                return None
        
        if ret:
            self.current_frame_num += 1
        
        return (frame, ret) if ret else None
    
    def get_position(self) -> Optional[float]:
        """
        Get current position in video (0.0 to 1.0).
        Returns None for camera input.
        """
        if not self.is_video_file or self.cap is None or self.total_frames is None:
            return None
        return self.current_frame_num / self.total_frames if self.total_frames > 0 else 0.0
    
    def get_current_frame(self) -> int:
        """Get current frame number."""
        return self.current_frame_num
    
    def get_total_frames(self) -> Optional[int]:
        """Get total number of frames (for video files only)."""
        return self.total_frames
    
    def is_camera(self) -> bool:
        """Check if source is a camera."""
        return not self.is_video_file
    
    def is_file(self) -> bool:
        """Check if source is a video file."""
        return self.is_video_file
    
    def release(self):
        """Release video resources."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.release()


# Backward compatibility alias
CameraCapture = VideoCapture

