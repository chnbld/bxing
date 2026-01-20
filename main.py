"""
Main application orchestrator for real-time boxing instruction.
Combines camera, pose estimation, technique analysis, and ChatGPT coaching.
Supports both live camera feed and video file input.
"""

import cv2
import time
import sys
import os
import argparse
from dotenv import load_dotenv
from camera_capture import VideoCapture
from pose_analyzer import PoseAnalyzer
from technique_analyzer import TechniqueAnalyzer
from coach_ai import CoachAI

# Load environment variables from .env file
load_dotenv()


class BoxingCoachApp:
    """Main application for real-time boxing coaching."""
    
    def __init__(self, video_source=None, loop_video=False, output_video=None):
        """
        Initialize all components.
        
        Args:
            video_source: Camera ID (int), video file path (str), or None for interactive selection
            loop_video: Whether to loop video file when it ends (default: False)
            output_video: Path to save output video (optional, None to disable saving)
        """
        print("Initializing Boxing Coach App...")
        
        # Determine video source
        if video_source is None:
            video_source = self._select_video_source()
        
        # Initialize video capture (supports both camera and video file)
        if isinstance(video_source, str):
            # Video file
            self.video = VideoCapture(source=video_source, loop_video=loop_video)
        else:
            # Camera
            self.video = VideoCapture(source=video_source, width=1280, height=720, fps=30)
        
        self.pose_analyzer = PoseAnalyzer()
        self.technique_analyzer = TechniqueAnalyzer(self.pose_analyzer)
        
        try:
            self.coach_ai = CoachAI()
            print("✓ ChatGPT coach initialized")
        except Exception as e:
            print(f"⚠ Warning: ChatGPT not available: {e}")
            print("  App will run with basic feedback only")
            self.coach_ai = None
        
        self.frame_count = 0
        self.last_feedback = ""
        self.running = False
        
        # Initialize video writer if output path is provided (will be initialized after video starts)
        self.output_video_path = output_video
        self.video_writer = None
    
    def _select_video_source(self):
        """Interactively select video source (camera or video file)."""
        print("\nSelect video source:")
        print("1. Camera (default)")
        print("2. Video file")
        
        choice = input("Enter choice (1 or 2, default=1): ").strip()
        
        if choice == "2":
            video_path = input("Enter video file path: ").strip().strip('"').strip("'")
            if os.path.exists(video_path):
                return video_path
            else:
                print(f"Error: File not found: {video_path}")
                print("Falling back to camera...")
                return 0
        else:
            return 0
        
    def _init_video_writer(self):
        """Initialize video writer for saving output."""
        # Get video properties
        if self.video.is_file():
            # Get properties from input video
            fps = self.video.cap.get(cv2.CAP_PROP_FPS) or 30.0
            width = int(self.video.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.video.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        else:
            # For camera, use default or detected resolution
            width = int(self.video.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.video.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(self.video.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        
        # Determine codec based on output file extension
        output_ext = os.path.splitext(self.output_video_path)[1].lower()
        if output_ext == '.mp4':
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        elif output_ext == '.avi':
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
        else:
            # Default to mp4
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            if not self.output_video_path.endswith('.mp4'):
                self.output_video_path += '.mp4'
        
        self.video_writer = cv2.VideoWriter(
            self.output_video_path,
            fourcc,
            fps,
            (width, height)
        )
        
        if not self.video_writer.isOpened():
            print(f"⚠ Warning: Could not initialize video writer for {self.output_video_path}")
            self.video_writer = None
        else:
            print(f"✓ Video output: {self.output_video_path} ({width}x{height} @ {fps:.2f} fps)")
    
    def run(self):
        """Run the main application loop."""
        if not self.video.start():
            source_type = "camera" if self.video.is_camera() else "video file"
            print(f"Failed to start {source_type}. Exiting.")
            return
        
        # Initialize video writer after video starts (so we can get frame dimensions)
        if self.output_video_path and not self.video_writer:
            self._init_video_writer()
        
        print("\n" + "="*50)
        print("Boxing Coach App Started")
        if self.video.is_file():
            print(f"Source: Video file ({os.path.basename(self.video.video_path)})")
        else:
            print(f"Source: Camera {self.video.source}")
        if self.video_writer:
            print(f"Output: Saving to {self.output_video_path}")
        print("Controls:")
        print("  Press 'q' to quit")
        print("  Press 's' to save screenshot")
        if self.video.is_file():
            print("  Press 'r' to restart video from beginning")
            print("  Press SPACE to pause/resume")
        print("="*50 + "\n")
        
        self.running = True
        paused = False
        fps_start_time = time.time()
        fps_counter = 0
        
        try:
            while self.running:
                if not paused:
                    frame_result = self.video.read_frame()
                    
                    if frame_result is None:
                        if self.video.is_file():
                            print("\nEnd of video file reached.")
                            print("Press 'r' to restart or 'q' to quit")
                            paused = True
                            # Wait a bit before showing the message
                            cv2.waitKey(1000)
                            continue
                        else:
                            print("Failed to read frame. Exiting.")
                            break
                
                    frame, success = frame_result
                    if not success:
                        continue
                else:
                    # Paused - show last frame
                    if 'annotated_frame' not in locals():
                        continue
                    frame = None
                
                if frame is not None:
                    # Analyze pose
                    pose_result = self.pose_analyzer.analyze_frame(frame)
                    
                    # Analyze technique
                    technique_analysis = self.technique_analyzer.analyze_frame(pose_result)
                    
                    # Get AI feedback (rate limited)
                    if self.coach_ai and technique_analysis.get('detected'):
                        feedback = self.coach_ai.generate_feedback(technique_analysis, self.frame_count)
                        if feedback:
                            self.last_feedback = feedback
                            print(f"💬 Coach: {feedback}")
                    
                    # Draw on frame
                    annotated_frame = self._draw_analysis(frame, pose_result, technique_analysis)
                    
                    # Display FPS
                    fps_counter += 1
                    if fps_counter >= 30:
                        fps = 30 / (time.time() - fps_start_time)
                        fps_start_time = time.time()
                        fps_counter = 0
                        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    # Display video progress for video files
                    if self.video.is_file():
                        progress = self.video.get_position()
                        if progress is not None:
                            progress_text = f"Progress: {progress*100:.1f}%"
                            cv2.putText(annotated_frame, progress_text, (10, 60),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    # Display ChatGPT feedback (make it prominent at top of screen)
                    if self.last_feedback:
                        self._draw_text_wrapped(annotated_frame, self.last_feedback, (10, 100),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, max_width=800)
                        
                        # Add a label to indicate this is AI feedback
                        cv2.putText(annotated_frame, "AI Coach:", (10, 85),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                
                # Show frame
                if 'annotated_frame' in locals():
                    # Show pause indicator
                    if paused:
                        pause_text = "PAUSED - Press SPACE to resume"
                        text_size = cv2.getTextSize(pause_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                        text_x = (annotated_frame.shape[1] - text_size[0]) // 2
                        text_y = (annotated_frame.shape[0] + text_size[1]) // 2
                        cv2.putText(annotated_frame, pause_text, (text_x, text_y),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    # Save frame to output video if writer is enabled
                    if self.video_writer and not paused:
                        self.video_writer.write(annotated_frame)
                    
                    cv2.imshow('Boxing Coach', annotated_frame)
                
                # Handle keyboard input
                wait_time = 1 if not paused else 30  # Longer wait when paused
                key = cv2.waitKey(wait_time) & 0xFF
                if key == ord('q'):
                    self.running = False
                elif key == ord('s') and 'annotated_frame' in locals():
                    filename = f"screenshot_{int(time.time())}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    print(f"Screenshot saved: {filename}")
                elif key == ord('r') and self.video.is_file():
                    # Restart video
                    self.video.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.video.current_frame_num = 0
                    paused = False
                    print("Video restarted from beginning")
                elif key == ord(' ') and self.video.is_file():
                    # Toggle pause
                    paused = not paused
                    print("Paused" if paused else "Resumed")
                
                if not paused:
                    self.frame_count += 1
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            self.cleanup()
    
    def _draw_analysis(self, frame, pose_result, technique_analysis):
        """Draw analysis results on frame."""
        # Draw pose landmarks
        if pose_result:
            annotated_frame = self.pose_analyzer.draw_landmarks(frame, pose_result)
        else:
            annotated_frame = frame.copy()
        
        # Draw technique analysis
        if technique_analysis.get('detected'):
            # Draw guard status
            guard = technique_analysis.get('guard_position', {})
            guard_status = f"Guard: {guard.get('position', 'unknown')}"
            cv2.putText(annotated_frame, guard_status, (10, annotated_frame.shape[0] - 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if guard.get('position') == 'good' else (0, 0, 255), 2)
            
            # Draw punch detection
            punch = technique_analysis.get('punch_detection')
            if punch:
                punch_text = f"Punch: {punch.get('type', 'unknown')}"
                cv2.putText(annotated_frame, punch_text, (10, annotated_frame.shape[0] - 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
            
            # Draw issues
            issues = technique_analysis.get('form_issues', [])
            if issues:
                issues_text = f"Issues: {len(issues)}"
                cv2.putText(annotated_frame, issues_text, (10, annotated_frame.shape[0] - 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            cv2.putText(annotated_frame, "No pose detected - Move into frame", 
                       (10, annotated_frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return annotated_frame
    
    def _draw_text_wrapped(self, img, text, pos, font, scale, color, thickness, max_width=600):
        """Draw text with word wrapping."""
        words = text.split(' ')
        lines = []
        current_line = []
        
        for word in words:
            test_line = ' '.join(current_line + [word])
            (text_width, _), _ = cv2.getTextSize(test_line, font, scale, thickness)
            
            if text_width <= max_width:
                current_line.append(word)
            else:
                if current_line:
                    lines.append(' '.join(current_line))
                current_line = [word]
        
        if current_line:
            lines.append(' '.join(current_line))
        
        y_offset = pos[1]
        line_height = int(scale * 30)
        for line in lines:
            cv2.putText(img, line, (pos[0], y_offset), font, scale, color, thickness)
            y_offset += line_height
    
    def cleanup(self):
        """Clean up resources."""
        print("\nCleaning up...")
        
        # Close video writer if it was opened
        if self.video_writer:
            self.video_writer.release()
            if os.path.exists(self.output_video_path):
                print(f"✓ Video saved: {self.output_video_path}")
        
        self.video.release()
        cv2.destroyAllWindows()
        print("Application closed.")


def main():
    """Entry point with command-line argument support."""
    parser = argparse.ArgumentParser(
        description="Boxing Coach App - Real-time boxing instruction with ChatGPT integration"
    )
    parser.add_argument(
        '-s', '--source',
        type=str,
        default=None,
        help='Video source: camera ID (e.g., 0) or path to video file'
    )
    parser.add_argument(
        '-l', '--loop',
        action='store_true',
        help='Loop video file when it ends (for video file input only)'
    )
    parser.add_argument(
        '-o', '--output',
        type=str,
        default=None,
        help='Output video file path (e.g., output.mp4). If not specified, video will not be saved.'
    )
    
    args = parser.parse_args()
    
    # Parse source
    video_source = None
    if args.source:
        # Try to parse as integer (camera ID)
        try:
            video_source = int(args.source)
        except ValueError:
            # Assume it's a video file path
            video_source = args.source
    
    app = BoxingCoachApp(video_source=video_source, loop_video=args.loop, output_video=args.output)
    app.run()


if __name__ == "__main__":
    main()

