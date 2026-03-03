"""
FastAPI web application for real-time boxing instruction.
Provides video streaming, pose analysis, and AI coaching feedback.
"""

import cv2
import numpy as np
import base64
import json
import asyncio
import os
import shutil
from pathlib import Path
from typing import Optional, Dict
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import uvicorn

from camera_capture import VideoCapture
from pose_analyzer import PoseAnalyzer
from technique_analyzer import TechniqueAnalyzer
from coach_ai import CoachAI

# Load environment variables
load_dotenv()

app = FastAPI(title="Boxing Coach Web App")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
class AppState:
    def __init__(self):
        self.video: Optional[VideoCapture] = None
        self.pose_analyzer: Optional[PoseAnalyzer] = None
        self.technique_analyzer: Optional[TechniqueAnalyzer] = None
        self.coach_ai: Optional[CoachAI] = None
        self.running = False
        self.frame_count = 0
        self.last_feedback = ""
        self.active_connections: set = set()
        
    def initialize(self):
        """Initialize all components."""
        if self.pose_analyzer is None:
            self.pose_analyzer = PoseAnalyzer()
        if self.technique_analyzer is None:
            self.technique_analyzer = TechniqueAnalyzer(self.pose_analyzer)
        if self.coach_ai is None:
            try:
                self.coach_ai = CoachAI()
            except Exception as e:
                print(f"⚠ Warning: ChatGPT not available: {e}")
                self.coach_ai = None
    
    def cleanup(self):
        """Clean up resources."""
        if self.video:
            self.video.release()
            self.video = None
        self.running = False

app_state = AppState()

# Pydantic models for request bodies
class StartRequest(BaseModel):
    source: Optional[str] = None
    source_type: str = "camera"

class AskRequest(BaseModel):
    question: str

# Create uploads directory if it doesn't exist
UPLOADS_DIR = Path("uploads")
UPLOADS_DIR.mkdir(exist_ok=True)

# Serve static files
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def get_root():
    """Serve the main HTML page."""
    with open("static/index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/api/upload")
async def upload_video(file: UploadFile = File(...)):
    """
    Upload a video file.
    
    Args:
        file: Uploaded video file
        
    Returns:
        Dictionary with uploaded file path
    """
    try:
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        # Check if it's a video file
        allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm', '.flv', '.wmv'}
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Save uploaded file
        file_path = UPLOADS_DIR / file.filename
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        return {
            "status": "uploaded",
            "file_path": str(file_path),
            "filename": file.filename
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error uploading file: {str(e)}")


@app.post("/api/start")
async def start_analysis(request: StartRequest):
    """
    Start video analysis.
    
    Args:
        request: StartRequest with source and source_type
    """
    if app_state.running:
        return {"status": "already_running", "message": "Analysis already running"}
    
    try:
        # Determine video source
        if request.source_type == "camera":
            video_source = int(request.source) if request.source else 0
            app_state.video = VideoCapture(source=video_source, width=1280, height=720, fps=30)
        else:
            if not request.source:
                raise HTTPException(status_code=400, detail="Video file path required")
            # Check if file exists
            if not os.path.exists(request.source):
                raise HTTPException(status_code=404, detail=f"Video file not found: {request.source}")
            app_state.video = VideoCapture(source=request.source, loop_video=False)
        
        # Initialize components
        app_state.initialize()
        
        # Start video capture
        if not app_state.video.start():
            raise HTTPException(status_code=500, detail="Failed to start video source")
        
        app_state.running = True
        app_state.frame_count = 0
        app_state.last_feedback = ""
        
        return {
            "status": "started",
            "message": "Analysis started successfully",
            "source_type": request.source_type
        }
    except Exception as e:
        app_state.cleanup()
        raise HTTPException(status_code=500, detail=f"Error starting analysis: {str(e)}")


@app.post("/api/stop")
async def stop_analysis():
    """Stop video analysis."""
    app_state.cleanup()
    return {"status": "stopped", "message": "Analysis stopped"}


@app.get("/api/status")
async def get_status():
    """Get current analysis status."""
    return {
        "running": app_state.running,
        "frame_count": app_state.frame_count,
        "last_feedback": app_state.last_feedback
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """WebSocket endpoint for real-time video streaming and analysis."""
    await websocket.accept()
    app_state.active_connections.add(websocket)
    
    try:
        # Check if analysis is running
        if not app_state.running:
            await websocket.send_json({
                "type": "error",
                "message": "Analysis not started. Please click 'Start Analysis' first."
            })
            await websocket.close()
            return
        
        # Ensure components are initialized
        if app_state.pose_analyzer is None or app_state.technique_analyzer is None:
            app_state.initialize()
        
        while app_state.running:
            if app_state.video is None:
                await asyncio.sleep(0.1)
                continue
            
            # Read frame
            frame_result = app_state.video.read_frame()
            
            if frame_result is None:
                if app_state.video.is_file():
                    # End of video
                    await websocket.send_json({
                        "type": "video_end",
                        "message": "End of video reached"
                    })
                    break
                else:
                    await asyncio.sleep(0.1)
                    continue
            
            frame, success = frame_result
            if not success:
                await asyncio.sleep(0.033)  # ~30 fps
                continue
            
            # Analyze pose
            pose_result = app_state.pose_analyzer.analyze_frame(frame)
            
            # Analyze technique
            technique_analysis = app_state.technique_analyzer.analyze_frame(pose_result)
            
            # Get AI feedback (rate limited)
            feedback = None
            if app_state.coach_ai and technique_analysis.get('detected'):
                feedback = app_state.coach_ai.generate_feedback(
                    technique_analysis, 
                    app_state.frame_count
                )
                if feedback:
                    app_state.last_feedback = feedback
            
            # Draw analysis on frame
            annotated_frame = _draw_analysis(frame, pose_result, technique_analysis)
            
            # Encode frame to JPEG
            _, buffer = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            frame_base64 = base64.b64encode(buffer).decode('utf-8')
            
            # Prepare analysis data
            analysis_data = {
                "type": "frame",
                "frame": f"data:image/jpeg;base64,{frame_base64}",
                "frame_count": app_state.frame_count,
                "pose_detected": pose_result is not None and pose_result.get('detected', False),
                "technique": {
                    "detected": technique_analysis.get('detected', False),
                    "guard_position": technique_analysis.get('guard_position', {}),
                    "punch_detection": technique_analysis.get('punch_detection'),
                    "form_issues": technique_analysis.get('form_issues', []),
                    "angles": technique_analysis.get('angles', {})
                },
                "ai_feedback": feedback if feedback else app_state.last_feedback
            }
            
            # Send to client
            try:
                await websocket.send_json(analysis_data)
            except:
                break  # Client disconnected
            
            app_state.frame_count += 1
            
            # Control frame rate (~30 fps)
            await asyncio.sleep(0.033)
            
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WebSocket error: {e}")
    finally:
        app_state.active_connections.discard(websocket)


@app.post("/api/ask")
async def ask_coach(request: AskRequest):
    """Ask the AI coach a question."""
    if not app_state.coach_ai:
        raise HTTPException(status_code=503, detail="AI coach not available")
    
    try:
        answer = app_state.coach_ai.answer_question(request.question)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting answer: {str(e)}")


def _draw_analysis(frame: np.ndarray, pose_result: Optional[Dict], technique_analysis: Dict) -> np.ndarray:
    """Draw analysis results on frame."""
    # Draw pose landmarks
    if pose_result:
        annotated_frame = app_state.pose_analyzer.draw_landmarks(frame, pose_result)
    else:
        annotated_frame = frame.copy()
    
    # Draw technique analysis
    if technique_analysis.get('detected'):
        # Draw guard status
        guard = technique_analysis.get('guard_position', {})
        guard_status = f"Guard: {guard.get('position', 'unknown')}"
        color = (0, 255, 0) if guard.get('position') == 'good' else (0, 0, 255)
        cv2.putText(annotated_frame, guard_status, (10, annotated_frame.shape[0] - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        # Draw punch detection
        punch = technique_analysis.get('punch_detection')
        if punch:
            punch_text = f"Punch: {punch.get('type', 'unknown')}"
            cv2.putText(annotated_frame, punch_text, (10, annotated_frame.shape[0] - 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
        
        # Draw issues count
        issues = technique_analysis.get('form_issues', [])
        if issues:
            issues_text = f"Issues: {len(issues)}"
            cv2.putText(annotated_frame, issues_text, (10, annotated_frame.shape[0] - 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        cv2.putText(annotated_frame, "No pose detected - Move into frame", 
                   (10, annotated_frame.shape[0] - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Draw AI feedback
    if app_state.last_feedback:
        _draw_text_wrapped(annotated_frame, app_state.last_feedback, (10, 100),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, max_width=800)
        cv2.putText(annotated_frame, "AI Coach:", (10, 85),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    
    # Draw FPS
    fps_text = f"Frame: {app_state.frame_count}"
    cv2.putText(annotated_frame, fps_text, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    return annotated_frame


def _draw_text_wrapped(img: np.ndarray, text: str, pos: tuple, font, scale: float, 
                      color: tuple, thickness: int, max_width: int = 600):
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


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown."""
    app_state.cleanup()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

