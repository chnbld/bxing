# Boxing Instruction App with ChatGPT Integration

A real-time boxing coaching application that uses computer vision for movement analysis and ChatGPT for natural language instruction.

## Architecture Overview

```
Camera Feed → Pose Estimation → Biomechanical Analysis → ChatGPT API → Voice/Text Feedback
```

### Key Components

1. **Video Capture Module** (`camera_capture.py`)
   - Supports both live camera feed and video file input
   - Captures real-time video from webcam or external camera
   - Processes video files frame-by-frame with optional looping
   - Handles frame capture at optimal rate for real-time analysis

2. **Pose Estimation** (`pose_analyzer.py`)
   - Uses YOLO26 (Ultralytics YOLOv8/v10) for body pose detection
   - Tracks key points: shoulders, elbows, wrists, hips, knees

3. **Biomechanical Analysis** (`technique_analyzer.py`)
   - Evaluates boxing techniques (jabs, crosses, hooks, uppercuts)
   - Detects form issues (guard position, foot placement, elbow angles)
   - Calculates metrics (punch speed, stance stability)

4. **ChatGPT Integration** (`coach_ai.py`)
   - Converts technical analysis into natural coaching language
   - Provides personalized, adaptive feedback
   - Handles user questions and explanations

5. **Main App** (`main.py`)
   - Orchestrates all components
   - Supports both camera and video file input
   - Manages real-time processing pipeline
   - Displays video feed with overlays
   - Provides video playback controls (pause, restart)

6. **Web Application** (`app.py`)
   - FastAPI-based web server
   - WebSocket support for real-time video streaming
   - RESTful API endpoints for control and interaction
   - Modern HTML/CSS/JavaScript frontend
   - Accessible from any device on the network

## Requirements

- **Python 3.9+** (Python 3.10 or 3.11 recommended)
  - Minimum 3.9 required by OpenAI SDK and NumPy 1.24+
  - Python 3.11 offers best performance (~10-60% faster than 3.10)
- Webcam/external camera OR video file (MP4, AVI, MOV, etc.)
- OpenAI API key (for ChatGPT integration, optional - app works without it)
- Ultralytics YOLO for pose estimation (automatically downloads model on first run)

## Installation

```bash
pip install -r requirements.txt
```

## Setup

1. Get an OpenAI API key from https://platform.openai.com/api-keys
2. Set environment variable:
   ```bash
   export OPENAI_API_KEY="your-api-key-here"
   ```
   Or on Windows:
   ```powershell
   $env:OPENAI_API_KEY="your-api-key-here"
   ```

## Usage

### Web Application (Recommended)

Start the FastAPI web server:
```bash
python app.py
```

Or using uvicorn directly:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000
```

Then open your browser and navigate to:
```
http://localhost:8000
```

The web interface provides:
- Real-time video streaming with pose detection
- Live analysis display (guard position, punch detection, form issues)
- AI coach feedback panel
- Interactive Q&A with the AI coach
- Support for both camera and video file input

### Desktop Application (Original)

#### Live Camera Feed (Default)
```bash
python main.py
```

Or specify camera ID:
```bash
python main.py -s 0
```

#### Video File Input
```bash
python main.py -s path/to/your/video.mp4
```

Or with looping (restarts video when it ends):
```bash
python main.py -s path/to/your/video.mp4 --loop
```

#### Save Output Video
Save the annotated video with pose detection, analysis, and ChatGPT feedback:
```bash
python main.py -s path/to/your/video.mp4 -o output.mp4
```

Or for camera input:
```bash
python main.py -o output.mp4
```

The output video will include all overlays: pose landmarks, guard status, punch detection, form issues, and ChatGPT coaching feedback.

#### Interactive Selection
If no source is specified, the app will prompt you to choose:
1. Camera (default)
2. Video file (enter path when prompted)

## How ChatGPT Enhances the Experience

While computer vision handles the technical analysis, ChatGPT:

- **Translates technical data** → "Your elbow angle is 120°" becomes "Keep your elbow tighter for more power"
- **Provides context** → Explains WHY a correction matters
- **Adapts to skill level** → Gives beginner-friendly or advanced tips
- **Personalizes coaching** → Remembers past mistakes and focuses on improvement areas
- **Answers questions** → Player can ask "Why am I dropping my guard?" and get explanations

## Limitations & Considerations

- **Latency**: Real-time processing requires optimization (target: <1 second feedback)
- **Accuracy**: Pose estimation may have errors in poor lighting or complex poses
- **API Costs**: ChatGPT API calls add cost - consider batching or throttling feedback
- **Hardware**: Requires decent CPU/GPU for smooth real-time processing

## Future Enhancements

- Add voice output for hands-free coaching
- Store session data for progress tracking
- Multi-punch combination analysis
- Comparison with professional boxer technique database

