#!/usr/bin/env python3
"""
Simple script to run the web application.
Usage: python run_web.py
"""

import uvicorn

if __name__ == "__main__":
    print("=" * 60)
    print("🥊 Boxing Coach Web Application")
    print("=" * 60)
    print("\nStarting server...")
    print("Open your browser and navigate to: http://localhost:8000")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 60 + "\n")
    
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)

