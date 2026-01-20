# Boxing Movement Detection: How the System Distinguishes Different Punch Types

## Overview

Our boxing instruction app uses computer vision and biomechanical analysis to automatically detect and classify different types of punches in real-time. This document explains how the system distinguishes between different boxing movements.

## How Punch Detection Works

### Step 1: Detecting When a Punch is Being Thrown

The system first determines if a punch is being thrown by measuring **arm extension**:

1. **Calculate Arm Extension**: Measures the straight-line distance from the shoulder to the wrist
2. **Calculate Full Arm Length**: Measures the total length of the arm (shoulder → elbow → wrist)
3. **Compare**: If the extension is greater than 80% of the full arm length, a punch is detected

**Why 80%?** This threshold ensures the arm is nearly fully extended, indicating an active punch rather than just movement or guard positioning.

### Step 2: Distinguishing Between Jab and Cross

Once a punch is detected, the system classifies it as either a **jab** or **cross** based on the **horizontal position** of the hand relative to the shoulder:

#### For Left Arm Punches:
- **Left Jab**: When the left wrist is positioned to the **right** of the left shoulder (crossing the body's centerline)
- **Left Cross**: When the left wrist is positioned to the **left** of the left shoulder (staying on the same side)

#### For Right Arm Punches:
- **Right Jab**: When the right wrist is positioned to the **left** of the right shoulder (crossing the body's centerline)
- **Right Cross**: When the right wrist is positioned to the **right** of the right shoulder (staying on the same side)

## Technical Logic

```
IF left arm is extended > 80% of full arm length:
    IF left wrist is to the right of left shoulder:
        → LEFT JAB (crosses centerline)
    ELSE:
        → LEFT CROSS (stays on left side)

IF right arm is extended > 80% of full arm length:
    IF right wrist is to the right of right shoulder:
        → RIGHT CROSS (stays on right side)
    ELSE:
        → RIGHT JAB (crosses centerline)
```

## Why This Works

1. **Jab Characteristics**: 
   - A jab typically crosses the body's centerline
   - The hand moves from one side of the body to the other
   - Example: Left jab moves from left side toward/over the center

2. **Cross Characteristics**:
   - A cross stays on the same side as the throwing arm
   - The hand extends forward without crossing the centerline
   - Example: Right cross extends forward from the right side

3. **Biomechanical Accuracy**:
   - Uses actual body landmark positions (shoulders, elbows, wrists)
   - Measures real distances and positions, not just movement direction
   - Accounts for different body sizes and camera angles

## Real-World Application

This detection system enables:

- **Real-time feedback**: Instant identification of punch types during training
- **Technique analysis**: Understanding which punches are being thrown most often
- **Form correction**: ChatGPT can provide specific advice based on punch type
- **Progress tracking**: Monitor improvement in punch execution over time

## Limitations & Future Enhancements

Current system detects:
- ✅ Jabs and Crosses (straight punches)
- ⏳ Hooks and Uppercuts (planned for future versions)

The system works best when:
- The boxer is facing the camera (front or side view)
- Good lighting conditions
- Full body is visible in frame

---

*This detection system is part of our AI-powered boxing coaching application that combines computer vision (MediaPipe pose estimation) with biomechanical analysis and ChatGPT for natural language coaching feedback.*

