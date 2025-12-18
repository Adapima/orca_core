# Architecture Overview

## System Components

```
┌─────────────────────────────────────────────────────────────────┐
│                     data_hand_a010.py                           │
│                     Main Application                            │
└────────┬───────────────────────┬────────────────────────────────┘
         │                       │
         │                       │
    ┌────▼─────┐          ┌──────▼──────┐
    │ ToF      │          │ Teleop      │
    │ Sensor   │          │ Controller  │
    └────┬─────┘          └──────┬──────┘
         │                       │
         │                  ┌────▼────────────┐
         │                  │ MediaPipe       │
         │                  │ Ingress         │
         │                  │ (Webcam)        │
         │                  └────┬────────────┘
         │                       │
         │                  ┌────▼────────────┐
         │                  │ Retargeter      │
         │                  │ (URDF + PyTorch)│
         │                  └────┬────────────┘
         │                       │
    ┌────▼───────────────────────▼─────┐
    │    OrcaHandInterface              │
    │    (Robot Control)                │
    └────┬──────────────────────────────┘
         │
    ┌────▼─────────────┐
    │ Physical Robot   │
    │ (Dynamixel)      │
    └──────────────────┘

Optional: ROS Visualization
    ┌────────────────────┐
    │ ROS Publishers     │
    │ - MANO points      │
    │ - Joint states     │
    └────┬───────────────┘
         │
    ┌────▼───────────────┐
    │ RViz               │
    │ - Robot model      │
    │ - Hand skeleton    │
    └────────────────────┘
```

## Data Flow

### Teleop Mode Active

```
Webcam → MediaPipe → Landmarks → Retargeter → Joint Angles → Robot
                                      ↓
                                  MANO Points
                                      ↓
                              [Optional: ROS Topics]
```

### Sensor Mode Active

```
ToF Sensor → Depth Image → Point Cloud → Object Detection
                                              ↓
                                         Recording
                                              ↓
                                    demonstrations/demo_XXXX/
```

### Combined Recording

```
Teleop:   Hand Pose → Joint Angles ──┐
                                      ├→ Recording → frames.npz
Sensor:   ToF → Point Cloud ─────────┘
```

## Class Structure

### TeleopController
```python
class TeleopController:
    - MediaPipeIngress: Hand tracking via webcam
    - Retargeter: Convert landmarks to joint angles
    - ROS Publishers (optional): Visualization
    
    Methods:
    - start(): Begin hand tracking
    - stop(): Stop hand tracking  
    - get_joint_angles(): Latest retargeted angles
    - get_mano_points(): MANO hand model points
    - display_frame(): Show webcam with skeleton
```

### OrcaHandInterface
```python
class OrcaHandInterface:
    - OrcaHand: Direct robot control
    
    Methods:
    - get_joint_positions(): Read current angles
    - disconnect(): Safe shutdown
```

### DemonstrationRecorder
```python
class DemonstrationRecorder:
    - Recording state management
    - Multi-modal data capture
    - File I/O
    
    Methods:
    - start_recording(): Begin demo
    - add_frame(): Capture frame data
    - save_demonstration(): Write to disk
    - discard_demonstration(): Delete current
```

## Coordinate Frames

### MediaPipe Hand Landmarks
- Origin: Wrist (landmark 0)
- Coordinates: Normalized 3D (meters)
- 21 landmarks per hand

### MANO Hand Model  
- Origin: Palm center
- Coordinates: 3D points (meters)
- 21 joints matching MediaPipe

### URDF Robot Model
- Origin: Hand base link
- Coordinates: Joint angles (radians/degrees)
- Transforms via forward kinematics

### ToF Sensor
- Origin: Camera optical center
- Coordinates: XYZ in meters
- Point cloud format

## State Machine

```
┌─────────────────┐
│  INITIALIZED    │
└────────┬────────┘
         │
         ├─[--teleop]──→ ┌──────────────┐
         │               │ TELEOP_READY │
         │               └──────┬───────┘
         │                      │
         ├─────────────────────[t]
         │                      ↓
         │               ┌──────────────┐
         │               │ SENSOR_READY │
         │               └──────┬───────┘
         │                      │
         └──────────────────────┘
                  │
            [r] - Recording toggle
            [s] - Save demo
            [d] - Discard demo
            [t] - Toggle mode
            [q] - Quit
```

## ROS Topics (when --visualize enabled)

### Published Topics
- `/retargeter/mano_points` (Float32MultiArray)
  - Flattened array of MANO joint positions
  - 21 joints × 3 coordinates = 63 values
  
- `/retargeter/joint_commands` (JointState)
  - Joint names and positions
  - Positions in radians
  - Compatible with robot_state_publisher

### Subscribed Topics
None (standalone operation)

## File Output Format

```
demonstrations/
├── demo_0000/
│   ├── metadata.json
│   │   {
│   │     "demo_id": 0,
│   │     "timestamp_start": 1234567890.123,
│   │     "timestamp_end": 1234567895.456,
│   │     "num_frames": 150,
│   │     "success": true,
│   │     "fps": 30.5,
│   │     "duration": 5.333
│   │   }
│   │
│   └── frames.npz
│       point_clouds: (150, ~1000, 3)      # Variable point count
│       distance_features: (150, 3)        # [dist, size, vol]
│       joint_positions: (150, 16)         # Robot DOFs
│       timestamps: (150,)                 # Unix timestamps
│
└── demo_counter.txt
    "1"
```

## Key Design Decisions

1. **Mode Switching**: Toggle vs separate recording allows repositioning without stopping recording session

2. **Optional ROS**: Core functionality works standalone, visualization is bonus

3. **Dual Source**: Both teleop and sensor data recorded simultaneously for rich training data

4. **Backward Compatible**: All original functionality preserved, teleop is additive

5. **Multimodal**: Point clouds (sensor) + joint angles (proprioception) + MANO (vision)

## Dependencies Graph

```
data_hand_a010.py
├── Required
│   ├── numpy
│   ├── opencv-python
│   ├── serial (pyserial)
│   └── sklearn (for DBSCAN clustering)
│
├── Optional - Teleop
│   ├── orca_core
│   ├── orca_teleop
│   │   ├── mediapipe-numpy2
│   │   ├── pytorch
│   │   └── pytorch_kinematics
│   └── MediaPipe hand_landmarker.task model
│
└── Optional - Visualization
    ├── rospy
    ├── std_msgs
    ├── sensor_msgs
    └── ROS packages (robot_state_publisher, rviz)
```
