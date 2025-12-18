# Data Collection with MediaPipe Teleop

This script combines ToF sensor data collection with MediaPipe hand tracking for teleoperation.

## Features

- **ToF Sensor Processing**: Real-time depth data processing and object detection
- **MediaPipe Hand Tracking**: Control the robot hand pose using your own hand
- **Retargeting**: Automatic conversion of hand poses to robot joint angles
- **RViz Visualization**: Optional 3D visualization of hand pose and MANO points
- **Data Recording**: Capture point clouds and joint positions for training

## Installation

### Required Dependencies

```bash
# Install orca_core (if not already installed)
cd ~/orca_ws/src/orca_core
pip install -e .

# Install orca_teleop (required for MediaPipe teleop)
cd ~/orca_ws/src/orca_ros/orca_teleop
pip install -e .
```

### Optional Dependencies (for RViz visualization)

```bash
# Install ROS packages
sudo apt-get install ros-noetic-robot-state-publisher ros-noetic-rviz

# Build ROS workspace
cd ~/orca_ws
catkin build
source devel/setup.bash
```

## Usage

### 1. Basic Data Collection (No Teleop)

View ToF sensor data only:
```bash
cd ~/orca_ws/src/orca_core/scripts
python3 data_hand_a010.py \
    --port /dev/ttyUSB0 \
    --baud 921600 \
    --calib-file calib_depth.npz \
    --show
```

### 2. Record Demonstrations with Joint Positions

```bash
python3 data_hand_a010.py \
    --port /dev/ttyUSB0 \
    --baud 921600 \
    --calib-file calib_depth.npz \
    --show \
    --record \
    --output-dir ./demonstrations \
    --hand-model-path ../../orca_core/models/orcahand_v1_right
```

### 3. Teleop Mode (MediaPipe Hand Tracking)

Control the robot hand with your own hand before recording:

```bash
python3 data_hand_a010.py \
    --port /dev/ttyUSB0 \
    --baud 921600 \
    --calib-file calib_depth.npz \
    --show \
    --record \
    --output-dir ./demonstrations \
    --hand-model-path ../../orca_core/models/orcahand_v1_right \
    --teleop \
    --urdf-path ../../orcahand_description/models/urdf/orcahand_right.urdf
```

### 4. Teleop with RViz Visualization

**Terminal 1** - Run data collection with visualization:
```bash
python3 data_hand_a010.py \
    --port /dev/ttyUSB0 \
    --baud 921600 \
    --calib-file calib_depth.npz \
    --show \
    --record \
    --output-dir ./demonstrations \
    --hand-model-path ../../orca_core/models/orcahand_v1_right \
    --teleop \
    --urdf-path ../../orcahand_description/models/urdf/orcahand_right.urdf \
    --visualize
```

**Terminal 2** - Launch RViz:
```bash
cd ~/orca_ws
source devel/setup.bash
roslaunch orca_core/scripts/visualize_teleop.launch
```

Or use the existing teleop launch file:
```bash
roslaunch orcahand_description visualize.launch
```

## Keyboard Controls

During operation:

- **`r`**: Start/stop recording demonstration
- **`s`**: Save current demonstration (marks as successful)
- **`d`**: Discard current demonstration
- **`t`**: Toggle between teleop mode and sensor mode (if `--teleop` enabled)
- **`q`**: Quit application
- **`c`**: Capture debug frame

## Modes

### Sensor Mode (Default)
- Only ToF sensor data is displayed
- Robot hand stays in current position
- Recording captures ToF point clouds

### Teleop Mode (When `--teleop` enabled)
- MediaPipe tracks your hand via webcam
- Robot hand mimics your hand pose in real-time
- You can position the hand around objects before recording
- Toggle with `t` key

## Workflow Example

1. Start the script with `--teleop` flag
2. Place an object in front of the ToF sensor
3. Use your hand (tracked by webcam) to position the robot hand near the object
4. Press `t` to switch to sensor mode
5. Press `r` to start recording
6. Perform the grasp/manipulation
7. Press `s` to save or `d` to discard
8. Press `t` to return to teleop mode for next demonstration

## Troubleshooting

### MediaPipe not detecting hand
- Ensure webcam is working: `ls /dev/video*`
- Make sure hand is well-lit
- Orient hand palm-down facing camera
- Keep hand within camera frame

### RViz not showing robot
- Check that ROS topics are publishing: `rostopic list`
- Verify `/retargeter/joint_commands` and `/retargeter/mano_points` exist
- Check TF tree: `rosrun rqt_tf_tree rqt_tf_tree`

### Robot not moving in teleop mode
- Verify hand is connected: check logs for "Connected to OrcaHand"
- Check joint limits in URDF file
- Ensure retargeting is working: check for "Retargeting failed" warnings

### Import errors
```bash
# Make sure all packages are installed
cd ~/orca_ws/src/orca_core && pip install -e .
cd ~/orca_ws/src/orca_ros/orca_teleop && pip install -e .
```

## Data Output

Recorded demonstrations are saved in the specified output directory:

```
demonstrations/
├── demo_0000/
│   ├── metadata.json      # Demo info (success, duration, fps)
│   └── frames.npz         # Point clouds, features, joint positions
├── demo_0001/
│   └── ...
└── demo_counter.txt       # Next demo ID
```

Each `frames.npz` contains:
- `point_clouds`: Array of 3D point clouds (N_frames, N_points, 3)
- `distance_features`: Distance/size/volume features (N_frames, 3)
- `joint_positions`: Robot joint angles (N_frames, N_joints)
- `timestamps`: Frame timestamps (N_frames,)

## Advanced Options

```bash
# Debug mode with verbose logging
python3 data_hand_a010.py --debug ...

# Custom calibration file
python3 data_hand_a010.py --calib-file /path/to/calib.npz ...

# Send AT commands to configure sensor
python3 data_hand_a010.py --send-at --control-port /dev/ttyUSB1 ...
```

## See Also

- [orca_teleop README](../../orca_ros/orca_teleop/README.md)
- [Teleop Example Launch](../../orca_ros/orca_examples/launch/teleop_example.launch)
