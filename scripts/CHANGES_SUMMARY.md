# Summary of Changes to data_hand_a010.py

## What Was Added

### 1. MediaPipe Hand Tracking Integration
- Added `TeleopController` class that wraps MediaPipe hand tracking
- Integrates with the existing `orca_teleop` package from your workspace
- Captures hand landmarks via webcam in real-time

### 2. Retargeting System
- Uses the `Retargeter` class to convert MediaPipe landmarks to robot joint angles
- Same retargeting system used in the ROS teleop example
- Supports both left and right hands based on your hand model

### 3. Dual-Mode Operation
- **Sensor Mode**: Original ToF-only data collection
- **Teleop Mode**: MediaPipe controls robot hand pose
- Toggle between modes with `t` key during operation

### 4. Robot Control in Teleop Mode
- Real-time joint angle commands sent to OrcaHand
- Move hand around object before recording
- Retains joint positions during recording for training data

### 5. RViz Visualization Support (Optional)
- Publishes MANO points to `/retargeter/mano_points` topic
- Publishes joint states to `/retargeter/joint_commands` topic
- Compatible with existing RViz launch files
- Visualize hand pose in 3D while teleoperating

### 6. Enhanced Status Display
- Shows current mode (TELEOP/SENSOR) in overlay
- Recording status with frame count and FPS
- Clear visual feedback for all operations

## New Command-Line Arguments

- `--teleop`: Enable MediaPipe hand tracking
- `--urdf-path`: Path to URDF file (required with `--teleop`)
- `--visualize`: Publish ROS topics for RViz (requires ROS)

## Key Features

### Teleop Workflow
1. Start script with `--teleop` flag
2. Your hand appears in webcam window
3. Robot hand mimics your pose in real-time
4. Position hand near object
5. Toggle to sensor mode (`t`)
6. Record demonstration (`r`)
7. Toggle back to teleop for repositioning

### Integration Points
- Uses existing `MediaPipeIngress` class from `orca_teleop`
- Uses existing `Retargeter` class from `orca_teleop`
- Compatible with existing `OrcaHandInterface`
- Works with existing visualization nodes (`visualize_mano_node.py`)

### Data Recording
- When teleop is enabled, joint positions come from retargeting
- When teleop is disabled, joint positions come from robot feedback (if connected)
- All existing data recording features preserved
- Point clouds, distance features, and timestamps recorded as before

## Files Created

1. **data_hand_a010.py** - Main script (modified)
2. **TELEOP_README.md** - Complete usage documentation
3. **visualize_teleop.launch** - ROS launch file for visualization

## Usage Examples

### Minimal (Teleop only, no recording)
```bash
python3 data_hand_a010.py \
    --port /dev/ttyUSB0 --baud 921600 --show \
    --hand-model-path ../../orca_core/models/orcahand_v1_right \
    --teleop --urdf-path ../../orcahand_description/models/urdf/orcahand_right.urdf
```

### Full Featured (Teleop + Recording + Visualization)
```bash
python3 data_hand_a010.py \
    --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz \
    --show --record --output-dir ./demonstrations \
    --hand-model-path ../../orca_core/models/orcahand_v1_right \
    --teleop --urdf-path ../../orcahand_description/models/urdf/orcahand_right.urdf \
    --visualize
```

## Dependencies

### Required for Teleop
- `orca_core` - Robot hand control
- `orca_teleop` - MediaPipe + Retargeting
- `mediapipe-numpy2` - Hand tracking
- `pytorch_kinematics` - URDF kinematics

### Optional for Visualization  
- `rospy` - ROS Python client
- `robot_state_publisher` - TF transforms
- `rviz` - 3D visualization

## Backward Compatibility

All original functionality is preserved:
- Original ToF sensor processing unchanged
- Recording without teleop works as before
- All command-line arguments backward compatible
- Teleop features are optional add-ons

## Next Steps

1. Test basic teleop without recording
2. Test mode switching (`t` key)
3. Test recording in teleop mode
4. Test RViz visualization (if ROS available)
5. Collect demonstration dataset with teleop positioning
