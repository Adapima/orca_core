#!/usr/bin/env python3
"""
Live processing script with data recording for grasping policy training.

Usage Examples:

1. View Only (ToF sensor visualization, no recording)
    python3 data_hand_a010.py --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz --show

2. Record Demonstrations (ToF sensor only)
    python3 data_hand_a010.py \
        --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz \
        --show --record --output-dir ./demonstrations

3. Record with Joint Positions (ToF + OrcaHand)
    python3 data_hand_a010.py \
        --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz \
        --show --record --output-dir ./demonstrations \
        --hand-model-path ../../orca_core/models/orcahand_v1_right

4. Teleop Mode with MediaPipe (control hand pose before recording)
    python3 data_hand_a010.py \
        --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz \
        --show --record --output-dir ./demonstrations \
        --hand-model-path ../../orca_core/models/orcahand_v1_right \
        --teleop --urdf-path ../../orcahand_description/models/urdf/orcahand_right.urdf

5. Teleop with RViz Visualization
    # Terminal 1: Run this script with visualization
    python3 data_hand_a010.py \
        --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz \
        --show --record --output-dir ./demonstrations \
        --hand-model-path ../../orca_core/models/orcahand_v1_right \
        --teleop --urdf-path ../../orcahand_description/models/urdf/orcahand_right.urdf \
        --visualize
    
    # Terminal 2: Launch RViz
    roslaunch orcahand_description visualize.launch

Controls during recording:
    - 'r': Start/stop recording a demonstration
    - 's': Save current demonstration and start new one
    - 'd': Discard current demonstration
    - 't': Toggle between teleop and sensor mode (if --teleop enabled)
    - 'q': Quit
    - 'c': Capture debug frame

"""
from __future__ import annotations
import argparse
import time
import logging
import serial
import numpy as np
import os
import json
from datetime import datetime
from pathlib import Path
import threading
from queue import Queue
import multiprocessing

from tof_main_host import parse_frames_from_buffer, payload_to_depth
from tof_processing import (
    sobel_edges_from_depth,
    region_grow_until_edge,
    build_pointcloud_from_depth,
)
import cv2
from collections import deque
from sklearn.cluster import DBSCAN

try:
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from orca_core import OrcaHand
    ORCA_HAND_AVAILABLE = True
except ImportError:
    ORCA_HAND_AVAILABLE = False
    logging.warning("OrcaHand not available - joint positions will not be recorded")

try:
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../orca_ros/orca_teleop'))
    from orca_teleop import MediaPipeIngress, Retargeter
    TELEOP_AVAILABLE = True
except ImportError:
    TELEOP_AVAILABLE = False
    logging.warning("Teleop packages not available - hand tracking will not be enabled")

# Optional ROS support for visualization
try:
    import rospy
    from std_msgs.msg import Float32MultiArray
    from sensor_msgs.msg import JointState
    ROS_AVAILABLE = True
except ImportError:
    ROS_AVAILABLE = False
    logging.warning("ROS not available - visualization will not be published")


class TeleopController:
    """Controller for MediaPipe hand tracking with retargeting"""
    def __init__(self, model_path: str, urdf_path: str, callback=None, publish_ros=False):
        if not TELEOP_AVAILABLE:
            raise ImportError("Teleop packages are not available")

        self.model_path = model_path
        self.urdf_path = urdf_path
        self.callback = callback
        self.publish_ros = publish_ros
        self.latest_landmarks = None
        self.latest_mano_points = None
        self.latest_joint_angles = None

        # Initialize ROS publishers if enabled
        self.mano_pub = None
        self.joint_pub = None
        if self.publish_ros and ROS_AVAILABLE:
            try:
                if not rospy.core.is_initialized():
                    rospy.init_node('teleop_data_collector', anonymous=True, disable_signals=True)
                self.mano_pub = rospy.Publisher('/retargeter/mano_points', Float32MultiArray, queue_size=10)
                self.joint_pub = rospy.Publisher('/retargeter/joint_commands', JointState, queue_size=10)
                logging.info("✓ ROS publishers initialized for visualization")
            except Exception as e:
                logging.warning(f"Failed to initialize ROS publishers: {e}")
                self.publish_ros = False

        # Initialize retargeter
        self.retargeter = Retargeter(model_path, urdf_path, source="mediapipe")
        logging.info("✓ Retargeter initialized")

        # Initialize MediaPipe ingress with callback
        self.ingress = MediaPipeIngress(model_path, callback=self._process_landmarks)
        logging.info("✓ MediaPipe ingress initialized")

        # Background retargeting worker to prevent blocking
        self._landmark_queue = Queue(maxsize=2)  # Small queue, drop old frames
        self._retarget_thread_active = threading.Event()
        self._retarget_thread = None
        self._start_retarget_worker()

        # Throttle display to reduce main loop blocking
        self._last_display_time = 0
        self._display_interval = 0.05  # Display at max ~20 FPS
    
    def _process_landmarks(self, landmarks: np.ndarray):
        """Process MediaPipe landmarks - just enqueue, don't block"""
        self.latest_landmarks = landmarks
        # Non-blocking enqueue - if queue full, drop oldest
        try:
            self._landmark_queue.put_nowait(landmarks.copy())
        except:
            # Queue full - clear it and add new one
            try:
                self._landmark_queue.get_nowait()
                self._landmark_queue.put_nowait(landmarks.copy())
            except:
                pass
    
    def _start_retarget_worker(self):
        """Start background thread for retargeting computation"""
        def retarget_worker():
            retarget_count = 0
            while self._retarget_thread_active.is_set():
                try:
                    # Get landmarks with timeout
                    landmarks = self._landmark_queue.get(timeout=0.1)

                    # Do heavy retargeting computation in background
                    angles = self.retargeter.retarget({"hand_landmarks": landmarks})
                    self.latest_joint_angles = angles
                    self.latest_mano_points = self.retargeter.mano_points

                    # Log first few
                    retarget_count += 1
                    if retarget_count <= 5:
                        logging.info(f"Retargeter output #{retarget_count}: {len(angles)} joints, sample: {list(angles.items())[:3]}")

                    # Publish to ROS if enabled
                    if self.publish_ros and self.mano_pub and self.joint_pub:
                        try:
                            mano_msg = Float32MultiArray()
                            mano_msg.data = self.latest_mano_points.flatten().tolist()
                            self.mano_pub.publish(mano_msg)

                            joint_msg = JointState()
                            joint_msg.header.stamp = rospy.Time.now() if ROS_AVAILABLE else None
                            joint_msg.name = list(angles.keys())
                            joint_msg.position = [np.deg2rad(v) for v in angles.values()]
                            self.joint_pub.publish(joint_msg)
                        except Exception as e:
                            logging.debug(f"ROS publish failed: {e}")

                    # Call user callback
                    if self.callback:
                        self.callback(angles, self.latest_mano_points)

                except Exception as e:
                    if not isinstance(e, Exception) or 'Empty' not in str(type(e)):
                        logging.error(f"Retargeting worker error: {e}")
                    continue

        self._retarget_thread_active.set()
        self._retarget_thread = threading.Thread(target=retarget_worker, daemon=True, name="retarget_worker")
        self._retarget_thread.start()
        logging.info("✓ Retargeting worker thread started")
    
    def start(self):
        """Start MediaPipe processing"""
        self.ingress.start()
        logging.info("✓ MediaPipe teleop started")
    
    def stop(self):
        """Stop MediaPipe processing"""
        self.ingress.stop()

    def display_frame(self) -> int:
        """Display MediaPipe frame with throttling to reduce main loop blocking.

        Returns:
            int: Key pressed (from cv2.waitKey), or -1 if no key or frame skipped
        """
        current_time = time.time()
        if current_time - self._last_display_time < self._display_interval:
            return -1  # Skip this frame to maintain performance
        self._last_display_time = current_time

        # Display the frame and capture key press
        with self.ingress.frame_lock:
            if self.ingress.latest_frame is None:
                return -1

            frame = self.ingress.latest_frame.copy()

            if self.ingress.latest_image_landmarks:
                from mediapipe.framework.formats import landmark_pb2
                import mediapipe as mp
                proto = landmark_pb2.NormalizedLandmarkList()
                for lm in self.ingress.latest_image_landmarks:
                    new_lm = proto.landmark.add()
                    new_lm.x, new_lm.y, new_lm.z = lm.x, lm.y, lm.z

                if self.ingress.orientation_good:
                    landmark_style = mp.solutions.drawing_styles.get_default_hand_landmarks_style()
                    connection_style = mp.solutions.drawing_styles.get_default_hand_connections_style()
                else:
                    landmark_style = connection_style = mp.solutions.drawing_utils.DrawingSpec(
                        color=(128, 128, 128), thickness=2, circle_radius=2)

                mp.solutions.drawing_utils.draw_landmarks(
                    frame, proto, mp.solutions.hands.HAND_CONNECTIONS,
                    landmark_style, connection_style)

            cv2.imshow('MediaPipe Hand Tracking', frame)
            return cv2.waitKey(1) & 0xFF

    def cleanup(self):
        """Cleanup resources"""
        # Stop retargeting worker
        if self._retarget_thread and self._retarget_thread.is_alive():
            self._retarget_thread_active.clear()
            self._retarget_thread.join(timeout=1.0)

        self.ingress.cleanup()
        logging.info("✓ MediaPipe teleop cleaned up")
    
    def get_joint_angles(self) -> dict:
        """Get latest retargeted joint angles"""
        return self.latest_joint_angles
    
    def get_mano_points(self) -> np.ndarray:
        """Get latest MANO points for visualization"""
        return self.latest_mano_points


class OrcaHandInterface:
    """Interface to OrcaHand for getting joint positions during recording"""
    def __init__(self, model_path: str = None):
        if not ORCA_HAND_AVAILABLE:
            raise ImportError("OrcaHand is not available. Cannot create OrcaHandInterface.")
        
        self.hand = OrcaHand(model_path)
        status = self.hand.connect()
        if not status[0]:
            raise RuntimeError(f"Failed to connect to OrcaHand: {status[1]}")
        logging.info(f"✓ Connected to OrcaHand: {status[1]}")
        
        # Rate limiting for hand control to avoid bus contention
        self._last_command_time = 0
        self._min_command_interval = 0.05  # Maximum 20 Hz update rate (increased from 10 Hz)
        self._command_error_count = 0
        self._command_success_count = 0
    
    def get_joint_positions(self) -> np.ndarray:
        """Get current joint positions as numpy array
        
        Returns:
            np.ndarray: Array of joint positions in degrees, shape (N,) where N is number of joints
        """
        try:
            joint_dict = self.hand.get_joint_pos(as_list=False)
            # Convert dict to ordered array - maintain consistent ordering
            joint_names = sorted(joint_dict.keys())
            positions = np.array([joint_dict[name] for name in joint_names], dtype=np.float32)
            return positions
        except Exception as e:
            logging.warning(f"Failed to read joint positions: {e}")
            return np.array([])  # Return empty array on error
    
    def get_joint_names(self) -> list:
        """Get list of joint names in the order they appear in get_joint_positions()"""
        joint_dict = self.hand.get_joint_pos(as_list=False)
        return sorted(joint_dict.keys())
    
    def set_joint_pos_rate_limited(self, joints: dict) -> bool:
        """Set joint positions with rate limiting to avoid bus contention
        
        Args:
            joints: Dictionary of {joint_name: angle_in_degrees}
            
        Returns:
            bool: True if command was sent, False if skipped due to rate limit
        """
        current_time = time.time()
        time_since_last = current_time - self._last_command_time
        
        # Skip if called too frequently
        if time_since_last < self._min_command_interval:
            return False
        
        # Try to send command with simple retry
        max_retries = 2
        for attempt in range(max_retries):
            try:
                # Send command - this is blocking but happens infrequently (max 10Hz)
                self.hand.set_joint_pos(joints)
                self._last_command_time = current_time
                self._command_error_count = 0
                self._command_success_count += 1
                if attempt > 0:
                    logging.debug(f"Hand command sent on retry {attempt}")
                if self._command_success_count <= 3:
                    logging.info(f"✓ Hand command #{self._command_success_count} sent successfully")
                return True
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(0.02)  # Small delay before retry
                    continue
                else:
                    # Final attempt failed
                    self._command_error_count += 1
                    if self._command_error_count <= 5:
                        logging.error(f"Hand control error after {max_retries} attempts ({self._command_error_count}): {e}")
                    return False
    
    def disconnect(self):
        """Disconnect from the hand"""
        if self.hand:
            self.hand.disconnect()
            logging.info("Disconnected from OrcaHand")


class DemonstrationRecorder:
    """Records demonstrations with point clouds and robot states"""
    
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.current_demo_id = None
        self.is_recording = False
        self.frames = []
        self.start_time = None
        
        # Track object metrics for metadata
        self.demo_diameters = []
        self.demo_avg_dists = []
        
        # Find next available demo ID
        existing_demos = sorted([int(d.name.split('_')[1]) for d in self.output_dir.iterdir() 
                                if d.is_dir() and d.name.startswith('demo_')])
        self.next_demo_id = existing_demos[-1] + 1 if existing_demos else 0
        
        logging.info(f"DemonstrationRecorder initialized: output_dir={output_dir}, next demo ID={self.next_demo_id}")
    
    def start_recording(self):
        """Start a new demonstration recording"""
        if self.is_recording:
            logging.warning("Already recording")
            return False
            
        self.current_demo_id = self.next_demo_id
        self.next_demo_id += 1
        self.is_recording = True
        self.frames = []
        self.demo_diameters = []
        self.demo_avg_dists = []
        self.start_time = time.time()
        
        logging.info(f"Started recording demo_{self.current_demo_id:04d}")
        return True
    
    def add_frame(self, object_pts: np.ndarray, joint_positions: dict, 
                  diameter: float = None, avg_dist: float = None):
        """Add a frame to current recording"""
        if not self.is_recording:
            return
        
        frame_data = {
            'timestamp': time.time(),
            'object_points': object_pts.copy(),
            'joint_positions': joint_positions.copy() if joint_positions is not None else {},
            'diameter': diameter,
            'avg_dist': avg_dist
        }
        self.frames.append(frame_data)
        
        # Track metrics for metadata
        if diameter is not None:
            self.demo_diameters.append(diameter)
        if avg_dist is not None:
            self.demo_avg_dists.append(avg_dist)
    
    def save_demonstration(self, success: bool = True, notes: str = ""):
        """Save current demonstration to disk"""
        if not self.is_recording or not self.frames:
            logging.warning("No recording to save")
            return False
        
        demo_dir = self.output_dir / f"demo_{self.current_demo_id:04d}"
        demo_dir.mkdir(parents=True, exist_ok=True)
        
        # Calculate statistics
        duration = time.time() - self.start_time
        fps = len(self.frames) / duration if duration > 0 else 0
        
        # Calculate average diameter and avg_dist (convert to native Python float)
        avg_diameter = float(np.mean(self.demo_diameters)) if self.demo_diameters else None
        avg_avg_dist = float(np.mean(self.demo_avg_dists)) if self.demo_avg_dists else None
        
        # Save metadata
        metadata = {
            'demo_id': self.current_demo_id,
            'timestamp_start': self.start_time,
            'timestamp_end': time.time(),
            'num_frames': len(self.frames),
            'success': success,
            'notes': notes,
            'fps': fps,
            'duration': duration,
            'date': datetime.fromtimestamp(self.start_time).isoformat(),
            'avg_diameter': avg_diameter,
            'avg_avg_dist': avg_avg_dist
        }
        
        with open(demo_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save frames
        for i, frame in enumerate(self.frames):
            frame_file = demo_dir / f"frame_{i:04d}.npz"
            np.savez_compressed(
                frame_file,
                timestamp=frame['timestamp'],
                object_points=frame['object_points'],
                joint_positions=frame['joint_positions'],
                diameter=frame['diameter'],
                avg_dist=frame['avg_dist']
            )
        
        logging.info(f"✓ Saved demo_{self.current_demo_id:04d}: {len(self.frames)} frames, "
                    f"{fps:.1f} fps, {duration:.1f}s, diameter={avg_diameter:.4f}, "
                    f"avg_dist={avg_avg_dist:.4f}")
        
        self.is_recording = False
        return True

    def discard_demonstration(self):
        """Discard the current demonstration without saving"""
        if not self.is_recording:
            logging.warning("No demonstration to discard")
            return False
        
        num_frames = len(self.frames)
        self.frames = []
        self.demo_diameters = []
        self.demo_avg_dists = []
        self.is_recording = False
        logging.info(f"✗ Discarded demonstration with {num_frames} frames")
        return True
    
    def get_status_text(self) -> str:
        """Get status text for overlay"""
        if not self.is_recording:
            return "READY - Press 'r' to record"
        
        duration = time.time() - self.start_time
        num_frames = len(self.frames)
        fps = num_frames / duration if duration > 0 else 0
        
        return f"RECORDING {self.current_demo_id:04d} | {duration:.1f}s | {num_frames} frames | {fps:.1f} fps"
    
    @property
    def demo_counter(self) -> int:
        """Get current demo counter for status display"""
        return self.next_demo_id


def compute_distance_features(point_cloud: np.ndarray, hand_position: np.ndarray = None) -> np.ndarray:
    """
    Compute distance features from point cloud
    
    Args:
        point_cloud: (N, 3) array of XYZ points
        hand_position: (3,) hand position (default: origin)
    
    Returns:
        (3,) array of [distance_to_object, object_size, object_volume]
    """
    if hand_position is None:
        hand_position = np.array([0.0, 0.0, 0.0])
    
    # Object centroid
    centroid = np.mean(point_cloud, axis=0)
    
    # Distance from hand to object
    distance_to_object = np.linalg.norm(hand_position - centroid)
    
    # Object size (maximum extent from centroid)
    centered_pc = point_cloud - centroid
    object_size = np.max(np.linalg.norm(centered_pc, axis=1))
    
    # Object volume (bounding box)
    bbox_min = point_cloud.min(axis=0)
    bbox_max = point_cloud.max(axis=0)
    bbox_dims = bbox_max - bbox_min
    object_volume = np.prod(bbox_dims)
    
    # Normalize features
    distance_features = np.array([
        distance_to_object / 0.5,  # Normalize by 50cm
        object_size / 0.1,          # Normalize by 10cm
        object_volume / 0.001       # Normalize by 1000cm³
    ], dtype=np.float32)
    
    return distance_features


def load_calib(path):
    if not path:
        return None
    data = np.load(path)
    if 'coefs_per_pixel' in data:
        return data['coefs_per_pixel']
    if 'coefs_global' in data:
        return data['coefs_global']
    for k in ('coefs', 'coefs_global', 'coefs_per_pixel'):
        if k in data:
            return data[k]
    return None


def rotate_depth_and_adjust_calib(depth: np.ndarray, angle: int, fx: float, fy: float, cx: float, cy: float):
    """
    Rotate depth image clockwise by angle (0, 90, 180, 270) and adjust fx, fy, cx, cy accordingly.

    Rotation mapping (clockwise):
      - 90° cw : new_r = c, new_c = H-1-r  => new shape (W, H)
      - 180°   : new_r = H-1-r, new_c = W-1-c => shape (H, W)
      - 270° cw: new_r = W-1-c, new_c = r     => shape (W, H)
    Returns: rotated_depth, new_fx, new_fy, new_cx, new_cy
    """
    if angle not in (0, 90, 180, 270):
        raise ValueError("Invalid rotation angle")
    H, W = depth.shape
    if angle == 0:
        return depth, fx, fy, cx, cy
    elif angle == 90:
        d = np.rot90(depth, k=-1)  # cw
        new_fx, new_fy = fy, fx
        new_cx = H - 1 - cy
        new_cy = cx
        return d, new_fx, new_fy, new_cx, new_cy
    elif angle == 180:
        d = np.rot90(depth, k=2)
        new_fx, new_fy = fx, fy
        new_cx = W - 1 - cx
        new_cy = H - 1 - cy
        return d, new_fx, new_fy, new_cx, new_cy
    elif angle == 270:
        d = np.rot90(depth, k=1)  # ccw == 270 cw
        new_fx, new_fy = fy, fx
        new_cx = cy
        new_cy = W - 1 - cx
        return d, new_fx, new_fy, new_cx, new_cy


def rotate_depth_arbitrary(depth: np.ndarray, angle: float, fx: float, fy: float, cx: float, cy: float):
    """
    Rotate depth image clockwise by an arbitrary angle (in degrees).

    Uses cv2.warpAffine for smooth interpolation. For 90° multiples, prefer
    rotate_depth_and_adjust_calib() which is faster and lossless.

    Note: Intrinsics (fx, fy) remain approximately valid for small rotations.
    For large rotations, the principal point (cx, cy) is adjusted to the new center.

    Returns: rotated_depth, new_fx, new_fy, new_cx, new_cy
    """
    if angle == 0:
        return depth, fx, fy, cx, cy

    H, W = depth.shape
    center = (W / 2, H / 2)

    # Rotation matrix (negative angle because cv2 rotates counter-clockwise)
    M = cv2.getRotationMatrix2D(center, -angle, 1.0)

    # Compute new bounding box size to avoid clipping
    cos_a = np.abs(M[0, 0])
    sin_a = np.abs(M[0, 1])
    new_W = int(H * sin_a + W * cos_a)
    new_H = int(H * cos_a + W * sin_a)

    # Adjust the rotation matrix for the new image size
    M[0, 2] += (new_W - W) / 2
    M[1, 2] += (new_H - H) / 2

    # Apply rotation with bilinear interpolation, fill invalid areas with 0
    rotated = cv2.warpAffine(depth, M, (new_W, new_H),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=0)

    # Update principal point to new center
    new_cx = new_W / 2
    new_cy = new_H / 2

    # For small rotations, fx/fy remain approximately correct
    # For larger rotations, this is an approximation
    new_fx = fx
    new_fy = fy

    return rotated, new_fx, new_fy, new_cx, new_cy


def transform_pixels_between_rotations(pixels: list, from_angle: float, to_angle: float,
                                        from_shape: tuple, to_shape: tuple) -> list:
    """
    Transform pixel coordinates from one rotation to another.

    pixels: list of (row, col) tuples in the 'from' rotation frame
    from_angle: the rotation angle (degrees) of the source frame
    to_angle: the rotation angle (degrees) of the target frame
    from_shape: (H, W) of the source rotated image
    to_shape: (H, W) of the target rotated image

    Returns: list of (row, col) tuples in the 'to' rotation frame
    """
    if from_angle == to_angle:
        return pixels

    # Compute the relative rotation needed: from -> original -> to
    # We need to reverse from_angle to get to original, then apply to_angle
    relative_angle = to_angle - from_angle

    from_H, from_W = from_shape
    to_H, to_W = to_shape

    # Center of source image
    from_cx = from_W / 2
    from_cy = from_H / 2

    # Center of target image
    to_cx = to_W / 2
    to_cy = to_H / 2

    # Rotation matrix for the relative angle (clockwise, so negative for cv2 convention)
    angle_rad = np.radians(-relative_angle)
    cos_a = np.cos(angle_rad)
    sin_a = np.sin(angle_rad)

    transformed = []
    for (r, c) in pixels:
        # Translate to center of source
        x = c - from_cx
        y = r - from_cy

        # Rotate
        x_rot = x * cos_a - y * sin_a
        y_rot = x * sin_a + y * cos_a

        # Translate to target center
        new_c = x_rot + to_cx
        new_r = y_rot + to_cy

        # Round to integer pixel coordinates
        new_r = int(round(new_r))
        new_c = int(round(new_c))

        # Only keep if within bounds
        if 0 <= new_r < to_H and 0 <= new_c < to_W:
            transformed.append((new_r, new_c))

    return transformed




def send_at_commands(port, cmds, baud=921600, timeout=0.2):
    try:
        s = serial.Serial(port, baud, timeout=timeout)
    except Exception as e:
        logging.warning('Failed to open control port %s: %s', port, e)
        return
    try:
        for c in cmds:
            try:
                s.reset_input_buffer(); s.reset_output_buffer()
            except Exception:
                pass
            s.write(c)
            time.sleep(0.05)
            _ = s.read(256)
    finally:
        try:
            s.close()
        except Exception:
            pass


def robot_control_worker(command_queue, position_queue, stop_event, ready_event, model_path):
    """Worker process for robot control - runs in separate process to avoid USB bus contention"""
    # Configure logging for this process
    logging.basicConfig(level=logging.INFO, format='[ROBOT WORKER] %(asctime)s %(levelname)s: %(message)s')
    
    try:
        print("[ROBOT WORKER] Starting robot control worker process...", flush=True)
        # Initialize robot in this process
        hand = OrcaHand(model_path)
        print(f"[ROBOT WORKER] OrcaHand created, attempting to connect...", flush=True)
        success, message = hand.connect()
        if not success:
            print(f"[ROBOT WORKER] Failed to connect: {message}", flush=True)
            logging.error(f"Robot worker: Failed to connect: {message}")
            return
        
        print("[ROBOT WORKER] Connected successfully!", flush=True)
        logging.info("Robot worker: Connected successfully")
        ready_event.set()
        
        last_command_time = 0
        min_command_interval = 0.05  # 20 Hz max
        command_count = 0
        
        while not stop_event.is_set():
            try:
                # Non-blocking get with timeout
                joints = command_queue.get(timeout=0.1)
                
                command_count += 1
                if command_count <= 5:
                    print(f"[ROBOT WORKER] Received command #{command_count}, joints: {list(joints.items())[:3]}", flush=True)
                    logging.info(f"Robot worker: Received command #{command_count}, joints: {list(joints.items())[:3]}")
                
                current_time = time.time()
                if current_time - last_command_time >= min_command_interval:
                    # Send command to robot
                    if command_count <= 5:
                        print(f"[ROBOT WORKER] Sending to motors...", flush=True)
                        logging.info(f"  Sending to motors...")
                    hand.set_joint_pos(joints)
                    if command_count <= 5:
                        print(f"[ROBOT WORKER] Motors commanded successfully", flush=True)
                        logging.info(f"  Motors commanded successfully")
                    last_command_time = current_time
                    
                    # Send current positions back for recording (non-blocking)
                    try:
                        current_pos = hand.get_joint_pos(as_list=False)
                        joint_names = sorted(current_pos.keys())
                        # Build a dict mapping joint name -> float(position)
                        positions = {name: float(current_pos[name]) for name in joint_names}
                        position_queue.put_nowait(positions)
                        if command_count <= 5:
                            print(f"[ROBOT WORKER] Pushed positions: {list(positions.items())[:3]}", flush=True)
                            logging.info(f"Robot worker: Pushed positions sample: {list(positions.items())[:3]}")
                    except:
                        pass  # Don't block on position updates
                        
            except multiprocessing.queues.Empty:
                continue
            except Exception as e:
                print(f"[ROBOT WORKER] Error: {e}", flush=True)
                logging.error(f"Robot worker error: {e}")
                continue
                
    except Exception as e:
        print(f"[ROBOT WORKER] Fatal error: {e}", flush=True)
        logging.error(f"Robot worker fatal error: {e}")
    finally:
        try:
            hand.disconnect()
            print("[ROBOT WORKER] Disconnected", flush=True)
            logging.info("Robot worker: Disconnected")
        except:
            pass


def find_object_candidates(depth_m: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                           min_object_size_xy: float, max_object_size_xy: float,
                           exclude_corner: str, exclude_corner_fraction: float,
                           max_seed_attempts: int = 5, debug: bool = False) -> list:
    """
    Find object candidates in a depth image using edge detection and region growing.

    Returns a list of candidate dictionaries, each containing:
        - object_pts: Nx3 array of 3D points
        - pixels: list of (r, c) pixel coordinates
        - pixels_to_pts_map: dict mapping point index to pixel
        - size_x, size_y, size_xy: object dimensions in meters
        - centroid: 3D centroid of the object
        - seed_attempt: which seed attempt found this object
    """
    from tof_processing import sobel_edges_from_depth, region_grow_until_edge, build_pointcloud_from_depth

    # Build point cloud
    pts, mapping = build_pointcloud_from_depth(depth_m, fx, fy, cx, cy)

    if len(pts) == 0:
        return []

    # Edge detection
    edges = sobel_edges_from_depth(depth_m, edge_threshold=0.06)

    # Valid mask for seeding
    valid_mask = (depth_m > 0) & (~edges) & (~np.isinf(depth_m))

    if not np.any(valid_mask):
        return []

    excluded_pixels = set()
    candidate_objects = []
    h_frame, w_frame = depth_m.shape

    for seed_attempt in range(max_seed_attempts):
        # Create mask excluding already-tried regions
        current_valid = valid_mask.copy()
        for (r, c) in excluded_pixels:
            if 0 <= r < current_valid.shape[0] and 0 <= c < current_valid.shape[1]:
                current_valid[r, c] = False

        if not np.any(current_valid):
            break

        # Find next seed: closest to camera
        masked_depth = np.where(current_valid, depth_m, np.inf)
        seed_idx = np.unravel_index(np.argmin(masked_depth), depth_m.shape)

        # Region growing from this seed
        pixels_candidate = region_grow_until_edge(depth_m, edges, seed_idx[0], seed_idx[1])

        if len(pixels_candidate) == 0:
            continue

        # Mark these pixels as excluded for next attempt
        excluded_pixels.update(pixels_candidate)

        # Convert to 3D points
        object_pts_list = []
        pixels_to_pts_map_candidate = {}
        for (r, c) in pixels_candidate:
            if (r, c) in mapping:
                pixels_to_pts_map_candidate[len(object_pts_list)] = (r, c)
                object_pts_list.append(mapping[(r, c)])

        if len(object_pts_list) < 50:
            continue

        object_pts_candidate = np.array(object_pts_list, dtype=np.float32)

        # Quick size check in XY plane
        obj_min_xy = np.min(object_pts_candidate[:, :2], axis=0)
        obj_max_xy = np.max(object_pts_candidate[:, :2], axis=0)
        obj_size_x_candidate = obj_max_xy[0] - obj_min_xy[0]
        obj_size_y_candidate = obj_max_xy[1] - obj_min_xy[1]
        obj_size_xy_candidate = max(obj_size_x_candidate, obj_size_y_candidate)

        if obj_size_xy_candidate < min_object_size_xy:
            continue

        if obj_size_xy_candidate > max_object_size_xy:
            continue

        # Compute centroid
        centroid_candidate = np.mean(object_pts_candidate, axis=0)

        # Compute pixel centroid for corner exclusion check
        pixel_rows = [r for (r, c) in pixels_candidate]
        pixel_cols = [c for (r, c) in pixels_candidate]
        pixel_centroid_r = np.mean(pixel_rows)
        pixel_centroid_c = np.mean(pixel_cols)

        # Check if object centroid is in excluded corner
        exclude_frac = exclude_corner_fraction
        in_excluded_corner = False

        if exclude_corner != 'none':
            if exclude_corner == 'bottom-left':
                in_excluded_corner = (pixel_centroid_r > h_frame * (1 - exclude_frac) and
                                      pixel_centroid_c < w_frame * exclude_frac)
            elif exclude_corner == 'bottom-right':
                in_excluded_corner = (pixel_centroid_r > h_frame * (1 - exclude_frac) and
                                      pixel_centroid_c > w_frame * (1 - exclude_frac))
            elif exclude_corner == 'top-left':
                in_excluded_corner = (pixel_centroid_r < h_frame * exclude_frac and
                                      pixel_centroid_c < w_frame * exclude_frac)
            elif exclude_corner == 'top-right':
                in_excluded_corner = (pixel_centroid_r < h_frame * exclude_frac and
                                      pixel_centroid_c > w_frame * (1 - exclude_frac))

        if in_excluded_corner:
            continue

        # Store as candidate
        candidate_objects.append({
            'object_pts': object_pts_candidate,
            'pixels': pixels_candidate,
            'pixels_to_pts_map': pixels_to_pts_map_candidate,
            'size_x': obj_size_x_candidate,
            'size_y': obj_size_y_candidate,
            'size_xy': obj_size_xy_candidate,
            'centroid': centroid_candidate,
            'seed_attempt': seed_attempt + 1
        })

    return candidate_objects


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', default='/dev/ttyUSB0')
    parser.add_argument('--baud', type=int, default=921600)
    parser.add_argument('--control-port', default=None)
    parser.add_argument('--calib-file', default=None)
    parser.add_argument('--fx', type=float, default=226.5)
    parser.add_argument('--fy', type=float, default=227.8)
    parser.add_argument('--cx', type=float, default=163.7)
    parser.add_argument('--cy', type=float, default=123.3)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--show', action='store_true', help='Show live visualization window')
    parser.add_argument('--send-at', action='store_true', help='Send AT+FPS/AT+DISP to control port before reading')
    
    # Recording arguments
    parser.add_argument('--record', action='store_true', help='Enable demonstration recording')
    parser.add_argument('--output-dir', default='./demonstrations', help='Directory to save demonstrations')
    parser.add_argument('--hand-model-path', default=None, help='Path to OrcaHand model (e.g., "orca_core/models/orcahand_v1_right")')
    
    # Teleop arguments
    parser.add_argument('--teleop', action='store_true', help='Enable MediaPipe hand tracking for teleoperation')
    parser.add_argument('--urdf-path', default=None, help='Path to URDF file for retargeting (e.g., "orcahand_description/models/urdf/orcahand_right.urdf")')
    parser.add_argument('--visualize', action='store_true', help='Publish ROS topics for RViz visualization (requires ROS)')
    # Optional: allow depth rotation per-frame; keep visualization sizing simple
    parser.add_argument('--depth-rotation', type=int, default=0, choices=[0,90,180,270],
                        help='Rotate depth image (0/90/180/270 degrees clockwise) and adjust fx,fy,cx,cy')
    parser.add_argument('--depth-rotation-secondary', type=float, default=50,
                        help='Secondary rotation angle (any degree) for dual-angle object search. (50 for small cup)'
                             'When set, searches at both primary and secondary angles.')
    parser.add_argument('--auto-distance-threshold', type=float, default=0.185,
                        help='Distance threshold in meters for auto-recording (default: 0.185m)')
    parser.add_argument('--min-object-size-xy', type=float, default=0.015,
                        help='Minimum object size in XY plane in meters (default: 0.015m = 1.5cm)')
    parser.add_argument('--max-object-size-xy', type=float, default=0.25,
                        help='Maximum object size in XY plane in meters (default: 0.25m = 25cm)')
    parser.add_argument('--exclude-corner', type=str, default='bottom-left',
                        choices=['none', 'bottom-left', 'bottom-right', 'top-left', 'top-right'],
                        help='Exclude objects with centroid in this corner (default: bottom-left)')
    parser.add_argument('--exclude-corner-fraction', type=float, default=0.45,
                        help='Fraction of frame to exclude in each dimension (default: 0.25 = 25%%)')

    args = parser.parse_args()
    # Defaults for visualization window size (keep this script simple)
    viz_width = 1280
    viz_height = 800

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

    calib = load_calib(args.calib_file)
    if args.calib_file:
        logging.info('Loaded calibration from %s', args.calib_file)

    # Initialize OrcaHand interface if provided
    robot_interface = None
    if args.hand_model_path:
        if not ORCA_HAND_AVAILABLE:
            logging.error("OrcaHand is not available. Install orca_core or remove --hand-model-path argument.")
        else:
            try:
                robot_interface = OrcaHandInterface(args.hand_model_path)
                joint_names = robot_interface.get_joint_names()
                logging.info(f"✓ OrcaHand interface loaded with {len(joint_names)} joints: {joint_names}")
            except Exception as e:
                logging.error(f"Failed to initialize OrcaHand interface: {e}")
                robot_interface = None
    
    # Initialize multiprocessing for robot control
    robot_command_queue = None
    robot_position_queue = None
    robot_process = None
    robot_stop_event = None
    latest_joint_positions = None
    
    # Initialize teleop controller if enabled
    teleop_controller = None
    teleop_mode = False
    if args.teleop:
        if not TELEOP_AVAILABLE:
            logging.error("Teleop requested but packages not available. Install orca_teleop.")
            return
        if not args.hand_model_path:
            logging.error("--teleop requires --hand-model-path")
            return
        if not args.urdf_path:
            logging.error("--teleop requires --urdf-path")
            return
        
        try:
            # Start robot control process
            robot_command_queue = multiprocessing.Queue(maxsize=2)
            robot_position_queue = multiprocessing.Queue(maxsize=10)
            robot_stop_event = multiprocessing.Event()
            robot_ready_event = multiprocessing.Event()
            
            robot_process = multiprocessing.Process(
                target=robot_control_worker,
                args=(robot_command_queue, robot_position_queue, robot_stop_event, 
                      robot_ready_event, args.hand_model_path),
                daemon=True
            )
            robot_process.start()
            
            # Wait for robot to be ready
            if not robot_ready_event.wait(timeout=10.0):
                logging.error("Robot initialization timeout")
                robot_process.terminate()
                return
            
            logging.info("✓ Robot control process started")
            
            def teleop_callback(angles, mano_points):
                # Send joint angles to robot process via queue (non-blocking)
                if robot_command_queue:
                    try:
                        # Convert angles dict: remove left_/right_ prefix AND convert radians to degrees
                        joints = {n.split('_',1)[1] if n.startswith(('left_','right_')) else n: np.rad2deg(float(p)) 
                                 for n,p in angles.items()}
                        # Retargeter outputs radians, motors need degrees
                        
                        # Log first few callbacks
                        if not hasattr(teleop_callback, '_call_count'):
                            teleop_callback._call_count = 0
                        teleop_callback._call_count += 1
                        if teleop_callback._call_count <= 5:
                            logging.info(f"Teleop callback #{teleop_callback._call_count}: Sending {len(joints)} joints to queue, sample: {list(joints.items())[:3]}")
                        
                        # Non-blocking put - if queue full, discard old command
                        try:
                            robot_command_queue.put_nowait(joints)
                            if teleop_callback._call_count <= 5:
                                logging.info(f"  Queue put successful, qsize={robot_command_queue.qsize()}")
                        except:
                            if teleop_callback._call_count <= 5:
                                logging.warning("  Queue full, command skipped")
                    except Exception as e:
                        logging.error(f"Failed to send joint commands: {e}")
            
            teleop_controller = TeleopController(
                model_path=args.hand_model_path,
                urdf_path=args.urdf_path,
                callback=teleop_callback,
                publish_ros=args.visualize
            )
            teleop_controller.start()
            teleop_mode = True
            logging.info("=" * 60)
            logging.info("TELEOP MODE ENABLED (Multiprocessing)")
            if args.visualize:
                logging.info("RViz visualization enabled - launch RViz separately")
            logging.info("=" * 60)
        except Exception as e:
            logging.error(f"Failed to initialize teleop: {e}")
            if robot_process and robot_process.is_alive():
                robot_stop_event.set()
                robot_process.terminate()
            return
    
    # Initialize recorder if recording enabled
    recorder = None
    if args.record:
        recorder = DemonstrationRecorder(args.output_dir)
        logging.info("=" * 60)
        logging.info("RECORDING MODE ENABLED")
        logging.info("=" * 60)
        logging.info("Controls:")
        logging.info("  'p' - Enable auto-recording mode (starts when object < threshold)")
        logging.info("  'm' - Switch to manual recording mode")
        logging.info("  'd' - Start recording (manual mode only)")
        logging.info("  'a' - Stop and save recording")
        logging.info("  's' - Request deletion of last demo")
        logging.info("  'e' - Confirm deletion (after 's')")
        logging.info("  'w' - Cancel deletion (after 's')")
        if args.teleop:
            logging.info("  't' - Toggle between teleop and sensor mode")
        logging.info("  'q' - Quit")
        logging.info("=" * 60)

    if args.send_at and args.control_port:
        send_at_commands(args.control_port, [b'AT+FPS=19\r', b'AT+DISP=2\r'], baud=args.baud)

    # Key press debouncing
    last_key_press = {}
    KEY_DEBOUNCE_TIME = 0.2  # 200ms debounce to prevent double-presses
    
    def is_key_pressed(key_char):
        """Check if enough time has passed since last press of this key"""
        current_time = time.time()
        if key_char not in last_key_press:
            last_key_press[key_char] = current_time
            return True
        
        time_since_last = current_time - last_key_press[key_char]
        if time_since_last >= KEY_DEBOUNCE_TIME:
            last_key_press[key_char] = current_time
            return True
        return False

    # Keep base intrinsics so we can compute rotated intrinsics per-frame without mutating args
    base_fx = args.fx
    base_fy = args.fy
    base_cx = args.cx
    base_cy = args.cy

    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
    except Exception as e:
        logging.error('Failed to open serial %s: %s', args.port, e)
        return

    # Send AT commands to configure the sensor for USB streaming
    try:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
    except Exception:
        pass
    
    # Force USB display only
    try:
        logging.info('Sending AT+DISP=2 to enable USB-only mode...')
        ser.write(b'AT+DISP=2\r')
        time.sleep(0.1)
        ser.write(b'AT+FPS=19\r')
        time.sleep(0.1)
        _ = ser.read(256)
        logging.info('AT commands sent, sensor should now stream via USB only')
    except Exception as e:
        logging.warning(f'Failed to send AT commands: {e}')
    
    try:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
    except Exception:
        pass
    
    time.sleep(0.2)

    buf = bytearray()
    frame_buffer = deque(maxlen=10)
    
    print('ts,center_raw,center_m,avg_m,count,center_x,center_y,center_z')
    
    if args.show:
        cv2.namedWindow('tof', cv2.WINDOW_NORMAL)
        try:
            cv2.resizeWindow('tof', viz_width, viz_height)
        except Exception:
            pass
    
    frame_count = 0
    last_log_time = time.time()
    last_teleop_status_time = time.time()
    vis_color = None
    edges = None
    pixels = []
    overlay_valid = True  # Whether detected object's pixels match displayed rotation
    selected_rotation = args.depth_rotation  # Which rotation the selected object came from
    secondary_depth_shape = None  # Shape of secondary rotated depth (for pixel transformation)
    
    # Debug frame capture
    capture_next_frame = False
    frame_capture_dir = "/home/pierre/A010/debug_frames"
    os.makedirs(frame_capture_dir, exist_ok=True)
    logging.info(f"Frame capture enabled: Press 'c' to capture debug data to {frame_capture_dir}")
    
    # Auto-recording state
    auto_mode = False  # False = manual mode, True = auto mode
    auto_distance_threshold = args.auto_distance_threshold

    # Deletion confirmation state
    deletion_pending = False
    demo_to_delete = None

    # Object tracking state
    tracked_centroid = None  # Last known object centroid (x, y, z) in meters
    tracked_size_xy = None   # Last known object size in XY
    frames_without_detection = 0  # Counter for frames without valid detection
    max_frames_without_detection = 15  # Reset tracking after this many frames (~0.75s at 20fps)
    tracking_distance_threshold = 0.05  # 5cm - max distance to consider same object
    
    # Key press debouncing
    last_key_time = {}
    KEY_DEBOUNCE_TIME = 0.3  # 300ms debounce
    
    def is_key_valid(key_char):
        """Check if enough time has passed since last press of this key"""
        current_time = time.time()
        if key_char not in last_key_time:
            last_key_time[key_char] = current_time
            return True
        
        time_since_last = current_time - last_key_time[key_char]
        if time_since_last >= KEY_DEBOUNCE_TIME:
            last_key_time[key_char] = current_time
            return True
        return False
    
    try:
        while True:
            data = ser.read(4096)
            if data:
                buf += data
                # if args.debug and time.time() - last_log_time > 2.0:
                #     logging.info(f"Buffer size: {len(buf)} bytes, received {len(data)} bytes")
                #     last_log_time = time.time()
            frames, buf = parse_frames_from_buffer(buf)
            
            # if args.debug and len(frames) > 0:
            #     logging.info(f"Parsed {len(frames)} frames from buffer")
            
            for resR, resC, payload in frames:
                frame_count += 1
                # if args.debug:
                #     logging.info(f"Frame {frame_count}: resolution {resR}x{resC}, payload size {len(payload)}")
                
                try:
                    depth, kind = payload_to_depth(resR, resC, payload)
                    if args.debug:
                        depth_min = np.min(depth[depth > 0]) if np.any(depth > 0) else 0
                        depth_max = np.max(depth)
                        valid_pixels = np.sum(depth > 0)
                        # logging.info(f"Depth image: {depth.shape}, kind={kind}, valid pixels={valid_pixels}, range=[{depth_min}, {depth_max}]")
                except Exception as e:
                    if args.debug:
                        logging.exception('Failed to convert payload')
                    continue

                # Convert raw -> meters
                try:
                    from tof_main_host import raw_depth_to_meters as _r2m
                    depth_m = _r2m(depth, calib)
                except Exception:
                    depth_m = depth.astype(np.float32)

                # Gaussian noise reduction
                try:
                    depth_m_blur = cv2.GaussianBlur(depth_m.astype(np.float32), (5,5), 0)
                except Exception:
                    depth_m_blur = depth_m

                # Temporal averaging
                frame_buffer.append(depth_m_blur)
                
                if len(frame_buffer) < frame_buffer.maxlen:
                    continue
                
                avg_depth_m = np.mean(np.stack(tuple(frame_buffer)), axis=0)

                # Compute per-frame intrinsics and optionally rotate the depth
                # (must happen BEFORE visualization so the displayed image matches the rotation)
                fx, fy, cx, cy = base_fx, base_fy, base_cx, base_cy
                if args.depth_rotation and args.depth_rotation != 0:
                    try:
                        avg_depth_m, fx, fy, cx, cy = rotate_depth_and_adjust_calib(
                            avg_depth_m, args.depth_rotation, base_fx, base_fy, base_cx, base_cy
                        )
                    except Exception as e:
                        logging.warning(f"Depth rotation failed: {e}")

                # ===== VISUALIZATION =====
                if args.show:
                    try:
                        dm = avg_depth_m.copy()
                        dm[np.isinf(dm)] = 0
                        dm[np.isnan(dm)] = 0
                        
                        if np.any(dm > 0):
                            vmax = np.percentile(dm[dm > 0], 98)
                            vmin = np.percentile(dm[dm > 0], 2)
                        else:
                            vmax = dm.max() if dm.max() > 0 else 1.0
                            vmin = 0.0
                        
                        norm = np.clip((dm - vmin) / max(1e-6, (vmax - vmin)), 0.0, 1.0)
                        vis = (norm * 255).astype(np.uint8)
                        vis_color = cv2.applyColorMap(vis, cv2.COLORMAP_MAGMA)
                    except Exception as e:
                        if args.debug:
                            logging.exception('Viz error')
                        vis_color = None

                # ===== PROCESSING PIPELINE =====
                # ===== DUAL-ANGLE OBJECT SEARCH =====
                # Search for objects at primary rotation and optionally at secondary rotation

                candidate_objects = []
                edges = None  # Will be set by primary rotation for visualization

                # --- Primary rotation search ---
                primary_depth_shape = avg_depth_m.shape
                candidates_primary = find_object_candidates(
                    avg_depth_m, fx, fy, cx, cy,
                    args.min_object_size_xy, args.max_object_size_xy,
                    args.exclude_corner, args.exclude_corner_fraction,
                    max_seed_attempts=5, debug=args.debug
                )
                # Tag candidates with rotation angle and shape
                for c in candidates_primary:
                    c['rotation_angle'] = args.depth_rotation
                    c['depth_shape'] = primary_depth_shape
                candidate_objects.extend(candidates_primary)

                # Get edges from primary rotation for visualization
                edges = sobel_edges_from_depth(avg_depth_m, edge_threshold=0.06)

                # --- Secondary rotation search (if enabled) ---
                if args.depth_rotation_secondary is not None:
                    try:
                        # Get unrotated depth for secondary rotation
                        # We need to start from the averaged (but not rotated) depth
                        avg_depth_unrotated = np.mean(np.stack(tuple(frame_buffer)), axis=0)

                        # Apply secondary rotation
                        if args.depth_rotation_secondary in (0, 90, 180, 270):
                            # Use fast 90-degree rotation
                            depth_secondary, fx2, fy2, cx2, cy2 = rotate_depth_and_adjust_calib(
                                avg_depth_unrotated, int(args.depth_rotation_secondary),
                                base_fx, base_fy, base_cx, base_cy
                            )
                        else:
                            # Use arbitrary angle rotation
                            depth_secondary, fx2, fy2, cx2, cy2 = rotate_depth_arbitrary(
                                avg_depth_unrotated, args.depth_rotation_secondary,
                                base_fx, base_fy, base_cx, base_cy
                            )

                        # Store secondary depth shape for pixel transformation
                        secondary_depth_shape = depth_secondary.shape

                        # Search for candidates in secondary rotation
                        candidates_secondary = find_object_candidates(
                            depth_secondary, fx2, fy2, cx2, cy2,
                            args.min_object_size_xy, args.max_object_size_xy,
                            args.exclude_corner, args.exclude_corner_fraction,
                            max_seed_attempts=5, debug=args.debug
                        )
                        # Tag with rotation angle and shape for pixel transformation
                        for c in candidates_secondary:
                            c['rotation_angle'] = args.depth_rotation_secondary
                            c['depth_shape'] = secondary_depth_shape
                        candidate_objects.extend(candidates_secondary)

                        if args.debug and len(candidates_secondary) > 0:
                            logging.info(f"Secondary rotation ({args.depth_rotation_secondary}°): found {len(candidates_secondary)} candidates")

                    except Exception as e:
                        if args.debug:
                            logging.warning(f"Secondary rotation search failed: {e}")

                # --- Select best candidate ---
                object_pts = None
                pixels_to_pts_map = {}
                pixels = []
                obj_size_x = 0
                obj_size_y = 0
                obj_size_xy = 0

                if len(candidate_objects) == 0:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    frames_without_detection += 1
                    if frames_without_detection > max_frames_without_detection:
                        tracked_centroid = None
                        tracked_size_xy = None
                    continue

                # Select best candidate based on tracking
                if tracked_centroid is not None:
                    # Find candidate closest to tracked position
                    best_candidate = None
                    best_distance = float('inf')
                    for candidate in candidate_objects:
                        dist = np.linalg.norm(candidate['centroid'] - tracked_centroid)
                        if dist < best_distance:
                            best_distance = dist
                            best_candidate = candidate

                    # Only use tracked object if within threshold
                    if best_distance <= tracking_distance_threshold:
                        object_pts = best_candidate['object_pts']
                        pixels = best_candidate['pixels']
                        pixels_to_pts_map = best_candidate['pixels_to_pts_map']
                        obj_size_x = best_candidate['size_x']
                        obj_size_y = best_candidate['size_y']
                        obj_size_xy = best_candidate['size_xy']
                    else:
                        # Tracked object lost, use candidate with most points (likely best detection)
                        best_candidate = max(candidate_objects, key=lambda c: len(c['object_pts']))
                        object_pts = best_candidate['object_pts']
                        pixels = best_candidate['pixels']
                        pixels_to_pts_map = best_candidate['pixels_to_pts_map']
                        obj_size_x = best_candidate['size_x']
                        obj_size_y = best_candidate['size_y']
                        obj_size_xy = best_candidate['size_xy']
                else:
                    # No tracking yet, use candidate with most points
                    best_candidate = max(candidate_objects, key=lambda c: len(c['object_pts']))
                    object_pts = best_candidate['object_pts']
                    pixels = best_candidate['pixels']
                    pixels_to_pts_map = best_candidate['pixels_to_pts_map']
                    obj_size_x = best_candidate['size_x']
                    obj_size_y = best_candidate['size_y']
                    obj_size_xy = best_candidate['size_xy']

                # Track which rotation the selected candidate came from
                selected_rotation = best_candidate.get('rotation_angle', args.depth_rotation)
                # Check if overlay pixels are valid for the displayed image
                overlay_valid = (selected_rotation == args.depth_rotation)

                if args.debug and 'rotation_angle' in best_candidate:
                    logging.info(f"Selected object from {best_candidate['rotation_angle']}° rotation, {len(object_pts)} pts, overlay_valid={overlay_valid}")

                # No valid object found after all attempts
                if object_pts is None or len(pixels) == 0:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    frames_without_detection += 1
                    if frames_without_detection > max_frames_without_detection:
                        tracked_centroid = None
                        tracked_size_xy = None
                    continue

                # Reset detection counter and update tracking
                frames_without_detection = 0
                initial_count = len(object_pts)
                
                # DEBUG: Save frame
                if capture_next_frame:
                    import pickle
                    timestamp = int(time.time() * 1000)
                    debug_data = {
                        'depth_raw': depth,
                        'depth_m': avg_depth_m,
                        'object_pts_before_density': object_pts.copy(),
                        'initial_count': initial_count,
                        'edges': edges,
                        'pixels': pixels,
                    }
                    debug_file = os.path.join(frame_capture_dir, f"frame_{timestamp}.pkl")
                    with open(debug_file, 'wb') as f:
                        pickle.dump(debug_data, f)
                    logging.info(f"DEBUG FRAME SAVED: {debug_file}")
                    capture_next_frame = False
                
                # Step 6: Remove background (XZ density)
                density_min_points = 5
                density_grid_resolution = 100
                
                try:
                    x_coords = object_pts[:, 0]
                    z_coords = object_pts[:, 2]
                    
                    x_min, x_max = np.min(x_coords), np.max(x_coords)
                    z_min, z_max = np.min(z_coords), np.max(z_coords)
                    
                    if x_max - x_min >= 0.001 and z_max - z_min >= 0.001:
                        grid_size = density_grid_resolution
                        density_grid = np.zeros((grid_size, grid_size), dtype=int)
                        
                        x_indices = ((x_coords - x_min) / (x_max - x_min) * (grid_size - 1)).astype(int)
                        z_indices = ((z_coords - z_min) / (z_max - z_min) * (grid_size - 1)).astype(int)
                        
                        x_indices = np.clip(x_indices, 0, grid_size - 1)
                        z_indices = np.clip(z_indices, 0, grid_size - 1)
                        
                        for xi, zi in zip(x_indices, z_indices):
                            density_grid[zi, xi] += 1
                        
                        point_mask = np.zeros(len(object_pts), dtype=bool)
                        
                        for i in range(len(object_pts)):
                            xi, zi = x_indices[i], z_indices[i]
                            if density_grid[zi, xi] >= density_min_points:
                                point_mask[i] = True
                        
                        before_count = len(object_pts)
                        surviving_indices = np.where(point_mask)[0]
                        object_pts = object_pts[point_mask]
                        
                        new_pixels_to_pts_map = {}
                        for new_idx, old_idx in enumerate(surviving_indices):
                            if old_idx in pixels_to_pts_map:
                                new_pixels_to_pts_map[new_idx] = pixels_to_pts_map[old_idx]
                        pixels_to_pts_map = new_pixels_to_pts_map
                        
                        removed = before_count - len(object_pts)
                        
                        occupied_cells = np.sum(density_grid > 0)
                        dense_cells = np.sum(density_grid >= density_min_points)
                        
                        # logging.info(f"Step 6 Density removal: {removed}/{before_count} pts removed | "
                        #             f"Dense cells: {dense_cells}/{occupied_cells} | REMAINING={len(object_pts)}")
                    else:
                        logging.warning("Point cloud too narrow for density analysis")
                        
                except Exception as e:
                    logging.exception(f'XZ density removal failed')
                
                # logging.info(f"After density filter: {len(object_pts)} points")
                if len(object_pts) < 20:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    logging.warning(f"REJECTED: only {len(object_pts)} points < 20")
                    continue
                
                density_count = len(object_pts)
                
                # Step 7: DBSCAN clustering
                before_clustering = len(object_pts)
                try:
                    if len(object_pts) >= 30:
                        xz_points = object_pts[:, [0, 2]]
                        clustering = DBSCAN(eps=0.005, min_samples=20).fit(xz_points)
                        labels = clustering.labels_
                        unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
                        if len(unique_labels) > 0:
                            main_cluster_label = unique_labels[np.argmax(counts)]
                            cluster_mask = labels == main_cluster_label
                            
                            surviving_indices = np.where(cluster_mask)[0]
                            new_pixels_to_pts_map = {}
                            for new_idx, old_idx in enumerate(surviving_indices):
                                if old_idx in pixels_to_pts_map:
                                    new_pixels_to_pts_map[new_idx] = pixels_to_pts_map[old_idx]
                            pixels_to_pts_map = new_pixels_to_pts_map
                            
                            object_pts = object_pts[cluster_mask]
                            # logging.info(f"Step 7 Clustering: {before_clustering - len(object_pts)}/{before_clustering} pts removed | REMAINING={len(object_pts)}")
                        else:
                            logging.warning(f"Step 7 Clustering: No valid clusters found!")
                except Exception as e:
                    logging.exception("Clustering failed")
                
                final_count = len(object_pts)

                # logging.info(f"After clustering: {final_count} points")
                if final_count < 30:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    logging.warning(f"REJECTED: only {final_count} points < 30")
                    continue

                # Step 8: Compute properties and distance features
                # (Size filter already done in Step 3-4 multi-seed loop)
                object_distances = np.sqrt(np.sum(object_pts**2, axis=1))
                avg_distance = np.mean(object_distances)
                min_obj_distance = np.min(object_distances)
                max_obj_distance = np.max(object_distances)

                min_coords = np.min(object_pts, axis=0)
                max_coords = np.max(object_pts, axis=0)
                center = (min_coords + max_coords) / 2
                size = max_coords - min_coords

                # Update tracking with current centroid
                tracked_centroid = np.mean(object_pts, axis=0)
                tracked_size_xy = obj_size_xy

                # Log object detection with size in XY plane (obj_size_x/y/xy computed in Step 3-4)
                # logging.info(f"OBJECT DETECTED: size_x={obj_size_x*1000:.1f}mm, size_y={obj_size_y*1000:.1f}mm, size_xy_max={obj_size_xy*1000:.1f}mm, dist={avg_distance:.3f}m, pts={final_count}")
                
                # Compute distance features (for training)
                hand_position = np.array([0.0, 0.0, 0.0])  # Camera/hand at origin
                distance_features = compute_distance_features(object_pts, hand_position)
                
                # Calculate cup diameter
                w = size[0] * 1000
                h = (size[2] / 2) * 1000
                cup_diameter_mm = None
                if h > 0:
                    R = (h**2 + (w/2)**2) / (2 * h)
                    cup_diameter_mm = 2 * R * 2.4
                
                # Get center pixel distance
                cy_idx, cx_idx = avg_depth_m.shape[0]//2, avg_depth_m.shape[1]//2
                center_m = float(avg_depth_m[cy_idx, cx_idx]) if avg_depth_m[cy_idx, cx_idx] > 0 else 0
                center_raw = float(depth[cy_idx, cx_idx])
                
                ts = time.time()
                cxv, cyv, czv = center[0], center[1], center[2]
                print(f"{ts:.3f},{center_raw},{center_m:.4f},{avg_distance:.4f},{final_count},{cxv:.4f},{cyv:.4f},{czv:.4f}")
                
                # Get latest joint positions from robot process
                if robot_position_queue:
                    try:
                        # Get all available positions (keep latest)
                        while not robot_position_queue.empty():
                            latest_joint_positions = robot_position_queue.get_nowait()
                            # If a numpy array is returned and we have a robot_interface, map names -> values
                            if isinstance(latest_joint_positions, np.ndarray):
                                if robot_interface is not None:
                                    try:
                                        joint_names = robot_interface.get_joint_names()
                                        # If length matches, convert to dict
                                        if len(joint_names) == latest_joint_positions.shape[0]:
                                            latest_joint_positions = {name: float(latest_joint_positions[i]) for i, name in enumerate(joint_names)}
                                    except Exception:
                                        pass
                            # Debug - log type/sample of latest positions
                            if args.debug:
                                try:
                                    sample_items = list(latest_joint_positions.items())[:3] if isinstance(latest_joint_positions, dict) else []
                                    logging.debug(f"Latest joint positions updated: type={type(latest_joint_positions)}, sample={sample_items}")
                                except Exception:
                                    logging.debug(f"Latest joint positions updated: type={type(latest_joint_positions)}")
                    except:
                        pass
                
                # ===== AUTO-RECORDING LOGIC =====
                if recorder and auto_mode and not recorder.is_recording:
                    # Auto-start when object enters threshold
                    if avg_distance < auto_distance_threshold:
                        recorder.start_recording()
                        logging.info(f"🔴 AUTO-REC STARTED (distance={avg_distance:.3f}m < {auto_distance_threshold}m)")
                
                # ===== RECORDING =====
                if recorder and recorder.is_recording:
                    recorder.add_frame(
                        object_pts=object_pts,
                        joint_positions=latest_joint_positions,
                        diameter=cup_diameter_mm,
                        avg_dist=avg_distance
                    )
                    if args.debug:
                        try:
                            if isinstance(latest_joint_positions, dict):
                                sample_j = list(latest_joint_positions.items())[:3]
                                logging.debug(f"Recording frame joint_positions sample: {sample_j}")
                            else:
                                logging.debug(f"Recording frame joint_positions type: {type(latest_joint_positions)}")
                        except Exception:
                            logging.debug("Recording frame: could not inspect joint_positions")
                
                # Add object overlay to visualization
            if args.show and vis_color is not None:
                try:
                    # Only draw overlay if the detected object's pixels match the displayed rotation
                    if len(pixels_to_pts_map) > 0 and overlay_valid:
                        # Green overlay for primary rotation objects
                        mask = np.zeros((vis_color.shape[0], vis_color.shape[1]), dtype=np.uint8)
                        for (r, c) in pixels_to_pts_map.values():
                            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]:
                                mask[r, c] = 255
                        vis_color = cv2.addWeighted(vis_color, 0.7,
                                                   np.stack([np.zeros_like(mask), mask, np.zeros_like(mask)], axis=2),
                                                   0.3, 0)
                    elif len(pixels_to_pts_map) > 0 and not overlay_valid:
                        # Yellow overlay for secondary rotation objects
                        # Transform pixels from secondary rotation back to primary rotation
                        secondary_pixels = list(pixels_to_pts_map.values())
                        from_shape = best_candidate.get('depth_shape', primary_depth_shape)
                        transformed_pixels = transform_pixels_between_rotations(
                            secondary_pixels,
                            selected_rotation,  # from secondary angle
                            args.depth_rotation,  # to primary angle
                            from_shape,
                            primary_depth_shape
                        )

                        if len(transformed_pixels) > 0:
                            mask = np.zeros((vis_color.shape[0], vis_color.shape[1]), dtype=np.uint8)
                            for (r, c) in transformed_pixels:
                                if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]:
                                    mask[r, c] = 255
                            # Yellow = Green + Red (BGR: 0, 255, 255)
                            vis_color = cv2.addWeighted(vis_color, 0.7,
                                                       np.stack([np.zeros_like(mask), mask, mask], axis=2),
                                                       0.3, 0)
                        # Also show rotation indicator text
                        cv2.putText(vis_color, f"@ {selected_rotation:.0f}deg",
                                   (2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

                    # Draw info
                    # cv2.putText(vis_color, f"dist={avg_distance:.3f}m pts={final_count}", 
                    #            (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    # cv2.putText(vis_color, f"center Z={czv:.3f}m", 
                    #            (2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    # if cup_diameter_mm:
                    #     cv2.putText(vis_color, f"diameter={cup_diameter_mm:.1f}mm", 
                    #                (2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    
                    # Recording status overlay
                    if recorder:
                        status_text = recorder.get_status_text()
                        status_color = (0, 0, 255) if recorder.is_recording else (255, 255, 255)
                        cv2.putText(vis_color, status_text, 
                                   (2, vis_color.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                                   0.4, status_color, 1)
                except Exception as e:
                    if args.debug:
                        logging.exception('Error adding overlays')

            # Display teleop frame (throttled internally to ~20 FPS to reduce blocking)
            if teleop_controller and teleop_mode:
                try:
                    teleop_key = teleop_controller.display_frame()
                    if teleop_key == ord('q'):
                        raise KeyboardInterrupt()
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    if args.debug:
                        logging.exception('Teleop display error')

            # Display visualization
            if args.show and vis_color is not None:
                try:
                    if edges is not None:
                        edge_vis = (edges.astype(np.uint8) * 255)
                        edge_vis_color = cv2.cvtColor(edge_vis, cv2.COLOR_GRAY2BGR)
                        combined = np.hstack([vis_color, edge_vis_color])
                    else:
                        combined = vis_color
                    
                    # Resize combined image to fill the visualization window so it doesn't appear too small
                    try:
                        if viz_width and viz_height and combined is not None:
                            display_frame = cv2.resize(combined, (viz_width, viz_height), interpolation=cv2.INTER_LINEAR)
                        else:
                            display_frame = combined
                    except Exception:
                        display_frame = combined
                    cv2.imshow('tof', display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        raise KeyboardInterrupt()
                    elif key == ord('c'):
                        if is_key_pressed('c'):
                            capture_next_frame = True
                            logging.info(">>> CAPTURE TRIGGERED")
                    
                    # Mode switching (p/m)
                    elif key == ord('p') and recorder:
                        if is_key_pressed('p'):
                            if not recorder.is_recording:
                                auto_mode = True
                                logging.info(f"✓ AUTO MODE ENABLED (threshold={auto_distance_threshold}m)")
                            else:
                                logging.warning("Can't switch modes while recording")
                    
                    elif key == ord('m') and recorder:
                        if is_key_pressed('m'):
                            if auto_mode:
                                auto_mode = False
                                logging.info("✓ MANUAL MODE ENABLED")
                            else:
                                logging.info("Already in manual mode")
                    
                    # Manual recording (d=start, a=stop) - only in manual mode
                    elif key == ord('d') and recorder:
                        if is_key_pressed('d'):
                            if auto_mode:
                                logging.warning("'d' only works in manual mode - press 'm' first")
                            elif recorder.is_recording:
                                logging.warning("Already recording - press 'a' to stop")
                            else:
                                recorder.start_recording()
                                logging.info("⏺ Started recording (manual)")
                    
                    elif key == ord('a') and recorder:
                        if is_key_pressed('a'):
                            if recorder.is_recording:
                                recorder.save_demonstration(success=True, notes="Manual save")
                                logging.info("⏹ Stopped and saved recording")
                                # Exit auto mode after saving
                                if auto_mode:
                                    auto_mode = False
                                    logging.info("✓ AUTO MODE DISABLED - press 'p' to re-enable")
                            else:
                                logging.warning("Not recording - press 'd' to start (manual mode)")
                    
                    # Deletion workflow (s to request, e to confirm, w to cancel)
                    elif key == ord('s') and recorder:
                        if is_key_pressed('s'):
                            if recorder.is_recording:
                                logging.warning("Can't delete while recording - press 'a' to stop first")
                            elif deletion_pending:
                                logging.warning("Deletion already pending - press 'e' to confirm or 'w' to cancel")
                            else:
                                # Find last demo
                                last_demo_id = recorder.next_demo_id - 1
                                if last_demo_id >= 0:
                                    demo_dir = recorder.output_dir / f"demo_{last_demo_id:04d}"
                                    if demo_dir.exists():
                                        deletion_pending = True
                                        demo_to_delete = (last_demo_id, demo_dir)
                                        logging.warning(f"⚠️  Delete demo_{last_demo_id:04d}? Press 'e' to confirm, 'w' to cancel")
                                    else:
                                        logging.warning(f"Demo_{last_demo_id:04d} not found")
                                else:
                                    logging.warning("No demonstrations to delete")
                    
                    elif key == ord('e') and recorder:
                        if is_key_pressed('e'):
                            if deletion_pending and demo_to_delete:
                                import shutil
                                last_demo_id, demo_dir = demo_to_delete
                                shutil.rmtree(demo_dir)
                                logging.info(f"🗑 Deleted demo_{last_demo_id:04d}")
                                recorder.next_demo_id = last_demo_id  # Reuse this ID
                                deletion_pending = False
                                demo_to_delete = None
                            else:
                                logging.warning("No deletion pending - press 's' first")
                    
                    elif key == ord('w') and recorder:
                        if is_key_pressed('w'):
                            if deletion_pending:
                                logging.info("✓ Deletion cancelled")
                                deletion_pending = False
                                demo_to_delete = None
                            else:
                                logging.warning("No deletion pending")
                    
                except Exception as e:
                    if args.debug:
                        logging.exception('Display error')
            
            time.sleep(0.001)
    
    except KeyboardInterrupt:
        if recorder and recorder.is_recording:
            logging.info("Interrupted - saving current recording")
            recorder.save_demonstration(success=False, notes="Interrupted")
            response = input("Save this demonstration? (y/n): ")
            if response.lower() == 'y':
                recorder.save_demonstration(success=True, notes="Interrupted but saved")
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass
        
        if teleop_controller:
            try:
                teleop_controller.cleanup()
            except Exception:
                pass
        
        # Stop robot control process
        if robot_process and robot_process.is_alive():
            logging.info("Stopping robot control process...")
            robot_stop_event.set()
            robot_process.join(timeout=3.0)
            if robot_process.is_alive():
                logging.warning("Robot process did not stop, terminating...")
                robot_process.terminate()
                robot_process.join(timeout=1.0)
        
        if recorder:
            logging.info(f"Total demonstrations recorded: {recorder.demo_counter}")

if __name__ == '__main__':
    # Set multiprocessing start method for compatibility
    multiprocessing.set_start_method('spawn', force=True)
    main()