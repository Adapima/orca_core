
#!/usr/bin/env python3
"""
Live processing script with data recording for grasping policy training.

Usage:
    # View only (no recording)
    python3 live_process.py --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz --show
    
    # Record demonstration
    python3 live_process.py --port /dev/ttyUSB0 --baud 921600 --calib-file calib_depth.npz --show --record --output-dir ./demonstrations

Controls during recording:
    - 'r': Start/stop recording a demonstration
    - 's': Save current demonstration and start new one
    - 'd': Discard current demonstration
    - 'q': Quit
    - 'c': Capture debug frame (existing)

1. Without Joint Recording (ToF sensor only)
    cd ~/orca_ws/src/orca_core/scripts
    python3 A010_data_collection.py --port /dev/ttyUSB0 --baud 921600 --show --record --output-dir ./demonstrations

2. With Joint Recording (ToF + OrcaHand)
    python3 A010_data_collection.py \
  --port /dev/ttyUSB0 \
  --baud 921600 \
  --calib-file calib_depth.npz \
  --show \
  --record \
  --output-dir ./demonstrations \
  --hand-model-path ../../orca_core/models/orcahand_v1_right

3. With Debug Logging
    python3 A010_data_collection.py \
  --port /dev/ttyUSB0 \
  --baud 921600 \
  --calib-file calib_depth.npz \
  --show \
  --record \
  --debug \
  --hand-model-path ../../orca_core/models/orcahand_v1_right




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
    
    def get_joint_positions(self) -> np.ndarray:
        """Get current joint positions as numpy array
        
        Returns:
            np.ndarray: Array of joint positions in degrees, shape (N,) where N is number of joints
        """
        joint_dict = self.hand.get_joint_pos(as_list=False)
        # Convert dict to ordered array - maintain consistent ordering
        joint_names = sorted(joint_dict.keys())
        positions = np.array([joint_dict[name] for name in joint_names], dtype=np.float32)
        return positions
    
    def get_joint_names(self) -> list:
        """Get list of joint names in the order they appear in get_joint_positions()"""
        joint_dict = self.hand.get_joint_pos(as_list=False)
        return sorted(joint_dict.keys())
    
    def disconnect(self):
        """Disconnect from the hand"""
        if self.hand:
            self.hand.disconnect()
            logging.info("Disconnected from OrcaHand")


class DemonstrationRecorder:
    """
    Records point clouds and robot joint states for training grasping policy
    """
    def __init__(self, output_dir: str, robot_interface=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.robot_interface = robot_interface
        
        # Current demonstration data
        self.is_recording = False
        self.current_demo = None
        self.demo_counter = 0
        
        # Load existing demo counter
        counter_file = self.output_dir / "demo_counter.txt"
        if counter_file.exists():
            try:
                self.demo_counter = int(counter_file.read_text().strip())
            except:
                self.demo_counter = 0
        
        logging.info(f"DemonstrationRecorder initialized: output_dir={output_dir}, next demo ID={self.demo_counter}")
    
    def start_recording(self):
        """Start a new demonstration recording"""
        if self.is_recording:
            logging.warning("Already recording, call stop_recording() first")
            return False
        
        self.is_recording = True
        self.current_demo = {
            'demo_id': self.demo_counter,
            'timestamp_start': time.time(),
            'frames': [],
            'metadata': {
                'fps': None,
                'total_duration': None,
                'success': None,  # To be set when saving
            }
        }
        logging.info(f"✓ Started recording demonstration {self.demo_counter}")
        return True
    
    def add_frame(self, point_cloud: np.ndarray, distance_features: np.ndarray, 
                  joint_positions: np.ndarray = None, metadata: dict = None):
        """
        Add a frame to the current demonstration
        
        Args:
            point_cloud: (N, 3) array of XYZ points in meters
            distance_features: (3,) array of [distance, size, volume]
            joint_positions: (16,) array of joint positions (if robot connected)
            metadata: Optional dict with additional frame info
        """
        if not self.is_recording:
            return False
        
        # Get joint positions from robot if not provided
        if joint_positions is None and self.robot_interface is not None:
            try:
                joint_positions = self.robot_interface.get_joint_positions()
            except Exception as e:
                logging.warning(f"Failed to get joint positions: {e}")
                joint_positions = np.array([])  # Empty array on error
        elif joint_positions is None:
            joint_positions = np.array([])  # Empty array when no robot
        
        frame_data = {
            'timestamp': time.time(),
            'point_cloud': point_cloud.copy(),  # (N, 3)
            'distance_features': distance_features.copy(),  # (3,)
            'joint_positions': joint_positions.copy() if len(joint_positions) > 0 else np.array([]),  # (N_joints,)
            'metadata': metadata or {}
        }
        
        self.current_demo['frames'].append(frame_data)
        return True
    
    def stop_recording(self):
        """Stop recording (but don't save yet)"""
        if not self.is_recording:
            return False
        
        self.is_recording = False
        duration = time.time() - self.current_demo['timestamp_start']
        self.current_demo['metadata']['total_duration'] = duration
        self.current_demo['metadata']['fps'] = len(self.current_demo['frames']) / duration if duration > 0 else 0
        
        logging.info(f"✓ Stopped recording: {len(self.current_demo['frames'])} frames, {duration:.1f}s")
        return True
    
    def save_demonstration(self, success: bool = True, notes: str = ""):
        """
        Save the current demonstration to disk
        
        Args:
            success: Whether the grasp was successful
            notes: Optional notes about this demonstration
        """
        if self.current_demo is None:
            logging.warning("No demonstration to save")
            return None
        
        if len(self.current_demo['frames']) < 5:
            logging.warning(f"Demonstration too short ({len(self.current_demo['frames'])} frames), not saving")
            return None
        
        self.current_demo['metadata']['success'] = success
        self.current_demo['metadata']['notes'] = notes
        self.current_demo['timestamp_end'] = time.time()
        
        # Create demo directory
        demo_dir = self.output_dir / f"demo_{self.demo_counter:04d}"
        demo_dir.mkdir(exist_ok=True)
        
        # Save metadata
        metadata_file = demo_dir / "metadata.json"
        metadata = {
            'demo_id': self.current_demo['demo_id'],
            'timestamp_start': self.current_demo['timestamp_start'],
            'timestamp_end': self.current_demo['timestamp_end'],
            'num_frames': len(self.current_demo['frames']),
            'success': success,
            'notes': notes,
            'fps': self.current_demo['metadata']['fps'],
            'duration': self.current_demo['metadata']['total_duration'],
            'date': datetime.fromtimestamp(self.current_demo['timestamp_start']).isoformat()
        }
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save frame data as compressed numpy arrays
        point_clouds = []
        distance_features = []
        joint_positions = []
        timestamps = []
        
        for frame in self.current_demo['frames']:
            point_clouds.append(frame['point_cloud'])
            distance_features.append(frame['distance_features'])
            joint_positions.append(frame['joint_positions'])
            timestamps.append(frame['timestamp'])
        
        # Save as compressed .npz
        data_file = demo_dir / "frames.npz"
        np.savez_compressed(
            data_file,
            point_clouds=np.array(point_clouds, dtype=object),  # List of variable-length arrays
            distance_features=np.array(distance_features),
            joint_positions=np.array(joint_positions),
            timestamps=np.array(timestamps)
        )
        
        logging.info(f"✓ SAVED demonstration {self.demo_counter}: {len(self.current_demo['frames'])} frames to {demo_dir}")
        
        # Update counter
        self.demo_counter += 1
        counter_file = self.output_dir / "demo_counter.txt"
        counter_file.write_text(str(self.demo_counter))
        
        # Reset current demo
        saved_id = self.current_demo['demo_id']
        self.current_demo = None
        
        return saved_id
    
    def discard_demonstration(self):
        """Discard the current demonstration without saving"""
        if self.current_demo is None:
            logging.warning("No demonstration to discard")
            return False
        
        num_frames = len(self.current_demo['frames'])
        self.current_demo = None
        self.is_recording = False
        logging.info(f"✗ Discarded demonstration with {num_frames} frames")
        return True
    
    def get_status_text(self) -> str:
        """Get status text for overlay"""
        if not self.is_recording:
            return "READY - Press 'r' to record"
        
        duration = time.time() - self.current_demo['timestamp_start']
        num_frames = len(self.current_demo['frames'])
        fps = num_frames / duration if duration > 0 else 0
        
        return f"RECORDING {self.demo_counter:04d} | {duration:.1f}s | {num_frames} frames | {fps:.1f} fps"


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
    parser.add_argument('--depth-rotation', type=int, default=0, choices=[0,90,180,270],
                        help='Rotate depth image (0/90/180/270 degrees clockwise) and adjust fx,fy,cx,cy')
    parser.add_argument('--viz-width', type=int, default=1280, help='Visualization window width in pixels')
    parser.add_argument('--viz-height', type=int, default=800, help='Visualization window height in pixels')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--show', action='store_true', help='Show live visualization window')
    parser.add_argument('--send-at', action='store_true', help='Send AT+FPS/AT+DISP to control port before reading')
    
    # Recording arguments
    parser.add_argument('--record', action='store_true', help='Enable demonstration recording')
    parser.add_argument('--output-dir', default='./demonstrations', help='Directory to save demonstrations')
    parser.add_argument('--hand-model-path', default=None, help='Path to OrcaHand model (e.g., "orca_core/models/orcahand_v1_right")')
    
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

    calib = load_calib(args.calib_file)
    if args.calib_file:
        logging.info('Loaded calibration from %s', args.calib_file)

    # Keep base intrinsics so we can compute rotated intrinsics per-frame without mutating args
    base_fx = args.fx
    base_fy = args.fy
    base_cx = args.cx
    base_cy = args.cy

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
    
    # Initialize recorder if recording enabled
    recorder = None
    if args.record:
        recorder = DemonstrationRecorder(args.output_dir, robot_interface=robot_interface)
        logging.info("=" * 60)
        logging.info("RECORDING MODE ENABLED")
        logging.info("=" * 60)
        logging.info("Controls:")
        logging.info("  'r' - Start/stop recording demonstration")
        logging.info("  's' - Save current demonstration (mark as successful)")
        logging.info("  'd' - Discard current demonstration")
        logging.info("  'q' - Quit")
        logging.info("=" * 60)

    if args.send_at and args.control_port:
        send_at_commands(args.control_port, [b'AT+FPS=19\r', b'AT+DISP=2\r'], baud=args.baud)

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
            cv2.resizeWindow('tof', args.viz_width, args.viz_height)
        except Exception:
            pass
    
    frame_count = 0
    last_log_time = time.time()
    vis_color = None
    edges = None
    pixels = []
    
    # Debug frame capture
    capture_next_frame = False
    frame_capture_dir = "/home/pierre/A010/debug_frames"
    os.makedirs(frame_capture_dir, exist_ok=True)
    logging.info(f"Frame capture enabled: Press 'c' to capture debug data to {frame_capture_dir}")
    
    try:
        while True:
            data = ser.read(4096)
            if data:
                buf += data
                if args.debug and time.time() - last_log_time > 2.0:
                    logging.info(f"Buffer size: {len(buf)} bytes, received {len(data)} bytes")
                    last_log_time = time.time()
            frames, buf = parse_frames_from_buffer(buf)
            
            if args.debug and len(frames) > 0:
                logging.info(f"Parsed {len(frames)} frames from buffer")
            
            for resR, resC, payload in frames:
                frame_count += 1
                if args.debug:
                    logging.info(f"Frame {frame_count}: resolution {resR}x{resC}, payload size {len(payload)}")
                
                try:
                    depth, kind = payload_to_depth(resR, resC, payload)
                    if args.debug:
                        depth_min = np.min(depth[depth > 0]) if np.any(depth > 0) else 0
                        depth_max = np.max(depth)
                        valid_pixels = np.sum(depth > 0)
                        logging.info(f"Depth image: {depth.shape}, kind={kind}, valid pixels={valid_pixels}, range=[{depth_min}, {depth_max}]")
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
                
                # Step 1: Build point cloud
                # Update intrinsics per-frame if rotation is requested (do not mutate `args`)
                fx, fy, cx, cy = base_fx, base_fy, base_cx, base_cy
                if args.depth_rotation and args.depth_rotation != 0:
                    try:
                        avg_depth_m, fx, fy, cx, cy = rotate_depth_and_adjust_calib(
                            avg_depth_m, args.depth_rotation, base_fx, base_fy, base_cx, base_cy
                        )
                    except Exception as e:
                        logging.warning(f"Depth rotation failed: {e}")

                pts, mapping = build_pointcloud_from_depth(avg_depth_m, fx, fy, cx, cy)
                
                if args.debug:
                    logging.info(f"Step 1: Built point cloud with {len(pts)} points")
                
                if len(pts) == 0:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    pixels = []
                    edges = None
                    continue
                
                # Step 2: Edge detection
                edges = sobel_edges_from_depth(avg_depth_m, edge_threshold=0.06)
                
                if args.debug:
                    edge_count = np.sum(edges)
                    logging.info(f"Step 2: Edge detection found {edge_count} edge pixels")
                
                # Step 3: Find seed point
                valid_mask = (avg_depth_m > 0) & (~edges) & (~np.isinf(avg_depth_m))
                
                if args.debug:
                    valid_count = np.sum(valid_mask)
                    logging.info(f"Step 3: Valid mask has {valid_count} valid pixels")
                
                if not np.any(valid_mask):
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    pixels = []
                    continue
                
                masked_depth = np.where(valid_mask, avg_depth_m, np.inf)
                seed_idx = np.unravel_index(np.argmin(masked_depth), avg_depth_m.shape)
                
                if args.debug:
                    min_depth = avg_depth_m[seed_idx]
                    logging.info(f"Step 3: Seed point at {seed_idx}, depth={min_depth:.4f}m")
                
                # Step 4: Region growing
                pixels = region_grow_until_edge(avg_depth_m, edges, seed_idx[0], seed_idx[1])
                
                if args.debug:
                    logging.info(f"Step 4: Region growing found {len(pixels)} pixels")
                
                if len(pixels) == 0:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    continue
                
                # Step 5: Convert to 3D points
                object_pts = []
                pixels_to_pts_map = {}
                for (r, c) in pixels:
                    if (r, c) in mapping:
                        pixels_to_pts_map[len(object_pts)] = (r, c)
                        object_pts.append(mapping[(r, c)])
                
                if len(object_pts) < 50:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    continue
                
                object_pts = np.array(object_pts, dtype=np.float32)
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
                        
                        logging.info(f"Step 6 Density removal: {removed}/{before_count} pts removed | "
                                    f"Dense cells: {dense_cells}/{occupied_cells} | REMAINING={len(object_pts)}")
                    else:
                        logging.warning("Point cloud too narrow for density analysis")
                        
                except Exception as e:
                    logging.exception(f'XZ density removal failed')
                
                logging.info(f"After density filter: {len(object_pts)} points")
                if len(object_pts) < 50:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    logging.warning(f"REJECTED: only {len(object_pts)} points < 50")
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
                            logging.info(f"Step 7 Clustering: {before_clustering - len(object_pts)}/{before_clustering} pts removed | REMAINING={len(object_pts)}")
                        else:
                            logging.warning(f"Step 7 Clustering: No valid clusters found!")
                except Exception as e:
                    logging.exception("Clustering failed")
                
                final_count = len(object_pts)
                
                logging.info(f"After clustering: {final_count} points")
                if final_count < 50:
                    ts = time.time()
                    print(f"{ts:.3f},,,,,,,")
                    logging.warning(f"REJECTED: only {final_count} points < 50")
                    continue
                
                # Step 8: Compute properties and distance features
                object_distances = np.sqrt(np.sum(object_pts**2, axis=1))
                avg_distance = np.mean(object_distances)
                min_obj_distance = np.min(object_distances)
                max_obj_distance = np.max(object_distances)
                
                min_coords = np.min(object_pts, axis=0)
                max_coords = np.max(object_pts, axis=0)
                center = (min_coords + max_coords) / 2
                size = max_coords - min_coords
                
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
                
                # ===== RECORDING =====
                if recorder and recorder.is_recording:
                    frame_metadata = {
                        'center': center.tolist(),
                        'size': size.tolist(),
                        'avg_distance': float(avg_distance),
                        'num_points': final_count,
                        'cup_diameter_mm': float(cup_diameter_mm) if cup_diameter_mm else None
                        }
                    recorder.add_frame(
                        point_cloud=object_pts,
                        distance_features=distance_features,
                        joint_positions=None,  # Will be filled by robot interface if available
                        metadata=frame_metadata
                    )
                
                # Add object overlay to visualization
            if args.show and vis_color is not None:
                try:
                    if len(pixels_to_pts_map) > 0:
                        mask = np.zeros((vis_color.shape[0], vis_color.shape[1]), dtype=np.uint8)
                        for (r, c) in pixels_to_pts_map.values():
                            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]:
                                mask[r, c] = 255
                        vis_color = cv2.addWeighted(vis_color, 0.7, 
                                                   np.stack([np.zeros_like(mask), mask, np.zeros_like(mask)], axis=2), 
                                                   0.3, 0)

                    # Draw info
                    cv2.putText(vis_color, f"dist={avg_distance:.3f}m pts={final_count}", 
                               (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    cv2.putText(vis_color, f"center Z={czv:.3f}m", 
                               (2, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    if cup_diameter_mm:
                        cv2.putText(vis_color, f"diameter={cup_diameter_mm:.1f}mm", 
                                   (2, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
                    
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
                        if args.viz_width and args.viz_height and combined is not None:
                            display_frame = cv2.resize(combined, (args.viz_width, args.viz_height), interpolation=cv2.INTER_LINEAR)
                        else:
                            display_frame = combined
                    except Exception:
                        display_frame = combined
                    cv2.imshow('tof', display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    
                    if key == ord('q'):
                        raise KeyboardInterrupt()
                    elif key == ord('c'):
                        capture_next_frame = True
                        logging.info(">>> CAPTURE TRIGGERED")
                    elif key == ord('r') and recorder:
                        if not recorder.is_recording:
                            recorder.start_recording()
                        else:
                            recorder.stop_recording()
                    elif key == ord('s') and recorder:
                        if recorder.current_demo:
                            recorder.stop_recording()
                            demo_id = recorder.save_demonstration(success=True, notes="Manual save")
                            logging.info(f"✓ Saved demonstration {demo_id}")
                    elif key == ord('d') and recorder:
                        if recorder.current_demo:
                            recorder.discard_demonstration()
                    
                except Exception as e:
                    if args.debug:
                        logging.exception('Display error')
            
            time.sleep(0.001)
    
    except KeyboardInterrupt:
        if recorder and recorder.is_recording:
            logging.info("Interrupted - stopping recording")
            recorder.stop_recording()
            response = input("Save this demonstration? (y/n): ")
            if response.lower() == 'y':
                recorder.save_demonstration(success=True, notes="Interrupted but saved")
        pass
    finally:
        try:
            ser.close()
        except Exception:
            pass
        
        if robot_interface:
            try:
                robot_interface.disconnect()
            except Exception:
                pass
        
        if recorder:
            logging.info(f"Total demonstrations recorded: {recorder.demo_counter}")

if __name__ == '__main__':
    main()