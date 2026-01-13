#!/usr/bin/env python3
"""
Test script for trained grasping policy with live ToF sensor visualization.

This script loads a trained ActionChunkingPolicyV2 model and runs inference
on live ToF sensor data, sending predicted joint angles to the OrcaHand.

Usage:
    python3 Hand_test_training.py --checkpoint ../checkpoints/best_model.pt

    With custom settings:
    python3 Hand_test_training.py \
        --checkpoint ../checkpoints/best_model.pt \
        --port /dev/ttyUSB0 \
        --baud 921600 \
        --calib-file calib_depth.npz \
        --hand-model-path ../../orca_core/models/orcahand_v1_right \
        --n-trials 5

Controls:
    - ENTER: Start next grasp trial
    - 'q': Quit
    - Ctrl+C: Emergency stop
"""
from __future__ import annotations
import argparse
import time
import logging
import serial
import numpy as np
import os
import sys
import json
from pathlib import Path
from datetime import datetime
from collections import deque

import cv2
from sklearn.cluster import DBSCAN

# Add parent directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# ToF sensor processing imports
from tof_main_host import parse_frames_from_buffer, payload_to_depth
from tof_processing import (
    sobel_edges_from_depth,
    region_grow_until_edge,
    build_pointcloud_from_depth,
)

# PyTorch for model
import torch

# Import model architecture from training_delta.py (DELTA VERSION)
from training_delta import ActionChunkingPolicyV2, sample_point_cloud_batch, normalize_distance_features

# OrcaHand import
try:
    from orca_core import OrcaHand
    ORCA_HAND_AVAILABLE = True
except ImportError:
    ORCA_HAND_AVAILABLE = False
    logging.warning("OrcaHand not available")


def load_calib(path):
    """Load calibration file for ToF sensor"""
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
    """Rotate depth image clockwise by angle (0, 90, 180, 270) and adjust intrinsics."""
    if angle not in (0, 90, 180, 270):
        raise ValueError("Invalid rotation angle")
    H, W = depth.shape
    if angle == 0:
        return depth, fx, fy, cx, cy
    elif angle == 90:
        d = np.rot90(depth, k=-1)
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
        d = np.rot90(depth, k=1)
        new_fx, new_fy = fy, fx
        new_cx = cy
        new_cy = W - 1 - cx
        return d, new_fx, new_fy, new_cx, new_cy


def find_object_candidates(depth_m: np.ndarray, fx: float, fy: float, cx: float, cy: float,
                           min_object_size_xy: float, max_object_size_xy: float,
                           exclude_corner: str = 'bottom-left', exclude_corner_fraction: float = 0.45,
                           max_seed_attempts: int = 5) -> list:
    """Find object candidates in depth image using edge detection and region growing."""
    pts, mapping = build_pointcloud_from_depth(depth_m, fx, fy, cx, cy)
    if len(pts) == 0:
        return []

    edges = sobel_edges_from_depth(depth_m, edge_threshold=0.06)
    valid_mask = (depth_m > 0) & (~edges) & (~np.isinf(depth_m))

    if not np.any(valid_mask):
        return []

    excluded_pixels = set()
    candidate_objects = []
    h_frame, w_frame = depth_m.shape

    for seed_attempt in range(max_seed_attempts):
        current_valid = valid_mask.copy()
        for (r, c) in excluded_pixels:
            if 0 <= r < current_valid.shape[0] and 0 <= c < current_valid.shape[1]:
                current_valid[r, c] = False

        if not np.any(current_valid):
            break

        masked_depth = np.where(current_valid, depth_m, np.inf)
        seed_idx = np.unravel_index(np.argmin(masked_depth), depth_m.shape)
        pixels_candidate = region_grow_until_edge(depth_m, edges, seed_idx[0], seed_idx[1])

        if len(pixels_candidate) == 0:
            continue

        excluded_pixels.update(pixels_candidate)

        object_pts_list = []
        pixels_to_pts_map_candidate = {}
        for (r, c) in pixels_candidate:
            if (r, c) in mapping:
                pixels_to_pts_map_candidate[len(object_pts_list)] = (r, c)
                object_pts_list.append(mapping[(r, c)])

        if len(object_pts_list) < 50:
            continue

        object_pts_candidate = np.array(object_pts_list, dtype=np.float32)

        obj_min_xy = np.min(object_pts_candidate[:, :2], axis=0)
        obj_max_xy = np.max(object_pts_candidate[:, :2], axis=0)
        obj_size_x_candidate = obj_max_xy[0] - obj_min_xy[0]
        obj_size_y_candidate = obj_max_xy[1] - obj_min_xy[1]
        obj_size_xy_candidate = max(obj_size_x_candidate, obj_size_y_candidate)

        if obj_size_xy_candidate < min_object_size_xy or obj_size_xy_candidate > max_object_size_xy:
            continue

        centroid_candidate = np.mean(object_pts_candidate, axis=0)

        pixel_rows = [r for (r, c) in pixels_candidate]
        pixel_cols = [c for (r, c) in pixels_candidate]
        pixel_centroid_r = np.mean(pixel_rows)
        pixel_centroid_c = np.mean(pixel_cols)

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

        candidate_objects.append({
            'object_pts': object_pts_candidate,
            'pixels': pixels_candidate,
            'pixels_to_pts_map': pixels_to_pts_map_candidate,
            'size_x': obj_size_x_candidate,
            'size_y': obj_size_y_candidate,
            'size_xy': obj_size_xy_candidate,
            'centroid': centroid_candidate,
        })

    return candidate_objects


def compute_distance_features(point_cloud: np.ndarray, hand_position: np.ndarray = None) -> tuple:
    """Compute distance and diameter from point cloud."""
    if hand_position is None:
        hand_position = np.array([0.0, 0.0, 0.0])

    centroid = np.mean(point_cloud, axis=0)
    distance_to_object = np.linalg.norm(hand_position - centroid)

    # Compute diameter (max extent in XY plane)
    min_coords = np.min(point_cloud, axis=0)
    max_coords = np.max(point_cloud, axis=0)
    size = max_coords - min_coords

    # Calculate cup diameter using arc formula
    w = size[0] * 1000  # mm
    h = (size[2] / 2) * 1000  # mm
    cup_diameter_mm = 0.0
    if h > 0:
        R = (h**2 + (w/2)**2) / (2 * h)
        cup_diameter_mm = 2 * R * 2.4

    return distance_to_object, cup_diameter_mm


class OrcaHandInterface:
    """Interface to OrcaHand for controlling the robot hand"""
    def __init__(self, model_path: str = None, log_commands: bool = True):
        if not ORCA_HAND_AVAILABLE:
            raise ImportError("OrcaHand is not available")

        self.hand = OrcaHand(model_path)
        status = self.hand.connect()
        if not status[0]:
            raise RuntimeError(f"Failed to connect to OrcaHand: {status[1]}")
        logging.info(f"Connected to OrcaHand: {status[1]}")

        self._last_command_time = 0
        self._min_command_interval = 0.05  # 20 Hz max

        # Load neutral positions and joint ROMs from config
        self._neutral_positions = {}
        self._joint_roms = {}
        try:
            import yaml
            config_path = Path(model_path) / "config.yaml"
            if config_path.exists():
                with open(config_path) as f:
                    config = yaml.safe_load(f)
                self._neutral_positions = config.get('neutral_position', {})
                self._joint_roms = config.get('joint_roms', {})
                logging.info(f"Loaded neutral positions for {len(self._neutral_positions)} joints")
                logging.info(f"Loaded ROM limits for {len(self._joint_roms)} joints")
        except Exception as e:
            logging.warning(f"Could not load neutral positions and ROMs from config: {e}")

        # CSV logging for commands
        self._log_commands = log_commands
        self._csv_file = None
        self._csv_writer = None
        self._log_start_time = time.time()
        if log_commands:
            self._init_csv_log()

    def _init_csv_log(self):
        """Initialize CSV file for logging commands"""
        import csv
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = f"hand_commands_{timestamp}.csv"
        self._csv_file = open(log_path, 'w', newline='')
        self._csv_writer = csv.writer(self._csv_file)
        # Header will be written on first command (once we know joint names)
        self._csv_header_written = False
        logging.info(f"Logging hand commands to: {log_path}")

    def _log_command(self, joint_names: list, positions: np.ndarray, current_positions: np.ndarray = None):
        """Log a command to CSV"""
        if not self._log_commands or self._csv_writer is None:
            return

        # Write header on first call
        if not self._csv_header_written:
            header = ['timestamp', 'elapsed_s']
            for name in joint_names:
                header.append(f'cmd_{name}')
            if current_positions is not None:
                for name in joint_names:
                    header.append(f'cur_{name}')
            self._csv_writer.writerow(header)
            self._csv_header_written = True

        # Write data row
        elapsed = time.time() - self._log_start_time
        row = [datetime.now().isoformat(), f"{elapsed:.3f}"]
        for pos in positions:
            row.append(f"{pos:.2f}")
        if current_positions is not None:
            for pos in current_positions:
                row.append(f"{pos:.2f}")
        self._csv_writer.writerow(row)
        self._csv_file.flush()

    def get_joint_positions(self) -> np.ndarray:
        """Get current joint positions as numpy array in degrees"""
        try:
            # Use hand.joint_ids order to match OrcaHand's internal ordering
            # DO NOT sort alphabetically - that breaks the joint mapping!
            joint_dict = self.hand.get_joint_pos(as_list=False)
            joint_names = self.hand.joint_ids
            positions = np.array([joint_dict[name] for name in joint_names], dtype=np.float32)
            return positions
        except Exception as e:
            logging.warning(f"Failed to read joint positions: {e}")
            return np.array([])

    def get_joint_names(self) -> list:
        """Get list of joint names in order (using hand.joint_ids order)"""
        # Use hand.joint_ids order to match OrcaHand's internal ordering
        # DO NOT sort alphabetically - that breaks the joint mapping!
        return self.hand.joint_ids

    def set_joint_positions(self, positions: np.ndarray, joint_names: list = None) -> bool:
        """Set joint positions with rate limiting"""
        current_time = time.time()
        if current_time - self._last_command_time < self._min_command_interval:
            return False

        try:
            if joint_names is None:
                joint_names = self.get_joint_names()

            # Get current positions for logging
            current_positions = self.get_joint_positions()

            # Log command to CSV
            self._log_command(joint_names, positions, current_positions)

            # Convert numpy array to dict
            joints_dict = {name: float(positions[i]) for i, name in enumerate(joint_names)}

            # Debug: log the exact dict being sent
            if self._log_commands:
                logging.debug(f"Sending to hand: {joints_dict}")

            self.hand.set_joint_pos(joints_dict)
            self._last_command_time = current_time
            return True
        except Exception as e:
            logging.error(f"Failed to set joint positions: {e}")
            return False

    def get_neutral_positions(self) -> dict:
        """Get neutral positions for all joints"""
        return self._neutral_positions.copy()

    def get_joint_roms(self) -> dict:
        """Get ROM limits for all joints"""
        return self._joint_roms.copy()

    def clip_to_joint_limits(self, positions: np.ndarray, joint_names: list = None) -> np.ndarray:
        """Clip joint positions to their specific ROM limits"""
        if joint_names is None:
            joint_names = self.get_joint_names()

        clipped = positions.copy()
        for i, name in enumerate(joint_names):
            if name in self._joint_roms:
                min_pos, max_pos = self._joint_roms[name]
                clipped[i] = np.clip(clipped[i], min_pos, max_pos)
            else:
                # Fallback to generic limits if ROM not defined
                clipped[i] = np.clip(clipped[i], -180, 180)

        return clipped

    def move_to_zero_position(self, duration: float = 2.0, steps: int = 50):
        """Smoothly move all joints to 0.0 (calibration reference position)"""
        try:
            # Get current positions
            current_dict = self.hand.get_joint_pos(as_list=False)
            joint_names = list(current_dict.keys())

            # Build target positions (0.0 for all joints)
            target_dict = {name: 0.0 for name in joint_names}

            # Interpolate smoothly
            step_delay = duration / steps
            for i in range(steps + 1):
                alpha = i / steps
                # Smooth easing (ease in-out)
                alpha = alpha * alpha * (3 - 2 * alpha)

                interpolated = {}
                for name in joint_names:
                    start = current_dict[name]
                    end = target_dict[name]
                    interpolated[name] = start + alpha * (end - start)

                self.hand.set_joint_pos(interpolated)
                time.sleep(step_delay)

            logging.info("Moved to zero position")
            return True

        except Exception as e:
            logging.error(f"Failed to move to zero position: {e}")
            return False

    def disconnect(self):
        """Disconnect from the hand"""
        # Close CSV log file
        if self._csv_file:
            self._csv_file.close()
            logging.info("Closed command log file")
        if self.hand:
            self.hand.disconnect()
            logging.info("Disconnected from OrcaHand")


class SafeGraspingTest:
    """Safe testing harness for trained policy with live ToF sensor"""

    def __init__(self, checkpoint_path, robot_interface, config, calib=None, delta_scale=5.0):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.robot = robot_interface
        self.config = config
        self.calib = calib
        self.delta_scale = delta_scale  # Default scale factor for all joints

        # Load policy
        self.policy, self.num_joints, self.K, self.use_diameter = self.load_policy(checkpoint_path)

        # Get joint names from robot
        self.joint_names = self.robot.get_joint_names() if self.robot else None

        # Per-joint delta scaling (can be customized)
        # By default, scale MCP/PIP/DIP joints more than abduction joints
        self.delta_scale_per_joint = self._create_delta_scale_array()
        if self.joint_names is not None:
            print(f"Delta scales per joint: {dict(zip(self.joint_names, self.delta_scale_per_joint))}")
        else:
            print(f"Delta scales: {self.delta_scale_per_joint}")

        # Safety parameters
        self.max_steps = 50
        self.max_joint_velocity = 15.0  # degrees per step
        self.safety_timeout = 5.0

        # Logging
        self.trial_log = []

        # ToF parameters (from config)
        self.fx = config.get('fx', 226.5)
        self.fy = config.get('fy', 227.8)
        self.cx = config.get('cx', 163.7)
        self.cy = config.get('cy', 123.3)
        self.depth_rotation = config.get('depth_rotation', 0)
        self.n_samples = config.get('n_samples', 1024)
        self.min_object_size_xy = config.get('min_object_size_xy', 0.015)
        self.max_object_size_xy = config.get('max_object_size_xy', 0.25)

        # Visualization window size
        self.viz_width = 1280
        self.viz_height = 800

    def _create_delta_scale_array(self):
        """
        Create per-joint delta scaling array.
        Extra scaling for thumb PIP and DIP joints.
        """
        if self.joint_names is None:
            return np.ones(self.num_joints) * self.delta_scale
        
        scales = []
        for joint_name in self.joint_names:
            # Extra scaling for thumb PIP and DIP
            if joint_name == 'thumb_pip' or joint_name == 'thumb_dip':
                scales.append(self.delta_scale * 3.0)
            # Default scaling for all other joints
            else:
                scales.append(self.delta_scale)
        
        return np.array(scales, dtype=np.float32)

    def load_policy(self, checkpoint_path):
        """Load trained policy from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        num_joints = checkpoint['num_joints']
        K = checkpoint['config']['K']

        # Try to detect num_distance_features from the model state
        # Look at the distance_encoder first layer weights
        num_distance_features = 2  # default
        if 'distance_encoder.0.weight' in checkpoint['model_state_dict']:
            weight_shape = checkpoint['model_state_dict']['distance_encoder.0.weight'].shape
            num_distance_features = weight_shape[1]  # input dimension

        use_diameter = (num_distance_features == 2)

        policy = ActionChunkingPolicyV2(
            K=K,
            num_joints=num_joints,
            num_distance_features=num_distance_features
        ).to(self.device)
        policy.load_state_dict(checkpoint['model_state_dict'])
        policy.eval()

        print(f"Loaded policy from epoch {checkpoint['epoch']}")
        print(f"  Train loss: {checkpoint['train_loss']:.6f}")
        print(f"  Val loss: {checkpoint['val_loss']:.6f}")
        print(f"  K={K}, num_joints={num_joints}")
        print(f"  Distance features: {num_distance_features} ({'distance+diameter' if use_diameter else 'distance only'})")

        return policy, num_joints, K, use_diameter

    def process_depth_frame(self, depth_m):
        """Process depth frame to extract point cloud and features"""
        fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy

        # Apply rotation if configured
        if self.depth_rotation and self.depth_rotation != 0:
            depth_m, fx, fy, cx, cy = rotate_depth_and_adjust_calib(
                depth_m, self.depth_rotation, self.fx, self.fy, self.cx, self.cy
            )

        # Find object candidates
        candidates = find_object_candidates(
            depth_m, fx, fy, cx, cy,
            self.min_object_size_xy, self.max_object_size_xy
        )

        if len(candidates) == 0:
            return None, None, None, None, depth_m

        # Select best candidate (most points)
        best = max(candidates, key=lambda c: len(c['object_pts']))
        object_pts = best['object_pts']
        pixels_to_pts_map = best['pixels_to_pts_map']

        # Apply density filtering
        object_pts, pixels_to_pts_map = self._density_filter(object_pts, pixels_to_pts_map)

        if object_pts is None or len(object_pts) < 30:
            return None, None, None, None, depth_m

        # Apply DBSCAN clustering
        object_pts, pixels_to_pts_map = self._cluster_filter(object_pts, pixels_to_pts_map)

        if object_pts is None or len(object_pts) < 30:
            return None, None, None, None, depth_m

        # Compute features
        distance, diameter = compute_distance_features(object_pts)

        return object_pts, distance, diameter, pixels_to_pts_map, depth_m

    def _density_filter(self, object_pts, pixels_to_pts_map, min_points=5, grid_res=100):
        """Remove sparse points using XZ density grid"""
        if len(object_pts) < 50:
            return object_pts, pixels_to_pts_map

        x_coords = object_pts[:, 0]
        z_coords = object_pts[:, 2]

        x_min, x_max = np.min(x_coords), np.max(x_coords)
        z_min, z_max = np.min(z_coords), np.max(z_coords)

        if x_max - x_min < 0.001 or z_max - z_min < 0.001:
            return object_pts, pixels_to_pts_map

        density_grid = np.zeros((grid_res, grid_res), dtype=int)

        x_indices = ((x_coords - x_min) / (x_max - x_min) * (grid_res - 1)).astype(int)
        z_indices = ((z_coords - z_min) / (z_max - z_min) * (grid_res - 1)).astype(int)

        x_indices = np.clip(x_indices, 0, grid_res - 1)
        z_indices = np.clip(z_indices, 0, grid_res - 1)

        for xi, zi in zip(x_indices, z_indices):
            density_grid[zi, xi] += 1

        point_mask = np.zeros(len(object_pts), dtype=bool)
        for i in range(len(object_pts)):
            xi, zi = x_indices[i], z_indices[i]
            if density_grid[zi, xi] >= min_points:
                point_mask[i] = True

        surviving_indices = np.where(point_mask)[0]
        new_pts = object_pts[point_mask]

        new_map = {}
        for new_idx, old_idx in enumerate(surviving_indices):
            if old_idx in pixels_to_pts_map:
                new_map[new_idx] = pixels_to_pts_map[old_idx]

        return new_pts, new_map

    def _cluster_filter(self, object_pts, pixels_to_pts_map):
        """Keep only main cluster using DBSCAN"""
        if len(object_pts) < 30:
            return object_pts, pixels_to_pts_map

        xz_points = object_pts[:, [0, 2]]
        clustering = DBSCAN(eps=0.005, min_samples=20).fit(xz_points)
        labels = clustering.labels_

        unique_labels, counts = np.unique(labels[labels >= 0], return_counts=True)
        if len(unique_labels) == 0:
            return object_pts, pixels_to_pts_map

        main_cluster_label = unique_labels[np.argmax(counts)]
        cluster_mask = labels == main_cluster_label

        surviving_indices = np.where(cluster_mask)[0]
        new_pts = object_pts[cluster_mask]

        new_map = {}
        for new_idx, old_idx in enumerate(surviving_indices):
            if old_idx in pixels_to_pts_map:
                new_map[new_idx] = pixels_to_pts_map[old_idx]

        return new_pts, new_map

    def create_visualization(self, depth_m, pixels_to_pts_map=None, status_text="", recording=False):
        """Create visualization image from depth data"""
        dm = depth_m.copy()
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

        # Add object overlay
        if pixels_to_pts_map and len(pixels_to_pts_map) > 0:
            mask = np.zeros((vis_color.shape[0], vis_color.shape[1]), dtype=np.uint8)
            for (r, c) in pixels_to_pts_map.values():
                if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]:
                    mask[r, c] = 255
            vis_color = cv2.addWeighted(
                vis_color, 0.7,
                np.stack([np.zeros_like(mask), mask, np.zeros_like(mask)], axis=2),
                0.3, 0
            )

        # Add edges visualization
        edges = sobel_edges_from_depth(depth_m, edge_threshold=0.06)
        edge_vis = (edges.astype(np.uint8) * 255)
        edge_vis_color = cv2.cvtColor(edge_vis, cv2.COLOR_GRAY2BGR)
        combined = np.hstack([vis_color, edge_vis_color])

        # Add status text
        status_color = (0, 0, 255) if recording else (255, 255, 255)
        cv2.putText(combined, status_text, (10, combined.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

        # Resize for display
        display_frame = cv2.resize(combined, (self.viz_width, self.viz_height),
                                   interpolation=cv2.INTER_LINEAR)

        return display_frame

    def execute_single_grasp(self, serial_port, trial_id, verbose=True):
        """Execute a single grasp attempt with safety checks"""
        if verbose:
            print(f"\n{'='*60}")
            print(f"TRIAL {trial_id}")
            print(f"{'='*60}")

        trial_data = {
            'trial_id': trial_id,
            'success': False,
            'steps_taken': 0,
            'final_distance': None,
            'errors': [],
            'trajectory': []
        }

        # Wait for user
        input("Press ENTER to start grasp attempt (Ctrl+C to abort)...")

        # Frame buffer for temporal averaging
        frame_buffer = deque(maxlen=10)
        buf = bytearray()

        N = 2  # Execute 2 actions before re-observing

        # Get initial joint positions
        previous_joints = self.robot.get_joint_positions() if self.robot else np.zeros(self.num_joints)

        # Create visualization window
        cv2.namedWindow('tof_test', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('tof_test', self.viz_width, self.viz_height)

        step = 0
        try:
            while step < self.max_steps:
                # Read sensor data
                data = serial_port.read(4096)
                if data:
                    buf += data

                frames, buf = parse_frames_from_buffer(buf)

                for resR, resC, payload in frames:
                    try:
                        depth, kind = payload_to_depth(resR, resC, payload)
                    except Exception:
                        continue

                    # Convert to meters
                    try:
                        from tof_main_host import raw_depth_to_meters
                        depth_m = raw_depth_to_meters(depth, self.calib)
                    except Exception:
                        depth_m = depth.astype(np.float32)

                    # Gaussian blur
                    depth_m_blur = cv2.GaussianBlur(depth_m.astype(np.float32), (5, 5), 0)
                    frame_buffer.append(depth_m_blur)

                    if len(frame_buffer) < frame_buffer.maxlen:
                        continue

                    # Temporal averaging
                    avg_depth_m = np.mean(np.stack(tuple(frame_buffer)), axis=0)

                    # Process frame
                    object_pts, distance, diameter, pixels_map, processed_depth = self.process_depth_frame(avg_depth_m)

                    # Create visualization
                    status = f"Trial {trial_id} | Step {step+1}/{self.max_steps}"
                    if distance is not None:
                        status += f" | Dist: {distance:.3f}m | Pts: {len(object_pts)}"
                    vis_frame = self.create_visualization(processed_depth, pixels_map, status, recording=True)
                    cv2.imshow('tof_test', vis_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        raise KeyboardInterrupt()

                    # Skip if no object detected
                    if object_pts is None or len(object_pts) < 50:
                        continue

                    step += 1
                    step_start_time = time.time()

                    if verbose:
                        print(f"\nStep {step}/{self.max_steps}")
                        print(f"  Object: dist={distance:.3f}m, diameter={diameter:.1f}mm, points={len(object_pts)}")

                    # Get current joint positions
                    current_joints = self.robot.get_joint_positions() if self.robot else np.zeros(self.num_joints)

                    # Prepare inputs for model (joints in radians for model)
                    current_joints_rad = np.deg2rad(current_joints)

                    # Sample point cloud to fixed size
                    point_cloud = sample_point_cloud_batch(object_pts, self.n_samples)

                    # Normalize distance features (conditionally use diameter)
                    if self.use_diameter:
                        distance_features = normalize_distance_features(distance, diameter)
                    else:
                        distance_features = normalize_distance_features(distance, None)

                    # Run inference
                    with torch.no_grad():
                        pc_tensor = torch.FloatTensor(point_cloud).unsqueeze(0).to(self.device)
                        joints_tensor = torch.FloatTensor(current_joints_rad).unsqueeze(0).to(self.device)
                        dist_tensor = torch.FloatTensor(distance_features).unsqueeze(0).to(self.device)

                        action_chunk = self.policy(pc_tensor, joints_tensor, dist_tensor)
                        action_chunk = action_chunk.squeeze(0).cpu().numpy()  # (K, num_joints) DELTAS in radians

                    if verbose:
                        print(f"  Predicted {self.K} action deltas")

                    # Execute actions with safety checks
                    for i in range(min(N, len(action_chunk))):
                        # Model predicts DELTA, apply per-joint scaling
                        delta_rad = action_chunk[i] * self.delta_scale_per_joint  # Per-joint scaling
                        target_rad = current_joints_rad + delta_rad
                        action_deg = np.rad2deg(target_rad)

                        if verbose:
                            delta_deg = np.rad2deg(delta_rad)
                            print(f"  Raw delta (scaled): max={np.max(np.abs(delta_deg)):.1f}°, joints: {delta_deg[:3]}...")

                        # Safety: limit joint velocity
                        joint_delta = np.abs(action_deg - current_joints)
                        max_delta = np.max(joint_delta)

                        if max_delta > self.max_joint_velocity:
                            if verbose:
                                print(f"  Scaling action (max_delta={max_delta:.1f} > {self.max_joint_velocity})")
                            scale = self.max_joint_velocity / max_delta
                            action_deg = current_joints + (action_deg - current_joints) * scale

                        # Clip to joint-specific ROM limits
                        action_deg = self.robot.clip_to_joint_limits(action_deg, self.joint_names) if self.robot else np.clip(action_deg, -180, 180)

                        if verbose:
                            print(f"  Executing action {i+1}/{N}: max_delta={np.max(np.abs(action_deg - current_joints)):.1f} deg")

                        # Send to robot
                        if self.robot:
                            self.robot.set_joint_positions(action_deg, self.joint_names)

                        time.sleep(0.1)

                        # Update current joints
                        current_joints = self.robot.get_joint_positions() if self.robot else action_deg

                        # Log trajectory
                        trial_data['trajectory'].append({
                            'step': step,
                            'action_id': i,
                            'joints': current_joints.tolist(),
                            'distance': float(distance)
                        })

                    trial_data['steps_taken'] = step
                    trial_data['final_distance'] = distance

                    # Check step timeout
                    step_duration = time.time() - step_start_time
                    if step_duration > self.safety_timeout:
                        trial_data['errors'].append(f"Timeout at step {step}")

                    previous_joints = current_joints

                time.sleep(0.001)

        except KeyboardInterrupt:
            print("\nTrial aborted by user!")
            trial_data['errors'].append("User abort")

        finally:
            cv2.destroyWindow('tof_test')

        if not trial_data['success']:
            print(f"\nGrasp completed after {trial_data['steps_taken']} steps")

        self.trial_log.append(trial_data)
        return trial_data

    def run_continuous(self, serial_port):
        """Run continuous visualization and inference - press 'r' to run policy, 'q' to quit"""
        print(f"\n{'='*60}")
        print(f"CONTINUOUS MODE")
        print(f"  'r' - Run policy (send commands to robot)")
        print(f"  's' - Stop policy (pause commands)")
        print(f"  'q' - Quit")
        print(f"{'='*60}")

        # Create visualization window BEFORE entering loop
        cv2.namedWindow('tof', cv2.WINDOW_NORMAL)
        try:
            cv2.resizeWindow('tof', self.viz_width, self.viz_height)
        except Exception:
            pass

        frame_buffer = deque(maxlen=10)
        buf = bytearray()

        running_policy = False  # Whether to send commands to robot
        step = 0
        vis_color = None
        edges = None
        display_frame = None
        object_pts = None
        distance = None
        diameter = None
        pixels_map = {}

        frame_count = 0
        last_debug_time = time.time()

        try:
            while True:
                # Read sensor data (non-blocking due to timeout=0.2)
                data = serial_port.read(4096)
                if data:
                    buf += data

                frames, buf = parse_frames_from_buffer(buf)

                # Debug: show buffer status periodically
                # if time.time() - last_debug_time > 2.0:
                #     print(f"[DEBUG] Buffer: {len(buf)} bytes, frames parsed: {frame_count}")
                #     last_debug_time = time.time()

                for resR, resC, payload in frames:
                    frame_count += 1
                    try:
                        depth, kind = payload_to_depth(resR, resC, payload)
                    except Exception:
                        continue

                    # Convert to meters
                    try:
                        from tof_main_host import raw_depth_to_meters
                        depth_m = raw_depth_to_meters(depth, self.calib)
                    except Exception:
                        depth_m = depth.astype(np.float32)

                    # Gaussian blur
                    depth_m_blur = cv2.GaussianBlur(depth_m.astype(np.float32), (5, 5), 0)
                    frame_buffer.append(depth_m_blur)

                    # Always create visualization even while buffering
                    # Use current frame for display
                    display_depth = depth_m_blur
                    if len(frame_buffer) >= frame_buffer.maxlen:
                        display_depth = np.mean(np.stack(tuple(frame_buffer)), axis=0)

                    # Apply rotation for display
                    fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
                    if self.depth_rotation and self.depth_rotation != 0:
                        display_depth, fx, fy, cx, cy = rotate_depth_and_adjust_calib(
                            display_depth, self.depth_rotation, self.fx, self.fy, self.cx, self.cy
                        )

                    # Build visualization
                    dm = display_depth.copy()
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

                    # Compute edges for display
                    edges = sobel_edges_from_depth(display_depth, edge_threshold=0.06)

                    # Process frame for object detection (only if buffer full)
                    object_pts = None
                    distance = None
                    diameter = None
                    pixels_map = {}

                    if len(frame_buffer) >= frame_buffer.maxlen:
                        avg_depth_m = np.mean(np.stack(tuple(frame_buffer)), axis=0)
                        object_pts, distance, diameter, pixels_map, _ = self.process_depth_frame(avg_depth_m)

                    # Add object overlay if detected
                    if pixels_map and len(pixels_map) > 0:
                        mask = np.zeros((vis_color.shape[0], vis_color.shape[1]), dtype=np.uint8)
                        for (r, c) in pixels_map.values():
                            if 0 <= r < mask.shape[0] and 0 <= c < mask.shape[1]:
                                mask[r, c] = 255
                        vis_color = cv2.addWeighted(
                            vis_color, 0.7,
                            np.stack([np.zeros_like(mask), mask, np.zeros_like(mask)], axis=2),
                            0.3, 0
                        )

                    # Create status text
                    if running_policy:
                        status = f"RUNNING | Step {step}"
                    else:
                        status = "PAUSED - Press 'r' to run"

                    if distance is not None and object_pts is not None:
                        status += f" | Dist: {distance:.3f}m | Pts: {len(object_pts)}"

                    # Add edges to visualization
                    edge_vis = (edges.astype(np.uint8) * 255)
                    edge_vis_color = cv2.cvtColor(edge_vis, cv2.COLOR_GRAY2BGR)
                    combined = np.hstack([vis_color, edge_vis_color])

                    # Add status text
                    status_color = (0, 0, 255) if running_policy else (255, 255, 255)
                    cv2.putText(combined, status, (10, combined.shape[0] - 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

                    # Resize for display
                    try:
                        display_frame = cv2.resize(combined, (self.viz_width, self.viz_height),
                                                   interpolation=cv2.INTER_LINEAR)
                    except Exception:
                        display_frame = combined

                    # Run policy if enabled and object detected
                    if running_policy and object_pts is not None and len(object_pts) >= 50:
                        step += 1

                        # Get current joint positions
                        current_joints = self.robot.get_joint_positions() if self.robot else np.zeros(self.num_joints)
                        current_joints_rad = np.deg2rad(current_joints)

                        # Sample point cloud
                        point_cloud = sample_point_cloud_batch(object_pts, self.n_samples)

                        # Normalize distance features (conditionally use diameter)
                        if self.use_diameter:
                            distance_features = normalize_distance_features(distance, diameter)
                        else:
                            distance_features = normalize_distance_features(distance, None)

                        # Run inference
                        with torch.no_grad():
                            pc_tensor = torch.FloatTensor(point_cloud).unsqueeze(0).to(self.device)
                            joints_tensor = torch.FloatTensor(current_joints_rad).unsqueeze(0).to(self.device)
                            dist_tensor = torch.FloatTensor(distance_features).unsqueeze(0).to(self.device)

                            action_chunk = self.policy(pc_tensor, joints_tensor, dist_tensor)
                            action_chunk = action_chunk.squeeze(0).cpu().numpy()  # (K, num_joints) DELTAS

                        # Model predicts DELTA, apply per-joint scaling
                        delta_rad = action_chunk[0] * self.delta_scale_per_joint  # Per-joint scaling
                        target_rad = current_joints_rad + delta_rad
                        action_deg = np.rad2deg(target_rad)

                        # Safety: limit joint velocity
                        joint_delta = np.abs(action_deg - current_joints)
                        max_delta = np.max(joint_delta)

                        if max_delta > self.max_joint_velocity:
                            scale = self.max_joint_velocity / max_delta
                            action_deg = current_joints + (action_deg - current_joints) * scale

                        # Clip to joint-specific ROM limits
                        action_deg = self.robot.clip_to_joint_limits(action_deg, self.joint_names) if self.robot else np.clip(action_deg, -180, 180)

                        # Debug: print action info
                        if step % 10 == 1:  # Print every 10 steps
                            print(f"[Step {step}] Current: {current_joints[:3]}... Predicted: {action_deg[:3]}... Delta: {np.max(np.abs(action_deg - current_joints)):.1f}deg")

                        # Send to robot
                        if self.robot:
                            sent = self.robot.set_joint_positions(action_deg, self.joint_names)
                            if step % 10 == 1:
                                print(f"  -> Command sent: {sent}")
                        else:
                            if step % 10 == 1:
                                print(f"  -> No robot connected!")

                # Display and handle keys OUTSIDE the frame loop (always runs)
                if display_frame is not None:
                    cv2.imshow('tof', display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\nQuitting...")
                    return
                elif key == ord('r'):
                    running_policy = True
                    print("Policy RUNNING - sending commands to robot")
                elif key == ord('s'):
                    running_policy = False
                    print("Policy PAUSED - Moving to zero position...")
                    if self.robot:
                        self.robot.move_to_zero_position(duration=1.5)
                    step = 0  # Reset step counter

                time.sleep(0.001)

        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            cv2.destroyAllWindows()

    def run_test_session(self, serial_port, n_trials=5):
        """Run multiple test trials"""
        print(f"\n{'='*60}")
        print(f"STARTING TEST SESSION: {n_trials} trials")
        print(f"{'='*60}")

        results = []

        for i in range(n_trials):
            input(f"\nReset object for trial {i+1}/{n_trials}, then press ENTER...")

            result = self.execute_single_grasp(serial_port, trial_id=i+1, verbose=True)
            results.append(result)

            successes = sum(1 for r in results if r['success'])
            print(f"\n--- Session Summary ---")
            print(f"  Trials: {len(results)}/{n_trials}")
            print(f"  Success rate: {successes}/{len(results)}")

        self.print_summary(results)
        return results

    def print_summary(self, results):
        """Print final summary"""
        print(f"\n{'='*60}")
        print(f"FINAL RESULTS")
        print(f"{'='*60}")

        successes = sum(1 for r in results if r['success'])
        total = len(results)

        print(f"\nSuccess Rate: {successes}/{total} ({100*successes/total:.1f}%)" if total > 0 else "\nNo trials run")

        if total > 0:
            avg_steps = np.mean([r['steps_taken'] for r in results])
            print(f"Average steps: {avg_steps:.1f}")

            print(f"\nPer-trial breakdown:")
            for r in results:
                status = "SUCCESS" if r['success'] else "COMPLETED"
                print(f"  Trial {r['trial_id']}: {status} ({r['steps_taken']} steps)")
                if r['errors']:
                    print(f"    Errors: {', '.join(r['errors'])}")

        # Save log
        timestamp = int(time.time())
        log_file = f"test_log_{timestamp}.json"
        with open(log_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nLog saved to: {log_file}")


def main():
    parser = argparse.ArgumentParser(description="Test trained grasping policy")
    parser.add_argument('--checkpoint', default='./checkpoints_delta/best_model.pt',
                        help='Path to model checkpoint')
    parser.add_argument('--port', default='/dev/ttyUSB1',
                        help='ToF sensor serial port')
    parser.add_argument('--baud', type=int, default=921600,
                        help='Serial baud rate')
    parser.add_argument('--calib-file', default='scripts/calib_depth.npz',
                        help='Path to calibration file')
    parser.add_argument('--hand-model-path', default='/home/pierre/orca_ws/src/orca_core/orca_core/models/orcahand_v1_right',
                        help='Path to OrcaHand model')
    parser.add_argument('--n-trials', type=int, default=5,
                        help='Number of test trials')
    parser.add_argument('--fx', type=float, default=226.5)
    parser.add_argument('--fy', type=float, default=227.8)
    parser.add_argument('--cx', type=float, default=163.7)
    parser.add_argument('--cy', type=float, default=123.3)
    parser.add_argument('--depth-rotation', type=int, default=0, choices=[0, 90, 180, 270],
                        help='Depth image rotation (degrees clockwise)')
    parser.add_argument('--n-samples', type=int, default=1024,
                        help='Number of points to sample from point cloud')
    parser.add_argument('--no-robot', action='store_true',
                        help='Run without robot (visualization only)')
    parser.add_argument('--trials-mode', action='store_true',
                        help='Use trials mode instead of continuous mode')
    parser.add_argument('--debug-log', action='store_true',
                        help='Log all hand commands to CSV file for debugging')
    parser.add_argument('--delta-scale', type=float, default=5.0,
                        help='Scale factor to amplify predicted deltas (default: 5.0)')

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

    # Load calibration
    calib = load_calib(args.calib_file)
    if args.calib_file and calib is not None:
        logging.info(f'Loaded calibration from {args.calib_file}')

    # Initialize robot interface
    robot_interface = None
    if not args.no_robot:
        if ORCA_HAND_AVAILABLE:
            try:
                robot_interface = OrcaHandInterface(args.hand_model_path, log_commands=args.debug_log)
                logging.info(f"Robot interface created: {robot_interface}")
            except Exception as e:
                logging.error(f"Failed to initialize OrcaHand: {e}")
                logging.info("Continuing without robot control")
        else:
            logging.warning("OrcaHand not available - running visualization only")
    else:
        logging.info("--no-robot flag set, skipping robot initialization")

    # Config
    config = {
        'K': 6,
        'n_samples': args.n_samples,
        'fx': args.fx,
        'fy': args.fy,
        'cx': args.cx,
        'cy': args.cy,
        'depth_rotation': args.depth_rotation,
        'min_object_size_xy': 0.015,
        'max_object_size_xy': 0.25,
    }

    # Initialize tester
    logging.info(f"Creating SafeGraspingTest with robot_interface={robot_interface}")
    tester = SafeGraspingTest(
        checkpoint_path=args.checkpoint,
        robot_interface=robot_interface,
        config=config,
        calib=calib,
        delta_scale=args.delta_scale
    )
    logging.info(f"Tester created, tester.robot={tester.robot}, delta_scale={args.delta_scale}")

    # Move robot to zero position at startup
    if robot_interface:
        logging.info("Moving robot to zero position...")
        robot_interface.move_to_zero_position(duration=2.0)

    # Open serial port
    try:
        ser = serial.Serial(args.port, args.baud, timeout=0.2)
        logging.info(f'Opened serial port {args.port}')
    except Exception as e:
        logging.error(f'Failed to open serial port {args.port}: {e}')
        return

    # Configure sensor
    try:
        ser.reset_input_buffer()
        ser.reset_output_buffer()
        ser.write(b'AT+DISP=2\r')
        time.sleep(0.1)
        ser.write(b'AT+FPS=19\r')
        time.sleep(0.1)
        _ = ser.read(256)
        logging.info('Sensor configured for USB streaming')
    except Exception as e:
        logging.warning(f'Failed to configure sensor: {e}')

    time.sleep(0.2)

    try:
        if args.trials_mode:
            # Run test session with trials
            results = tester.run_test_session(ser, n_trials=args.n_trials)
        else:
            # Run continuous mode (default)
            tester.run_continuous(ser)
    finally:
        ser.close()
        if robot_interface:
            robot_interface.disconnect()


if __name__ == '__main__':
    main()
