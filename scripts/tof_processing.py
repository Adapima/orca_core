#!/usr/bin/env python3
"""
TOF processing library (non-ROS).

Provides functions to process depth images or point clouds produced by the MaixSense
TOF sensor. Built from the logic in `object_shape_detector_simple.py` but without ROS.

Functions:
- process_depth_image(depth_raw, calib_coefs, fx, fy, cx, cy, params) -> dict
- process_point_cloud(points, params) -> dict

The result dict contains summary values (center_raw, center_m, mean_m, std_m,
valid_count, sample_point (x,y,z), bbox, size, cup_diameter_mm, etc.).
"""
from __future__ import annotations
import numpy as np
import cv2
from collections import deque
from typing import Dict, Any, Tuple, Optional

try:
    from sklearn.cluster import DBSCAN
except Exception:
    DBSCAN = None

try:
    from scipy.spatial import KDTree
except Exception:
    KDTree = None

from tof_main_host import raw_depth_to_meters


def build_pointcloud_from_depth(depth_m: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> Tuple[np.ndarray, Dict[Tuple[int,int], Tuple[float,float,float]]]:
    """Convert depth image in meters to Nx3 point cloud and a mapping of pixel->3D point.

    Vectorized implementation for 10-50x speedup over pure Python loops.
    """
    h, w = depth_m.shape

    # Create coordinate grids (v=row, u=col)
    v, u = np.mgrid[0:h, 0:w]

    # Mask valid pixels: positive, finite depth values
    valid = (depth_m > 0) & np.isfinite(depth_m)

    if not np.any(valid):
        return np.zeros((0, 3), dtype=np.float32), {}

    # Extract valid coordinates and depth values
    z = depth_m[valid].astype(np.float32)
    u_valid = u[valid].astype(np.float32)
    v_valid = v[valid].astype(np.float32)

    # Vectorized 3D point computation
    x = (u_valid - cx) * z / fx
    y = (v_valid - cy) * z / fy

    # Stack into Nx3 array
    points = np.stack([x, y, z], axis=1)

    # Build mapping: (row, col) -> (x, y, z)
    valid_rows, valid_cols = np.where(valid)
    mapping = {(int(r), int(c)): (float(points[i, 0]), float(points[i, 1]), float(points[i, 2]))
               for i, (r, c) in enumerate(zip(valid_rows, valid_cols))}

    return points, mapping


def sobel_edges_from_depth(depth_m: np.ndarray, edge_threshold: float = None) -> np.ndarray:
    """Return boolean edge mask using Sobel on normalized depth image.

    If `edge_threshold` (in meters) is provided, scale it relative to the
    normalized image range similar to the ROS node behavior.
    """
    depth = np.array(depth_m, dtype=np.float32)
    depth[np.isinf(depth)] = 0
    if depth.max() == 0:
        return np.zeros_like(depth, dtype=bool)
    depth_norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    depth_blurred = cv2.GaussianBlur(depth_norm, (5,5), 0)
    sobelx = cv2.Sobel(depth_blurred, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(depth_blurred, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.sqrt(sobelx**2 + sobely**2)

    if edge_threshold is not None:
        try:
            max_depth = np.max(depth)
            if max_depth <= 0 or np.isinf(max_depth) or np.isnan(max_depth):
                # fallback
                thresh = np.median(grad) * 1.5
            else:
                # scale threshold (meters) to 0-255 gradient range
                edge_threshold_scaled = (edge_threshold / float(max_depth)) * 255.0
                thresh = edge_threshold_scaled
        except Exception:
            thresh = np.median(grad) * 1.5
    else:
        # simple threshold: median-based heuristic
        thresh = np.median(grad) * 1.5

    edges = grad > thresh
    # close small holes
    kernel = np.ones((3,3), np.uint8)
    edges = cv2.morphologyEx(edges.astype(np.uint8), cv2.MORPH_CLOSE, kernel).astype(bool)
    return edges


def region_grow_until_edge(depth_m: np.ndarray, edges: np.ndarray, seed_r: int, seed_c: int) -> list:
    h, w = depth_m.shape
    visited = np.zeros((h,w), dtype=bool)
    q = deque([(seed_r, seed_c)])
    out = []
    while q:
        r,c = q.popleft()
        if visited[r,c] or edges[r,c]:
            continue
        if depth_m[r,c] <= 0 or np.isinf(depth_m[r,c]) or np.isnan(depth_m[r,c]):
            continue
        visited[r,c] = True
        out.append((r,c))
        for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
            nr, nc = r+dr, c+dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr,nc] and not edges[nr,nc]:
                q.append((nr,nc))
    return out


def apply_dbscan(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    if DBSCAN is None:
        return points
    if len(points) < min_samples:
        return points
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(points)
    valid = labels >= 0
    if not np.any(valid):
        return points
    # keep largest cluster
    uniq, counts = np.unique(labels[valid], return_counts=True)
    main = uniq[np.argmax(counts)]
    return points[labels == main]


def remove_background_density(points: np.ndarray, y_tolerance: float=0.02, y_offset: float=0.0) -> np.ndarray:
    if len(points) == 0:
        return points
    y = points[:,1]
    hist, bins = np.histogram(y, bins=50)
    peak = np.argmax(hist)
    background_y = (bins[peak] + bins[peak+1]) / 2.0 + y_offset
    mask = np.abs(y - background_y) > y_tolerance
    return points[mask]


def remove_statistical_outliers(points: np.ndarray, k: int = 20, std_ratio: float = 1.0) -> np.ndarray:
    if KDTree is None or len(points) < k+1:
        return points
    tree = KDTree(points)
    means = []
    for p in points:
        dists, _ = tree.query(p, k=k+1)
        means.append(np.mean(dists[1:]))
    means = np.array(means)
    gm = means.mean()
    gs = means.std()
    mask = means <= (gm + std_ratio * gs)
    return points[mask]


def compute_properties(object_points: np.ndarray) -> Dict[str, Any]:
    if object_points is None or len(object_points) == 0:
        return {}
    dists = np.sqrt(np.sum(object_points**2, axis=1))
    avg = float(dists.mean())
    mn = float(dists.min())
    mx = float(dists.max())
    min_coords = object_points.min(axis=0)
    max_coords = object_points.max(axis=0)
    center = (min_coords + max_coords) / 2.0
    size = max_coords - min_coords
    # cup diameter heuristic using X width (size[0]) and Z arc height (size[2]/2)
    w = size[0] * 1000.0
    h = (size[2] / 2.0) * 1000.0
    cup_diameter_mm = None
    if h > 0:
        R = (h**2 + (w/2.0)**2) / (2.0 * h)
        cup_diameter_mm = 2.0 * R
    return {
        'avg_m': avg,
        'min_m': mn,
        'max_m': mx,
        'center_xyz': center.tolist(),
        'size_m': size.tolist(),
        'cup_diameter_mm': cup_diameter_mm,
        'count': int(len(object_points))
    }


def process_depth_image(depth_raw: np.ndarray,
                        calib_coefs=None,
                        fx: float = 226.5,
                        fy: float = 227.8,
                        cx: float = 163.7,
                        cy: float = 123.3,
                        params: Optional[Dict[str,Any]] = None) -> Dict[str,Any]:
    """High-level processing of a raw depth image.

    depth_raw: 2D numpy array (uint8 or uint16) as read from payload_to_depth
    calib_coefs: global or per-pixel coefficients to convert raw->meters (np.polyval format or per-pixel coefs)
    params: dict of processing options (keys used below)
    """
    if params is None:
        params = {}
    # convert raw to meters, or accept input already in meters
    if params.get('input_in_meters', False):
        depth_m = np.array(depth_raw, dtype=np.float32)
    else:
        depth_m = raw_depth_to_meters(depth_raw, calib_coefs)

    # build point cloud mapping
    pts, mapping = build_pointcloud_from_depth(depth_m, fx, fy, cx, cy)

    # edge detection
    edges = sobel_edges_from_depth(depth_m)

    # seed: pick closest non-edge
    valid_mask = (depth_m > 0) & (~edges) & (~np.isinf(depth_m))
    if not np.any(valid_mask):
        return {}
    masked = np.where(valid_mask, depth_m, np.inf)
    seed_idx = np.unravel_index(np.argmin(masked), depth_m.shape)

    if params.get('use_region_growing', True):
        pixels = region_grow_until_edge(depth_m, edges, seed_idx[0], seed_idx[1])
    else:
        # distance threshold approach
        min_d = np.min(depth_m[valid_mask])
        thresh = params.get('distance_threshold', 0.15)
        mask = (depth_m < (min_d + thresh)) & valid_mask
        pixels = [(r,c) for r in range(depth_m.shape[0]) for c in range(depth_m.shape[1]) if mask[r,c]]

    object_pts = []
    for (r,c) in pixels:
        if (r,c) in mapping:
            object_pts.append(mapping[(r,c)])
    if len(object_pts) == 0:
        return {}
    object_pts = np.array(object_pts, dtype=np.float32)

    # optional pipeline steps
    if params.get('remove_background', True):
        object_pts = remove_background_density(object_pts,
                                               y_tolerance=params.get('background_y_tolerance',0.02),
                                               y_offset=params.get('background_y_offset',0.0))
    if params.get('use_clustering', False):
        object_pts = apply_dbscan(object_pts, eps=params.get('cluster_tolerance',0.005), min_samples=params.get('cluster_min_samples',20))
    if params.get('use_clustering_after_density', False):
        object_pts = apply_dbscan(object_pts, eps=params.get('cluster_tolerance',0.005), min_samples=params.get('cluster_min_samples',20))
    if params.get('remove_outliers', False):
        object_pts = remove_statistical_outliers(object_pts, k=params.get('outlier_neighbors',20), std_ratio=params.get('outlier_std_ratio',1.0))

    props = compute_properties(object_pts)

    # center raw and calibrated
    h,w = depth_raw.shape
    cy_idx, cx_idx = h//2, w//2
    center_raw = float(depth_raw[cy_idx, cx_idx])
    center_m = float(depth_m[cy_idx, cx_idx]) if depth_m[cy_idx, cx_idx] > 0 else None

    out = {
        'center_raw': center_raw,
        'center_m': center_m,
        'valid_count': int(props.get('count', 0)),
        'avg_m': props.get('avg_m'),
        'min_m': props.get('min_m'),
        'max_m': props.get('max_m'),
        'center_xyz': props.get('center_xyz'),
        'size_m': props.get('size_m'),
        'cup_diameter_mm': props.get('cup_diameter_mm')
    }
    return out


def process_point_cloud(points: np.ndarray, params: Optional[Dict[str,Any]] = None) -> Dict[str,Any]:
    """Process an Nx3 point cloud (assumed meters)."""
    if params is None:
        params = {}
    pts = points.copy()
    if params.get('remove_background', True):
        pts = remove_background_density(pts, y_tolerance=params.get('background_y_tolerance',0.02), y_offset=params.get('background_y_offset',0.0))
    if params.get('use_clustering', False):
        pts = apply_dbscan(pts, eps=params.get('cluster_tolerance',0.005), min_samples=params.get('cluster_min_samples',20))
    if params.get('remove_outliers', False):
        pts = remove_statistical_outliers(pts, k=params.get('outlier_neighbors',20), std_ratio=params.get('outlier_std_ratio',1.0))
    props = compute_properties(pts)
    return props
