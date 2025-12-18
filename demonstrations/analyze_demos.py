#!/usr/bin/env python3
"""
Analyze demonstration folders containing .npy files.

Each demo folder (e.g., demo_0006/) should contain:
- avg_dist.npy
- diameter.npy
- joint_positions.npy
- object_points.npy
- timestamp.npy

This script scans all demo folders, loads the data, computes statistics,
and outputs a summary CSV and optional plots.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Any


def load_demo_data(demo_path: Path) -> Dict[str, Any]:
    """Load all .npy files from a demo folder (supports .npy, .npz, and frame_* subdirs)."""
    data = {}
    
    # Expected files
    files = {
        'avg_dist': 'avg_dist.npy',
        'diameter': 'diameter.npy',
        'joint_positions': 'joint_positions.npy',
        'object_points': 'object_points.npy',
        'timestamp': 'timestamp.npy'
    }
    
    # First check if files are directly in demo folder
    all_exist_flat = all((demo_path / fn).exists() for fn in files.values())
    
    if all_exist_flat:
        # Flat structure: demo_*/filename.npy
        for key, filename in files.items():
            filepath = demo_path / filename
            try:
                arr = np.load(filepath, allow_pickle=True)
                data[key] = arr
            except Exception as e:
                print(f"Warning: Failed to load {filepath}: {e}", file=sys.stderr)
                data[key] = None
    else:
        # Check for .npz files (zipped numpy archives)
        npz_files = list(demo_path.glob("frame_*.npz"))
        
        if npz_files:
            # Load from .npz files
            frame_data = {key: [] for key in files.keys()}
            
            for npz_file in sorted(npz_files):
                try:
                    with np.load(npz_file, allow_pickle=True) as npz:
                        for key in files.keys():
                            if key in npz:
                                frame_data[key].append(npz[key])
                except Exception as e:
                    print(f"Warning: Failed to load {npz_file}: {e}", file=sys.stderr)
            
            # Aggregate frames
            for key in files.keys():
                if frame_data[key]:
                    try:
                        if all(isinstance(x, np.ndarray) and x.dtype != object for x in frame_data[key]):
                            data[key] = np.array(frame_data[key])
                        else:
                            data[key] = frame_data[key]
                    except Exception:
                        data[key] = frame_data[key]
                else:
                    data[key] = None
        else:
            # Nested structure: demo_*/frame_*/filename.npy
            # Find all frame_* subdirectories
            frame_dirs = sorted([p for p in demo_path.glob("frame_*") if p.is_dir()])
            
            if frame_dirs:
                # Load data from all frames and aggregate
                frame_data = {key: [] for key in files.keys()}
                
                for frame_dir in frame_dirs:
                    for key, filename in files.items():
                        filepath = frame_dir / filename
                        if filepath.exists():
                            try:
                                arr = np.load(filepath, allow_pickle=True)
                                frame_data[key].append(arr)
                            except Exception as e:
                                print(f"Warning: Failed to load {filepath}: {e}", file=sys.stderr)
                
                # Aggregate frames (stack arrays when possible)
                for key in files.keys():
                    if frame_data[key]:
                        # Try to stack if all are numeric arrays with same shape
                        try:
                            if all(isinstance(x, np.ndarray) and x.dtype != object for x in frame_data[key]):
                                data[key] = np.array(frame_data[key])
                            else:
                                # Store as list if can't stack
                                data[key] = frame_data[key]
                        except Exception:
                            data[key] = frame_data[key]
                    else:
                        data[key] = None
            else:
                # No files found
                for key in files.keys():
                    data[key] = None
    
    return data


def analyze_demo(demo_name: str, data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute statistics for a single demo."""
    stats = {'demo_name': demo_name}
    
    # Analyze avg_dist
    if data['avg_dist'] is not None:
        arr = data['avg_dist']
        # Handle list of scalars/arrays (from multiple frames)
        if isinstance(arr, list):
            values = []
            for a in arr:
                if np.ndim(a) == 0:
                    values.append(float(a))
                else:
                    values.extend(np.atleast_1d(a).flatten())
            arr = np.array(values)
        else:
            arr = np.atleast_1d(arr)
        stats['avg_dist_mean'] = float(np.mean(arr)) if arr.size > 0 else None
        stats['avg_dist_std'] = float(np.std(arr)) if arr.size > 0 else None
        stats['avg_dist_min'] = float(np.min(arr)) if arr.size > 0 else None
        stats['avg_dist_max'] = float(np.max(arr)) if arr.size > 0 else None
        stats['avg_dist_frames'] = len(data['avg_dist']) if isinstance(data['avg_dist'], list) else 1
    else:
        stats['avg_dist_mean'] = None
        stats['avg_dist_std'] = None
        stats['avg_dist_min'] = None
        stats['avg_dist_max'] = None
        stats['avg_dist_frames'] = 0
    
    # Analyze diameter
    if data['diameter'] is not None:
        arr = data['diameter']
        if isinstance(arr, list):
            values = []
            for a in arr:
                if np.ndim(a) == 0:
                    values.append(float(a))
                else:
                    values.extend(np.atleast_1d(a).flatten())
            arr = np.array(values)
        else:
            arr = np.atleast_1d(arr)
        stats['diameter_mean'] = float(np.mean(arr)) if arr.size > 0 else None
        stats['diameter_std'] = float(np.std(arr)) if arr.size > 0 else None
        stats['diameter_min'] = float(np.min(arr)) if arr.size > 0 else None
        stats['diameter_max'] = float(np.max(arr)) if arr.size > 0 else None
        stats['diameter_frames'] = len(data['diameter']) if isinstance(data['diameter'], list) else 1
    else:
        stats['diameter_mean'] = None
        stats['diameter_std'] = None
        stats['diameter_min'] = None
        stats['diameter_max'] = None
        stats['diameter_frames'] = 0
    
    # Analyze joint_positions - extract dict values into individual columns
    if data['joint_positions'] is not None:
        arr = data['joint_positions']
        num_frames = len(arr) if isinstance(arr, list) else 1
        
        # Sample first item to understand structure
        sample = arr[0] if isinstance(arr, list) else arr
        
        # Handle 0-d object arrays (dict)
        if hasattr(sample, 'ndim') and sample.ndim == 0:
            val = sample.item() if hasattr(sample, 'item') else sample
            if isinstance(val, dict):
                # Expand dict keys into individual columns
                for key, value in val.items():
                    stats[f'joint_{key}'] = float(value) if isinstance(value, (int, float, np.number)) else value
                stats['joint_positions_num_keys'] = len(val)
            else:
                stats['joint_positions_num_keys'] = 0
        else:
            stats['joint_positions_num_keys'] = 0
        stats['joint_positions_frames'] = num_frames
    else:
        stats['joint_positions_num_keys'] = 0
        stats['joint_positions_frames'] = 0
    
    # Analyze object_points
    if data['object_points'] is not None:
        arr = data['object_points']
        if isinstance(arr, list):
            # Concatenate all frames
            try:
                arr = np.concatenate([np.atleast_2d(a) for a in arr], axis=0)
            except Exception:
                arr = arr[0]  # fallback to first frame
        arr = np.asarray(arr)
        stats['object_points_shape'] = str(arr.shape)
        stats['object_points_dtype'] = str(arr.dtype)
        stats['object_points_num_points'] = int(arr.shape[0]) if arr.ndim > 0 else 0
        stats['object_points_frames'] = len(data['object_points']) if isinstance(data['object_points'], list) else 1
        if arr.size > 0 and np.issubdtype(arr.dtype, np.number):
            stats['object_points_mean'] = float(np.mean(arr))
            stats['object_points_std'] = float(np.std(arr))
        else:
            stats['object_points_mean'] = None
            stats['object_points_std'] = None
    else:
        stats['object_points_shape'] = None
        stats['object_points_dtype'] = None
        stats['object_points_num_points'] = None
        stats['object_points_mean'] = None
        stats['object_points_std'] = None
        stats['object_points_frames'] = 0
    
    # Analyze timestamp
    if data['timestamp'] is not None:
        arr = data['timestamp']
        if isinstance(arr, list):
            values = []
            for a in arr:
                if np.ndim(a) == 0:
                    values.append(float(a))
                else:
                    values.extend(np.atleast_1d(a).flatten())
            arr = np.array(values)
        else:
            arr = np.atleast_1d(arr)
        stats['timestamp_frames'] = len(data['timestamp']) if isinstance(data['timestamp'], list) else 1
        if arr.size > 0:
            stats['timestamp_start'] = float(np.min(arr))
            stats['timestamp_end'] = float(np.max(arr))
            stats['timestamp_duration'] = float(np.max(arr) - np.min(arr))
        else:
            stats['timestamp_start'] = None
            stats['timestamp_end'] = None
            stats['timestamp_duration'] = None
    else:
        stats['timestamp_start'] = None
        stats['timestamp_end'] = None
        stats['timestamp_duration'] = None
        stats['timestamp_frames'] = 0
    
    return stats


def find_demo_folders(root_path: Path, pattern: str = "demo_*") -> List[Path]:
    """Find all demo folders matching the pattern."""
    return sorted([p for p in root_path.glob(pattern) if p.is_dir()])


def main():
    parser = argparse.ArgumentParser(description="Analyze demonstration folders containing .npy files")
    parser.add_argument("root", nargs="?", default=".", help="Root directory containing demo folders (default: current directory)")
    parser.add_argument("-o", "--output", default="demo_analysis.csv", help="Output CSV file (default: demo_analysis.csv)")
    parser.add_argument("-p", "--pattern", default="demo_*", help="Pattern to match demo folders (default: demo_*)")
    parser.add_argument("--plot", action="store_true", help="Generate plots (requires matplotlib)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    root_path = Path(args.root).resolve()
    if not root_path.exists():
        print(f"Error: Root path does not exist: {root_path}", file=sys.stderr)
        sys.exit(1)
    
    # Find demo folders
    demo_folders = find_demo_folders(root_path, args.pattern)
    
    if not demo_folders:
        print(f"No demo folders found matching pattern '{args.pattern}' in {root_path}", file=sys.stderr)
        sys.exit(1)
    
    print(f"Found {len(demo_folders)} demo folders")
    
    # Analyze each demo
    all_stats = []
    for demo_path in demo_folders:
        demo_name = demo_path.name
        if args.verbose:
            print(f"Analyzing {demo_name}...")
        
        data = load_demo_data(demo_path)
        stats = analyze_demo(demo_name, data)
        all_stats.append(stats)
    
    # Create DataFrame
    df = pd.DataFrame(all_stats)
    
    # Save to CSV
    df.to_csv(args.output, index=False)
    print(f"Saved analysis to {args.output}")
    
    # Print summary
    print("\n=== Summary ===")
    print(f"Total demos: {len(df)}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Optional plotting
    if args.plot:
        try:
            import matplotlib.pyplot as plt
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle('Demo Analysis Summary', fontsize=16)
            
            # Plot avg_dist stats
            if 'avg_dist_mean' in df.columns and not df['avg_dist_mean'].isna().all():
                ax = axes[0, 0]
                df_valid = df.dropna(subset=['avg_dist_mean'])
                ax.bar(df_valid['demo_name'], df_valid['avg_dist_mean'], color='steelblue')
                ax.set_title('Average Distance (Mean)', fontsize=12)
                ax.set_xlabel('Demo', fontsize=10)
                ax.set_ylabel('Mean Distance', fontsize=10)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(axis='y', alpha=0.3)
            
            # Plot diameter stats
            if 'diameter_mean' in df.columns and not df['diameter_mean'].isna().all():
                ax = axes[0, 1]
                df_valid = df.dropna(subset=['diameter_mean'])
                ax.bar(df_valid['demo_name'], df_valid['diameter_mean'], color='coral')
                ax.set_title('Diameter (Mean)', fontsize=12)
                ax.set_xlabel('Demo', fontsize=10)
                ax.set_ylabel('Mean Diameter', fontsize=10)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(axis='y', alpha=0.3)
            
            # Plot object points count
            if 'object_points_num_points' in df.columns and not df['object_points_num_points'].isna().all():
                ax = axes[1, 0]
                df_valid = df.dropna(subset=['object_points_num_points'])
                ax.bar(df_valid['demo_name'], df_valid['object_points_num_points'], color='seagreen')
                ax.set_title('Number of Object Points (Total)', fontsize=12)
                ax.set_xlabel('Demo', fontsize=10)
                ax.set_ylabel('Count', fontsize=10)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(axis='y', alpha=0.3)
            
            # Plot timestamp duration
            if 'timestamp_duration' in df.columns and not df['timestamp_duration'].isna().all():
                ax = axes[1, 1]
                df_valid = df.dropna(subset=['timestamp_duration'])
                ax.bar(df_valid['demo_name'], df_valid['timestamp_duration'], color='mediumpurple')
                ax.set_title('Timestamp Duration (seconds)', fontsize=12)
                ax.set_xlabel('Demo', fontsize=10)
                ax.set_ylabel('Duration (s)', fontsize=10)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(axis='y', alpha=0.3)
            
            plt.tight_layout()
            plot_file = args.output.replace('.csv', '_plots.png')
            plt.savefig(plot_file, dpi=150, bbox_inches='tight')
            print(f"Saved plots to {plot_file}")
            plt.close()
            
        except ImportError:
            print("Warning: matplotlib not available, skipping plots", file=sys.stderr)
        except Exception as e:
            print(f"Warning: Failed to generate plots: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
