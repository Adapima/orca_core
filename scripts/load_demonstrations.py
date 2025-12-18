#!/usr/bin/env python3
"""
Utility to load recorded demonstrations from a demonstrations directory.

Features:
- List available demo directories
- Load single demo by id
- Summary of metadata across demos
- Export per-frame CSV with fields: demo_id, frame_idx, timestamp, num_points, diameter, avg_dist, joint_names

Usage examples:
  python3 scripts/load_demonstrations.py --list --dir ./demonstrations
  python3 scripts/load_demonstrations.py --demo 0 --dir ./demonstrations --summary
  python3 scripts/load_demonstrations.py --demo 0 --dir ./demonstrations --export-csv demo0.csv

"""

import argparse
from pathlib import Path
import json
import numpy as np
import csv
import sys
from typing import Dict, Any, List, Tuple


def list_demos(output_dir: Path) -> List[Path]:
    """Return sorted list of demo directories inside output_dir."""
    if not output_dir.exists():
        return []
    demos = [p for p in output_dir.iterdir() if p.is_dir() and p.name.startswith('demo_')]
    # sort by numeric id
    def demo_id(p: Path) -> int:
        parts = p.name.split('_')
        try:
            return int(parts[1])
        except Exception:
            return 0
    return sorted(demos, key=demo_id)


def load_metadata(demo_dir: Path) -> Dict[str, Any]:
    """Load metadata.json from a demo directory and return as dict."""
    md_file = demo_dir / 'metadata.json'
    if not md_file.exists():
        raise FileNotFoundError(f"No metadata.json in {demo_dir}")
    with open(md_file, 'r') as f:
        md = json.load(f)
    return md


def load_frame(demo_dir: Path, frame_idx: int) -> Dict[str, Any]:
    """Load a single frame NPZ into a dict."""
    frame_file = demo_dir / f"frame_{frame_idx:04d}.npz"
    if not frame_file.exists():
        raise FileNotFoundError(f"Frame file not found: {frame_file}")
    data = np.load(frame_file, allow_pickle=True)
    # npz file may contain many arrays: timestamp, object_points, joint_positions, diameter, avg_dist
    # timestamp
    timestamp = float(data['timestamp']) if 'timestamp' in data else None
    # object_points
    object_points = data['object_points'] if 'object_points' in data else None
    # joint_positions may be stored as object-encoded dict
    joint_positions_raw = data['joint_positions'] if 'joint_positions' in data else None
    joint_positions = {}
    if joint_positions_raw is not None:
        try:
            if isinstance(joint_positions_raw, np.ndarray):
                if joint_positions_raw.shape == ():
                    jp = joint_positions_raw.item()
                    joint_positions = jp if isinstance(jp, dict) else (jp.tolist() if hasattr(jp, 'tolist') else {})
                else:
                    # shape > 0, try tolist()
                    joint_positions = joint_positions_raw.tolist()
            elif isinstance(joint_positions_raw, dict):
                joint_positions = joint_positions_raw
            else:
                joint_positions = {}
        except Exception:
            joint_positions = {}

    frame_data = {
        'timestamp': timestamp,
        'object_points': object_points,
        'joint_positions': joint_positions,
        'diameter': float(data['diameter']) if 'diameter' in data else None,
        'avg_dist': float(data['avg_dist']) if 'avg_dist' in data else None,
    }
    return frame_data


def load_demo(demo_dir: Path) -> Dict[str, Any]:
    """Load demo metadata and frames and return a dict.

    Returns {
        'metadata': {...},
        'frames': [frame_data, ...]
    }
    """
    md = load_metadata(demo_dir)
    num_frames = md.get('num_frames', 0)
    frames = []
    for i in range(num_frames):
        try:
            frames.append(load_frame(demo_dir, i))
        except FileNotFoundError:
            # skip missing frames but keep metadata
            continue
    return {
        'metadata': md,
        'frames': frames
    }


def demo_summary(demo_data: Dict[str, Any]) -> Dict[str, Any]:
    """Compute a brief summary of a loaded demo (averages, counts).

    Returns a dict with values like average diameter, average avg_dist, num_frames.
    """
    md = demo_data['metadata']
    frames = demo_data['frames']
    num_frames = len(frames)
    avg_diameter = None
    avg_avg_dist = None
    if num_frames > 0:
        diameters = [f['diameter'] for f in frames if f.get('diameter') is not None]
        avg_diameter = float(np.mean(diameters)) if len(diameters) > 0 else None
        avg_dists = [f['avg_dist'] for f in frames if f.get('avg_dist') is not None]
        avg_avg_dist = float(np.mean(avg_dists)) if len(avg_dists) > 0 else None
    return {
        'demo_id': md.get('demo_id'),
        'duration': md.get('duration'),
        'num_frames': num_frames,
        'avg_diameter': avg_diameter,
        'avg_avg_dist': avg_avg_dist,
    }


def export_demo_csv(demo_dir: Path, out_file: Path) -> None:
    """Export frame-level CSV for a demo with some columns."""
    demo = load_demo(demo_dir)
    frames = demo['frames']
    with open(out_file, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['demo_id', 'frame_idx', 'timestamp', 'num_points', 'diameter_mm', 'avg_dist_m'])
        for idx, f in enumerate(frames):
            num_points = f['object_points'].shape[0] if (f['object_points'] is not None and hasattr(f['object_points'], 'shape')) else ''
            writer.writerow([
                demo['metadata'].get('demo_id'), idx,
                f.get('timestamp'), num_points, f.get('diameter'), f.get('avg_dist')
            ])


def main(argv: List[str] = sys.argv[1:]):
    p = argparse.ArgumentParser(description='Load recorded demonstrations and optionally summarize or export.')
    p.add_argument('--dir', '-d', default='./demonstrations', help='Demonstrations directory')
    p.add_argument('--list', action='store_true', help='List demos')
    p.add_argument('--demo', type=int, help='Load demo id')
    p.add_argument('--summary', action='store_true', help='Print summary for demo(s)')
    p.add_argument('--export-csv', type=str, help='Export demo frame info to CSV')
    p.add_argument('--dump-frames', action='store_true', help='Dump all frame data to JSON/NPZ files for the selected demo')
    p.add_argument('--dump-dir', type=str, help='Directory to write dumped frames (default: demo_<id>_frames)')
    p.add_argument('--dump-format', type=str, default='json', choices=['json', 'npz'], help='Format to dump frames (json or npz)')
    p.add_argument('--include-points', action='store_true', help='Include full point clouds when dumping frames (JSON may get large)')

    args = p.parse_args(argv)

    output_dir = Path(args.dir)
    if not output_dir.exists():
        print(f"Output directory not found: {output_dir}")
        return 1

    demos = list_demos(output_dir)
    if args.list:
        print("Available demos:")
        for d in demos:
            try:
                md = load_metadata(d)
                print(f" - {d.name}: id={md.get('demo_id')} frames={md.get('num_frames')} success={md.get('success')} start={md.get('date')}")
            except Exception as e:
                print(f" - {d.name}: ERROR reading metadata: {e}")
        return 0

    if args.demo is not None:
        demo_name = f"demo_{args.demo:04d}"
        demo_dir = output_dir / demo_name
        if not demo_dir.exists():
            print(f"Demo not found: {demo_dir}")
            return 1
        demo_data = load_demo(demo_dir)
        if args.summary:
            s = demo_summary(demo_data)
            print(json.dumps(s, indent=2))
        # export CSV
        if args.export_csv:
            export_demo_csv(demo_dir, Path(args.export_csv))
            print(f"Exported CSV to {args.export_csv}")
        if args.dump_frames:
            target_dir = Path(args.dump_dir) if args.dump_dir else (demo_dir.parent / f"{demo_dir.name}_frames")
            dump_frames(demo_dir, target_dir, fmt=args.dump_format, include_points=args.include_points)
            print(f"Dumped frames to {target_dir} as {args.dump_format}")
        return 0

    # If no demo specified, print a total summary
    if args.summary:
        total = []
        for d in demos:
            try:
                demo_data = load_demo(d)
                total.append(demo_summary(demo_data))
            except Exception:
                continue
        print(json.dumps(total, indent=2))
        return 0

    p.print_help()
    return 0


def frame_to_serializable(frame: Dict[str, Any], include_points: bool = False) -> Dict[str, Any]:
    """Convert frame data to JSON-serializable dict.

    Args:
        frame: frame dict as returned by load_frame
        include_points: if True, include full object_points as list-of-lists
    """
    serial = {
        'timestamp': float(frame.get('timestamp')) if frame.get('timestamp') is not None else None,
        'num_points': int(frame['object_points'].shape[0]) if (frame.get('object_points') is not None and hasattr(frame['object_points'], 'shape')) else 0,
        'diameter': float(frame.get('diameter')) if frame.get('diameter') is not None else None,
        'avg_dist': float(frame.get('avg_dist')) if frame.get('avg_dist') is not None else None,
    }
    # joint positions: ensure inner values are floats
    jp = frame.get('joint_positions') or {}
    jp_serial = {}
    if isinstance(jp, dict):
        for k, v in jp.items():
            try:
                jp_serial[k] = float(v)
            except Exception:
                try:
                    # maybe array-like
                    jp_serial[k] = float(np.asarray(v).item())
                except Exception:
                    jp_serial[k] = v
    else:
        # fallback: try to convert to dict or list
        try:
            tmp = dict(jp)
            for k, v in tmp.items():
                try:
                    jp_serial[k] = float(v)
                except Exception:
                    jp_serial[k] = v
        except Exception:
            jp_serial = jp
    serial['joint_positions'] = jp_serial
    if include_points and frame.get('object_points') is not None:
        try:
            serial['object_points'] = frame['object_points'].tolist()
        except Exception:
            serial['object_points'] = None
    return serial


def dump_frames(demo_dir: Path, target_dir: Path, fmt: str = 'json', include_points: bool = False) -> None:
    """Dump frame-level data for a demo to the target directory.

    fmt: one of 'json' or 'npz'
    include_points: include object_points (json may get very large)
    """
    demo = load_demo(demo_dir)
    frames = demo['frames']
    target_dir.mkdir(parents=True, exist_ok=True)
    if fmt == 'json':
        for idx, f in enumerate(frames):
            out_file = target_dir / f"frame_{idx:04d}.json"
            serial = frame_to_serializable(f, include_points=include_points)
            with open(out_file, 'w') as of:
                json.dump(serial, of, indent=2)
    elif fmt == 'npz':
        # Copy original NPZs into target dir
        for idx in range(len(frames)):
            src = demo_dir / f"frame_{idx:04d}.npz"
            dst = target_dir / f"frame_{idx:04d}.npz"
            if src.exists():
                # simple copy without loading into memory
                try:
                    import shutil
                    shutil.copy2(src, dst)
                except Exception:
                    # fallback to load and re-save
                    data = np.load(src, allow_pickle=True)
                    np.savez_compressed(dst, **{k: data[k] for k in data.files})
    else:
        raise ValueError(f"Unknown format: {fmt}")


if __name__ == '__main__':
    raise SystemExit(main())
