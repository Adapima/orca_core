"""
Training script using a pretrained PointNet++ encoder for grasping policy.
Uses transfer learning: freeze pretrained encoder, only train task-specific layers.

This is based on training_delta.py but uses a pretrained PointNet++ model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
import json
import ast
import math
import yaml
import sys

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

# Add PointNet++ repository to path
POINTNET2_PATH = Path(__file__).parent.parent.parent.parent.parent / 'Pointnet_Pointnet2_pytorch'
if POINTNET2_PATH.exists():
    sys.path.insert(0, str(POINTNET2_PATH / 'models'))
    print(f"Added PointNet++ path: {POINTNET2_PATH / 'models'}")


# ============================================================================
# PointNet++ Implementation (from yanx27/Pointnet_Pointnet2_pytorch)
# ============================================================================

def square_distance(src, dst):
    """Calculate Euclid distance between each two points."""
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def index_points(points, idx):
    """Index points by given indices."""
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def farthest_point_sample(xyz, npoint):
    """Farthest point sampling."""
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    return centroids


def query_ball_point(radius, nsample, xyz, new_xyz):
    """Query ball point."""
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    return group_idx


def sample_and_group(npoint, radius, nsample, xyz, points):
    """Sample and group operation."""
    B, N, C = xyz.shape
    S = npoint
    fps_idx = farthest_point_sample(xyz, npoint)
    new_xyz = index_points(xyz, fps_idx)
    idx = query_ball_point(radius, nsample, xyz, new_xyz)
    grouped_xyz = index_points(xyz, idx)
    grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)

    if points is not None:
        grouped_points = index_points(points, idx)
        new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
    else:
        new_points = grouped_xyz_norm
    return new_xyz, new_points


def sample_and_group_all(xyz, points):
    """Sample and group all points."""
    device = xyz.device
    B, N, C = xyz.shape
    new_xyz = torch.zeros(B, 1, C).to(device)
    grouped_xyz = xyz.view(B, 1, N, C)
    if points is not None:
        new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
    else:
        new_points = grouped_xyz
    return new_xyz, new_points


class PointNetSetAbstraction(nn.Module):
    """PointNet++ Set Abstraction layer."""
    def __init__(self, npoint, radius, nsample, in_channel, mlp, group_all):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel
        self.group_all = group_all

    def forward(self, xyz, points):
        """
        Input:
            xyz: input points position data, [B, C, N]
            points: input points data, [B, D, N]
        Return:
            new_xyz: sampled points position data, [B, C, S]
            new_points: sample points feature data, [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        if self.group_all:
            new_xyz, new_points = sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = sample_and_group(self.npoint, self.radius, self.nsample, xyz, points)

        new_points = new_points.permute(0, 3, 2, 1)  # [B, C+D, nsample, npoint]
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))

        new_points = torch.max(new_points, 2)[0]
        new_xyz = new_xyz.permute(0, 2, 1)
        return new_xyz, new_points


class PointNet2Encoder(nn.Module):
    """
    PointNet++ SSG (Single-Scale Grouping) encoder.
    Extracts 1024-dim global features from point clouds.

    This matches the architecture from yanx27/Pointnet_Pointnet2_pytorch
    """
    def __init__(self, normal_channel=False):
        super(PointNet2Encoder, self).__init__()
        in_channel = 6 if normal_channel else 3
        self.normal_channel = normal_channel

        # Set Abstraction layers (hierarchical feature learning)
        self.sa1 = PointNetSetAbstraction(
            npoint=512, radius=0.2, nsample=32,
            in_channel=in_channel, mlp=[64, 64, 128], group_all=False
        )
        self.sa2 = PointNetSetAbstraction(
            npoint=128, radius=0.4, nsample=64,
            in_channel=128 + 3, mlp=[128, 128, 256], group_all=False
        )
        self.sa3 = PointNetSetAbstraction(
            npoint=None, radius=None, nsample=None,
            in_channel=256 + 3, mlp=[256, 512, 1024], group_all=True
        )

    def forward(self, xyz):
        """
        Input:
            xyz: (B, N, 3) or (B, N, 6) if normal_channel
        Output:
            (B, 1024) global feature
        """
        B, N, C = xyz.shape

        # Transpose to (B, C, N) for the SA layers
        if self.normal_channel:
            norm = xyz[:, :, 3:].permute(0, 2, 1)  # (B, 3, N)
            xyz_coords = xyz[:, :, :3].permute(0, 2, 1)  # (B, 3, N)
        else:
            norm = None
            xyz_coords = xyz.permute(0, 2, 1)  # (B, 3, N)

        # Hierarchical point set abstraction
        l1_xyz, l1_points = self.sa1(xyz_coords, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)

        # Global feature
        x = l3_points.view(B, 1024)
        return x

    def load_pretrained(self, checkpoint_path):
        """Load pretrained weights from a PointNet++ classification checkpoint."""
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            else:
                state_dict = checkpoint

            # Filter only encoder layers (sa1, sa2, sa3)
            encoder_state = {}
            for k, v in state_dict.items():
                if k.startswith('sa1.') or k.startswith('sa2.') or k.startswith('sa3.'):
                    encoder_state[k] = v

            # Load the filtered state dict
            missing, unexpected = self.load_state_dict(encoder_state, strict=False)

            loaded_count = len(encoder_state)
            print(f"Loaded {loaded_count} pretrained encoder weights from {checkpoint_path}")
            if missing:
                print(f"  Missing keys: {len(missing)}")
            if unexpected:
                print(f"  Unexpected keys: {len(unexpected)}")

            # Print accuracy info if available
            if 'instance_acc' in checkpoint:
                print(f"  Pretrained model accuracy: {checkpoint['instance_acc']:.2f}%")

        except Exception as e:
            print(f"Warning: Could not load pretrained weights: {e}")
            print("Training encoder from scratch.")


class PretrainedGraspPolicy(nn.Module):
    """
    Grasping policy using a pretrained PointNet++ encoder.

    Transfer learning approach:
    1. Use pretrained PointNet++ encoder (optionally frozen)
    2. Add task-specific heads for joint/distance encoding
    3. Train only the task-specific layers (or fine-tune everything)

    Predicts DELTA (changes) in joint positions, not absolute positions.
    """
    def __init__(self, K=6, num_joints=17, pretrained_path=None, freeze_encoder=False):
        super().__init__()
        self.K = K
        self.num_joints = num_joints
        self.freeze_encoder = freeze_encoder
        self.encoder_dim = 1024  # PointNet++ outputs 1024-dim features

        # 1. PointNet++ encoder
        self.pointnet_encoder = PointNet2Encoder(normal_channel=False)

        # 2. Load pretrained weights if provided
        if pretrained_path is not None:
            self.pointnet_encoder.load_pretrained(pretrained_path)

        # 3. Optionally freeze encoder weights
        if freeze_encoder:
            print("Freezing PointNet++ encoder weights")
            for param in self.pointnet_encoder.parameters():
                param.requires_grad = False

        # 4. Task-specific layers (always trainable)
        self.joint_encoder = nn.Sequential(
            nn.Linear(num_joints, 64),
            nn.ReLU(),
            nn.Linear(64, 128)
        )

        self.distance_encoder = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 64)
        )

        # 5. Action prediction head
        # Input: 1024 (PointNet++) + 128 (joint) + 64 (distance)
        self.action_head = nn.Sequential(
            nn.Linear(self.encoder_dim + 128 + 64, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, K * num_joints)
        )

    def forward(self, point_cloud, current_joints, distance_features):
        """
        Args:
            point_cloud: (B, N, 3) - Point cloud in absolute coordinates
            current_joints: (B, num_joints) - Current joint positions (radians)
            distance_features: (B, 2) - [distance, diameter] normalized
        Returns:
            (B, K, num_joints) - Next K joint position DELTAS
        """
        # Encode point cloud
        if self.freeze_encoder:
            with torch.no_grad():
                pc_features = self.pointnet_encoder(point_cloud)
        else:
            pc_features = self.pointnet_encoder(point_cloud)

        # Encode other inputs
        joint_features = self.joint_encoder(current_joints)
        dist_features = self.distance_encoder(distance_features)

        # Combine all features
        combined = torch.cat([pc_features, joint_features, dist_features], dim=-1)

        # Predict action chunk
        actions = self.action_head(combined)
        actions = actions.reshape(-1, self.K, self.num_joints)

        return actions


# ============================================================================
# Data loading utilities (same as training_delta.py)
# ============================================================================

def sample_point_cloud_batch(points, n_samples=1024):
    """Sample fixed number of points from variable-size point cloud"""
    N = len(points)

    if N == 0:
        return np.zeros((n_samples, 3), dtype=np.float32)

    if N >= n_samples:
        indices = np.random.choice(N, n_samples, replace=False)
    else:
        indices = np.random.choice(N, n_samples, replace=True)

    return points[indices]


def normalize_distance_features(distance, diameter):
    """Normalize raw distance features to similar scales"""
    normalized = np.array([
        distance / 0.5,
        diameter / 100.0
    ], dtype=np.float32)
    return normalized


def _parse_joint_positions(raw_jp, joint_order=None):
    """Parse and normalize joint positions from various raw formats"""
    if isinstance(raw_jp, np.ndarray) and raw_jp.dtype == object and raw_jp.size == 1:
        raw_jp = raw_jp.item()

    if isinstance(raw_jp, str):
        try:
            raw_jp = ast.literal_eval(raw_jp)
        except Exception:
            try:
                raw_jp = ast.literal_eval(raw_jp.strip('"').strip("'"))
            except Exception:
                raise ValueError("Unable to parse joint positions string")

    if isinstance(raw_jp, dict):
        if joint_order is None:
            joint_names = sorted(raw_jp.keys())
        else:
            joint_names = list(joint_order)
        vals = []
        for name in joint_names:
            v = raw_jp.get(name, 0.0)
            vals.append(float(v))
        arr = np.array(vals, dtype=np.float32)
    else:
        arr = np.asarray(raw_jp, dtype=np.float32).ravel()

    if np.any(np.abs(arr) > 2 * math.pi):
        arr = np.deg2rad(arr)

    return arr


def load_joint_order_from_config(model_path):
    """Load joint order from OrcaHand config file"""
    if model_path is None:
        return None

    config_path = Path(model_path) / 'config.yaml'
    if not config_path.exists():
        print(f"Warning: Config file not found at {config_path}")
        return None

    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        joint_ids = config.get('joint_ids', None)
        if joint_ids is None or not isinstance(joint_ids, list):
            print("Warning: 'joint_ids' not found or invalid in config.yaml")
            return None

        print(f"Loaded joint order from {config_path}")
        return joint_ids
    except Exception as e:
        print(f"Warning: Failed to load config: {e}")
        return None


def infer_joint_order(demo_root, max_examples_per_demo=3):
    """Scan demo folders to build a canonical joint order"""
    demo_root = Path(demo_root)
    joint_names_set = set()
    possible_joint_keys = ['joint_positions', 'joints', 'joint_pos', 'joint_states', 'joint_angles', 'joint_positions_dict']

    for demo_dir in sorted(demo_root.glob("demo_*")):
        if not demo_dir.is_dir():
            continue
        frame_files = sorted(demo_dir.glob("frame_*.npz"))
        count = 0
        for ff in frame_files:
            if count >= max_examples_per_demo:
                break
            try:
                data = np.load(ff, allow_pickle=True)
                keys = data.files
                joint_key = None
                for k in possible_joint_keys:
                    if k in keys:
                        joint_key = k
                        break
                if joint_key is None:
                    for k in keys:
                        v = data[k]
                        if isinstance(v, (dict, np.ndarray)):
                            if isinstance(v, np.ndarray) and v.dtype == object and v.size == 1:
                                candidate = v.item()
                                if isinstance(candidate, dict):
                                    joint_names_set.update(candidate.keys())
                                    joint_key = k
                                    break
                            elif isinstance(v, dict):
                                joint_names_set.update(v.keys())
                                joint_key = k
                                break
                            elif isinstance(v, str):
                                try:
                                    cand = ast.literal_eval(v)
                                    if isinstance(cand, dict):
                                        joint_names_set.update(cand.keys())
                                        joint_key = k
                                        break
                                except Exception:
                                    pass
                else:
                    raw_jp = data[joint_key]
                    if isinstance(raw_jp, np.ndarray) and raw_jp.dtype == object and raw_jp.size == 1:
                        raw_jp = raw_jp.item()
                    if isinstance(raw_jp, dict):
                        joint_names_set.update(raw_jp.keys())
                count += 1
            except Exception:
                continue

    if not joint_names_set:
        return None
    return sorted(joint_names_set)


class GraspingDataset(torch.utils.data.Dataset):
    """Dataset for loading grasping demonstrations from frame_*.npz files"""

    @staticmethod
    def normalize_point_cloud_for_pretrained(points):
        """
        Normalize point cloud to match pretrained model's expected input
        Similar to ShapeNet normalization
        """
        if len(points) == 0:
            return points
        
        # 1. Center at origin
        centroid = np.mean(points, axis=0)
        centered = points - centroid
        
        # 2. Scale to unit sphere (max distance = 1)
        distances = np.linalg.norm(centered, axis=1)
        max_dist = np.max(distances)
        
        if max_dist > 1e-6:
            normalized = centered / max_dist
        else:
            normalized = centered
        
        return normalized




    def __init__(self, demo_dirs, K=6, n_samples=1024, augment=True, joint_order=None, frozen_joints=None):
        self.demo_dirs = demo_dirs
        self.K = K
        self.n_samples = n_samples
        self.augment = augment
        self.joint_order = joint_order
        self.frozen_joints = frozen_joints or {}
        self.samples = []
        self._load_demonstrations()

    def _load_demonstrations(self):
        """Load all demos from individual frame_*.npz files"""
        for demo_dir in self.demo_dirs:
            try:
                metadata_path = demo_dir / "metadata.json"
                if not metadata_path.exists():
                    print(f"Skipping {demo_dir}: no metadata.json")
                    continue

                with open(metadata_path) as f:
                    metadata = json.load(f)

                if not metadata.get('success', False):
                    print(f"Skipping {demo_dir}: not successful")
                    continue

                frame_files = sorted(demo_dir.glob("frame_*.npz"))
                if len(frame_files) == 0:
                    print(f"Skipping {demo_dir}: no frame files")
                    continue

                frames_data = []
                for frame_file in frame_files:
                    try:
                        frame = np.load(frame_file, allow_pickle=True)
                        frames_data.append({
                            'object_pts': frame['object_points'],
                            'joint_positions': frame['joint_positions'],
                            'diameter': frame.get('diameter', 0.0),
                            'avg_dist': frame.get('avg_dist', 0.0)
                        })
                    except Exception as e:
                        print(f"Error loading {frame_file}: {e}")
                        continue

                if len(frames_data) < self.K + 1:
                    print(f"Skipping {demo_dir}: not enough frames ({len(frames_data)} < {self.K + 1})")
                    continue

                joint_arrays = []
                for frame in frames_data:
                    jp = frame['joint_positions']
                    jp_array = _parse_joint_positions(jp, joint_order=self.joint_order)

                    if self.frozen_joints and self.joint_order:
                        for joint_name, fixed_value in self.frozen_joints.items():
                            if joint_name in self.joint_order:
                                joint_idx = self.joint_order.index(joint_name)
                                if abs(fixed_value) > 2 * math.pi:
                                    fixed_value_rad = math.radians(fixed_value)
                                else:
                                    fixed_value_rad = fixed_value
                                jp_array[joint_idx] = fixed_value_rad

                    joint_arrays.append(jp_array)

                T = len(frames_data)
                for t in range(T - self.K):
                    valid = True
                    for i in range(self.K + 1):
                        if len(frames_data[t + i]['object_pts']) < 50:
                            valid = False
                            break

                    if not valid:
                        continue

                    target_deltas = []
                    for i in range(self.K):
                        delta = joint_arrays[t+i+1] - joint_arrays[t+i]
                        target_deltas.append(delta)

                    sample = {
                        'point_cloud': frames_data[t]['object_pts'],
                        'current_joints': joint_arrays[t],
                        'distance_features': np.array([
                            frames_data[t]['avg_dist'],
                            frames_data[t]['diameter']
                        ], dtype=np.float32),
                        'target_actions': np.stack(target_deltas, axis=0)
                    }
                    self.samples.append(sample)

                print(f"Loaded {demo_dir.name}: {len(frame_files)} frames")

            except Exception as e:
                print(f"Error loading {demo_dir}: {e}")
                import traceback
                traceback.print_exc()
                continue

        print(f"\n=== Dataset Summary ===")
        print(f"Total demonstrations: {len(self.demo_dirs)}")
        print(f"Total training samples: {len(self.samples)}")
        print(f"======================\n")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        point_cloud = sample_point_cloud_batch(sample['point_cloud'], self.n_samples)
        point_cloud = self.normalize_point_cloud_for_pretrained(point_cloud)

        if self.augment:
            point_cloud, distance_features = self._augment(
                point_cloud,
                sample['distance_features'].copy()
            )
        else:
            distance_features = sample['distance_features'].copy()

        distance_features = normalize_distance_features(
            distance_features[0],
            distance_features[1]
        )

        return {
            'point_cloud': torch.FloatTensor(point_cloud),
            'current_joints': torch.FloatTensor(sample['current_joints']),
            'distance_features': torch.FloatTensor(distance_features),
            'target_actions': torch.FloatTensor(sample['target_actions'])
        }

    def _augment(self, point_cloud, distance_features):
        """Apply data augmentation"""
        # Rotation around Z axis
        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        R = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ], dtype=np.float32)
        point_cloud = point_cloud @ R.T

        # Small translation
        translation = np.random.uniform(-0.02, 0.02, size=3)
        point_cloud = point_cloud + translation
        distance_features[0] += np.random.uniform(-0.01, 0.01)

        # Point cloud noise
        noise = np.random.normal(0, 0.003, point_cloud.shape)
        point_cloud = point_cloud + noise

        # Random point dropout
        keep_ratio = np.random.uniform(0.85, 1.0)
        n_keep = int(len(point_cloud) * keep_ratio)
        if n_keep < len(point_cloud):
            indices = np.random.choice(len(point_cloud), n_keep, replace=False)
            point_cloud = point_cloud[indices]
            point_cloud = sample_point_cloud_batch(point_cloud, self.n_samples)

        return point_cloud, distance_features


def compute_loss(predicted_actions, target_actions, K=6):
    """Temporal discounted MSE loss"""
    device = predicted_actions.device
    weights = torch.exp(-0.1 * torch.arange(K, device=device))
    weights = weights.view(1, K, 1)

    mse = (predicted_actions - target_actions) ** 2
    weighted_mse = weights * mse
    loss = weighted_mse.mean()

    return loss


def train_policy(demo_root, output_dir, config, model_path=None, pretrained_path=None):
    """
    Training pipeline with pretrained PointNet++ encoder

    Args:
        demo_root: Path to demonstrations directory
        output_dir: Where to save checkpoints
        config: Training configuration dict
        model_path: Path to hand model directory (for loading joint order)
        pretrained_path: Path to pretrained PointNet++ weights
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Using PointNet++ encoder with pretrained weights")

    frozen_joints = config.get('frozen_joints', {})
    if frozen_joints:
        print(f"Freezing joints at fixed values: {frozen_joints}")

    # Find demonstrations
    demo_dirs = []
    demo_root = Path(demo_root)
    for demo_dir in sorted(demo_root.glob("demo_*")):
        if not demo_dir.is_dir():
            continue
        demo_dirs.append(demo_dir)

    print(f"Found {len(demo_dirs)} demonstration directories")

    if len(demo_dirs) < 5:
        print("WARNING: Very few demonstrations! Collect more data for better results.")

    # Split train/val
    n_train = max(1, int(len(demo_dirs) * 0.9))
    train_dirs = demo_dirs[:n_train]
    val_dirs = demo_dirs[n_train:] if n_train < len(demo_dirs) else []

    print(f"Train: {len(train_dirs)} demos, Val: {len(val_dirs)} demos")

    # Load joint order
    joint_order = None
    if model_path is not None:
        joint_order = load_joint_order_from_config(model_path)
        if joint_order is not None:
            print(f"Using joint order from config ({len(joint_order)}): {joint_order}")

    if joint_order is None:
        print("Falling back to inferring joint order from demos...")
        joint_order = infer_joint_order(demo_root)
        if joint_order:
            print(f"Inferred joint order ({len(joint_order)}): {joint_order}")

    # Create datasets
    train_dataset = GraspingDataset(
        train_dirs,
        K=config['K'],
        n_samples=config['n_samples'],
        augment=True,
        joint_order=joint_order,
        frozen_joints=frozen_joints
    )

    val_dataset = GraspingDataset(
        val_dirs,
        K=config['K'],
        n_samples=config['n_samples'],
        augment=False,
        joint_order=joint_order,
        frozen_joints=frozen_joints
    ) if val_dirs else None

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=2
    ) if val_dataset and len(val_dataset) > 0 else None

    # Get num_joints from first sample
    sample = train_dataset[0]
    num_joints = sample['current_joints'].shape[0]
    print(f"Detected {num_joints} joints")

    # Initialize model with pretrained encoder
    model = PretrainedGraspPolicy(
        K=config['K'],
        num_joints=num_joints,
        pretrained_path=pretrained_path,
        freeze_encoder=config.get('freeze_encoder', False)
    ).to(device)

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params / 1e6:.2f}M")
    print(f"Trainable parameters: {trainable_params / 1e6:.2f}M")

    # Optimizer (only for trainable parameters)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10
    )

    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(config['epochs']):
        # Training
        model.train()
        train_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}")
        for batch in pbar:
            point_clouds = batch['point_cloud'].to(device)
            current_joints = batch['current_joints'].to(device)
            distance_features = batch['distance_features'].to(device)
            target_actions = batch['target_actions'].to(device)

            predicted_actions = model(point_clouds, current_joints, distance_features)
            loss = compute_loss(predicted_actions, target_actions, K=config['K'])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.6f}"})

        avg_train_loss = train_loss / len(train_loader)

        # Validation
        avg_val_loss = 0.0
        if val_loader:
            model.eval()
            val_loss = 0.0

            with torch.no_grad():
                for batch in val_loader:
                    point_clouds = batch['point_cloud'].to(device)
                    current_joints = batch['current_joints'].to(device)
                    distance_features = batch['distance_features'].to(device)
                    target_actions = batch['target_actions'].to(device)

                    predicted_actions = model(point_clouds, current_joints, distance_features)
                    loss = compute_loss(predicted_actions, target_actions, K=config['K'])

                    val_loss += loss.item()

            avg_val_loss = val_loss / len(val_loader)
            print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}")

            scheduler.step(avg_val_loss)
        else:
            print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}")
            avg_val_loss = avg_train_loss

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'config': config,
                'num_joints': num_joints,
                'pretrained_path': pretrained_path,
                'freeze_encoder': config.get('freeze_encoder', False),
                'encoder_type': 'pointnet2_ssg'
            }, output_dir / 'best_model_pretrained.pt')
            print(f"Saved best model (val_loss: {best_val_loss:.6f})")
        else:
            patience_counter += 1

        # Early stopping
        if patience_counter >= config['patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break

        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'config': config,
                'num_joints': num_joints,
                'encoder_type': 'pointnet2_ssg'
            }, output_dir / f'checkpoint_pretrained_epoch_{epoch+1}.pt')

    print("\n=== Training Complete ===")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: {output_dir / 'best_model_pretrained.pt'}")
    print("=========================\n")

    return model


# Default pretrained weights path
DEFAULT_PRETRAINED_PATH = '/home/pierre/orca_ws/Pointnet_Pointnet2_pytorch/log/classification/pointnet2_ssg_wo_normals/checkpoints/best_model.pth'

# Training configuration
config = {
    'K': 6,                    # Action chunk size
    'n_samples': 1024,         # Points to sample from each point cloud
    'batch_size': 16,          # Batch size
    'learning_rate': 3e-4,     # Learning rate
    'weight_decay': 1e-4,      # L2 regularization
    'epochs': 100,             # Maximum epochs
    'patience': 15,            # Early stopping patience
    'freeze_encoder': False,   # Set True to freeze pretrained encoder weights
    'frozen_joints': {         # Joints to freeze at fixed values (in degrees)
        'wrist': 0.0,
    }
}


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Train grasping policy with pretrained PointNet++')
    parser.add_argument('--demo_root', type=str,
                        default='/home/pierre/orca_ws/src/orca_core/demonstrations',
                        help='Path to demonstrations directory')
    parser.add_argument('--output_dir', type=str,
                        default='/home/pierre/orca_ws/src/orca_core/checkpoints_pretrained',
                        help='Where to save checkpoints')
    parser.add_argument('--model_path', type=str,
                        default='/home/pierre/orca_ws/src/orca_core/orca_core/models/orcahand_v1_right',
                        help='Path to hand model directory')
    parser.add_argument('--pretrained', type=str,
                        default=DEFAULT_PRETRAINED_PATH,
                        help='Path to pretrained PointNet++ weights')
    parser.add_argument('--freeze_encoder', action='store_true',
                        help='Freeze the pretrained encoder weights')
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Learning rate')

    args = parser.parse_args()

    # Update config from args
    config['epochs'] = args.epochs
    config['batch_size'] = args.batch_size
    config['learning_rate'] = args.lr
    config['freeze_encoder'] = args.freeze_encoder

    print(f"Demo root: {args.demo_root}")
    print(f"Output dir: {args.output_dir}")
    print(f"Model path: {args.model_path}")
    print(f"Pretrained weights: {args.pretrained}")
    print(f"Freeze encoder: {args.freeze_encoder}")

    train_policy(
        demo_root=args.demo_root,
        output_dir=args.output_dir,
        config=config,
        model_path=args.model_path,
        pretrained_path=args.pretrained
    )
