import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
import numpy as np
import json
import ast
import math
import yaml
try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable


class PositionAwarePointNet(nn.Module):
    """
    PointNet that processes absolute positions (not normalized)
    Preserves spatial information critical for grasping
    """
    def __init__(self, output_dim=256):
        super().__init__()
        
        # Process XYZ coordinates directly
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 256, 1)
        self.conv4 = nn.Conv1d(256, output_dim, 1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(256)
        self.bn4 = nn.BatchNorm1d(output_dim)
        
        self.relu = nn.ReLU()
    
    def forward(self, x):
        """
        Args:
            x: (B, N, 3) point cloud in meters (absolute coordinates)
        Returns:
            (B, output_dim) global feature
        """
        # x: (B, N, 3) -> (B, 3, N)
        x = x.transpose(2, 1)
        
        # MLPs on each point
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.relu(self.bn4(self.conv4(x)))
        
        # Max pooling to get global feature
        x = torch.max(x, 2)[0]  # (B, output_dim)
        
        return x


class ActionChunkingPolicyV2(nn.Module):
    """
    Policy for unnormalized point clouds with distance features
    Predicts absolute joint positions
    """
    def __init__(self, K=6, num_joints=17, num_distance_features=1):
        super().__init__()
        self.K = K
        self.num_joints = num_joints
        self.num_distance_features = num_distance_features

        # Point cloud encoder (handles absolute positions)
        self.pointnet = PositionAwarePointNet(output_dim=256)

        # Joint position encoder
        self.joint_encoder = nn.Sequential(
            nn.Linear(num_joints, 64),
            nn.ReLU(),
            nn.Linear(64, 128)
        )

        # Distance features encoder (flexible: 1 or 2 features)
        self.distance_encoder = nn.Sequential(
            nn.Linear(num_distance_features, 32),
            nn.ReLU(),
            nn.Linear(32, 64)
        )

        # Action prediction head
        self.action_head = nn.Sequential(
            nn.Linear(256 + 128 + 64, 512),  # PC + joints + distance
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, K * num_joints)
        )

    def forward(self, point_cloud, current_joints, distance_features):
        """
        Args:
            point_cloud: (B, N, 3) - Variable N, absolute coordinates in meters
            current_joints: (B, num_joints) - Current joint positions (radians)
            distance_features: (B, num_distance_features) - Distance features in raw units
                               Can be [distance] or [distance, diameter]
        Returns:
            (B, K, num_joints) - Next K absolute joint positions (radians)
        """
        # Encode inputs
        pc_features = self.pointnet(point_cloud)                  # (B, 256)
        joint_features = self.joint_encoder(current_joints)       # (B, 128)
        dist_features = self.distance_encoder(distance_features)  # (B, 64)

        # Concatenate all features
        combined = torch.cat([pc_features, joint_features, dist_features], dim=-1)  # (B, 448)

        # Predict action chunk
        actions = self.action_head(combined)  # (B, K*num_joints)
        actions = actions.reshape(-1, self.K, self.num_joints)  # (B, K, num_joints)

        return actions


def sample_point_cloud_batch(points, n_samples=1024):
    """
    Sample fixed number of points from variable-size point cloud
    Handles both upsampling and downsampling
    
    Args:
        points: (N, 3) numpy array
        n_samples: Target number of points
    
    Returns:
        (n_samples, 3) sampled points
    """
    N = len(points)
    
    if N == 0:
        # No points - return zeros (should be filtered out)
        return np.zeros((n_samples, 3), dtype=np.float32)
    
    if N >= n_samples:
        # Downsample: random selection without replacement
        indices = np.random.choice(N, n_samples, replace=False)
    else:
        # Upsample: random selection with replacement
        indices = np.random.choice(N, n_samples, replace=True)
    
    return points[indices]


def normalize_distance_features(distance, diameter=None):
    """
    Normalize raw distance features to similar scales

    Args:
        distance: Distance in meters
        diameter: Diameter in millimeters (optional, can be None)

    Returns:
        (1,) or (2,) normalized features
    """
    if diameter is None:
        # Only distance feature
        normalized = np.array([
            distance / 0.5,         # Normalize by 50cm
        ], dtype=np.float32)
    else:
        # Distance and diameter features
        normalized = np.array([
            distance / 0.5,         # Normalize by 50cm
            diameter / 100.0        # Normalize by 100mm
        ], dtype=np.float32)

    return normalized


def _parse_joint_positions(raw_jp, joint_order=None):
    """
    Parse and normalize joint positions from various raw formats to a consistent 1D array.
    
    Args:
        raw_jp: Raw joint positions (could be dict, list, numpy array, or string)
        joint_order: Optional fixed order for joints (list of joint names)
    
    Returns:
        1D numpy array of joint positions, normalized to range [-pi, pi] if needed
    """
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
    """
    Load joint order from OrcaHand config file.
    This ensures the model uses the same joint ordering as the physical hand.
    
    Args:
        model_path: Path to the hand model directory (e.g., 'orca_core/models/orcahand_v1_right')
    
    Returns:
        List of joint names in the order specified by config.yaml, or None if not found
    """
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
    """
    Scan demo folders to build a canonical joint order (union of keys).
    Returns sorted list of joint names (deterministic).
    NOTE: This uses alphabetical sorting which may NOT match the hand config!
    Prefer using load_joint_order_from_config() instead.
    """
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
                # find joint key
                joint_key = None
                for k in possible_joint_keys:
                    if k in keys:
                        joint_key = k
                        break
                if joint_key is None:
                    # try any key that looks like joint dict (heuristic)
                    for k in keys:
                        v = data[k]
                        if isinstance(v, (dict, np.ndarray)):
                            # check for object scalar dict or stringified dict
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
    # deterministic ordering
    joint_order = sorted(joint_names_set)
    return joint_order


class GraspingDataset(torch.utils.data.Dataset):
    """
    Dataset for loading grasping demonstrations from frame_*.npz files
    """
    def __init__(self, demo_dirs, K=6, n_samples=1024, augment=True, joint_order=None, frozen_joints=None, use_diameter=False):
        """
        Args:
            demo_dirs: List of paths to demonstration directories
            K: Action chunk size
            n_samples: Number of points to sample from each point cloud
            augment: Whether to apply data augmentation
            joint_order: Fixed order for joints (list of joint names)
            frozen_joints: Dict of {joint_name: fixed_value} to freeze certain joints at fixed values
            use_diameter: Whether to include diameter as a distance feature (default: False)
        """
        self.demo_dirs = demo_dirs
        self.K = K
        self.n_samples = n_samples
        self.augment = augment
        self.joint_order = joint_order  # set canonical ordering
        self.frozen_joints = frozen_joints or {}  # joints to freeze at fixed values
        self.use_diameter = use_diameter
        self.samples = []

        # Load all demonstrations and create training samples
        self._load_demonstrations()
    
    def _load_demonstrations(self):
        """Load all demos from individual frame_*.npz files"""
        for demo_dir in self.demo_dirs:
            try:
                # Load metadata
                metadata_path = demo_dir / "metadata.json"
                if not metadata_path.exists():
                    print(f"Skipping {demo_dir}: no metadata.json")
                    continue
                
                with open(metadata_path) as f:
                    metadata = json.load(f)
                
                # Only use successful demonstrations
                if not metadata.get('success', False):
                    print(f"Skipping {demo_dir}: not successful")
                    continue
                
                # Load all frame files
                frame_files = sorted(demo_dir.glob("frame_*.npz"))
                if len(frame_files) == 0:
                    print(f"Skipping {demo_dir}: no frame files")
                    continue
                
                # Load frames
                frames_data = []
                for frame_file in frame_files:
                    try:
                        frame = np.load(frame_file, allow_pickle=True)
                        frames_data.append({
                            'object_pts': frame['object_points'],  # (N, 3)
                            'joint_positions': frame['joint_positions'],  # dict or array
                            'diameter': frame.get('diameter', 0.0),
                            'avg_dist': frame.get('avg_dist', 0.0)
                        })
                    except Exception as e:
                        print(f"Error loading {frame_file}: {e}")
                        continue
                
                if len(frames_data) < self.K + 1:
                    print(f"Skipping {demo_dir}: not enough frames ({len(frames_data)} < {self.K + 1})")
                    continue
                
                # Convert joint_positions to arrays using the parser
                joint_arrays = []
                for frame in frames_data:
                    jp = frame['joint_positions']
                    jp_array = _parse_joint_positions(jp, joint_order=self.joint_order)
                    
                    # Apply frozen joints (set specific joints to fixed values)
                    if self.frozen_joints and self.joint_order:
                        for joint_name, fixed_value in self.frozen_joints.items():
                            if joint_name in self.joint_order:
                                joint_idx = self.joint_order.index(joint_name)
                                # Convert to radians if needed
                                if abs(fixed_value) > 2 * math.pi:
                                    fixed_value_rad = math.radians(fixed_value)
                                else:
                                    fixed_value_rad = fixed_value
                                jp_array[joint_idx] = fixed_value_rad
                    
                    joint_arrays.append(jp_array)
                
                # Create sliding window samples
                T = len(frames_data)
                for t in range(T - self.K):
                    # Check if all frames in window have valid point clouds
                    valid = True
                    for i in range(self.K + 1):
                        if len(frames_data[t + i]['object_pts']) < 50:
                            valid = False
                            break

                    if not valid:
                        continue

                    # Build distance features based on use_diameter flag
                    if self.use_diameter:
                        distance_features = np.array([
                            frames_data[t]['avg_dist'],
                            frames_data[t]['diameter']
                        ], dtype=np.float32)  # (2,)
                    else:
                        distance_features = np.array([
                            frames_data[t]['avg_dist']
                        ], dtype=np.float32)  # (1,)

                    sample = {
                        'point_cloud': frames_data[t]['object_pts'],  # (N, 3)
                        'current_joints': joint_arrays[t],  # (num_joints,)
                        'distance_features': distance_features,
                        'target_actions': np.stack(joint_arrays[t+1:t+self.K+1], axis=0)  # (K, num_joints) - absolute positions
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

        # Sample point cloud to fixed size
        point_cloud = sample_point_cloud_batch(sample['point_cloud'], self.n_samples)

        # Apply augmentation if enabled
        if self.augment:
            point_cloud, distance_features = self._augment(
                point_cloud,
                sample['distance_features'].copy()
            )
        else:
            distance_features = sample['distance_features'].copy()

        # Normalize distance features
        if self.use_diameter and len(distance_features) == 2:
            distance_features = normalize_distance_features(
                distance_features[0],  # distance
                distance_features[1]   # diameter
            )
        else:
            distance_features = normalize_distance_features(
                distance_features[0],  # distance
                None                   # no diameter
            )

        return {
            'point_cloud': torch.FloatTensor(point_cloud),  # (n_samples, 3)
            'current_joints': torch.FloatTensor(sample['current_joints']),  # (num_joints,)
            'distance_features': torch.FloatTensor(distance_features),  # (1,) or (2,)
            'target_actions': torch.FloatTensor(sample['target_actions'])  # (K, num_joints) - absolute positions
        }
    
    def _augment(self, point_cloud, distance_features):
        """
        Apply data augmentation
        
        Since point cloud is NOT centered/normalized, we need to be careful:
        - Rotation: Only around vertical axis (Z), preserves gravity direction
        - Translation: Small perturbations
        - Noise: Sensor noise simulation
        """
        # 1. Rotation around Z axis (vertical)
        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        R = np.array([
            [cos_a, -sin_a, 0],
            [sin_a,  cos_a, 0],
            [0,      0,     1]
        ], dtype=np.float32)
        point_cloud = point_cloud @ R.T
        
        # 2. Small translation (simulate hand position uncertainty)
        translation = np.random.uniform(-0.02, 0.02, size=3)  # ±2cm
        point_cloud = point_cloud + translation
        
        # Update distance (translation affects centroid distance)
        distance_features[0] += np.random.uniform(-0.01, 0.01)  # ±1cm noise
        
        # 3. Point cloud noise (sensor noise)
        noise = np.random.normal(0, 0.003, point_cloud.shape)  # 3mm std
        point_cloud = point_cloud + noise
        
        # 4. Random point dropout (occlusion simulation)
        keep_ratio = np.random.uniform(0.85, 1.0)
        n_keep = int(len(point_cloud) * keep_ratio)
        if n_keep < len(point_cloud):
            indices = np.random.choice(len(point_cloud), n_keep, replace=False)
            point_cloud = point_cloud[indices]
            # Re-sample to fixed size after dropout
            point_cloud = sample_point_cloud_batch(point_cloud, self.n_samples)
        
        return point_cloud, distance_features


def compute_loss(predicted_actions, target_actions, K=6):
    """
    Temporal discounted MSE loss
    """
    device = predicted_actions.device
    weights = torch.exp(-0.1 * torch.arange(K, device=device))
    weights = weights.view(1, K, 1)  # (1, K, 1)
    
    mse = (predicted_actions - target_actions) ** 2
    weighted_mse = weights * mse
    loss = weighted_mse.mean()
    
    return loss


def train_policy(demo_root, output_dir, config, model_path=None, use_diameter=False):
    """
    Complete training pipeline

    Args:
        demo_root: Path to demonstrations directory
        output_dir: Where to save checkpoints
        config: Training configuration dict
        model_path: Path to hand model directory (for loading joint order from config)
        use_diameter: Whether to use diameter as a distance feature (default: False)
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Get frozen joints from config
    frozen_joints = config.get('frozen_joints', {})
    if frozen_joints:
        print(f"Freezing joints at fixed values: {frozen_joints}")

    # Print diameter usage
    if use_diameter:
        print("Using distance + diameter as features (2 features)")
    else:
        print("Using only distance as feature (1 feature) - diameter DISABLED")
    
    # Find all successful demonstrations
    demo_dirs = []
    demo_root = Path(demo_root)
    for demo_dir in sorted(demo_root.glob("demo_*")):
        if not demo_dir.is_dir():
            continue
        demo_dirs.append(demo_dir)
    
    print(f"Found {len(demo_dirs)} demonstration directories")
    
    if len(demo_dirs) < 5:
        print("WARNING: Very few demonstrations! Collect more data for better results.")
    
    # Split into train/val (90/10), but require at least 10 demos for validation
    if len(demo_dirs) < 10:
        print(f"WARNING: Only {len(demo_dirs)} demos - using all for training (no validation)")
        n_train = len(demo_dirs)
        train_dirs = demo_dirs
        val_dirs = []
    else:
        n_train = max(1, int(len(demo_dirs) * 0.9))
        train_dirs = demo_dirs[:n_train]
        val_dirs = demo_dirs[n_train:]
    
    print(f"Train: {len(train_dirs)} demos, Val: {len(val_dirs)} demos")
    
    # Load joint order from hand config (preferred) or infer from demos (fallback)
    joint_order = None
    if model_path is not None:
        joint_order = load_joint_order_from_config(model_path)
        if joint_order is not None:
            print(f"Using joint order from config ({len(joint_order)}): {joint_order}")
    
    if joint_order is None:
        print("Falling back to inferring joint order from demos (alphabetical)...")
        joint_order = infer_joint_order(demo_root)
        if joint_order is None:
            print("Warning: Could not infer joint order from demos; will use alphabetical/sorted keys at parse time")
        else:
            print(f"Inferred joint order ({len(joint_order)}): {joint_order}")
            print("WARNING: This uses alphabetical sorting which may NOT match your hand's config!")

    # Create datasets
    train_dataset = GraspingDataset(
        train_dirs,
        K=config['K'],
        n_samples=config['n_samples'],
        augment=True,
        joint_order=joint_order,
        frozen_joints=frozen_joints,
        use_diameter=use_diameter
    )

    val_dataset = GraspingDataset(
        val_dirs,
        K=config['K'],
        n_samples=config['n_samples'],
        augment=False,
        joint_order=joint_order,
        frozen_joints=frozen_joints,
        use_diameter=use_diameter
    ) if val_dirs and len(val_dirs) > 0 else None
    
    # Check if validation dataset has samples
    if val_dataset is not None and len(val_dataset) == 0:
        print("WARNING: Validation dataset has no valid samples - disabling validation")
        val_dataset = None
    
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
    
    # Load first sample to get num_joints and num_distance_features
    sample = train_dataset[0]
    num_joints = sample['current_joints'].shape[0]
    num_distance_features = sample['distance_features'].shape[0]
    print(f"Detected {num_joints} joints, {num_distance_features} distance features")

    # Initialize model
    model = ActionChunkingPolicyV2(
        K=config['K'],
        num_joints=num_joints,
        num_distance_features=num_distance_features
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    
    # Optimizer
    optimizer = optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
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
            
            # Forward pass
            predicted_actions = model(point_clouds, current_joints, distance_features)
            loss = compute_loss(predicted_actions, target_actions, K=config['K'])
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.6f}"})
        
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        avg_val_loss = 0.0
        has_valid_val = False
        if val_loader is not None:
            model.eval()
            val_loss = 0.0
            n_batches = 0
            
            with torch.no_grad():
                for batch in val_loader:
                    point_clouds = batch['point_cloud'].to(device)
                    current_joints = batch['current_joints'].to(device)
                    distance_features = batch['distance_features'].to(device)
                    target_actions = batch['target_actions'].to(device)
                    
                    predicted_actions = model(point_clouds, current_joints, distance_features)
                    loss = compute_loss(predicted_actions, target_actions, K=config['K'])
                    
                    if not torch.isnan(loss):
                        val_loss += loss.item()
                        n_batches += 1
            
            if n_batches > 0:
                avg_val_loss = val_loss / n_batches
                has_valid_val = True
                print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f}, Val Loss = {avg_val_loss:.6f}")
                
                # Learning rate scheduling
                scheduler.step(avg_val_loss)
            else:
                print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f} (validation loss is NaN - using train loss)")
                avg_val_loss = avg_train_loss
        else:
            print(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.6f} (no validation data)")
            avg_val_loss = avg_train_loss
        
        # Save best model (handle NaN validation loss)
        # Use train loss if no valid validation loss
        comparison_loss = avg_val_loss if has_valid_val else avg_train_loss
        
        if comparison_loss < best_val_loss and not np.isnan(comparison_loss):
            best_val_loss = comparison_loss
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss if has_valid_val else avg_train_loss,
                'config': config,
                'num_joints': num_joints
            }, output_dir / 'best_model.pt')
            metric_name = "val_loss" if has_valid_val else "train_loss"
            print(f"✓ Saved best model ({metric_name}: {best_val_loss:.6f})")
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
                'num_joints': num_joints
            }, output_dir / f'checkpoint_epoch_{epoch+1}.pt')
    
    print("\n=== Training Complete ===")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Model saved to: {output_dir / 'best_model.pt'}")
    print("=========================\n")
    
    return model


# Training configuration
config = {
    'K': 25,                    # Action chunk size
    'n_samples': 1024,         # Points to sample from each point cloud
    'batch_size': 16,          # Batch size (reduced for stability)
    'learning_rate': 3e-4,     # Learning rate
    'weight_decay': 1e-4,      # L2 regularization
    'epochs': 100,             # Maximum epochs
    'patience': 15,            # Early stopping patience
    'frozen_joints': {         # Joints to freeze at fixed values (in degrees)
        'wrist': 0.0,          # Keep wrist at 0 degrees during training
    }
}

# Run training
if __name__ == '__main__':
    import argparse

    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train delta-based grasping policy')
    parser.add_argument('--demo-root', type=str,
                        default='/home/pierre/orca_ws/src/orca_core/demonstrations',
                        help='Path to demonstrations directory')
    parser.add_argument('--output-dir', type=str,
                        default='/home/pierre/orca_ws/src/orca_core/checkpoints',
                        help='Where to save checkpoints')
    parser.add_argument('--model-path', type=str,
                        default='/home/pierre/orca_ws/src/orca_core/orca_core/models/orcahand_v1_right',
                        help='Path to hand model directory (for loading joint order)')
    parser.add_argument('--use-diameter', action='store_true',
                        help='Enable diameter feature (default: disabled, use only distance)')

    args = parser.parse_args()

    use_diameter = args.use_diameter

    print(f"Demo root: {args.demo_root}")
    print(f"Output dir: {args.output_dir}")
    print(f"Model path: {args.model_path}")
    print(f"Use diameter: {use_diameter}")

    train_policy(
        demo_root=args.demo_root,
        output_dir=args.output_dir,
        config=config,
        model_path=args.model_path,
        use_diameter=use_diameter
    )