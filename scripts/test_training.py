import torch
from pathlib import Path

checkpoint_path = Path('./checkpoints/best_model.pt')
checkpoint = torch.load(checkpoint_path, map_location='cpu')

print("=" * 70)
print("COMPREHENSIVE MODEL ANALYSIS")
print("=" * 70)

print("\n1. TRAINING SUMMARY")
print("-" * 70)
print(f"  ✓ Training completed at epoch: {checkpoint['epoch']}")
print(f"  ✓ Final train loss: {checkpoint['train_loss']:.6f}")
print(f"  ✓ Final validation loss: {checkpoint['val_loss']:.6f}")
print(f"  ✓ Overfitting ratio (val/train): {checkpoint['val_loss']/checkpoint['train_loss']:.2f}x")

if checkpoint['val_loss'] < checkpoint['train_loss']:
    print(f"  ⚠️  UNUSUAL: Val loss < Train loss (possible data leakage or very small val set)")
elif checkpoint['val_loss'] / checkpoint['train_loss'] < 1.5:
    print(f"  ✓ Good generalization (minimal overfitting)")
elif checkpoint['val_loss'] / checkpoint['train_loss'] < 2.0:
    print(f"  ⚠️  Moderate overfitting")
else:
    print(f"  ❌ Severe overfitting - model memorizing training data")

print("\n2. CONFIGURATION")
print("-" * 70)
config = checkpoint['config']
for key, value in config.items():
    print(f"  {key:20s}: {value}")
print(f"  {'num_joints':20s}: {checkpoint['num_joints']}")

print("\n3. MODEL ARCHITECTURE")
print("-" * 70)
state_dict = checkpoint['model_state_dict']
total_params = sum(p.numel() for p in state_dict.values())
trainable_params = sum(p.numel() for p in state_dict.values() if p.dtype in [torch.float32, torch.float16, torch.float64])

print(f"  Total parameters: {total_params:,}")
print(f"  Trainable parameters: {trainable_params:,}")
print(f"  Model size: {total_params * 4 / 1024 / 1024:.2f} MB (float32)")

print("\n4. LAYER BREAKDOWN")
print("-" * 70)
layer_groups = {
    'pointnet': 0,
    'joint_encoder': 0,
    'distance_encoder': 0,
    'action_head': 0
}

for name, param in state_dict.items():
    for group in layer_groups.keys():
        if name.startswith(group):
            layer_groups[group] += param.numel()
            break

total_counted = sum(layer_groups.values())
for layer, count in layer_groups.items():
    percentage = (count / total_counted) * 100
    print(f"  {layer:20s}: {count:>8,} params ({percentage:>5.1f}%)")

print("\n5. PARAMETER STATISTICS")
print("-" * 70)
for name, param in state_dict.items():
    if param.dtype in [torch.float32, torch.float16, torch.float64]:
        print(f"  {name:50s} shape={str(param.shape):20s} "
              f"mean={param.mean():.4f} std={param.std():.4f} "
              f"min={param.min():.4f} max={param.max():.4f}")
    else:
        # Handle non-float tensors (like running_mean counters)
        print(f"  {name:50s} shape={str(param.shape):20s} dtype={param.dtype}")

print("\n6. WEIGHT INITIALIZATION HEALTH CHECK")
print("-" * 70)
issues = []

for name, param in state_dict.items():
    if param.dtype not in [torch.float32, torch.float16, torch.float64]:
        continue
    
    # Check for dead neurons
    if 'weight' in name and param.std() < 0.001:
        issues.append(f"⚠️  Very low std in {name} ({param.std():.6f}) - possible dead neurons")
    
    # Check for exploding weights
    if 'weight' in name and param.abs().max() > 10.0:
        issues.append(f"⚠️  Large weights in {name} (max={param.abs().max():.2f})")
    
    # Check for NaN or Inf
    if torch.isnan(param).any():
        issues.append(f"❌ NaN values in {name}")
    if torch.isinf(param).any():
        issues.append(f"❌ Inf values in {name}")

if issues:
    for issue in issues:
        print(f"  {issue}")
else:
    print("  ✓ All weights look healthy")

print("\n7. BATCH NORMALIZATION STATISTICS")
print("-" * 70)
for name, param in state_dict.items():
    if 'running_mean' in name or 'running_var' in name:
        print(f"  {name:50s} mean={param.mean():.6f} std={param.std():.6f}")

print("\n8. MODEL ASSESSMENT")
print("-" * 70)

# Dataset efficiency
samples_per_param = None
if 'train_loss' in checkpoint:
    # Estimate: assuming ~30 demos, ~10 steps each, K=6 sliding window
    estimated_samples = 30 * 10 * (10 - 6)  # rough estimate
    samples_per_param = estimated_samples / total_params if total_params > 0 else 0
    print(f"  Parameters: {total_params:,}")
    print(f"  Estimated training samples: ~{estimated_samples:,}")
    print(f"  Samples per parameter: ~{samples_per_param:.3f}")
    
    if samples_per_param < 0.1:
        print(f"  ❌ SEVERE: Very low samples/param ratio - high overfitting risk")
        print(f"     Recommendation: Collect 5-10x more data OR use smaller model")
    elif samples_per_param < 0.5:
        print(f"  ⚠️  Low samples/param ratio - overfitting likely")
        print(f"     Recommendation: Collect more data or increase augmentation")
    elif samples_per_param < 2.0:
        print(f"  ⚠️  Moderate samples/param ratio - use heavy augmentation")
    else:
        print(f"  ✓ Good samples/param ratio")

# Loss assessment
print(f"\n  Final losses:")
print(f"    Train: {checkpoint['train_loss']:.6f}")
print(f"    Val:   {checkpoint['val_loss']:.6f}")

if checkpoint['train_loss'] > 0.05:
    print(f"  ⚠️  High training loss - model may be underfitting")
    print(f"     Recommendations:")
    print(f"       - Train for more epochs")
    print(f"       - Increase model capacity")
    print(f"       - Lower learning rate")
elif checkpoint['train_loss'] < 0.001:
    print(f"  ⚠️  Very low training loss - possible memorization")
    print(f"     Check if validation loss is much higher")

print("\n9. RECOMMENDED NEXT STEPS")
print("-" * 70)

if checkpoint['val_loss'] < checkpoint['train_loss']:
    print("  1. ⚠️  CRITICAL: Val loss < train loss is unusual")
    print("     - Check for data leakage (same demos in train and val?)")
    print("     - Verify train/val split is correct")
    print("     - Ensure validation set is large enough")

if checkpoint['train_loss'] < 0.02 and checkpoint['val_loss'] / checkpoint['train_loss'] > 1.2:
    print("  2. Model shows some overfitting:")
    print("     - Collect more demonstrations (target: 50-100)")
    print("     - Increase augmentation factor (currently 10x → try 20x)")
    print("     - Add dropout (increase from 0.2 to 0.3)")

print("  3. Test on real robot:")
print("     - Run inference on 10-20 real grasp attempts")
print("     - Measure success rate")
print("     - Analyze failure modes")

print("  4. Data quality check:")
print("     - Verify all demonstrations are high quality")
print("     - Remove any failed grasps from training data")
print("     - Check for consistent joint position recording")

print("\n" + "=" * 70)