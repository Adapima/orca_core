import torch
import json
from pathlib import Path

# Load and analyze checkpoint
checkpoint_path = './checkpoints/best_model.pt'  # Adjust path
checkpoint = torch.load(checkpoint_path, map_location='cpu')

print("=" * 70)
print("MODEL CHECKPOINT ANALYSIS")
print("=" * 70)

print("\n1. CHECKPOINT KEYS:")
print("-" * 70)
for key in checkpoint.keys():
    if isinstance(checkpoint[key], dict):
        print(f"  {key}: {type(checkpoint[key])} with {len(checkpoint[key])} items")
    else:
        print(f"  {key}: {type(checkpoint[key])}")

print("\n2. TRAINING METADATA:")
print("-" * 70)
print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
print(f"  Train Loss: {checkpoint.get('train_loss', 'N/A')}")
print(f"  Val Loss: {checkpoint.get('val_loss', 'N/A')}")

if 'config' in checkpoint:
    print(f"\n3. CONFIGURATION:")
    print("-" * 70)
    for key, value in checkpoint['config'].items():
        print(f"  {key}: {value}")

print("\n4. MODEL ARCHITECTURE:")
print("-" * 70)
state_dict = checkpoint['model_state_dict']
total_params = 0
layer_info = {}

for name, param in state_dict.items():
    num_params = param.numel()
    total_params += num_params
    
    # Group by layer
    layer_name = name.split('.')[0]
    if layer_name not in layer_info:
        layer_info[layer_name] = {'params': 0, 'layers': []}
    layer_info[layer_name]['params'] += num_params
    layer_info[layer_name]['layers'].append((name, param.shape, num_params))

print(f"  Total Parameters: {total_params:,}")
print(f"\n  Layer Summary:")
for layer_name, info in layer_info.items():
    print(f"    {layer_name}: {info['params']:,} parameters")

print("\n5. DETAILED LAYER INFO:")
print("-" * 70)
for name, param in state_dict.items():
    print(f"  {name:50s} {str(param.shape):20s} "
          f"mean={param.mean():.4f} std={param.std():.4f}")

print("\n" + "=" * 70)