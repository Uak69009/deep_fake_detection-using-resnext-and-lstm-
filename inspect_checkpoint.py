import torch
import sys

def inspect_checkpoint(checkpoint_path):
    """Inspect what's inside a PyTorch checkpoint file"""
    print(f"\n{'='*70}")
    print(f"INSPECTING: {checkpoint_path}")
    print(f"{'='*70}")
    
    try:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Check if it's a state dict or has a state dict
        if isinstance(checkpoint, dict):
            if 'state_dict' in checkpoint:
                print("✓ Checkpoint contains 'state_dict' key")
                state_dict = checkpoint['state_dict']
            elif 'model' in checkpoint:
                print("✓ Checkpoint contains 'model' key")
                state_dict = checkpoint['model']
            else:
                print("✓ Checkpoint appears to be a raw state_dict")
                state_dict = checkpoint
        else:
            print("✗ Checkpoint is not a dictionary!")
            return
        
        # Get all keys
        keys = list(state_dict.keys())
        print(f"\nTotal parameters: {len(keys)}")
        
        # Analyze architecture
        print("\n" + "-"*70)
        print("ARCHITECTURE DETECTION:")
        print("-"*70)
        
        has_lstm = any('lstm' in k.lower() for k in keys)
        has_fc = any('fc.' in k for k in keys)
        has_linear = any('linear' in k.lower() for k in keys)
        has_model_prefix = any(k.startswith('model.') for k in keys)
        has_layer_prefix = any(k.startswith('layer') for k in keys)
        
        print(f"Has LSTM layers: {has_lstm}")
        print(f"Has 'fc' layer: {has_fc}")
        print(f"Has 'linear' layer: {has_linear}")
        print(f"Has 'model.' prefix: {has_model_prefix}")
        print(f"Has 'layer' prefix: {has_layer_prefix}")
        
        # Determine architecture
        if has_lstm and has_model_prefix:
            print("\n📹 LIKELY: ResNet + LSTM (Video Model)")
        elif has_layer_prefix and has_fc:
            print("\n🖼️  LIKELY: Plain ResNet (Image Model)")
        else:
            print("\n❓ UNKNOWN architecture")
        
        # Show sample keys
        print("\n" + "-"*70)
        print("FIRST 20 PARAMETER KEYS:")
        print("-"*70)
        for i, key in enumerate(keys[:20]):
            # Get shape if possible
            try:
                shape = tuple(state_dict[key].shape)
                print(f"{i+1:2d}. {key:50s} {shape}")
            except:
                print(f"{i+1:2d}. {key}")
        
        if len(keys) > 20:
            print(f"... and {len(keys)-20} more parameters")
        
        # Show last 10 keys (usually the classifier)
        if len(keys) > 20:
            print("\n" + "-"*70)
            print("LAST 10 PARAMETER KEYS (usually classifier):")
            print("-"*70)
            for i, key in enumerate(keys[-10:]):
                try:
                    shape = tuple(state_dict[key].shape)
                    print(f"{len(keys)-10+i+1:2d}. {key:50s} {shape}")
                except:
                    print(f"{len(keys)-10+i+1:2d}. {key}")
        
        # Check for num_classes
        print("\n" + "-"*70)
        print("CLASSIFICATION LAYER:")
        print("-"*70)
        fc_keys = [k for k in keys if 'fc.weight' in k or 'linear1.weight' in k or 'classifier.weight' in k]
        if fc_keys:
            for k in fc_keys:
                shape = tuple(state_dict[k].shape)
                print(f"Layer: {k}")
                print(f"Shape: {shape}")
                print(f"Output classes: {shape[0]}")
        else:
            print("Could not find final classification layer")
        
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        for path in sys.argv[1:]:
            inspect_checkpoint(path)
    else:
        print("Usage: python inspect_checkpoint.py <checkpoint_path> [checkpoint_path2 ...]")
        print("\nExample:")
        print("  python inspect_checkpoint.py model/best.pt model/best_2.pt")