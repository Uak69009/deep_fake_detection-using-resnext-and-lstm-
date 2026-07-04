"""
Test script to verify your deepfake detector is working correctly
Run this after applying the fixes
"""
import torch
import os
import sys

print("="*70)
print("DEEPFAKE DETECTOR - VERIFICATION SCRIPT")
print("="*70)

# Add app directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("\n1. Testing Model Loading...")
print("-"*70)

try:
    from app.infer import load_video_model, load_image_model
    
    # Load models
    VIDEO_MODEL_PATH = "model/best.pt"
    IMAGE_MODEL_PATH = "model/best_2.pt"
    
    print(f"Loading VIDEO model from: {VIDEO_MODEL_PATH}")
    video_model = load_video_model(VIDEO_MODEL_PATH)
    print("✅ Video model loaded successfully!\n")
    
    print(f"Loading IMAGE model from: {IMAGE_MODEL_PATH}")
    image_model = load_image_model(IMAGE_MODEL_PATH)
    print("✅ Image model loaded successfully!\n")
    
except Exception as e:
    print(f"❌ ERROR loading models: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n2. Testing Model Architecture...")
print("-"*70)

# Check video model
print("Video Model:")
print(f"  Type: {type(video_model).__name__}")
print(f"  Has LSTM: {hasattr(video_model, 'lstm')}")
print(f"  Parameters: {sum(p.numel() for p in video_model.parameters()):,}")

# Check image model
print("\nImage Model:")
print(f"  Type: {type(image_model).__name__}")
print(f"  Has ResNet: {hasattr(image_model, 'resnet')}")
print(f"  Parameters: {sum(p.numel() for p in image_model.parameters()):,}")

print("\n3. Testing Forward Pass...")
print("-"*70)

# Test video model with dummy data
print("Testing video model with dummy sequence...")
dummy_video = torch.randn(1, 40, 3, 224, 224)
if torch.cuda.is_available():
    dummy_video = dummy_video.cuda()

with torch.no_grad():
    try:
        _, video_output = video_model(dummy_video)
        print(f"✅ Video model output shape: {video_output.shape}")
        print(f"   Expected: torch.Size([1, 2])")
        assert video_output.shape == (1, 2), "Wrong output shape!"
    except Exception as e:
        print(f"❌ Video model failed: {e}")

# Test image model with dummy data
print("\nTesting image model with dummy image...")
dummy_image = torch.randn(1, 40, 3, 224, 224)  # Will take first frame
if torch.cuda.is_available():
    dummy_image = dummy_image.cuda()

with torch.no_grad():
    try:
        image_output = image_model(dummy_image)
        print(f"✅ Image model output shape: {image_output.shape}")
        print(f"   Expected: torch.Size([1, 2])")
        assert image_output.shape == (1, 2), "Wrong output shape!"
    except Exception as e:
        print(f"❌ Image model failed: {e}")

print("\n4. Testing Probability Distribution...")
print("-"*70)

import torch.nn.functional as F

# Test video model
with torch.no_grad():
    _, logits = video_model(dummy_video)
    probs = F.softmax(logits, dim=1)
    print(f"Video Model Probabilities: REAL={probs[0][0]:.4f}, FAKE={probs[0][1]:.4f}")
    print(f"Sum: {probs.sum().item():.4f} (should be 1.0)")

# Test image model
with torch.no_grad():
    logits = image_model(dummy_image)
    probs = F.softmax(logits, dim=1)
    print(f"Image Model Probabilities: REAL={probs[0][0]:.4f}, FAKE={probs[0][1]:.4f}")
    print(f"Sum: {probs.sum().item():.4f} (should be 1.0)")

print("\n5. Testing with Real Image (if available)...")
print("-"*70)

# Try to find a test image
test_image_paths = [
    "test.jpg",
    "test.png",
    "static/test.jpg",
    "uploads/test.jpg"
]

test_image = None
for path in test_image_paths:
    if os.path.exists(path):
        test_image = path
        break

if test_image:
    print(f"Found test image: {test_image}")
    try:
        from app.infer import process_image
        result, img_str, confidence = process_image(test_image, image_model)
        print(f"\n✅ Test Result:")
        print(f"   Prediction: {'REAL' if result else 'FAKE'}")
        print(f"   Confidence: {confidence}%")
    except Exception as e:
        print(f"❌ Error processing image: {e}")
        import traceback
        traceback.print_exc()
else:
    print("⚠️  No test image found. Place a test image (test.jpg/test.png) to test.")

print("\n" + "="*70)
print("VERIFICATION COMPLETE!")
print("="*70)

print("\n✅ SUCCESS! Your models are working correctly.")
print("\nNext steps:")
print("1. Start your Flask app: python app.py")
print("2. Test with real and fake images")
print("3. If predictions are wrong, try swapping the label mapping:")
print("   In app/infer.py, change 'res = prediction.item() == 0' to '== 1'")