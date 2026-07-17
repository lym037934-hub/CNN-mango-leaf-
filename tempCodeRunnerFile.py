import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os

# ─────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────

MODEL_PATH  = "D:\\CNN Model\\outputs\\mango.pth"
IMAGE_PATH  = "D:\\CNN Model\\pngtree-mango-leaves-in-green-hue-on-a-white-photo-png-image_14276614.png"   # single image OR folder path
CLASS_NAMES = ["Anthracnose", "Bacterial Canker", "Cutting Weevil", "Die Back" ,"Gall Midge", "Healthy", "Powdery Mildew", "Sooty Mould"]  # must match your training class order
IMG_SIZE    = 224


# ─────────────────────────────────────────────
# 2. LOAD MODEL — ResNet-50 (matches your saved weights)
# ─────────────────────────────────────────────

def load_model(model_path, num_classes):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = models.resnet50(weights=None)

    # Custom fc head — matches fc.1.weight in your saved weights
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features, num_classes),
    )

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    print(f"✅ Model loaded successfully on {device}")
    return model, device


# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────
# 4. PREDICT A SINGLE IMAGE
# ─────────────────────────────────────────────

def predict_image(model, device, image_path):
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_idx = torch.max(probabilities, dim=1)

    predicted_class = CLASS_NAMES[predicted_idx.item()]
    confidence_pct  = confidence.item() * 100

    print(f"  Image      : {os.path.basename(image_path)}")
    print(f"  Prediction : {predicted_class}")
    print(f"  Confidence : {confidence_pct:.2f}%")
    print(f"  All probs  : { {CLASS_NAMES[i]: f'{probabilities[0][i].item()*100:.2f}%' for i in range(len(CLASS_NAMES))} }")
    return predicted_class, confidence_pct


# ─────────────────────────────────────────────
# 5. PREDICT A FOLDER OF IMAGES
# ─────────────────────────────────────────────

def predict_folder(model, device, folder_path):
    supported = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")
    image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(supported)]

    if not image_files:
        print("No images found in folder.")
        return

    print(f"\n📁 Running predictions on {len(image_files)} images in '{folder_path}':\n")
    results = []
    for filename in image_files:
        path = os.path.join(folder_path, filename)
        print(f"─── {filename}")
        cls, conf = predict_image(model, device, path)
        results.append((filename, cls, conf))
        print()

    return results


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model, device = load_model(MODEL_PATH, num_classes=len(CLASS_NAMES))

    if os.path.isdir(IMAGE_PATH):
        predict_folder(model, device, IMAGE_PATH)
    elif os.path.isfile(IMAGE_PATH):
        print(f"\n🔍 Predicting: {IMAGE_PATH}\n")
        predict_image(model, device, IMAGE_PATH)
    else:
        print(f"❌ Path not found: {IMAGE_PATH}")