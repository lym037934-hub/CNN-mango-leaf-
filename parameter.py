import torch
from torchvision import models
import torch.nn as nn

# Recreate the EXACT same model as in your training script
model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

# Replace classifier — USE 3, NOT 8 (this file was trained with 3 classes)
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, 8)  # ← CHANGED to 3
)

# Load your saved weights
state_dict = torch.load(r'D:\CNN Model\outputs\mango4000(1).pth', map_location='cpu')
model.load_state_dict(state_dict)

# Now count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Total parameters: {total_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Approximate model size (FP32): {total_params * 4 / (1024**2):.1f} MB")