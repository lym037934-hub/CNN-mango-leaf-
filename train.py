import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets
from torch.utils.data import DataLoader
from model import MangoLeafXNet 

# 1. Check for CUDA (GPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 2. Image Preprocessing
transformations = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 3. Load BOTH Train and Validation Datasets
train_dataset = datasets.ImageFolder(root=r'D:\CNN Model\mango.v2i.folder\train', transform=transformations)
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

val_dataset = datasets.ImageFolder(root=r'D:\CNN Model\mango.v2i.folder\valid', transform=transformations)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False) # No need to shuffle validation data

# 4. Initialize Model, Loss, and Optimizer
num_classes = len(train_dataset.classes)
model = MangoLeafXNet(num_classes=num_classes).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.0003) # Lowered learning rate for stability

# 5. Training and Validation Loop
epochs = 30

# NEW: Initialize the best tracker to infinity
best_val_loss = float('inf') 

print("Starting training with validation checking...")

for epoch in range(epochs):
    # --- TRAINING PHASE ---
    model.train()
    running_train_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        running_train_loss += loss.item() * images.size(0)
        
    epoch_train_loss = running_train_loss / len(train_loader.dataset)

    # --- VALIDATION PHASE ---
    model.eval() # Sets the model to evaluation mode (turns off dropout)
    running_val_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad(): # Disables gradient calculation to save memory and speed up
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item() * images.size(0)
            
            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
    epoch_val_loss = running_val_loss / len(val_loader.dataset)
    val_accuracy = (correct / total) * 100
    
    # Print progress for both sets
    print(f"Epoch [{epoch+1}/{epochs}] -> "
          f"Train Loss: {epoch_train_loss:.4f} | "
          f"Val Loss: {epoch_val_loss:.4f} | "
          f"Val Accuracy: {val_accuracy:.2f}%")
          
    # NEW: Check if this epoch is the best one so far based on Val Loss
    if epoch_val_loss < best_val_loss:
        best_val_loss = epoch_val_loss
        # Saves the weights instantly when an improvement happens
        torch.save(model.state_dict(), 'best_mangoleafxnet_weights.pth')
        print(f"   --> Saved new best model weights! (Val Loss dropped to {best_val_loss:.4f})")

print(f"\nTraining complete! The absolute best weights were saved to 'best_mangoleafxnet_weights.pth'")