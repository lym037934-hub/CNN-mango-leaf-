import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from model import MangoLeafXNet  # Imports your 6-layer architecture

# 1. Defined in strict alphabetical order matching your dataset subfolders!
CLASS_NAMES = ['Anthracnose', 'Bacterial Canker', 'Healthy']  

# 2. Setup the processing device (GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running inference on: {device}")

# 3. Recreate the model architecture and load your best saved weights
num_classes = len(CLASS_NAMES)
model = MangoLeafXNet(num_classes=num_classes)

# Load the saved .pth file weights into the model structure
model.load_state_dict(torch.load(r'D:\CNN Model\best_mangoleafxnet_weights.pth', map_location=device))
model = model.to(device)
model.eval()  # Crucial: Puts the model in evaluation mode

# 4. Define the exact same image preprocessing used during training
transformations = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_leaf_disease(image_path):
    try:
        # FIXED: Now opens the dynamically passed image path
        img = Image.open(image_path).convert('RGB')
        
        # Apply transforms and add a "batch dimension" at index 0
        input_tensor = transformations(img).unsqueeze(0).to(device)
        
        # Disable gradient calculations for lightning-fast testing
        with torch.no_grad():
            outputs = model(input_tensor)
            
            # Apply Softmax to convert raw outputs into probability percentages
            probabilities = torch.nn.functional.softmax(outputs, dim=1)[0]
            
            # Find the class index with the highest probability value
            confidence, class_idx = torch.max(probabilities, dim=0)
            
        # Get the predicted label name string
        predicted_label = CLASS_NAMES[class_idx.item()]
        confidence_percentage = confidence.item() * 100
        
        print("\n=== PREDICTION RESULT ===")
        print(f"Image File: {image_path}")
        print(f"Detected Condition: {predicted_label}")
        print(f"Confidence Level: {confidence_percentage:.2f}%")
        print("=========================")
        
    except FileNotFoundError:
        print(f"\nError: The image file at '{image_path}' was not found. Please check your path.")

# 5. TEST IT: Point to whatever image you want to test!
image_to_test = r'D:\CNN Model\images (1).jpg'
predict_leaf_disease(image_to_test)

#  python predict.py scipt to run 