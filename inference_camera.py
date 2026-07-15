import os
import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# ============================================================
# 1. RE-DEFINE THE MODEL ARCHITECTURE
# ============================================================
class CornerCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 224 -> 112

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 112 -> 56

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 56 -> 28
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 28 * 28, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ============================================================
# 2. SETUP CONFIGURATION & INFERENCE TRANSFORMS
# ============================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_WEIGHTS = "corner_cnn_best.pt"
IMG_SIZE = 224

# Match the eval_tf configuration exactly from your training script
inference_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ============================================================
# 3. INITIALIZE MODEL & OPEN CAMERA
# ============================================================
print(f"Using device: {DEVICE}")
model = CornerCNN().to(DEVICE)

if os.path.exists(MODEL_WEIGHTS):
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()
    print(f"Successfully loaded weights from {MODEL_WEIGHTS}")
else:
    raise FileNotFoundError(f"Could not find model weights file: {MODEL_WEIGHTS}")

# Using camera index 2 as per your capture script configuration
cap = cv2.VideoCapture(2)
if not cap.isOpened():
    print("Cannot open camera index 2. Trying index 0...")
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Cannot open any camera index")

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 15)

print("\n--- Inference running! Press 'q' or 'ESC' to quit ---")

# ============================================================
# 4. MAIN INFERENCE LOOP
# ============================================================
with torch.no_grad():
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera")
            break

        # 1. Prepare frame for PyTorch model processing
        # Convert OpenCV BGR array to PIL RGB Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        
        # Apply normalization transformations and add batch dimension [1, 3, 224, 224]
        input_tensor = inference_transforms(pil_img).unsqueeze(0).to(DEVICE)

        # 2. Run model inference pipeline
        raw_logit = model(input_tensor)
        probability = torch.sigmoid(raw_logit).item() 

        # 3. Interpret outputs based on alphabetical dataset mapping
        # Index 0 = 'corner', Index 1 = 'no_corner'
        # Therefore: lower probability values = 'corner'
        if probability < 0.5:
            label = "CORNER DETECTED"
            confidence = (1.0 - probability) * 100
            color = (0, 255, 0)  # Bright Green
        else:
            label = "NO CORNER"
            confidence = probability * 100
            color = (0, 0, 255)  # Bright Red

        # 4. Render visual readout display overlay onto the feed frame
        display_frame = frame.copy()
        display_text = f"{label} ({confidence:.1f}%)"
        
        cv2.putText(display_frame, display_text, (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)

        cv2.imshow("Drone Model Inference Feed", display_frame)
        
        # Monitor escape keys
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break

cap.release()
cv2.destroyAllWindows()