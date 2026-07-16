import cv2
import numpy as np

# ============================================================
# CONFIGURATION
# ============================================================
ONNX_MODEL = "best.onnx"
IMG_SIZE = 224

# Load the ONNX model using OpenCV's Deep Learning Network module
net = cv2.dnn.readNetFromONNX(ONNX_MODEL)

cap = cv2.VideoCapture(2)
if not cap.isOpened():
    raise RuntimeError("Cannot open any camera index")

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 15)

print("\n--- OpenCV ONNX Inference running! Press 'q' to quit ---")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera")
        break

    # 1. Preprocess: Resize, scale to [0, 1], swap Red/Blue channels
    # YOLO expects images normalized by 1/255.0
    blob = cv2.dnn.blobFromImage(
        frame, 
        scalefactor=1.0/255.0, 
        size=(IMG_SIZE, IMG_SIZE), 
        swapRB=True, 
        crop=False
    )
    
    # 2. Pass the preprocessed image into the network
    net.setInput(blob)
    outputs = net.forward()  # Shape: (1, 2) representing [prob_corner, prob_no_corner]
    
    # 3. Apply Softmax to get actual probabilities (OpenCV raw output is logits)
    logits = outputs[0]
    exp_logits = np.exp(logits - np.max(logits))  # Subtract max for numerical stability
    probabilities = exp_logits / np.sum(exp_logits)
    
    p_corner = float(probabilities[0])
    p_no_corner = float(probabilities[1])

    # 4. Map the highest probability class
    if p_corner > p_no_corner:
        label = "CORNER DETECTED"
        confidence = p_corner * 100
        color = (0, 255, 0)  # Bright Green
    else:
        label = "NO CORNER"
        confidence = p_no_corner * 100
        color = (0, 0, 255)  # Bright Red

    # 5. Render display
    display_frame = frame.copy()
    display_text = f"{label} ({confidence:.1f}%)"
    cv2.putText(display_frame, display_text, (30, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)

    cv2.imshow("Drone ONNX Inference Feed", display_frame)
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()