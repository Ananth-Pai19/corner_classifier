import cv2
import numpy as np
import onnxruntime as ort  # 1. Import ONNX Runtime

# ============================================================
# CONFIGURATION
# ============================================================
ONNX_MODEL = "yolo_corner_classifier.onnx"
IMG_SIZE = 224

# 2. Load the model using ONNX Runtime instead of cv2.dnn
session = ort.InferenceSession(ONNX_MODEL, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name

cap = cv2.VideoCapture(2) # Changed to 0 assuming internal webcam; change back if needed
if not cap.isOpened():
    raise RuntimeError("Cannot open any camera index")

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 15)

print("\n--- ONNX Runtime Inference running! Press 'q' to quit ---")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera")
        break

    # 1. Preprocess: Resize, scale to [0, 1], swap Red/Blue channels
    blob = cv2.dnn.blobFromImage(
        frame, 
        scalefactor=1.0/255.0, 
        size=(IMG_SIZE, IMG_SIZE), 
        swapRB=True, 
        crop=False
    )
    
    # 3. Run Inference using ONNX Runtime session
    outputs = session.run(None, {input_name: blob})
    
    # 4. Apply Softmax (YOLO outputs logit shapes: e.g., [1, 2])
    logits = outputs[0][0] 
    exp_logits = np.exp(logits - np.max(logits))
    probabilities = exp_logits / np.sum(exp_logits)
    
    p_corner = float(probabilities[0])
    p_no_corner = float(probabilities[1])

    # 5. Map the highest probability class based on a strict 90% threshold
    THRESHOLD = 0.73
    
    if p_corner >= THRESHOLD:
        label = "CORNER DETECTED"
        confidence = p_corner * 100
        color = (0, 255, 0)  # Bright Green
    else:
        label = "NO CORNER"
        # If the model leaned towards corner but missed the threshold, 
        # display the true confidence of 'no_corner' instead.
        confidence = p_corner * 100
        color = (0, 0, 255)  # Bright Red

    # 6. Render display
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