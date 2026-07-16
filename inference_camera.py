import cv2
from ultralytics import YOLO

# ============================================================
# 2. SETUP CONFIGURATION & INFERENCE TRANSFORMS
# ============================================================
MODEL_WEIGHTS = "best.pt"
IMG_SIZE = 224

model = YOLO("best.pt")

# Using camera index 2 as per your capture script configuration
cap = cv2.VideoCapture(2)

if not cap.isOpened():
    raise RuntimeError("Cannot open any camera index")

cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
cap.set(cv2.CAP_PROP_FPS, 15)

print("\n--- Inference running! Press 'q' or 'ESC' to quit ---")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame from camera")
        break

    results = model(frame)
    probs = results[0].probs
    
    # Map index 0 ('corner') and index 1 ('no_corner')
    # probs.data is a list/tensor of probabilities [p_corner, p_no_corner]
    p_corner = float(probs.data[0])
    p_no_corner = float(probs.data[1])

    # Choose the class with the highest probability
    if p_corner > p_no_corner:
        label = "CORNER DETECTED"
        confidence = p_corner * 100
        color = (0, 255, 0)  # Bright Green
    else:
        label = "NO CORNER"
        confidence = p_no_corner * 100
        color = (0, 0, 255)  # Bright Red

    # 4. Render visual readout display overlay onto the feed frame
    display_frame = frame.copy()
    display_text = f"{label} ({confidence:.1f}%)"
    
    cv2.putText(display_frame, display_text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)

    cv2.imshow("Drone Model Inference Feed", display_frame)
    
    # Monitor escape keys
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()