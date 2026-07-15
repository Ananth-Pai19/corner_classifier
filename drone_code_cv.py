"""
Standalone corner-detection camera capture tool.

Extracted from the full mission perception node - keeps only:
  - camera opening / configuration
  - yellow-tape line + corner detection (for the live overlay)

Adds:
  - a live window showing the camera feed with the detection overlay
  - SPACE  -> saves the current RAW frame (no overlay) to ./captures/
  - q/ESC  -> quits

Usage:
    python3 corner_capture.py
"""

import os
import math
import subprocess
import re

import cv2
import numpy as np


# ============================================================
# HELPER FUNCTIONS (MATH & GEOMETRY)
# ============================================================

def line_angle(x1, y1, x2, y2):
    return math.degrees(math.atan2((y2 - y1), (x2 - x1)))


def line_length(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def angle_difference(a1, a2):
    diff = abs(a1 - a2)
    if diff > 180:
        diff = 360 - diff
    return diff


def intersection(line1, line2):
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    denominator = ((x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4))
    if abs(denominator) < 1e-6:
        return None
    px = (((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denominator)
    py = (((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denominator)
    return int(px), int(py)


def nearest_point_on_line(px, py, line):
    x1, y1, x2, y2 = line
    dx = x2 - x1
    dy = y2 - y1
    if dx == 0 and dy == 0:
        return x1, y1
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0, min(1, t))
    return int(x1 + t * dx), int(y1 + t * dy)


def point_to_line_distance(px, py, line):
    x1, y1, x2, y2 = line
    numerator = abs((y2 - y1) * px - (x2 - x1) * py + x2 * y1 - y2 * x1)
    denominator = math.hypot(y2 - y1, x2 - x1)
    if denominator == 0:
        return 9999
    return numerator / denominator


def merge_two_lines(line1, line2):
    x1, y1, x2, y2 = line1
    x3, y3, x4, y4 = line2
    angle1 = math.atan2(y2 - y1, x2 - x1)
    angle2 = math.atan2(y4 - y3, x4 - x3)
    if abs(angle1 - angle2) > math.pi / 2:
        if angle2 < angle1:
            angle2 += math.pi
        else:
            angle2 -= math.pi
    avg_angle = (angle1 + angle2) / 2
    dx = math.cos(avg_angle)
    dy = math.sin(avg_angle)
    pdx, pdy = -dy, dx
    pts = [(x1, y1), (x2, y2), (x3, y3), (x4, y4)]
    t_vals = [p[0] * dx + p[1] * dy for p in pts]
    p_vals = [p[0] * pdx + p[1] * pdy for p in pts]
    p_mid = sum(p_vals) / 4
    t_min, t_max = min(t_vals), max(t_vals)
    rx1 = int(t_min * dx + p_mid * pdx)
    ry1 = int(t_min * dy + p_mid * pdy)
    rx2 = int(t_max * dx + p_mid * pdx)
    ry2 = int(t_max * dy + p_mid * pdy)
    return (rx1, ry1, rx2, ry2)


# ============================================================
# CORNER / LINE DETECTOR (no ROS - just the CV logic)
# ============================================================

class CornerDetector:
    def __init__(self):
        # No odometry feed in standalone mode, so drone height is fixed.
        # Only affects the meter-scale numbers overlaid on screen, not
        # the corner/line detection itself.
        self.drone_height_meters = 1.0
        self.roll_rad = 0.0
        self.pitch_rad = 0.0
        self.fx = 1430
        self.fy = 1426
        self.focal_length_pixels = (self.fx + self.fy) / 2

        self.corner_history_size = 4
        self.corner_history = []
        self.frames_without_corner = 0
        self.max_frames_without_corner = 5

        self.lower_yellow = np.array([16, 89, 162])
        self.upper_yellow = np.array([24, 143, 249])

        self.min_line_length_meters = 0.35
        self.max_lines = 10
        self.parallel_angle_threshold = 30
        self.parallel_dist_thresh_meters = 0.33

        # Tape-edge pairing (two Canny edges belonging to the same strip)
        self.tape_width_meters = 0.10
        self.tape_edge_angle_threshold = 15

        self.canny_low = 50
        self.canny_high = 150

    def lines_are_similar(self, line1, line2, center_x, center_y,
                           angle_threshold_deg=None, dist_threshold_meters=None):
        if angle_threshold_deg is None:
            angle_threshold_deg = self.parallel_angle_threshold
        if dist_threshold_meters is None:
            dist_threshold_meters = self.parallel_dist_thresh_meters

        angle1 = line_angle(*line1)
        angle2 = line_angle(*line2)
        diff = angle_difference(angle1, angle2)

        if diff > angle_threshold_deg:
            return False

        d1 = point_to_line_distance(center_x, center_y, line1)
        d2 = point_to_line_distance(center_x, center_y, line2)

        parallel_distance_threshold = dist_threshold_meters * self.focal_length_pixels / self.drone_height_meters

        dist = abs(d1 - d2)
        return dist <= parallel_distance_threshold

    def merge_lines_pass(self, raw_lines, center_x, center_y, angle_threshold_deg, dist_threshold_meters):
        sortable = []
        for l in raw_lines:
            if len(l) == 5:
                sortable.append(l)
            else:
                x1, y1, x2, y2 = l
                sortable.append((x1, y1, x2, y2, line_length(x1, y1, x2, y2)))
        sortable = sorted(sortable, key=lambda l: l[4], reverse=True)

        merged = []
        for line_data in sortable:
            candidate = line_data[:4]
            was_merged = False
            for i, accepted in enumerate(merged):
                if self.lines_are_similar(candidate, accepted, center_x, center_y,
                                           angle_threshold_deg, dist_threshold_meters):
                    merged[i] = merge_two_lines(accepted, candidate)
                    was_merged = True
                    break
            if not was_merged:
                merged.append(candidate)
            if len(merged) >= self.max_lines:
                break
        return merged

    def update_corner_history(self, corner):
        self.corner_history.append(corner)
        if len(self.corner_history) > self.corner_history_size:
            self.corner_history.pop(0)

    def get_stable_corner(self):
        if len(self.corner_history) == 0:
            return None
        pts = np.array(self.corner_history, dtype=np.float32)
        (x, y), radius = cv2.minEnclosingCircle(pts)
        return (int(x), int(y)), int(radius)

    def classify_corner(self, line1, line2, corner):
        px, py = corner
        angle1 = abs(line_angle(*line1))

        if angle1 < 45:
            horizontal, vertical = line1, line2
        else:
            horizontal, vertical = line2, line1

        hx1, hy1, hx2, hy2 = horizontal
        d1 = math.hypot(hx1 - px, hy1 - py)
        d2 = math.hypot(hx2 - px, hy2 - py)
        hvx, hvy = (hx1 - px, hy1 - py) if d1 > d2 else (hx2 - px, hy2 - py)

        vx1, vy1, vx2, vy2 = vertical
        d1 = math.hypot(vx1 - px, vy1 - py)
        d2 = math.hypot(vx2 - px, vy2 - py)
        vvx, vvy = (vx1 - px, vy1 - py) if d1 > d2 else (vx2 - px, vy2 - py)

        cross = (hvx * vvy - hvy * vvx)
        return "RIGHT" if cross < 0 else "LEFT"

    def process_line_detection(self, frame):
        """Runs the yellow-tape line + corner detection and draws the overlay
        directly onto `frame` (in place). Returns (corner_detected, corner_type)."""
        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2

        min_line_length_pixels = (self.min_line_length_meters * self.focal_length_pixels) / self.drone_height_meters

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_yellow, self.upper_yellow)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(mask)
        for cnt in contours:
            if cv2.contourArea(cnt) > 300:
                cv2.drawContours(filled_mask, [cnt], -1, 255, -1)
        mask = filled_mask

        blurred_mask = cv2.GaussianBlur(mask, (7, 7), 0)
        edges = cv2.Canny(blurred_mask, self.canny_low, self.canny_high)

        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50,
                                 minLineLength=min_line_length_pixels, maxLineGap=20)

        raw_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = line_length(x1, y1, x2, y2)
                if length >= min_line_length_pixels:
                    raw_lines.append((x1, y1, x2, y2, length))

        tape_paired = self.merge_lines_pass(raw_lines, center_x, center_y,
                                             angle_threshold_deg=self.tape_edge_angle_threshold,
                                             dist_threshold_meters=self.tape_width_meters)
        merged_lines = self.merge_lines_pass(tape_paired, center_x, center_y,
                                              angle_threshold_deg=self.parallel_angle_threshold,
                                              dist_threshold_meters=self.parallel_dist_thresh_meters)

        min_distance_pixels_parallel = 999999
        min_distance_pixels_perpendicular = 999999
        closest_line_parallel = None
        closest_line_perpendicular = None

        frame[edges > 0] = [0, 255, 0]

        for line in merged_lines:
            x1, y1, x2, y2 = line
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 3)

            dist_pixels = point_to_line_distance(center_x, center_y, line)

            if (x2 - x1) != 0 and abs((y2 - y1) / (x2 - x1)) <= 1:
                if dist_pixels < min_distance_pixels_parallel:
                    min_distance_pixels_parallel = dist_pixels
                    closest_line_parallel = line
            else:
                if dist_pixels < min_distance_pixels_perpendicular:
                    min_distance_pixels_perpendicular = dist_pixels
                    closest_line_perpendicular = line

        corner_detected = False
        corner_type = "NONE"

        if closest_line_parallel is not None and closest_line_perpendicular is not None:
            pt = intersection(closest_line_parallel, closest_line_perpendicular)
            if pt is not None:
                px, py = pt
                if 0 <= px < width and 0 <= py < height:
                    self.frames_without_corner = 0
                    self.update_corner_history((px, py))
                    stable_result = self.get_stable_corner()

                    if stable_result is not None:
                        (sx, sy), radius = stable_result
                        corner_detected = True
                        corner_type = self.classify_corner(closest_line_parallel, closest_line_perpendicular, (sx, sy))

                        cv2.circle(frame, (sx, sy), radius + 5, (255, 0, 255), 3)
                        cv2.putText(frame, "CORNER", (sx + 15, sy - 15),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2, cv2.LINE_AA)

        if not corner_detected:
            self.frames_without_corner += 1
            if self.frames_without_corner > self.max_frames_without_corner:
                self.corner_history = []

        return corner_detected, corner_type


# ============================================================
# CAMERA SETUP
# ============================================================

def open_camera():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera index 0. Trying index 2...")
        cap = cv2.VideoCapture(2)

    if not cap.isOpened():
        raise RuntimeError("Cannot open any camera index")

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 15)
    print("Camera opened at 1080p / 15 FPS")
    return cap


def configure_camera_controls(camera_index):
    device_path = f"/dev/video{camera_index}"
    try:
        subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "exposure_auto=3"], check=False)
        subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "white_balance_temperature_auto=1"], check=False)
        print("Camera: Auto Exposure ON, Auto White Balance ON.")
    except Exception as e:
        print(f"Failed to configure camera controls: {e}")


# ============================================================
# MAIN LOOP
# ============================================================

def main():
    cap = open_camera()
    configure_camera_controls(0)

    detector = CornerDetector()

    save_dir = os.path.join(os.getcwd(), "captures")
    os.makedirs(save_dir, exist_ok=True)

    # Resume numbering from whatever is already in the folder instead of overwriting.
    existing = [f for f in os.listdir(save_dir) if f.startswith("capture_") and f.endswith(".jpg")]
    counter = len(existing) + 1

    print("Live feed running. SPACE = save frame, q/ESC = quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame from camera")
            break

        raw_frame = frame.copy()  # untouched copy for saving
        corner_detected, corner_type = detector.process_line_detection(frame)  # draws overlay onto `frame` in place

        status_text = f"Corner: {corner_type}" if corner_detected else "Corner: none"
        cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Captured: {counter - 1}", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Camera Feed - Corner Detection", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  # SPACE
            filename = os.path.join(save_dir, f"capture_{counter:04d}.jpg")
            cv2.imwrite(filename, raw_frame)
            print(f"Saved {filename}")
            counter += 1
        elif key == ord('q') or key == 27:  # q or ESC
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()