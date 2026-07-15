import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
import numpy as np
import cv2
import tf_transformations
from collections import deque
import yaml
import math
import os
from datetime import datetime
from sensor_msgs.msg import CompressedImage
from geometry_msgs.msg import PoseArray, Pose, PoseStamped, Point
from nav_msgs.msg import Odometry
from ros2_aruco_interfaces.msg import ArucoMarkers
# from rcl_interfaces.msg import ParameterDescriptor, ParameterType
from std_msgs.msg import Bool, Float32, String, Int32, Int8MultiArray
import subprocess
import re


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

class CombinedPerceptionNode(Node):

    def __init__(self):
        super().__init__("combined_perception_node")

        # ---------------- 1. ARUCO INITIALIZATION ---------------- #

        self.camera_info_path = os.path.expanduser("~/iroc_2026-scripts/zebronics_HD_new.yaml")

        self.declare_parameter("marker_size", 0.09)
        self.declare_parameter("aruco_dictionary_id", "DICT_5X5_100")
        self.declare_parameter("camera_frame", "")
        self.debug_mode = True
        self.show_gui = False
        self.lock_wb_4600 = False  # Set to True to lock white balance at 4600K

        self.mission_complete = False

        self.c = 0
        self.prev_time = 0
        self.window_size = 5
        self.position_history = {}
        self.vel_history = {}

        self.marker_size = 0.09
        dictionary_name = "DICT_5X5_100"
        self.camera_frame = self.get_parameter("camera_frame").value

        self.intrinsic_mat = None
        self.distortion = None
        self.load_camera_info(self.camera_info_path)
        self.max_image_counter_path = os.path.expanduser("~/iroc_2026-scripts/max_image_counter.yaml")
        self.max_image_counter = 1
        self.load_max_img(self.max_image_counter_path)

        try:
            dictionary_id = getattr(cv2.aruco, dictionary_name)
        except AttributeError:
            raise

        self.aruco_dictionary = cv2.aruco.getPredefinedDictionary(dictionary_id)
        self.aruco_parameters = cv2.aruco.DetectorParameters()
        self.detector = cv2.aruco.ArucoDetector(self.aruco_dictionary, self.aruco_parameters)

        # ---------------- 2. LINE DETECTION INITIALIZATION ---------------- #
        self.current_x = 0
        self.current_y = 0
        self.drone_height_meters = 2.0
        self.roll_rad = 0.0
        self.pitch_rad = 0.0
        self.fx = 1430
        self.fy = 1426
        self.focal_length_pixels = (self.fx + self.fy) / 2

        self.corner_history_size = 4
        self.corner_history = []
        self.frames_without_corner = 0
        self.max_frames_without_corner = 5
        self._latest_mask = None

        self.lower_yellow = np.array([16, 89, 162])
        self.upper_yellow = np.array([24, 143, 249])

        self.min_line_length_meters = 0.35
        self.max_lines = 10
        self.angle_threshold = 45
        self.parallel_angle_threshold = 30
        self.parallel_dist_thresh_meters = 0.33

        # Tape-edge pairing (two Canny edges belonging to the same strip)
        self.tape_width_meters = 0.10
        self.tape_edge_angle_threshold = 15

        # Canny edge detection parameters
        self.canny_low = 50
        self.canny_high = 150
        self.roi_dilate_iterations = 2

        # ---------------- 3. ROS & OPENCV SETUP ---------------- #
        camera_index = 0
        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            self.get_logger().warn("Cannot open camera index 0. Trying index 2...")
            camera_index = 2
            self.cap = cv2.VideoCapture(camera_index)

        if not self.cap.isOpened():
            self.get_logger().error("Cannot open any camera index")
        else:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

            # Change this to match your ROS timer
            self.cap.set(cv2.CAP_PROP_FPS, 15)

            self.get_logger().info("Camera successfully opened in 1080p at 15 FPS")
            self.camera_index = camera_index
            # Configure camera settings via v4l2-ctl
            self.configure_camera_controls(camera_index)
        self._wb_dynamic_locked = False
        # frame capturing and self.take_picture subscriber
        self.save_dir = os.path.expanduser("~/captured_frames")
        os.makedirs(self.save_dir, exist_ok=True)

        self.take_picture_sub = self.create_subscription(
            Bool, '/take_picture', self.take_picture_cb, 10
        )
        self.picture_trigger_state = False
        self._latest_frame = None  # cache the latest frame

        # ArUco Publishers
        self.poses_pub = self.create_publisher(PoseArray, "aruco_poses", 10)
        self.markers_pub = self.create_publisher(ArucoMarkers, "aruco_markers", 10)
        self.vel_pub = self.create_publisher(Odometry, 'aruco_vel', 10)
        self.aruco_detected_pub = self.create_publisher(Bool, '/aruco_detected', 10)

        # Line Detection Publishers
        self.boundary_pub = self.create_publisher(Bool, '/boundary_detected', 10)
        self.boundary_offset_pub = self.create_publisher(Point, '/boundary_offset', 10)
        self.front_back_offset_pub = self.create_publisher(Point, '/front_back_offset', 10)
        self.side_line_offset_pub = self.create_publisher(Point, '/side_line_offset', 10)
        self.line1_dist_pub = self.create_publisher(Float32, '/distance1', 10)
        self.line2_dist_pub = self.create_publisher(Float32, '/distance2', 10)
        self.corner_pub = self.create_publisher(Bool, '/corner_detected', 10)
        self.corner_type_pub = self.create_publisher(String, '/corner_type', 10)
        self.line_detect_array_pub = self.create_publisher(Int8MultiArray, '/line_detect_array', 10)
        self.corner_detected_new_pub = self.create_publisher(Bool, '/corner_detected_new', 10)


        # Shared Image Publisher
        self.image_pub = self.create_publisher(CompressedImage, "aruco_debug_image/compressed", qos_profile_sensor_data)
        self.camera_feed_pub = self.create_publisher(CompressedImage, "camera/image_raw/compressed", qos_profile_sensor_data)

        # Height Subscriber
        self.height_sub = self.create_subscription(PoseStamped, '/reference_odom', self.height_callback,
                                                   qos_profile_sensor_data)
        self.mission_complete_sub = self.create_subscription(Bool, '/mission_complete', self.mission_complete_cb, 10)

        # Create a timer to fetch frames at 20 Hz
        timer_period = 1.0 / 20.0
        self.timer = self.create_timer(timer_period, self.timer_callback)

    def mission_complete_cb(self, msg):
        self.mission_complete = msg.data

    # ---------------- YAML LOADER ---------------- #
    def load_max_img(self, file_path):
        try:
            with open(file_path, "r") as file:
                counter_data = yaml.safe_load(file)
                self.max_image_counter = counter_data["count"]
                self.get_logger().info(f"Successfully read the counter {self.max_image_counter}")
        except Exception as e:
            self.get_logger().error(f"Failed to load max_counter from {file_path}. Error: {e}")

    def update_max_counter(self):
        data = {
            "count": self.max_image_counter,
        }
        try:
            with open(self.max_image_counter_path, "w") as file:
                yaml.dump(data, file)
                self.get_logger().info(f"Max Count updated : {self.max_image_counter}")
        except Exception as e:
            self.get_logger().info(f"Error : {e}")

    def load_camera_info(self, file_path):
        try:
            with open(file_path, 'r') as file:
                calib_data = yaml.safe_load(file)
                self.intrinsic_mat = np.array(calib_data['camera_matrix']['data']).reshape((3, 3))
                self.distortion = np.array(calib_data['distortion_coefficients']['data'])
                self.get_logger().info("Camera info loaded successfully from file.")
        except Exception as e:
            self.get_logger().error(f"Failed to load camera info from {file_path}. Error: {e}")
            self.intrinsic_mat = np.eye(3, dtype=np.float32)
            self.distortion = np.zeros(5, dtype=np.float32)

    # ---------------- IMAGE COMPRESSION ---------------- #

    def publish_compressed_image(self, img, timestamp, frame_id):
        h, w = img.shape[:2]
        target_h = 360
        target_w = int(w * (target_h / h))
        small_image = cv2.resize(img, (target_w, target_h))
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        success, encoded_image = cv2.imencode('.jpg', small_image, encode_param)

        if success:
            msg = CompressedImage()
            msg.header.stamp = timestamp
            msg.header.frame_id = frame_id
            msg.format = "jpeg"
            msg.data = encoded_image.tobytes()
            self.image_pub.publish(msg)

    def publish_raw_camera_feed(self, img, timestamp, frame_id):
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
        success, encoded_image = cv2.imencode('.jpg', img, encode_param)

        if success:
            msg = CompressedImage()
            msg.header.stamp = timestamp
            msg.header.frame_id = frame_id
            msg.format = "jpeg"
            msg.data = encoded_image.tobytes()
            self.camera_feed_pub.publish(msg)

    def configure_camera_controls(self, camera_index):
        device_path = f"/dev/video{camera_index}"
        self.get_logger().info(f"Configuring camera controls on {device_path}...")
        try:
            # 1. Enable Auto Exposure (3 = Aperture Priority Mode / Auto)
            subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "exposure_auto=3"], check=False)
            # 2. Configure White Balance based on self.lock_wb_4600
            if getattr(self, "lock_wb_4600", False):
                subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "white_balance_temperature_auto=0"], check=False)
                subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "white_balance_temperature=4600"], check=False)
                self.get_logger().info("Camera: Auto Exposure ON, White Balance LOCKED at 4600K.")
            else:
                subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "white_balance_temperature_auto=1"], check=False)
                self.get_logger().info("Camera: Auto Exposure ON, Auto White Balance ON.")
        except Exception as e:
            self.get_logger().warn(f"Failed to configure camera controls: {e}")

    def lock_wb_to_current_temperature(self):
        """Read the current white balance temperature and lock it in the camera."""
        device_path = f"/dev/video{getattr(self, 'camera_index', 0)}"
        try:
            result = subprocess.run(
                ["v4l2-ctl", "-d", device_path, "--get-ctrl", "white_balance_temperature"],
                capture_output=True, text=True, timeout=2
            )
            output = result.stdout.strip()
            match = re.search(r'\d+', output)
            if match:
                wb_val = int(match.group(0))
                self.get_logger().info(f"[DYNAMIC WB LOCK] Current Auto WB value is {wb_val}K. Locking camera WB to {wb_val}K...")
                subprocess.run(["v4l2-ctl", "-d", device_path, "-c", "white_balance_temperature_auto=0"], check=False)
                subprocess.run(["v4l2-ctl", "-d", device_path, "-c", f"white_balance_temperature={wb_val}"], check=False)
                self.get_logger().info(f"[DYNAMIC WB LOCK] White balance successfully locked at {wb_val}K.")
            else:
                self.get_logger().warn(f"[DYNAMIC WB LOCK] Failed to parse WB value from: '{output}'")
        except Exception as e:
            self.get_logger().warn(f"[DYNAMIC WB LOCK] Failed to lock WB dynamically: {e}")

    # ---------------- DRONE HEIGHT ---------------- #

    def height_callback(self, msg):
        self.drone_height_meters = msg.pose.position.z
        self.current_x = msg.pose.position.x
        self.current_y = msg.pose.position.y
        
        # Extract orientation quaternion and compute euler angles (roll, pitch)
        q = msg.pose.orientation
        q_list = [q.x, q.y, q.z, q.w]
        try:
            self.roll_rad, self.pitch_rad, _ = tf_transformations.euler_from_quaternion(q_list)
        except Exception:
            self.roll_rad = 0.0
            self.pitch_rad = 0.0

        if self.drone_height_meters < 0.05:
            self.drone_height_meters = 0.05
        # self.get_logger().info(f"x: {self.current_x}, y:{self.current_y}, z:{self.drone_height_meters}")

    # TAKING THE PICTURE#
    def take_picture_cb(self, msg: Bool):
        current_signal = msg.data
        if current_signal and not self.picture_trigger_state:
            for _ in range(0, 10):
                ret, cv_image = self.cap.read()
                if not ret:
                    self.get_logger().warn("Failed to grab frame from camera")
                    return
                self._latest_frame = cv_image.copy()
                self.picture_trigger_state = True
                if self._latest_frame is None:
                    self.get_logger().info("Cannot take picture: No frame available.")
                    return

                # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                filename = os.path.join(self.save_dir, f"image_{self.max_image_counter}.jpg")
                self.max_image_counter += 1

                cv2.imwrite(filename, self._latest_frame)

                # Write metadata sidecar file
                self.get_logger().info(f"x: {self.current_x}, y:{self.current_y}, z:{self.drone_height_meters}")
                meta = {
                    "position": {
                        "x": self.current_x,
                        "y": self.current_y,
                        "z": self.drone_height_meters,
                    },
                }

                meta_path = filename.replace(".jpg", ".yaml")
                with open(meta_path, "w") as f:
                    yaml.dump(meta, f)

                self.get_logger().info(f"Saved frame → {filename}")
        elif not current_signal:
            self.picture_trigger_state = False


    def lines_are_similar(self, line1, line2, center_x, center_y, angle_threshold_deg=None, dist_threshold_meters=None):
        # angle_threshold_deg / dist_threshold_meters let this same check be reused
        # for two different jobs: (1) pairing the left/right edges of one tape strip
        # (tight thresholds), and (2) bridging a gap between two pieces of the same
        # edge (looser thresholds). Falls back to the old looser defaults if not given.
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
        # Generic merge pass: raw_lines can be either (x1,y1,x2,y2,length) tuples
        # (straight from Hough) or plain (x1,y1,x2,y2) tuples (output of a previous pass).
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

        if d1 > d2:
            hvx, hvy = hx1 - px, hy1 - py
        else:
            hvx, hvy = hx2 - px, hy2 - py

        vx1, vy1, vx2, vy2 = vertical
        d1 = math.hypot(vx1 - px, vy1 - py)
        d2 = math.hypot(vx2 - px, vy2 - py)

        if d1 > d2:
            vvx, vvy = vx1 - px, vy1 - py
        else:
            vvx, vvy = vx2 - px, vy2 - py

        cross = (hvx * vvy - hvy * vvx)
        return "RIGHT" if cross < 0 else "LEFT"


    def process_line_detection(self, frame):
        height, width = frame.shape[:2]
        center_x = width // 2
        center_y = height // 2

        # Dynamic Threshold calculation based on height
        min_line_length_pixels = (self.min_line_length_meters * self.focal_length_pixels) / self.drone_height_meters

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_yellow, self.upper_yellow)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # External Contour Hole-Filling (Void Removal)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_mask = np.zeros_like(mask)
        for cnt in contours:
            if cv2.contourArea(cnt) > 300:  # Remove small background noise blobs
                cv2.drawContours(filled_mask, [cnt], -1, 255, -1)  # Fill the interior completely
        mask = filled_mask

        # Apply Gaussian Blur directly to the binary mask to create smooth transition gradients
        blurred_mask = cv2.GaussianBlur(mask, (7, 7), 0)
        self._latest_mask = blurred_mask.copy()

        # Run Canny Edge Detection on the blurred mask
        edges = cv2.Canny(blurred_mask, self.canny_low, self.canny_high)

        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=50, minLineLength=min_line_length_pixels, maxLineGap=20)

        raw_lines = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                length = line_length(x1, y1, x2, y2)
                if length >= min_line_length_pixels:
                    raw_lines.append((x1, y1, x2, y2, length))

        # Canny gives two edges per tape strip (left side + right side), not one
        # centerline. Pass 1 pairs those two edges together with tight angle/distance
        # thresholds (they must be near-parallel and only ~one tape-width apart).
        # Pass 2 then bridges gaps between separate pieces of what is now one
        # centerline per edge (looser thresholds, same as before).
        tape_paired = self.merge_lines_pass(raw_lines, center_x, center_y,
                                             angle_threshold_deg=self.tape_edge_angle_threshold,
                                             dist_threshold_meters=self.tape_width_meters)
        merged_lines = self.merge_lines_pass(tape_paired, center_x, center_y,
                                              angle_threshold_deg=self.parallel_angle_threshold,
                                              dist_threshold_meters=self.parallel_dist_thresh_meters)

        line_detected = True if len(merged_lines) > 0 else False

        # One-shot WB Lock: read and lock white balance on the first line detection
        if line_detected and not getattr(self, "lock_wb_4600", False) and not getattr(self, "_wb_dynamic_locked", False):
            self.lock_wb_to_current_temperature()
            self._wb_dynamic_locked = True
        min_distance_pixels_parallel = 999999
        min_distance_pixels_perpendicular = 999999
        closest_line_parallel = None
        closest_line_perpendicular = None        # VISUALIZATION: Overlay the thinned centerline skeleton in Green on the frame
        frame[edges > 0] = [0, 255, 0]

        front_detected = False
        right_detected = False
        back_detected = False
        left_detected = False

        for line in merged_lines:
            x1, y1, x2, y2 = line
            # VISUALIZATION: Draw the detected boundary lines on the frame
            cv2.line(frame, (x1, y1), (x2, y2), (255, 255, 0), 3)  # Cyan line

            dist_pixels = point_to_line_distance(center_x, center_y, line)
            mid_x = (x1 + x2) / 2.0
            mid_y = (y1 + y2) / 2.0

            if (x2 - x1) != 0 and abs((y2 - y1) / (x2 - x1)) <= 1:
                if dist_pixels < min_distance_pixels_parallel:
                    min_distance_pixels_parallel = dist_pixels
                    closest_line_parallel = line
                if mid_y < center_y:
                    front_detected = True
                else:
                    back_detected = True
            else:
                if dist_pixels < min_distance_pixels_perpendicular:
                    min_distance_pixels_perpendicular = dist_pixels
                    closest_line_perpendicular = line
                if mid_x < center_x:
                    left_detected = True
                else:
                    right_detected = True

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

                        # VISUALIZATION: Draw the stable corner point and label
                        cv2.circle(frame, (sx, sy), radius + 5, (255, 0, 255), 3)
                        cv2.putText(frame, "CORNER", (sx + 15, sy - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2, cv2.LINE_AA)

        corner_detected_new = corner_detected or ((front_detected or back_detected) and (left_detected or right_detected))

        if corner_detected_new and not corner_detected:
            if closest_line_parallel is not None and closest_line_perpendicular is not None:
                pt = intersection(closest_line_parallel, closest_line_perpendicular)
                if pt is not None:
                    px, py = pt
                    if 0 <= px < width and 0 <= py < height:
                        cv2.circle(frame, (px, py), 15, (0, 255, 255), 2)
                        cv2.putText(frame, "L-CORNER (LOGIC)", (px + 15, py + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)

        if not corner_detected:
            # No corner this frame. Since the drone keeps moving, a corner point
            # found several frames ago is no longer where the corner actually is
            # in the current image. If we've gone too many frames without a fresh
            # detection, drop the stale history instead of letting it blend with
            # (and drag around) the next real detection.
            self.frames_without_corner += 1
            if self.frames_without_corner > self.max_frames_without_corner:
                self.corner_history = []

        parallel_distance_meters = 0.0
        perpendicular_distance_meters = 0.0

        if closest_line_parallel is not None:
            parallel_distance_meters = min_distance_pixels_parallel * self.drone_height_meters / self.focal_length_pixels
        if closest_line_perpendicular is not None:
            perpendicular_distance_meters = min_distance_pixels_perpendicular * self.drone_height_meters / self.focal_length_pixels

        # Calculate vector to front/back line (closest_line_parallel)
        parallel_offset = (0.0, 0.0)
        parallel_angle = 0.0
        if closest_line_parallel is not None:
            nx, ny = nearest_point_on_line(center_x, center_y, closest_line_parallel)
            vx_pix = nx - center_x
            vy_pix = ny - center_y
            offset_x_m = (vx_pix * self.drone_height_meters) / self.focal_length_pixels
            offset_y_m = (vy_pix * self.drone_height_meters) / self.focal_length_pixels
            parallel_offset = (offset_x_m, offset_y_m)
            x1, y1, x2, y2 = closest_line_parallel
            parallel_angle = math.atan2(y2 - y1, x2 - x1)

        # Calculate vector to side line (closest_line_perpendicular)
        perpend_offset = (0.0, 0.0)
        perpend_angle = 0.0
        if closest_line_perpendicular is not None:
            nx, ny = nearest_point_on_line(center_x, center_y, closest_line_perpendicular)
            vx_pix = nx - center_x
            vy_pix = ny - center_y
            offset_x_m = (vx_pix * self.drone_height_meters) / self.focal_length_pixels
            offset_y_m = (vy_pix * self.drone_height_meters) / self.focal_length_pixels
            perpend_offset = (offset_x_m, offset_y_m)
            x1, y1, x2, y2 = closest_line_perpendicular
            perpend_angle = math.atan2(y2 - y1, x2 - x1)

        return line_detected, parallel_distance_meters, perpendicular_distance_meters, corner_detected, corner_type, parallel_offset, parallel_angle, perpend_offset, perpend_angle, (front_detected, right_detected, back_detected, left_detected), corner_detected_new


    def process_aruco_detection(self, cv_image, current_time, frame_id):
        gray_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
        corners, marker_ids, _ = self.detector.detectMarkers(gray_image)

        isdetected = Bool()
        isdetected.data = False

        if marker_ids is None:
            self.aruco_detected_pub.publish(isdetected)
            return

        cv2.aruco.drawDetectedMarkers(cv_image, corners, marker_ids)

        for corner in corners:
            pts = corner.reshape(4, 2).astype(int)
            cv2.polylines(cv_image, [pts], True, (0, 255, 0), thickness=4)

        markers_msg = ArucoMarkers()
        pose_array = PoseArray()
        vel_msg = Odometry()

        markers_msg.header.frame_id = frame_id
        pose_array.header.frame_id = frame_id
        markers_msg.header.stamp = current_time
        pose_array.header.stamp = current_time

        half_size = self.marker_size / 2.0
        object_points = np.array([
            [-half_size, half_size, 0],
            [half_size, half_size, 0],
            [half_size, -half_size, 0],
            [-half_size, -half_size, 0]
        ], dtype=np.float32)

        for i, marker_id in enumerate(marker_ids):
            corner = corners[i]
            success, rvec, tvec = cv2.solvePnP(object_points, corner, self.intrinsic_mat, self.distortion)
            if not success: continue

            R, _ = cv2.Rodrigues(rvec)
            roll, pitch, yaw = tf_transformations.euler_from_matrix(
                np.vstack((np.hstack((R, np.zeros((3, 1)))), [0, 0, 0, 1]))
            )

            roll = np.degrees(roll)
            pitch = np.degrees(pitch)
            yaw = np.degrees(yaw)

            cv2.drawFrameAxes(cv_image, self.intrinsic_mat, self.distortion, rvec, tvec, self.marker_size * 0.5)

            pose = Pose()
            m_id = int(marker_id[0])
            
            raw_z_optical = float(tvec[2][0])
            if raw_z_optical > 0.05 and self.drone_height_meters > 0.05:
                # Compute tilt-compensated optical depth
                cos_tilt = math.cos(self.roll_rad) * math.cos(self.pitch_rad)
                cos_tilt = max(0.1, cos_tilt)  # Avoid division by zero
                z_target = self.drone_height_meters / cos_tilt
                
                scale_factor = z_target / raw_z_optical
                raw_x = float(tvec[0][0]) * scale_factor
                raw_y = float(tvec[1][0]) * scale_factor
                raw_z = z_target
            else:
                raw_x = float(tvec[0][0])
                raw_y = float(tvec[1][0])
                raw_z = raw_z_optical

            if m_id not in self.position_history:
                self.position_history[m_id] = deque(maxlen=self.window_size)

            self.position_history[m_id].append((raw_x, raw_y, raw_z))
            history = self.position_history[m_id]

            pose.position.x = float(np.median([p[0] for p in history]))
            pose.position.y = float(np.median([p[1] for p in history]))
            pose.position.z = float(np.median([p[2] for p in history]))

            # Euler angles in degrees stored in orientation fields (x: roll, y: pitch, z: yaw)
            pose.orientation.x = float(roll)
            pose.orientation.y = float(pitch)
            pose.orientation.z = float(yaw)
            pose.orientation.w = 1.0

            # ArUco Text Background
            cv2.rectangle(cv_image, (10, 10), (280, 190), (0, 0, 0), -1)
            cv2.rectangle(cv_image, (10, 10), (280, 190), (0, 255, 255), 2)

            lines = [
                f"ID : {m_id}",
                f"X : {pose.position.x:.3f} m",
                f"Y : {pose.position.y:.3f} m",
                f"Z : {pose.position.z:.3f} m",
                f"Roll  : {roll:.1f}",
                f"Pitch : {pitch:.1f}",
                f"Yaw   : {yaw:.1f}"
            ]

            y = 35
            for line in lines:
                cv2.putText(cv_image, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
                y += 25

            pose_array.poses.append(pose)
            markers_msg.poses.append(pose)
            markers_msg.marker_ids.append(m_id)

            time_in_seconds = current_time.sec + (current_time.nanosec * 1e-9)
            dt = time_in_seconds - self.prev_time

            if dt > 0 and self.c == 1:
                raw_vx = (pose.position.x - self.prev_x) / dt
                raw_vy = (pose.position.y - self.prev_y) / dt
                raw_vz = (pose.position.z - self.prev_z) / dt

                if m_id not in self.vel_history:
                    self.vel_history[m_id] = deque(maxlen=self.window_size)
                self.vel_history[m_id].append((raw_vx, raw_vy, raw_vz))

                history2 = self.vel_history[m_id]
                vel_msg.twist.twist.linear.x = float(np.median([p[0] for p in history2]))
                vel_msg.twist.twist.linear.y = float(np.median([p[1] for p in history2]))
                vel_msg.twist.twist.linear.z = float(np.median([p[2] for p in history2]))

            self.prev_x = pose.position.x
            self.prev_y = pose.position.y
            self.prev_z = pose.position.z
            self.prev_time = time_in_seconds
            self.c = 1

        self.poses_pub.publish(pose_array)
        self.markers_pub.publish(markers_msg)
        self.vel_pub.publish(vel_msg)

        isdetected.data = True
        self.aruco_detected_pub.publish(isdetected)

    # ---------------- MAIN TIMER LOOP ---------------- #

    def timer_callback(self):
        ret, cv_image = self.cap.read()
        if not ret:
            self.get_logger().warn("Failed to grab frame from camera")
            return
        self._latest_frame = cv_image.copy()

        current_time = self.get_clock().now().to_msg()
        frame_id = self.camera_frame if self.camera_frame != "" else "camera_link"

        # Publish the clean raw camera feed
        if self.debug_mode:
            self.publish_raw_camera_feed(cv_image, current_time, frame_id)

        detected_msg = Bool()
        d1_msg = Float32()
        d2_msg = Float32()
        c_msg = Bool()
        c_type = String()
        offset_msg = Point()
        front_back_offset_msg = Point()
        side_offset_msg = Point()
        line_detect_array_msg = Int8MultiArray()
        corner_detected_new_msg = Bool()
        
        if not self.mission_complete:

            # 1. Process Boundary/Lines (Modifies cv_image by drawing lines)
            detected, dist1, dist2, c_detected, corner_type, par_offset, par_angle, perp_offset, perp_angle, line_flags, c_detected_new = self.process_line_detection(cv_image)

            # Update Values
            detected_msg.data = detected
            d1_msg.data = float(dist1)
            d2_msg.data = float(dist2)
            c_msg.data = c_detected
            c_type.data = corner_type
            line_detect_array_msg.data = [int(x) for x in line_flags]
            corner_detected_new_msg.data = c_detected_new

            if par_offset[0]**2 + par_offset[1]**2 < perp_offset[0]**2 + perp_offset[1]**2:
                if par_offset[0]**2 + par_offset[1]**2 == 0:
                    nearest_offset = perp_offset
                    nearest_angle = perp_angle
                else:
                    nearest_offset = par_offset
                    nearest_angle = par_angle
            else:
                if perp_offset[0]**2 + perp_offset[1]**2 == 0:
                    nearest_offset = par_offset
                    nearest_angle = par_angle
                else:
                    nearest_offset = perp_offset
                    nearest_angle = perp_angle
            offset_msg.x = float(nearest_offset[0])
            offset_msg.y = float(nearest_offset[1])
            offset_msg.z = float(nearest_angle)

            front_back_offset_msg.x = float(par_offset[0])
            front_back_offset_msg.y = float(par_offset[1])
            front_back_offset_msg.z = float(par_angle)

            side_offset_msg.x = float(perp_offset[0])
            side_offset_msg.y = float(perp_offset[1])
            side_offset_msg.z = float(perp_angle)

            not_detected = Bool()
            not_detected.data = False
            self.aruco_detected_pub.publish(not_detected)

        else:
            # 2. Process ArUco (Modifies the SAME cv_image by drawing markers)
            self.process_aruco_detection(cv_image, current_time, frame_id)
            detected_msg.data = False
            d1_msg.data = float(0)
            d2_msg.data = float(0)
            c_msg.data = False
            c_type.data = "NONE"
            offset_msg.x = 0.0
            offset_msg.y = 0.0
            offset_msg.z = 0.0
            front_back_offset_msg.x = 0.0
            front_back_offset_msg.y = 0.0
            front_back_offset_msg.z = 0.0
            side_offset_msg.x = 0.0
            side_offset_msg.y = 0.0
            side_offset_msg.z = 0.0
            line_detect_array_msg.data = [0, 0, 0, 0]
            corner_detected_new_msg.data = False

        self.boundary_pub.publish(detected_msg)
        self.boundary_offset_pub.publish(offset_msg)
        self.front_back_offset_pub.publish(front_back_offset_msg)
        self.side_line_offset_pub.publish(side_offset_msg)
        self.line1_dist_pub.publish(d1_msg)
        self.line2_dist_pub.publish(d2_msg)
        self.corner_pub.publish(c_msg)
        self.corner_type_pub.publish(c_type)
        self.line_detect_array_pub.publish(line_detect_array_msg)
        self.corner_detected_new_pub.publish(corner_detected_new_msg)

        # 3. Publish the combined, drawn image
        debug_img = cv_image
        if not self.mission_complete and self._latest_mask is not None:
            mask_bgr = cv2.cvtColor(self._latest_mask, cv2.COLOR_GRAY2BGR)
            debug_img = np.hstack((cv_image, mask_bgr))

        if self.debug_mode:
            self.publish_compressed_image(debug_img, current_time, frame_id)

        # Show GUI window if local display is enabled
        if self.show_gui:
            cv2.imshow("Debug Frame", debug_img)
            cv2.waitKey(1)

    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        if self.show_gui:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = CombinedPerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Attempting to save maxcounter")
        node.update_max_counter()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()