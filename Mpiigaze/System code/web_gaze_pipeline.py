conn = psycopg2.connect(**DB_CONN)
cur = conn.cursor()

# Determine flags (warning_count already incremented above if needed)
no_face = (status == 'NO_FACE') < / an >
< parameter
name = "old_str" > conn = psycopg2.connect(**DB_CONN)
cur = conn.cursor()

# Increment warning count if violation
if is_violation:
    self.warning_count += 1

# Determine flags
no_face = (status == 'NO_FACE')
"""
Webcam Gaze Tracking Pipeline for AI-Based Exam Proctoring System
Uses iTracker model for gaze estimation and MediaPipe for face/eye detection
File: webcam_gaze_pipeline.py
"""

import os
import cv2
import numpy as np
import torch
import psycopg2
from datetime import datetime
import time
import logging
from collections import deque
import mediapipe as mp

# Import iTracker model from separate file
from itracker_model import ITrackerModel, load_trained_model

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Gaze Tracking Parameters ---
CALIBRATION_DURATION = 5  # seconds for baseline calibration
GAZE_CHECK_INTERVAL = 1.0  # Check gaze every N seconds
OFF_SCREEN_THRESHOLD = 0.3  # Distance threshold from baseline
WARNING_THRESHOLD = 3  # Number of off-screen warnings before alert
HISTORY_SIZE = 30  # Keep last N gaze points for smoothing

# Screen boundaries (normalized 0-1)
SAFE_ZONE = {
    'x_min': 0.2,
    'x_max': 0.8,
    'y_min': 0.2,
    'y_max': 0.8
}

# --- PostgreSQL connection params ---
DB_CONN = {
    'host': 'localhost',
    'database': 'Proctoring',
    'user': 'postgres',
    'password': '526183'
}

# --- Local storage for captures ---
GAZE_CAPTURES_DIR = r"D:\GazeCaptures"
os.makedirs(GAZE_CAPTURES_DIR, exist_ok=True)

# --- Local text logs directory ---
LOGS_DIR = r"D:\logs"
os.makedirs(LOGS_DIR, exist_ok=True)


# =============================================================================
# Webcam Gaze Tracking Pipeline
# =============================================================================

class WebcamGazePipeline:
    """
    Webcam Gaze Tracking Pipeline using iTracker
    Matches your documentation's Parallel Webcam Pipeline
    """

    def __init__(self, candidate_id, exam_session_id=None, model_path=None):
        self.candidate_id = candidate_id
        self.exam_session_id = exam_session_id
        self.warning_count = 0
        self.is_monitoring = False
        self.is_calibrated = False

        # Gaze tracking
        self.baseline_gaze = None
        self.gaze_history = deque(maxlen=HISTORY_SIZE)

        # Initialize text log file
        self.log_file_path = os.path.join(
            LOGS_DIR,
            f"gaze_{candidate_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        self._write_log("=" * 70)
        self._write_log("WEBCAM/GAZE PIPELINE - SESSION STARTED")
        self._write_log(f"Candidate ID: {candidate_id}")
        self._write_log(f"Exam Session ID: {exam_session_id}")
        self._write_log(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._write_log("=" * 70 + "\n")

        # Device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")

        # Load iTracker model
        if model_path and os.path.exists(model_path):
            self.model = load_trained_model(model_path, self.device)
            logger.info(f"Loaded pre-trained model from: {model_path}")
        else:
            self.model = ITrackerModel().to(self.device)
            self.model.eval()
            logger.warning("No pre-trained model provided - using randomly initialized weights")
            logger.warning("For production, train the model on MPIIGaze/ETH-XGaze dataset")

        # Initialize MediaPipe for face/eye detection
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh

        self.face_detection = self.mp_face_detection.FaceDetection(
            min_detection_confidence=0.5
        )
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Initialize database
        self._initialize_database()

        # Webcam
        self.cap = None

    def _initialize_database(self):
        """Create necessary database tables"""
        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            # Create gaze_tracking_events table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS gaze_tracking_events (
                    id SERIAL PRIMARY KEY,
                    candidate_id VARCHAR(100) NOT NULL,
                    exam_session_id VARCHAR(100),
                    timestamp TIMESTAMP NOT NULL,
                    gaze_x FLOAT,
                    gaze_y FLOAT,
                    baseline_distance FLOAT,
                    is_off_screen BOOLEAN,
                    no_face_detected BOOLEAN,
                    multiple_faces BOOLEAN,
                    captured_image_path TEXT,
                    warning_number INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Create gaze_warnings table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS gaze_warnings (
                    id SERIAL PRIMARY KEY,
                    candidate_id VARCHAR(100) NOT NULL,
                    exam_session_id VARCHAR(100),
                    warning_count INTEGER,
                    last_warning_time TIMESTAMP,
                    status VARCHAR(50),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(candidate_id, exam_session_id)
                )
            """)

            conn.commit()
            cur.close()
            conn.close()
            logger.info("Database tables initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing database: {e}")

    def _write_log(self, message):
        """Write message to text log file"""
        try:
            with open(self.log_file_path, 'a', encoding='utf-8') as f:
                f.write(f"{message}\n")
        except Exception as e:
            logger.error(f"Error writing to log file: {e}")

    def _detect_face_and_eyes(self, frame):
        """
        Detect face and extract eye regions using MediaPipe
        Returns: dict with face, left_eye, right_eye, face_grid, or None
        """
        try:
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w = frame.shape[:2]

            # Detect face
            face_results = self.face_detection.process(rgb_frame)

            if not face_results.detections:
                return None

            # Check for multiple faces
            if len(face_results.detections) > 1:
                logger.warning("Multiple faces detected!")
                return {'multiple_faces': True}

            # Get face mesh landmarks
            mesh_results = self.face_mesh.process(rgb_frame)

            if not mesh_results.multi_face_landmarks:
                return None

            landmarks = mesh_results.multi_face_landmarks[0]

            # Extract eye landmarks (MediaPipe Face Mesh indices)
            # Left eye: 33, 133, 160, 144, 159, 145
            # Right eye: 362, 263, 387, 373, 380, 374

            left_eye_indices = [33, 133, 160, 159, 158, 157, 173, 144, 145, 153]
            right_eye_indices = [362, 263, 387, 386, 385, 384, 398, 373, 374, 380]

            # Get bounding boxes for eyes
            left_eye_points = [(int(landmarks.landmark[i].x * w),
                                int(landmarks.landmark[i].y * h))
                               for i in left_eye_indices]
            right_eye_points = [(int(landmarks.landmark[i].x * w),
                                 int(landmarks.landmark[i].y * h))
                                for i in right_eye_indices]

            # Calculate bounding boxes with padding
            padding = 20

            # Left eye bbox
            left_x = max(0, min([p[0] for p in left_eye_points]) - padding)
            left_y = max(0, min([p[1] for p in left_eye_points]) - padding)
            left_w = min(w - left_x, max([p[0] for p in left_eye_points]) - left_x + padding)
            left_h = min(h - left_y, max([p[1] for p in left_eye_points]) - left_y + padding)

            # Right eye bbox
            right_x = max(0, min([p[0] for p in right_eye_points]) - padding)
            right_y = max(0, min([p[1] for p in right_eye_points]) - padding)
            right_w = min(w - right_x, max([p[0] for p in right_eye_points]) - right_x + padding)
            right_h = min(h - right_y, max([p[1] for p in right_eye_points]) - right_y + padding)

            # Extract eye crops
            left_eye = frame[left_y:left_y + left_h, left_x:left_x + left_w]
            right_eye = frame[right_y:right_y + right_h, right_x:right_x + right_w]

            # Get face bounding box
            face_bbox = face_results.detections[0].location_data.relative_bounding_box
            face_x = int(face_bbox.xmin * w)
            face_y = int(face_bbox.ymin * h)
            face_w = int(face_bbox.width * w)
            face_h = int(face_bbox.height * h)

            # Extract face region
            face = frame[face_y:face_y + face_h, face_x:face_x + face_w]

            # Create face grid (25x25)
            face_grid = self._create_face_grid(face_x, face_y, face_w, face_h, w, h)

            # Resize images
            left_eye = cv2.resize(left_eye, (224, 224))
            right_eye = cv2.resize(right_eye, (224, 224))
            face = cv2.resize(face, (224, 224))

            return {
                'left_eye': left_eye,
                'right_eye': right_eye,
                'face': face,
                'face_grid': face_grid,
                'multiple_faces': False,
                'face_bbox': (face_x, face_y, face_w, face_h)
            }

        except Exception as e:
            logger.error(f"Error in face/eye detection: {e}")
            return None

    def _create_face_grid(self, face_x, face_y, face_w, face_h, img_w, img_h, grid_size=25):
        """Create 25x25 face grid encoding spatial position"""
        grid = np.zeros((grid_size, grid_size), dtype=np.float32)

        # Normalize face position
        center_x = (face_x + face_w / 2) / img_w
        center_y = (face_y + face_h / 2) / img_h

        # Map to grid coordinates
        grid_x = int(center_x * grid_size)
        grid_y = int(center_y * grid_size)

        # Clip to valid range
        grid_x = np.clip(grid_x, 0, grid_size - 1)
        grid_y = np.clip(grid_y, 0, grid_size - 1)

        # Create Gaussian blob at face position
        y, x = np.ogrid[:grid_size, :grid_size]
        mask = np.exp(-((x - grid_x) ** 2 + (y - grid_y) ** 2) / (2 * 3 ** 2))

        grid = mask

        return grid

    def _preprocess_for_model(self, detection_result):
        """Preprocess images for iTracker model with ImageNet normalization"""
        try:
            # Convert BGR to RGB first
            left_eye = cv2.cvtColor(detection_result['left_eye'], cv2.COLOR_BGR2RGB)
            right_eye = cv2.cvtColor(detection_result['right_eye'], cv2.COLOR_BGR2RGB)
            face = cv2.cvtColor(detection_result['face'], cv2.COLOR_BGR2RGB)

            # Normalize to [0, 1]
            left_eye = left_eye.astype(np.float32) / 255.0
            right_eye = right_eye.astype(np.float32) / 255.0
            face = face.astype(np.float32) / 255.0

            # Apply ImageNet normalization (same as training)
            # This is CRITICAL for consistency with trained model
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

            left_eye = (left_eye - mean) / std
            right_eye = (right_eye - mean) / std
            face = (face - mean) / std

            # Convert to tensors [B, C, H, W]
            left_eye = torch.from_numpy(left_eye).permute(2, 0, 1).unsqueeze(0).to(self.device)
            right_eye = torch.from_numpy(right_eye).permute(2, 0, 1).unsqueeze(0).to(self.device)
            face = torch.from_numpy(face).permute(2, 0, 1).unsqueeze(0).to(self.device)

            # Face grid
            face_grid = torch.from_numpy(detection_result['face_grid']).unsqueeze(0).unsqueeze(0).to(self.device)

            return left_eye, right_eye, face, face_grid

        except Exception as e:
            logger.error(f"Error in preprocessing: {e}")
            return None

    def _predict_gaze(self, frame):
        """Predict gaze from frame using iTracker"""
        # Detect face and eyes
        detection = self._detect_face_and_eyes(frame)

        if detection is None:
            return None, 'NO_FACE'

        if detection.get('multiple_faces'):
            return None, 'MULTIPLE_FACES'

        # Preprocess for model
        preprocessed = self._preprocess_for_model(detection)

        if preprocessed is None:
            return None, 'PREPROCESSING_ERROR'

        left_eye, right_eye, face, face_grid = preprocessed

        # Predict gaze
        with torch.no_grad():
            gaze = self.model(left_eye, right_eye, face, face_grid)

        # Convert to numpy
        gaze_point = gaze.cpu().numpy()[0]

        # Apply sigmoid to normalize to [0, 1]
        gaze_x = 1 / (1 + np.exp(-gaze_point[0]))
        gaze_y = 1 / (1 + np.exp(-gaze_point[1]))

        return (gaze_x, gaze_y), 'SUCCESS'

    def _calibrate_baseline(self):
        """Calibrate baseline gaze during first N seconds"""
        logger.info(f"Starting {CALIBRATION_DURATION}s calibration period...")
        logger.info("Please look at the screen center")

        calibration_gazes = []
        start_time = time.time()

        while time.time() - start_time < CALIBRATION_DURATION:
            ret, frame = self.cap.read()

            if not ret:
                continue

            # Display calibration message
            display_frame = frame.copy()
            remaining = int(CALIBRATION_DURATION - (time.time() - start_time))
            cv2.putText(
                display_frame,
                f"CALIBRATING... {remaining}s",
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 255, 255),
                3
            )
            cv2.putText(
                display_frame,
                "Look at the screen center",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 255),
                2
            )

            # Draw center target
            h, w = display_frame.shape[:2]
            cv2.circle(display_frame, (w // 2, h // 2), 20, (0, 255, 255), 3)
            cv2.circle(display_frame, (w // 2, h // 2), 5, (0, 255, 255), -1)

            cv2.imshow('Gaze Tracking - Calibration', display_frame)
            cv2.waitKey(1)

            # Predict gaze
            gaze, status = self._predict_gaze(frame)

            if status == 'SUCCESS' and gaze is not None:
                calibration_gazes.append(gaze)

        if len(calibration_gazes) > 0:
            # Calculate average baseline
            self.baseline_gaze = np.mean(calibration_gazes, axis=0)
            self.is_calibrated = True
            logger.info(f"✓ Calibration complete! Baseline: ({self.baseline_gaze[0]:.3f}, {self.baseline_gaze[1]:.3f})")
        else:
            logger.error("✗ Calibration failed - no valid gaze points detected")
            self.is_calibrated = False

    def _check_gaze_violation(self, gaze_point):
        """Check if gaze is off-screen or outside safe zone"""
        if gaze_point is None or not self.is_calibrated:
            return False, 0.0

        # Calculate distance from baseline
        distance = np.linalg.norm(np.array(gaze_point) - self.baseline_gaze)

        # Check if outside safe zone
        x, y = gaze_point
        in_safe_zone = (
                SAFE_ZONE['x_min'] <= x <= SAFE_ZONE['x_max'] and
                SAFE_ZONE['y_min'] <= y <= SAFE_ZONE['y_max']
        )

        is_violation = distance > OFF_SCREEN_THRESHOLD or not in_safe_zone

        return is_violation, distance

    def _save_violation_capture(self, frame, timestamp, gaze_point, distance):
        """Save frame when violation detected"""
        filename = f"{self.candidate_id}_gaze_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = os.path.join(GAZE_CAPTURES_DIR, filename)

        try:
            # Draw info on frame
            cv2.putText(
                frame,
                f"OFF-SCREEN - Distance: {distance:.3f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            if gaze_point:
                cv2.putText(
                    frame,
                    f"Gaze: ({gaze_point[0]:.3f}, {gaze_point[1]:.3f})",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            cv2.imwrite(filepath, frame)
            logger.info(f"Saved violation capture: {filepath}")
            return filepath

        except Exception as e:
            logger.error(f"Error saving capture: {e}")
            return None

    def _log_gaze_event(self, gaze_point, distance, is_violation, status,
                        image_path, timestamp):
        """Log gaze event to database and text file"""

        # Write to text log
        log_message = f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S')}] "

        if status == 'NO_FACE':
            log_message += "NO FACE DETECTED"
        elif status == 'MULTIPLE_FACES':
            log_message += "MULTIPLE FACES DETECTED | VIOLATION"
            self.warning_count += 1
            log_message += f" | WARNING #{self.warning_count}"
        elif status == 'SUCCESS':
            if gaze_point:
                log_message += f"Gaze: ({gaze_point[0]:.3f}, {gaze_point[1]:.3f})"
                if distance:
                    log_message += f" | Distance from baseline: {distance:.4f}"

                if is_violation:
                    self.warning_count += 1
                    log_message += f" | OFF-SCREEN | WARNING #{self.warning_count}"
                    if image_path:
                        log_message += f" | Image: {image_path}"

        self._write_log(log_message)

        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            # Increment warning count if violation
            if is_violation:
                self.warning_count += 1

            # Determine flags
            no_face = (status == 'NO_FACE')
            multiple_faces = (status == 'MULTIPLE_FACES')

            cur.execute("""
                INSERT INTO gaze_tracking_events 
                (candidate_id, exam_session_id, timestamp, gaze_x, gaze_y, 
                 baseline_distance, is_off_screen, no_face_detected, multiple_faces,
                 captured_image_path, warning_number)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (
                self.candidate_id,
                self.exam_session_id,
                timestamp,
                gaze_point[0] if gaze_point else None,
                gaze_point[1] if gaze_point else None,
                distance if distance else None,
                is_violation,
                no_face,
                multiple_faces,
                image_path,
                self.warning_count if is_violation else None
            ))

            event_id = cur.fetchone()[0]

            # Update warnings table if violation
            if is_violation:
                cur.execute("""
                    INSERT INTO gaze_warnings 
                    (candidate_id, exam_session_id, warning_count, last_warning_time, status)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (candidate_id, exam_session_id) 
                    DO UPDATE SET 
                        warning_count = gaze_warnings.warning_count + 1,
                        last_warning_time = %s,
                        status = CASE 
                            WHEN gaze_warnings.warning_count + 1 >= %s THEN 'CRITICAL'
                            ELSE 'ACTIVE'
                        END
                """, (
                    self.candidate_id,
                    self.exam_session_id,
                    self.warning_count,
                    timestamp,
                    'ACTIVE',
                    timestamp,
                    WARNING_THRESHOLD
                ))

            conn.commit()
            cur.close()
            conn.close()

            return event_id

        except Exception as e:
            logger.error(f"Error logging gaze event: {e}")
            return None

    def check_warning_threshold(self):
        """Check if warning threshold exceeded"""
        if self.warning_count >= WARNING_THRESHOLD:
            alert_msg = (
                f"⚠️ GAZE WARNING THRESHOLD EXCEEDED for {self.candidate_id}: "
                f"{self.warning_count} violations!"
            )
            logger.critical(alert_msg)
            self._write_log("\n" + "!" * 70)
            self._write_log(alert_msg)
            self._write_log("!" * 70 + "\n")
            self.raise_critical_alert()
            return True
        return False

    def raise_critical_alert(self):
        """Raise critical alert"""
        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            cur.execute("""
                INSERT INTO critical_alerts 
                (candidate_id, exam_session_id, alert_type, alert_message, timestamp)
                VALUES (%s, %s, %s, %s, %s)
            """, (
                self.candidate_id,
                self.exam_session_id,
                'GAZE_VIOLATION',
                f'Multiple gaze violations detected: {self.warning_count} warnings',
                datetime.utcnow()
            ))

            conn.commit()
            cur.close()
            conn.close()

        except Exception as e:
            logger.error(f"Error raising critical alert: {e}")

    def start_monitoring(self, model_path=None):
        """Start gaze tracking monitoring"""
        try:
            # Initialize webcam
            self.cap = cv2.VideoCapture(0)

            if not self.cap.isOpened():
                logger.error("Could not open webcam")
                return

            self.is_monitoring = True
            logger.info(f"Gaze tracking started for candidate: {self.candidate_id}")

            # Calibration phase
            self._calibrate_baseline()

            if not self.is_calibrated:
                logger.error("Calibration failed - stopping monitoring")
                self.stop_monitoring()
                return

            # Start monitoring loop
            self._monitoring_loop()

        except Exception as e:
            logger.error(f"Error starting gaze monitoring: {e}")
            self.is_monitoring = False

    def _monitoring_loop(self):
        """Main gaze monitoring loop"""
        last_check_time = time.time()

        try:
            while self.is_monitoring:
                ret, frame = self.cap.read()

                if not ret:
                    logger.warning("Could not read frame")
                    time.sleep(0.1)
                    continue

                display_frame = frame.copy()

                # Add status overlay
                cv2.putText(
                    display_frame,
                    f"Candidate: {self.candidate_id}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display_frame,
                    f"Warnings: {self.warning_count}/{WARNING_THRESHOLD}",
                    (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0) if self.warning_count < WARNING_THRESHOLD else (0, 0, 255),
                    2
                )

                # Check gaze periodically
                current_time = time.time()
                if current_time - last_check_time >= GAZE_CHECK_INTERVAL:
                    # Predict gaze
                    gaze_point, status = self._predict_gaze(frame)

                    timestamp = datetime.utcnow()
                    is_violation = False
                    distance = 0.0
                    image_path = None

                    if status == 'SUCCESS' and gaze_point:
                        # Check for violation
                        is_violation, distance = self._check_gaze_violation(gaze_point)

                        # Add gaze point to history
                        self.gaze_history.append(gaze_point)

                        # Display gaze info
                        color = (0, 0, 255) if is_violation else (0, 255, 0)
                        cv2.putText(
                            display_frame,
                            f"Gaze: ({gaze_point[0]:.2f}, {gaze_point[1]:.2f})",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2
                        )

                        if is_violation:
                            logger.warning(
                                f"Gaze violation! Point: {gaze_point}, "
                                f"Distance: {distance:.3f}"
                            )

                            # Save capture
                            image_path = self._save_violation_capture(
                                frame, timestamp, gaze_point, distance
                            )

                            # Check threshold
                            self.check_warning_threshold()

                    elif status == 'NO_FACE':
                        logger.warning("No face detected")
                        cv2.putText(
                            display_frame,
                            "NO FACE DETECTED",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )

                    elif status == 'MULTIPLE_FACES':
                        logger.warning("Multiple faces detected")
                        cv2.putText(
                            display_frame,
                            "MULTIPLE FACES DETECTED",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )
                        is_violation = True

                    # Log event
                    self._log_gaze_event(
                        gaze_point, distance, is_violation,
                        status, image_path, timestamp
                    )

                    last_check_time = current_time

                # Show frame
                cv2.imshow('Gaze Tracking', display_frame)

                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("Monitoring stopped by user")
                    break

        except KeyboardInterrupt:
            logger.info("Gaze monitoring stopped by user")
        except Exception as e:
            logger.error(f"Error in monitoring loop: {e}")
        finally:
            self.stop_monitoring()

    def stop_monitoring(self):
        """Stop gaze monitoring"""
        self.is_monitoring = False

        if self.cap:
            self.cap.release()

        cv2.destroyAllWindows()

        # Write session summary to log
        self._write_log("\n" + "=" * 70)
        self._write_log("WEBCAM/GAZE PIPELINE - SESSION ENDED")
        self._write_log(f"Ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._write_log(f"Total Warnings: {self.warning_count}")
        if self.baseline_gaze is not None:
            self._write_log(f"Baseline Gaze: ({self.baseline_gaze[0]:.3f}, {self.baseline_gaze[1]:.3f})")
        self._write_log("=" * 70)

        logger.info(f"Gaze monitoring stopped for candidate: {self.candidate_id}")
        logger.info(f"Session log saved to: {self.log_file_path}")

    def get_session_summary(self):
        """Get summary of gaze tracking events"""
        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            cur.execute("""
                SELECT 
                    COUNT(*) as total_checks,
                    SUM(CASE WHEN is_off_screen THEN 1 ELSE 0 END) as violations,
                    SUM(CASE WHEN no_face_detected THEN 1 ELSE 0 END) as no_face,
                    SUM(CASE WHEN multiple_faces THEN 1 ELSE 0 END) as multiple_faces,
                    AVG(baseline_distance) as avg_distance,
                    MIN(timestamp) as first_check,
                    MAX(timestamp) as last_check
                FROM gaze_tracking_events
                WHERE candidate_id = %s AND exam_session_id = %s
            """, (self.candidate_id, self.exam_session_id))

            result = cur.fetchone()
            cur.close()
            conn.close()

            return {
                'total_checks': result[0] or 0,
                'violations': result[1] or 0,
                'no_face': result[2] or 0,
                'multiple_faces': result[3] or 0,
                'avg_distance': result[4],
                'first_check': result[5],
                'last_check': result[6],
                'warning_count': self.warning_count,
                'baseline_gaze': self.baseline_gaze.tolist() if self.baseline_gaze is not None else None
            }

        except Exception as e:
            logger.error(f"Error getting session summary: {e}")
            return None


# =============================================================================
# Usage Example
# =============================================================================

def main():
    """Example usage"""

    print("\n" + "=" * 60)
    print("GAZE TRACKING PIPELINE - DEMO")
    print("=" * 60)

    candidate_id = input("\nEnter Candidate ID: ").strip()
    exam_session_id = input("Enter Exam Session ID: ").strip()
    model_path = input("Enter model path (or press Enter