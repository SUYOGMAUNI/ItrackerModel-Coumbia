"""
Face Match Pipeline for AI-Based Exam Proctoring System
Uses dlib ResNet for face recognition and MediaPipe for face detection
Compares live webcam feed with registered student images
File: face_match_pipeline.py
"""

import os
import cv2
import numpy as np
import dlib
import psycopg2
from datetime import datetime
import time
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# --- Face Match Parameters ---
FACE_MATCH_THRESHOLD = 0.6  # Euclidean distance threshold (lower = stricter)
CHECK_INTERVAL = 10  # Check face match every N seconds
WARNING_THRESHOLD = 3  # Number of mismatches before critical alert
REGISTERED_IMAGES_DIR = r"D:\Saved Images"

# --- PostgreSQL connection params ---
DB_CONN = {
    'host': 'localhost',
    'database': 'Proctoring',
    'user': 'postgres',
    'password': '526183'
}

# --- Local storage for captured mismatches ---
MISMATCH_CAPTURES_DIR = r"D:\MismatchCaptures"
os.makedirs(MISMATCH_CAPTURES_DIR, exist_ok=True)

# --- Local text logs directory ---
LOGS_DIR = r"D:\logs"
os.makedirs(LOGS_DIR, exist_ok=True)


class FaceMatchPipeline:
    """
    Face Match Pipeline using dlib for recognition
    Matches your documentation's Parallel Face Match Pipeline
    """

    def __init__(self, candidate_id, exam_session_id=None):
        self.candidate_id = candidate_id
        self.exam_session_id = exam_session_id
        self.warning_count = 0
        self.is_monitoring = False

        # Initialize text log file
        self.log_file_path = os.path.join(
            LOGS_DIR,
            f"facematch_{candidate_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        )
        self._write_log("=" * 70)
        self._write_log("FACE MATCH PIPELINE - SESSION STARTED")
        self._write_log(f"Candidate ID: {candidate_id}")
        self._write_log(f"Exam Session ID: {exam_session_id}")
        self._write_log(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._write_log("=" * 70 + "\n")

        # Initialize dlib face recognition
        try:
            # Load dlib models
            self.face_detector = dlib.get_frontal_face_detector()
            self.shape_predictor = dlib.shape_predictor(
                'shape_predictor_68_face_landmarks.dat'
            )
            self.face_recognizer = dlib.face_recognition_model_v1(
                'dlib_face_recognition_resnet_model_v1.dat'
            )
            logger.info("Dlib models loaded successfully")
        except Exception as e:
            logger.error(f"Error loading dlib models: {e}")
            logger.error("Please download models from: http://dlib.net/files/")
            raise

        # Load registered face embedding
        self.registered_embedding = None
        self.registered_image_path = None
        self._load_registered_face()

        # Initialize database
        self._initialize_database()

        # Webcam
        self.cap = None

    def _initialize_database(self):
        """Create necessary database tables"""
        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            # Create face_match_events table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS face_match_events (
                    id SERIAL PRIMARY KEY,
                    candidate_id VARCHAR(100) NOT NULL,
                    exam_session_id VARCHAR(100),
                    timestamp TIMESTAMP NOT NULL,
                    match_status VARCHAR(20),
                    euclidean_distance FLOAT,
                    captured_image_path TEXT,
                    warning_number INTEGER,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            # Create face_match_warnings table
            cur.execute("""
                CREATE TABLE IF NOT EXISTS face_match_warnings (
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

            # Create student_registration table (if not exists)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS student_registration (
                    id SERIAL PRIMARY KEY,
                    candidate_id VARCHAR(100) UNIQUE NOT NULL,
                    name VARCHAR(200),
                    email VARCHAR(200),
                    registered_image_path TEXT,
                    face_embedding BYTEA,
                    registration_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)

            conn.commit()
            cur.close()
            conn.close()
            logger.info("Database tables initialized successfully")

        except Exception as e:
            logger.error(f"Error initializing database: {e}")

    def _load_registered_face(self):
        """Load registered student face from local directory"""
        # Look for image file with candidate_id as filename
        possible_extensions = ['.jpg', '.jpeg', '.png', '.bmp']

        for ext in possible_extensions:
            image_path = os.path.join(REGISTERED_IMAGES_DIR, f"{self.candidate_id}{ext}")
            if os.path.exists(image_path):
                self.registered_image_path = image_path
                logger.info(f"Found registered image: {image_path}")
                break

        if self.registered_image_path is None:
            logger.error(f"No registered image found for candidate: {self.candidate_id}")
            logger.error(f"Please save image as: {REGISTERED_IMAGES_DIR}/{self.candidate_id}.jpg")
            raise FileNotFoundError(f"Registered image not found for {self.candidate_id}")

        # Generate face embedding from registered image
        self.registered_embedding = self._get_face_embedding(self.registered_image_path)

        if self.registered_embedding is None:
            raise ValueError("Could not extract face from registered image")

        logger.info(f"Registered face embedding loaded for: {self.candidate_id}")

    def _write_log(self, message):
        """Write message to text log file"""
        try:
            with open(self.log_file_path, 'a', encoding='utf-8') as f:
                f.write(f"{message}\n")
        except Exception as e:
            logger.error(f"Error writing to log file: {e}")

    def _get_face_embedding(self, image_path_or_frame):
        """
        Extract 128D face embedding using dlib
        Args:
            image_path_or_frame: Either file path (str) or numpy array (frame)
        Returns:
            128D numpy array or None
        """
        try:
            # Load image if path provided
            if isinstance(image_path_or_frame, str):
                img = cv2.imread(image_path_or_frame)
                if img is None:
                    logger.error(f"Could not read image: {image_path_or_frame}")
                    return None
            else:
                img = image_path_or_frame

            # Convert BGR to RGB
            rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Detect face
            faces = self.face_detector(rgb_img, 1)

            if len(faces) == 0:
                logger.warning("No face detected in image")
                return None

            # Use the first/largest face
            face = faces[0]

            # Get facial landmarks
            shape = self.shape_predictor(rgb_img, face)

            # Compute face embedding (128D vector)
            face_embedding = self.face_recognizer.compute_face_descriptor(rgb_img, shape)

            # Convert to numpy array
            embedding = np.array(face_embedding)

            return embedding

        except Exception as e:
            logger.error(f"Error extracting face embedding: {e}")
            return None

    def compare_faces(self, live_embedding):
        """
        Compare live face embedding with registered embedding
        Returns: (match_status, distance)
        """
        if self.registered_embedding is None or live_embedding is None:
            return "ERROR", 999.0

        # Calculate Euclidean distance
        distance = np.linalg.norm(self.registered_embedding - live_embedding)

        # Determine match status
        if distance <= FACE_MATCH_THRESHOLD:
            match_status = "MATCH"
        else:
            match_status = "MISMATCH"

        logger.debug(f"Face comparison - Status: {match_status}, Distance: {distance:.4f}")

        return match_status, float(distance)

    def save_mismatch_capture(self, frame, timestamp, distance):
        """Save frame when face mismatch is detected"""
        filename = f"{self.candidate_id}_mismatch_{timestamp.strftime('%Y%m%d_%H%M%S')}.jpg"
        filepath = os.path.join(MISMATCH_CAPTURES_DIR, filename)

        try:
            # Draw warning text on frame
            cv2.putText(
                frame,
                f"MISMATCH - Distance: {distance:.3f}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2
            )

            cv2.imwrite(filepath, frame)
            logger.info(f"Saved mismatch capture: {filepath}")
            return filepath

        except Exception as e:
            logger.error(f"Error saving mismatch capture: {e}")
            return None

    def log_face_match_event(self, match_status, distance, image_path, timestamp):
        """Log face match event to database and text file"""

        # Write to text log file
        log_message = f"[{timestamp.strftime('%Y-%m-%d %H:%M:%S')}] "
        log_message += f"Status: {match_status} | Distance: {distance:.4f}"

        if match_status == "MISMATCH":
            log_message += f" | WARNING #{self.warning_count}"
            if image_path:
                log_message += f" | Image: {image_path}"

        self._write_log(log_message)

        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            # If mismatch, increment warning count
            if match_status == "MISMATCH":
                self.warning_count += 1

            # Insert face match event
            cur.execute("""
                INSERT INTO face_match_events 
                (candidate_id, exam_session_id, timestamp, match_status, 
                 euclidean_distance, captured_image_path, warning_number)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING id
            """, (
                self.candidate_id,
                self.exam_session_id,
                timestamp,
                match_status,
                distance,
                image_path,
                self.warning_count if match_status == "MISMATCH" else None
            ))

            event_id = cur.fetchone()[0]

            # Update warning count if mismatch
            if match_status == "MISMATCH":
                cur.execute("""
                    INSERT INTO face_match_warnings 
                    (candidate_id, exam_session_id, warning_count, last_warning_time, status)
                    VALUES (%s, %s, %s, %s, %s)
                    ON CONFLICT (candidate_id, exam_session_id) 
                    DO UPDATE SET 
                        warning_count = face_match_warnings.warning_count + 1,
                        last_warning_time = %s,
                        status = CASE 
                            WHEN face_match_warnings.warning_count + 1 >= %s THEN 'CRITICAL'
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

            logger.info(f"Logged face match event #{event_id}: {match_status}")
            return event_id

        except Exception as e:
            logger.error(f"Error logging face match event: {e}")
            return None

    def check_warning_threshold(self):
        """Check if warning threshold exceeded"""
        if self.warning_count >= WARNING_THRESHOLD:
            alert_msg = (
                f"⚠️ FACE MATCH WARNING THRESHOLD EXCEEDED for {self.candidate_id}: "
                f"{self.warning_count} mismatches!"
            )
            logger.critical(alert_msg)
            self._write_log("\n" + "!" * 70)
            self._write_log(alert_msg)
            self._write_log("!" * 70 + "\n")
            self.raise_critical_alert()
            return True
        return False

    def raise_critical_alert(self):
        """Raise critical alert when threshold exceeded"""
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
                'FACE_MISMATCH',
                f'Multiple face mismatches detected: {self.warning_count} warnings',
                datetime.utcnow()
            ))

            conn.commit()
            cur.close()
            conn.close()

            logger.critical(f"Critical alert raised for {self.candidate_id}")

        except Exception as e:
            logger.error(f"Error raising critical alert: {e}")

    def start_monitoring(self):
        """Start face match monitoring"""
        try:
            # Initialize webcam
            self.cap = cv2.VideoCapture(0)

            if not self.cap.isOpened():
                logger.error("Could not open webcam")
                return

            self.is_monitoring = True
            logger.info(f"Face match monitoring started for candidate: {self.candidate_id}")

            self._monitoring_loop()

        except Exception as e:
            logger.error(f"Error starting face match monitoring: {e}")
            self.is_monitoring = False

    def _monitoring_loop(self):
        """Main monitoring loop - periodic face verification"""
        last_check_time = time.time()

        try:
            while self.is_monitoring:
                ret, frame = self.cap.read()

                if not ret:
                    logger.warning("Could not read frame from webcam")
                    time.sleep(1)
                    continue

                # Display live feed
                display_frame = frame.copy()

                # Add status text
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

                # Check if it's time for periodic verification
                current_time = time.time()
                if current_time - last_check_time >= CHECK_INTERVAL:
                    logger.info("Performing periodic face verification...")

                    # Extract face embedding from current frame
                    live_embedding = self._get_face_embedding(frame)

                    if live_embedding is not None:
                        # Compare with registered face
                        match_status, distance = self.compare_faces(live_embedding)

                        timestamp = datetime.utcnow()

                        # Display match status
                        color = (0, 255, 0) if match_status == "MATCH" else (0, 0, 255)
                        cv2.putText(
                            display_frame,
                            f"Status: {match_status} ({distance:.3f})",
                            (10, 90),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            color,
                            2
                        )

                        # Handle mismatch
                        if match_status == "MISMATCH":
                            logger.warning(
                                f"Face mismatch detected! Distance: {distance:.4f} "
                                f"(threshold: {FACE_MATCH_THRESHOLD})"
                            )

                            # Save capture
                            image_path = self.save_mismatch_capture(frame, timestamp, distance)

                            # Log event
                            self.log_face_match_event(match_status, distance, image_path, timestamp)

                            # Check threshold
                            self.check_warning_threshold()
                        else:
                            logger.info(f"Face match verified - Distance: {distance:.4f}")

                            # Log successful match too (optional)
                            self.log_face_match_event(match_status, distance, None, timestamp)
                    else:
                        logger.warning("No face detected in current frame")

                        # Log as no face detected
                        timestamp = datetime.utcnow()
                        self.log_face_match_event("NO_FACE", 999.0, None, timestamp)

                    last_check_time = current_time

                # Show frame
                cv2.imshow('Face Match Monitoring', display_frame)

                # Exit on 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logger.info("Monitoring stopped by user (q pressed)")
                    break

        except KeyboardInterrupt:
            logger.info("Face match monitoring stopped by user")
        except Exception as e:
            logger.error(f"Error in monitoring loop: {e}")
        finally:
            self.stop_monitoring()

    def stop_monitoring(self):
        """Stop face match monitoring"""
        self.is_monitoring = False

        if self.cap:
            self.cap.release()

        cv2.destroyAllWindows()

        # Write session summary to log
        self._write_log("\n" + "=" * 70)
        self._write_log("FACE MATCH PIPELINE - SESSION ENDED")
        self._write_log(f"Ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._write_log(f"Total Warnings: {self.warning_count}")
        self._write_log("=" * 70)

        logger.info(f"Face match monitoring stopped for candidate: {self.candidate_id}")
        logger.info(f"Session log saved to: {self.log_file_path}")

    def get_session_summary(self):
        """Get summary of face match events for this session"""
        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            cur.execute("""
                SELECT 
                    COUNT(*) as total_checks,
                    SUM(CASE WHEN match_status = 'MATCH' THEN 1 ELSE 0 END) as matches,
                    SUM(CASE WHEN match_status = 'MISMATCH' THEN 1 ELSE 0 END) as mismatches,
                    SUM(CASE WHEN match_status = 'NO_FACE' THEN 1 ELSE 0 END) as no_face,
                    AVG(CASE WHEN match_status = 'MATCH' THEN euclidean_distance END) as avg_match_distance,
                    MIN(timestamp) as first_check,
                    MAX(timestamp) as last_check
                FROM face_match_events
                WHERE candidate_id = %s AND exam_session_id = %s
            """, (self.candidate_id, self.exam_session_id))

            result = cur.fetchone()
            cur.close()
            conn.close()

            return {
                'total_checks': result[0] or 0,
                'matches': result[1] or 0,
                'mismatches': result[2] or 0,
                'no_face': result[3] or 0,
                'avg_match_distance': result[4],
                'first_check': result[5],
                'last_check': result[6],
                'warning_count': self.warning_count
            }

        except Exception as e:
            logger.error(f"Error getting session summary: {e}")
            return None


# =============================================================================
# Student Registration Module
# =============================================================================

class StudentRegistration:
    """Handle student registration with face capture"""

    def __init__(self):
        self.face_detector = dlib.get_frontal_face_detector()
        self.shape_predictor = dlib.shape_predictor(
            'shape_predictor_68_face_landmarks.dat'
        )
        self.face_recognizer = dlib.face_recognition_model_v1(
            'dlib_face_recognition_resnet_model_v1.dat'
        )

    def capture_registration_photo(self, candidate_id, name=None, email=None):
        """
        Capture photo from webcam for student registration
        Saves to D:\Saved Images\{candidate_id}.jpg
        """
        logger.info(f"Starting registration photo capture for: {candidate_id}")

        cap = cv2.VideoCapture(0)
        captured = False
        captured_frame = None

        print("\n" + "=" * 60)
        print("STUDENT REGISTRATION - PHOTO CAPTURE")
        print("=" * 60)
        print(f"Candidate ID: {candidate_id}")
        print("\nInstructions:")
        print("  1. Position your face in the center of the frame")
        print("  2. Ensure good lighting")
        print("  3. Look directly at the camera")
        print("  4. Press SPACE to capture, Q to quit")
        print("=" * 60 + "\n")

        try:
            while not captured:
                ret, frame = cap.read()

                if not ret:
                    logger.error("Could not read from webcam")
                    break

                display_frame = frame.copy()

                # Detect face
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                faces = self.face_detector(rgb_frame, 1)

                # Draw face rectangles
                for face in faces:
                    x1, y1, x2, y2 = face.left(), face.top(), face.right(), face.bottom()
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        display_frame,
                        "Face Detected - Press SPACE to capture",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        2
                    )

                # Display instructions
                if len(faces) == 0:
                    cv2.putText(
                        display_frame,
                        "No face detected - Please position your face",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )
                elif len(faces) > 1:
                    cv2.putText(
                        display_frame,
                        "Multiple faces detected - Only one person allowed",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                cv2.imshow('Registration - Photo Capture', display_frame)

                key = cv2.waitKey(1) & 0xFF

                # Capture on SPACE key
                if key == ord(' '):
                    if len(faces) == 1:
                        captured_frame = frame.copy()
                        captured = True
                        logger.info("Photo captured successfully")
                    else:
                        logger.warning("Cannot capture - ensure exactly one face is visible")

                # Quit on Q key
                elif key == ord('q'):
                    logger.info("Registration cancelled by user")
                    break

        finally:
            cap.release()
            cv2.destroyAllWindows()

        if captured and captured_frame is not None:
            # Save image
            os.makedirs(REGISTERED_IMAGES_DIR, exist_ok=True)
            image_path = os.path.join(REGISTERED_IMAGES_DIR, f"{candidate_id}.jpg")
            cv2.imwrite(image_path, captured_frame)
            logger.info(f"Registration photo saved: {image_path}")

            # Generate face embedding
            embedding = self._get_face_embedding(captured_frame)

            if embedding is not None:
                # Save to database
                self._save_registration_to_db(
                    candidate_id, name, email, image_path, embedding
                )

                print(f"\n✅ Registration successful for {candidate_id}")
                print(f"   Image saved: {image_path}")
                return True
            else:
                logger.error("Could not extract face embedding from captured photo")
                return False

        return False

    def _get_face_embedding(self, frame):
        """Extract face embedding from frame"""
        try:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = self.face_detector(rgb_frame, 1)

            if len(faces) == 0:
                return None

            face = faces[0]
            shape = self.shape_predictor(rgb_frame, face)
            embedding = self.face_recognizer.compute_face_descriptor(rgb_frame, shape)

            return np.array(embedding)

        except Exception as e:
            logger.error(f"Error extracting face embedding: {e}")
            return None

    def _save_registration_to_db(self, candidate_id, name, email, image_path, embedding):
        """Save registration info to database"""
        try:
            conn = psycopg2.connect(**DB_CONN)
            cur = conn.cursor()

            # Convert embedding to bytes
            embedding_bytes = psycopg2.Binary(embedding.tobytes())

            cur.execute("""
                INSERT INTO student_registration 
                (candidate_id, name, email, registered_image_path, face_embedding)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (candidate_id) 
                DO UPDATE SET 
                    name = EXCLUDED.name,
                    email = EXCLUDED.email,
                    registered_image_path = EXCLUDED.registered_image_path,
                    face_embedding = EXCLUDED.face_embedding,
                    registration_date = CURRENT_TIMESTAMP
            """, (candidate_id, name, email, image_path, embedding_bytes))

            conn.commit()
            cur.close()
            conn.close()

            logger.info(f"Registration saved to database for {candidate_id}")

        except Exception as e:
            logger.error(f"Error saving registration to database: {e}")


# =============================================================================
# Usage Examples
# =============================================================================

def main():
    """Example usage"""

    print("\n" + "=" * 60)
    print("FACE MATCH PIPELINE - DEMO")
    print("=" * 60)
    print("\nChoose an option:")
    print("  1. Register new student")
    print("  2. Start face match monitoring")
    print("  3. Exit")

    choice = input("\nEnter choice (1-3): ").strip()

    if choice == '1':
        # Registration
        print("\n--- STUDENT REGISTRATION ---")
        candidate_id = input("Enter Candidate ID: ").strip()
        name = input("Enter Name (optional): ").strip() or None
        email = input("Enter Email (optional): ").strip() or None

        registration = StudentRegistration()
        registration.capture_registration_photo(candidate_id, name, email)

    elif choice == '2':
        # Face match monitoring
        print("\n--- FACE MATCH MONITORING ---")
        candidate_id = input("Enter Candidate ID: ").strip()
        exam_session_id = input("Enter Exam Session ID: ").strip()

        pipeline = FaceMatchPipeline(candidate_id, exam_session_id)

        try:
            pipeline.start_monitoring()
        except KeyboardInterrupt:
            pipeline.stop_monitoring()

        # Get summary
        summary = pipeline.get_session_summary()
        if summary:
            print("\n" + "=" * 60)
            print("SESSION SUMMARY")
            print("=" * 60)
            print(f"Total Checks: {summary['total_checks']}")
            print(f"Matches: {summary['matches']}")
            print(f"Mismatches: {summary['mismatches']}")
            print(f"No Face: {summary['no_face']}")
            print(f"Warning Count: {summary['warning_count']}")
            print("=" * 60)

    else:
        print("Exiting...")


if __name__ == "__main__":
    main()