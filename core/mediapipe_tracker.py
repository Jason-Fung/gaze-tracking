# Curiosity Modeling System - MediaPipe Gaze Tracker
# Phase 1: Proof of Concept
#
# Uses MediaPipe Face Mesh with Iris landmarks for accurate gaze tracking

import logging
import cv2
import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass
from threading import Thread, Event
import time

try:
    import mediapipe as mp
except ImportError:
    raise ImportError("mediapipe not installed. Run: pip install mediapipe")

from PyQt6.QtCore import QObject, pyqtSignal, QThread

from data.schemas import GazeEvent, timestamp_now
from core.neural_calibrator import NeuralGazeCalibrator

logger = logging.getLogger(__name__)


# MediaPipe Iris landmark indices
# Face mesh has 468 landmarks, iris landmarks are 468-477
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_IRIS_CENTER = 473
RIGHT_IRIS_CENTER = 468

# Eye corners for gaze direction
LEFT_EYE_INNER = 362
LEFT_EYE_OUTER = 263
RIGHT_EYE_INNER = 133
RIGHT_EYE_OUTER = 33

# Eye top/bottom for vertical tracking
LEFT_EYE_TOP = 386
LEFT_EYE_BOTTOM = 374
RIGHT_EYE_TOP = 159
RIGHT_EYE_BOTTOM = 145


@dataclass
class IrisData:
    """Data from iris detection."""
    left_iris_center: Optional[Tuple[float, float]] = None
    right_iris_center: Optional[Tuple[float, float]] = None
    left_iris_ratio: Optional[Tuple[float, float]] = None  # Position within eye (0-1)
    right_iris_ratio: Optional[Tuple[float, float]] = None
    left_eye_open: bool = True
    right_eye_open: bool = True
    confidence: float = 0.0


@dataclass
class CalibrationPoint:
    """A calibration point mapping iris position to screen position."""
    screen_x: float
    screen_y: float
    left_iris_ratio: Tuple[float, float]
    right_iris_ratio: Tuple[float, float]
    timestamp: float


class MediaPipeGazeTracker(QThread):
    """Gaze tracking using MediaPipe Face Mesh with Iris landmarks.
    
    This runs in a separate thread, capturing video and processing
    iris positions to estimate gaze direction.
    """
    
    # Signals
    gaze_event = pyqtSignal(object)  # Emits GazeEvent
    frame_ready = pyqtSignal(object)  # Emits processed frame (numpy array)
    left_eye_ready = pyqtSignal(object)  # Emits left eye image (numpy array)
    right_eye_ready = pyqtSignal(object)  # Emits right eye image (numpy array)
    iris_data_ready = pyqtSignal(object)  # Emits IrisData
    calibration_point_collected = pyqtSignal(int, int)  # points collected, total
    calibration_complete = pyqtSignal(float)  # quality score
    tracking_started = pyqtSignal()
    tracking_stopped = pyqtSignal()
    error_occurred = pyqtSignal(str)
    
    def __init__(self, camera_id: int = 0, target_fps: int = 30):
        """Initialize the gaze tracker.
        
        Args:
            camera_id: Camera device ID (0 for default webcam)
            target_fps: Target frame rate for processing
        """
        super().__init__()
        
        self.camera_id = camera_id
        self.target_fps = target_fps
        self.frame_delay = 1.0 / target_fps
        
        # State
        self.is_running = False
        self.is_calibrated = False
        self.is_calibrating = False
        self._stop_event = Event()
        
        # MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = None
        
        # Camera
        self.cap = None
        self.frame_width = 640
        self.frame_height = 480
        
        # Screen dimensions (will be set during calibration)
        self.screen_width = 1920
        self.screen_height = 1080
        
        # Calibration data
        self.calibration_points: List[CalibrationPoint] = []
        self.current_calibration_target: Optional[Tuple[float, float]] = None
        
        # Gaze mapping coefficients (computed from calibration)
        self.gaze_model_x = None  # Polynomial coefficients for x
        self.gaze_model_y = None  # Polynomial coefficients for y
        
        # Smoothing
        self.smoothing_enabled = True
        self.smoothing_factor = 0.3  # Exponential smoothing
        self._last_gaze_x = 0.0
        self._last_gaze_y = 0.0
        
        # Neural calibrator for accurate gaze prediction
        self.neural_calibrator = None  # Initialized after screen size is set
        self.use_neural_calibration = True  # Use neural network instead of linear
        self.cursor_tracking_enabled = False  # Track cursor for active learning
        
        # Statistics
        self.total_frames = 0
        self.total_gaze_events = 0
        
        logger.info("MediaPipeGazeTracker initialized")
    
    def set_screen_size(self, width: int, height: int):
        """Set the screen dimensions for gaze mapping.
        
        Args:
            width: Screen width in pixels
            height: Screen height in pixels
        """
        self.screen_width = width
        self.screen_height = height
        
        # Initialize neural calibrator with screen dimensions
        if self.neural_calibrator is None:
            from pathlib import Path
            model_path = Path.home() / ".curiosity" / "gaze_model.pt"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            self.neural_calibrator = NeuralGazeCalibrator(
                screen_width=width,
                screen_height=height,
                model_path=model_path
            )
        else:
            self.neural_calibrator.screen_width = width
            self.neural_calibrator.screen_height = height
        
        logger.info(f"Screen size set to {width}x{height}")
    
    def run(self):
        """Main tracking loop (runs in separate thread)."""
        try:
            self._initialize()
            self.is_running = True
            self.tracking_started.emit()
            
            while not self._stop_event.is_set():
                start_time = time.time()
                
                # Capture frame
                ret, frame = self.cap.read()
                if not ret:
                    logger.warning("Failed to capture frame")
                    continue
                
                # Flip for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame
                iris_data = self._process_frame(frame)
                
                if iris_data and iris_data.confidence > 0.5:
                    self.iris_data_ready.emit(iris_data)
                    
                    # Store current iris data for cursor tracking
                    self._current_iris_data = iris_data
                    
                    # If calibrating, collect point AND show estimated gaze
                    if self.is_calibrating and self.current_calibration_target:
                        self._collect_calibration_point(iris_data)
                        
                        # Estimate gaze using neural network if available
                        if self.neural_calibrator:
                            gaze_x, gaze_y = self.neural_calibrator.predict(
                                iris_data.left_iris_ratio,
                                iris_data.right_iris_ratio
                            )
                        else:
                            # Fallback: Map iris ratio to screen coordinates
                            avg_x = (iris_data.left_iris_ratio[0] + iris_data.right_iris_ratio[0]) / 2
                            gaze_x = (1 - avg_x) * self.screen_width
                            gaze_y = self.screen_height / 2
                        
                        # Emit for visualization during calibration
                        event = GazeEvent(
                            timestamp=timestamp_now(),
                            x=gaze_x,
                            y=gaze_y,
                            confidence=iris_data.confidence * 0.5  # Lower confidence during calibration
                        )
                        self.gaze_event.emit(event)
                    
                    # If calibrated (either neural or linear), compute accurate gaze position
                    elif self.is_calibrated or (self.neural_calibrator and self.neural_calibrator.is_calibrated):
                        gaze_x, gaze_y = self._compute_gaze_position(iris_data)
                        
                        # Apply smoothing
                        if self.smoothing_enabled:
                            gaze_x = self._smooth(gaze_x, self._last_gaze_x)
                            gaze_y = self._smooth(gaze_y, self._last_gaze_y)
                            self._last_gaze_x = gaze_x
                            self._last_gaze_y = gaze_y
                        
                        # Emit gaze event
                        event = GazeEvent(
                            timestamp=timestamp_now(),
                            x=gaze_x,
                            y=gaze_y,
                            confidence=iris_data.confidence
                        )
                        self.gaze_event.emit(event)
                        self.total_gaze_events += 1
                    
                    # Not calibrating and not calibrated - still emit with fallback mapping
                    else:
                        # Use simple linear mapping as fallback
                        avg_x = (iris_data.left_iris_ratio[0] + iris_data.right_iris_ratio[0]) / 2
                        avg_y = (iris_data.left_iris_ratio[1] + iris_data.right_iris_ratio[1]) / 2
                        gaze_x = (1 - avg_x) * self.screen_width
                        gaze_y = avg_y * self.screen_height
                        
                        # Apply smoothing
                        if self.smoothing_enabled:
                            gaze_x = self._smooth(gaze_x, self._last_gaze_x)
                            gaze_y = self._smooth(gaze_y, self._last_gaze_y)
                            self._last_gaze_x = gaze_x
                            self._last_gaze_y = gaze_y
                        
                        event = GazeEvent(
                            timestamp=timestamp_now(),
                            x=gaze_x,
                            y=gaze_y,
                            confidence=iris_data.confidence * 0.3  # Low confidence when uncalibrated
                        )
                        self.gaze_event.emit(event)
                
                # Draw visualization on frame
                self._draw_visualization(frame, iris_data)
                self.frame_ready.emit(frame)
                
                self.total_frames += 1
                
                # Maintain frame rate
                elapsed = time.time() - start_time
                if elapsed < self.frame_delay:
                    time.sleep(self.frame_delay - elapsed)
            
        except Exception as e:
            logger.error(f"Tracking error: {e}")
            self.error_occurred.emit(str(e))
        finally:
            self._cleanup()
            self.is_running = False
            self.tracking_stopped.emit()
    
    def _initialize(self):
        """Initialize camera and MediaPipe."""
        # Try multiple times to open camera
        max_retries = 3
        
        for attempt in range(max_retries):
            # On macOS, use AVFoundation backend
            if attempt == 0:
                self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_AVFOUNDATION)
            else:
                self.cap = cv2.VideoCapture(self.camera_id)
            
            if self.cap.isOpened():
                # Test read
                ret, _ = self.cap.read()
                if ret:
                    logger.info(f"Camera opened successfully on attempt {attempt + 1}")
                    break
                else:
                    self.cap.release()
                    logger.warning(f"Camera opened but can't read frames, attempt {attempt + 1}")
            else:
                logger.warning(f"Failed to open camera, attempt {attempt + 1}")
            
            time.sleep(0.5)
        
        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id} after {max_retries} attempts. Check camera permissions in System Settings > Privacy > Camera")
        
        # Set resolution
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        
        # Log actual camera settings
        actual_w = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        logger.info(f"Camera resolution: {actual_w}x{actual_h}")
        
        # Initialize Face Mesh with iris refinement
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,  # Enables iris landmarks
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        logger.info("Camera and MediaPipe initialized")
    
    def _cleanup(self):
        """Clean up resources."""
        if self.cap:
            self.cap.release()
        if self.face_mesh:
            self.face_mesh.close()
        logger.info("Resources cleaned up")
    
    def _process_frame(self, frame: np.ndarray) -> Optional[IrisData]:
        """Process a frame and extract iris data.
        
        Args:
            frame: BGR image from camera
            
        Returns:
            IrisData if face detected, None otherwise
        """
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            return None
        
        face_landmarks = results.multi_face_landmarks[0]
        h, w = frame.shape[:2]
        
        # Get iris centers
        left_iris = self._get_landmark(face_landmarks, LEFT_IRIS_CENTER, w, h)
        right_iris = self._get_landmark(face_landmarks, RIGHT_IRIS_CENTER, w, h)
        
        if left_iris is None or right_iris is None:
            return None
        
        # Get eye corners for horizontal ratio
        left_inner = self._get_landmark(face_landmarks, LEFT_EYE_INNER, w, h)
        left_outer = self._get_landmark(face_landmarks, LEFT_EYE_OUTER, w, h)
        right_inner = self._get_landmark(face_landmarks, RIGHT_EYE_INNER, w, h)
        right_outer = self._get_landmark(face_landmarks, RIGHT_EYE_OUTER, w, h)
        
        # Get eye top/bottom for vertical ratio
        left_top = self._get_landmark(face_landmarks, LEFT_EYE_TOP, w, h)
        left_bottom = self._get_landmark(face_landmarks, LEFT_EYE_BOTTOM, w, h)
        right_top = self._get_landmark(face_landmarks, RIGHT_EYE_TOP, w, h)
        right_bottom = self._get_landmark(face_landmarks, RIGHT_EYE_BOTTOM, w, h)
        
        # Calculate iris position as ratio within eye (0-1)
        left_ratio = self._calculate_iris_ratio(left_iris, left_inner, left_outer, left_top, left_bottom)
        right_ratio = self._calculate_iris_ratio(right_iris, right_inner, right_outer, right_top, right_bottom)
        
        # Extract eye region images for debugging
        self._extract_eye_regions(frame, left_inner, left_outer, left_top, left_bottom,
                                  right_inner, right_outer, right_top, right_bottom,
                                  left_iris, right_iris)
        
        return IrisData(
            left_iris_center=left_iris,
            right_iris_center=right_iris,
            left_iris_ratio=left_ratio,
            right_iris_ratio=right_ratio,
            confidence=0.9
        )
    
    def _extract_eye_regions(self, frame, left_inner, left_outer, left_top, left_bottom,
                             right_inner, right_outer, right_top, right_bottom,
                             left_iris, right_iris):
        """Extract and emit eye region images for debugging."""
        h, w = frame.shape[:2]
        padding = 10
        
        try:
            # Left eye region
            if all([left_inner, left_outer, left_top, left_bottom]):
                x1 = max(0, int(min(left_inner[0], left_outer[0])) - padding)
                x2 = min(w, int(max(left_inner[0], left_outer[0])) + padding)
                y1 = max(0, int(left_top[1]) - padding)
                y2 = min(h, int(left_bottom[1]) + padding)
                
                if x2 > x1 and y2 > y1:
                    left_eye_img = frame[y1:y2, x1:x2].copy()
                    # Draw iris center on the cropped image
                    iris_x = int(left_iris[0] - x1)
                    iris_y = int(left_iris[1] - y1)
                    cv2.circle(left_eye_img, (iris_x, iris_y), 3, (0, 255, 0), -1)
                    cv2.circle(left_eye_img, (iris_x, iris_y), 8, (0, 255, 0), 1)
                    self.left_eye_ready.emit(left_eye_img)
            
            # Right eye region
            if all([right_inner, right_outer, right_top, right_bottom]):
                x1 = max(0, int(min(right_inner[0], right_outer[0])) - padding)
                x2 = min(w, int(max(right_inner[0], right_outer[0])) + padding)
                y1 = max(0, int(right_top[1]) - padding)
                y2 = min(h, int(right_bottom[1]) + padding)
                
                if x2 > x1 and y2 > y1:
                    right_eye_img = frame[y1:y2, x1:x2].copy()
                    # Draw iris center on the cropped image
                    iris_x = int(right_iris[0] - x1)
                    iris_y = int(right_iris[1] - y1)
                    cv2.circle(right_eye_img, (iris_x, iris_y), 3, (0, 255, 0), -1)
                    cv2.circle(right_eye_img, (iris_x, iris_y), 8, (0, 255, 0), 1)
                    self.right_eye_ready.emit(right_eye_img)
        except Exception as e:
            logger.debug(f"Failed to extract eye regions: {e}")
    
    def _get_landmark(self, landmarks, idx: int, w: int, h: int) -> Optional[Tuple[float, float]]:
        """Get landmark coordinates in pixels."""
        try:
            lm = landmarks.landmark[idx]
            return (lm.x * w, lm.y * h)
        except IndexError:
            return None
    
    def _calculate_iris_ratio(
        self, 
        iris: Tuple[float, float], 
        inner: Tuple[float, float], 
        outer: Tuple[float, float],
        top: Optional[Tuple[float, float]] = None,
        bottom: Optional[Tuple[float, float]] = None
    ) -> Tuple[float, float]:
        """Calculate iris position as ratio within eye bounds.
        
        Returns (x_ratio, y_ratio) where 0.5, 0.5 is center.
        """
        # X ratio: position between inner and outer corner
        eye_width = abs(outer[0] - inner[0])
        if eye_width > 0:
            x_ratio = (iris[0] - min(inner[0], outer[0])) / eye_width
        else:
            x_ratio = 0.5
        
        # Y ratio: position between top and bottom of eye
        if top is not None and bottom is not None:
            eye_height = abs(bottom[1] - top[1])
            if eye_height > 0:
                y_ratio = (iris[1] - top[1]) / eye_height
            else:
                y_ratio = 0.5
        else:
            y_ratio = 0.5
        
        return (np.clip(x_ratio, 0, 1), np.clip(y_ratio, 0, 1))
    
    def _smooth(self, current: float, previous: float) -> float:
        """Apply exponential smoothing."""
        return self.smoothing_factor * current + (1 - self.smoothing_factor) * previous
    
    # ========================
    # Calibration
    # ========================
    
    def start_calibration(self, points: List[Tuple[float, float]]):
        """Start calibration with given screen points.
        
        Args:
            points: List of (x, y) screen coordinates to calibrate at
        """
        self.calibration_points.clear()
        self.is_calibrating = True
        self.is_calibrated = False
        self._calibration_targets = points
        self._calibration_index = 0
        self._samples_per_point = 10  # Collect 10 samples per point
        self._current_samples = 0
        
        if points:
            self.current_calibration_target = points[0]
        
        logger.info(f"Calibration started with {len(points)} points")
    
    def next_calibration_point(self):
        """Move to next calibration point."""
        # Reset sample counter for this point
        self._current_samples = 0
        self._calibration_index += 1
        
        if self._calibration_index < len(self._calibration_targets):
            self.current_calibration_target = self._calibration_targets[self._calibration_index]
            logger.info(f"Calibration point {self._calibration_index + 1}/{len(self._calibration_targets)}")
        else:
            self._finish_calibration()
    
    def _collect_calibration_point(self, iris_data: IrisData):
        """Collect a calibration sample."""
        if not self.current_calibration_target:
            return
        
        # Only collect up to samples_per_point samples
        if hasattr(self, '_current_samples') and self._current_samples >= self._samples_per_point:
            return
        
        point = CalibrationPoint(
            screen_x=self.current_calibration_target[0],
            screen_y=self.current_calibration_target[1],
            left_iris_ratio=iris_data.left_iris_ratio,
            right_iris_ratio=iris_data.right_iris_ratio,
            timestamp=time.time()
        )
        self.calibration_points.append(point)
        
        if hasattr(self, '_current_samples'):
            self._current_samples += 1
        
        self.calibration_point_collected.emit(
            len(self.calibration_points),
            len(self._calibration_targets) * self._samples_per_point if hasattr(self, '_samples_per_point') else 16
        )
    
    def _finish_calibration(self):
        """Finish calibration and compute gaze mapping."""
        self.is_calibrating = False
        self.current_calibration_target = None
        
        if len(self.calibration_points) < 4:
            logger.warning("Not enough calibration points")
            self.calibration_complete.emit(0.0)
            return
        
        # Train neural calibrator with collected data
        if self.neural_calibrator and self.use_neural_calibration:
            logger.info(f"Training neural calibrator with {len(self.calibration_points)} samples")
            
            # Add all calibration points to the neural calibrator
            for point in self.calibration_points:
                self.neural_calibrator.add_sample(
                    left_iris_ratio=point.left_iris_ratio,
                    right_iris_ratio=point.right_iris_ratio,
                    cursor_x=point.screen_x,
                    cursor_y=point.screen_y
                )
            
            # Force train on all data
            self.neural_calibrator.force_train(epochs=20)
            self.neural_calibrator.save_model()
            
            quality = min(1.0, len(self.calibration_points) / 50.0)
            self.is_calibrated = True
            self.calibration_complete.emit(quality)
            logger.info(f"Neural calibration complete with quality {quality:.0%}")
        else:
            # Fallback: Compute linear mapping
            try:
                self._compute_gaze_mapping()
                self.is_calibrated = True
                quality = min(1.0, len(self.calibration_points) / 9.0)
                self.calibration_complete.emit(quality)
                logger.info(f"Linear calibration complete with {len(self.calibration_points)} points")
            except Exception as e:
                logger.error(f"Calibration failed: {e}")
                self.calibration_complete.emit(0.0)
    
    def _compute_gaze_mapping(self):
        """Compute polynomial mapping from iris ratio to screen position."""
        # Extract data
        X = []
        Y_x = []
        Y_y = []
        
        for point in self.calibration_points:
            # Average left and right iris ratios
            avg_x = (point.left_iris_ratio[0] + point.right_iris_ratio[0]) / 2
            avg_y = (point.left_iris_ratio[1] + point.right_iris_ratio[1]) / 2
            X.append([avg_x, avg_y])
            Y_x.append(point.screen_x)
            Y_y.append(point.screen_y)
        
        X = np.array(X)
        Y_x = np.array(Y_x)
        Y_y = np.array(Y_y)
        
        # Simple linear mapping
        # For better accuracy, could use polynomial features or neural network
        self.gaze_model_x = np.polyfit(X[:, 0], Y_x, 1)  # X ratio -> screen X
        self.gaze_model_y = np.polyfit(X[:, 1], Y_y, 1)  # Y ratio -> screen Y
    
    def _compute_gaze_position(self, iris_data: IrisData) -> Tuple[float, float]:
        """Compute screen gaze position from iris data.
        
        Returns:
            (x, y) screen coordinates
        """
        # Prefer neural calibrator if available and calibrated
        if self.use_neural_calibration and self.neural_calibrator and self.neural_calibrator.is_calibrated:
            return self.neural_calibrator.predict(
                iris_data.left_iris_ratio,
                iris_data.right_iris_ratio
            )
        
        # Fallback to linear model
        if self.gaze_model_x is None or self.gaze_model_y is None:
            # Last fallback: simple linear mapping
            avg_x = (iris_data.left_iris_ratio[0] + iris_data.right_iris_ratio[0]) / 2
            avg_y = (iris_data.left_iris_ratio[1] + iris_data.right_iris_ratio[1]) / 2
            return (
                (1 - avg_x) * self.screen_width,
                avg_y * self.screen_height
            )
        
        # Average iris ratios
        avg_x = (iris_data.left_iris_ratio[0] + iris_data.right_iris_ratio[0]) / 2
        avg_y = (iris_data.left_iris_ratio[1] + iris_data.right_iris_ratio[1]) / 2
        
        # Apply linear mapping
        gaze_x = np.polyval(self.gaze_model_x, avg_x)
        gaze_y = np.polyval(self.gaze_model_y, avg_y)
        
        # Clamp to screen bounds
        gaze_x = np.clip(gaze_x, 0, self.screen_width)
        gaze_y = np.clip(gaze_y, 0, self.screen_height)
        
        return (float(gaze_x), float(gaze_y))
    
    # ========================
    # Visualization
    # ========================
    
    def _draw_visualization(self, frame: np.ndarray, iris_data: Optional[IrisData]):
        """Draw iris tracking visualization on frame."""
        if iris_data is None:
            return
        
        # Draw iris centers
        if iris_data.left_iris_center:
            cv2.circle(frame, 
                      (int(iris_data.left_iris_center[0]), int(iris_data.left_iris_center[1])),
                      3, (0, 255, 0), -1)
        
        if iris_data.right_iris_center:
            cv2.circle(frame,
                      (int(iris_data.right_iris_center[0]), int(iris_data.right_iris_center[1])),
                      3, (0, 255, 0), -1)
        
        # Draw info
        cv2.putText(frame, f"Confidence: {iris_data.confidence:.2f}",
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        if self.is_calibrating:
            cv2.putText(frame, "CALIBRATING",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        elif self.is_calibrated:
            cv2.putText(frame, "TRACKING",
                       (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # ========================
    # Control
    # ========================
    
    def stop(self):
        """Stop the tracking thread."""
        self._stop_event.set()
        logger.info("Stop requested")
    
    def get_statistics(self) -> dict:
        """Get tracking statistics."""
        stats = {
            'is_running': self.is_running,
            'is_calibrated': self.is_calibrated,
            'total_frames': self.total_frames,
            'total_gaze_events': self.total_gaze_events,
            'calibration_points': len(self.calibration_points),
            'cursor_tracking': self.cursor_tracking_enabled
        }
        
        # Add neural calibrator stats
        if self.neural_calibrator:
            neural_stats = self.neural_calibrator.get_statistics()
            stats['neural'] = neural_stats
        
        return stats
    
    def update_cursor_position(self, cursor_x: float, cursor_y: float):
        """Feed cursor position for active learning.
        
        Call this continuously while the user is looking at their cursor.
        The neural network will learn to map iris position to cursor position.
        
        Args:
            cursor_x: Cursor X position in screen pixels
            cursor_y: Cursor Y position in screen pixels
        """
        if not self.cursor_tracking_enabled:
            return
        
        if not hasattr(self, '_current_iris_data') or self._current_iris_data is None:
            return
        
        if self.neural_calibrator:
            self.neural_calibrator.add_sample(
                left_iris_ratio=self._current_iris_data.left_iris_ratio,
                right_iris_ratio=self._current_iris_data.right_iris_ratio,
                cursor_x=cursor_x,
                cursor_y=cursor_y
            )
    
    def enable_cursor_tracking(self, enabled: bool = True):
        """Enable or disable cursor tracking for active learning.
        
        When enabled, call update_cursor_position() with the cursor position
        to continuously train the neural calibrator.
        """
        self.cursor_tracking_enabled = enabled
        logger.info(f"Cursor tracking {'enabled' if enabled else 'disabled'}")
    
    def save_calibration(self):
        """Save the neural calibration model."""
        if self.neural_calibrator:
            self.neural_calibrator.save_model()
    
    def reset_calibration(self):
        """Reset calibration data."""
        self.calibration_points.clear()
        self.is_calibrated = False
        self.gaze_model_x = None
        self.gaze_model_y = None
        
        if self.neural_calibrator:
            self.neural_calibrator.reset()
        
        logger.info("Calibration reset")
