# Curiosity Modeling System - Main Window (MediaPipe Version)
# Phase 1: Proof of Concept
#
# PyQt6 main application window with MediaPipe gaze tracking

import logging
from pathlib import Path
from typing import Optional

from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QStatusBar, QPushButton, QLabel, QApplication,
    QTextEdit, QLineEdit, QFrame, QSplitter
)
from PyQt6.QtCore import Qt, QUrl, pyqtSlot, pyqtSignal, QTimer
from PyQt6.QtGui import QImage, QPixmap, QFont, QScreen
import numpy as np

from ui.styles import MAIN_STYLESHEET
from core.mediapipe_tracker import MediaPipeGazeTracker
from core.content_mapper import ContentMapper
from core.session_logger import SessionLogger
from config import get_config

logger = logging.getLogger(__name__)


class GazeIndicator(QWidget):
    """Full-screen transparent overlay for gaze indicator."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        
        # Get screen size
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        
        # Make window transparent and click-through
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | 
            Qt.WindowType.WindowStaysOnTopHint |
            Qt.WindowType.Tool |
            Qt.WindowType.WindowTransparentForInput
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        
        # Gaze position
        self.gaze_x = 0
        self.gaze_y = 0
        self.is_active = False
        
        self.hide()
    
    def move_to(self, x: float, y: float):
        """Update gaze position and repaint."""
        self.gaze_x = int(x)
        self.gaze_y = int(y)
        self.is_active = True
        
        if not self.isVisible():
            self.show()
            self.raise_()
        
        self.update()  # Trigger repaint
    
    def paintEvent(self, event):
        """Paint the gaze indicator."""
        if not self.is_active:
            return
        
        from PyQt6.QtGui import QPainter, QBrush, QPen, QColor
        
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        # Draw red circle with white border
        painter.setPen(QPen(QColor(255, 255, 255), 3))
        painter.setBrush(QBrush(QColor(255, 50, 50)))
        painter.drawEllipse(self.gaze_x - 15, self.gaze_y - 15, 30, 30)
        
        # Draw inner dot
        painter.setBrush(QBrush(QColor(255, 255, 255)))
        painter.drawEllipse(self.gaze_x - 4, self.gaze_y - 4, 8, 8)


class CalibrationOverlay(QWidget):
    """Full-screen calibration overlay."""
    
    point_clicked = pyqtSignal(float, float)  # screen x, y
    calibration_done = pyqtSignal()
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        
        # Get screen size
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        
        # Calibration state
        self.points = self._generate_points(screen.width(), screen.height())
        self.current_index = 0
        self.current_point = None
        
        # Style
        self.setStyleSheet("background-color: rgba(250, 250, 250, 0.95);")
        
        # Layout
        layout = QVBoxLayout(self)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.instruction_label = QLabel("Look at each point and press SPACE")
        self.instruction_label.setStyleSheet("font-size: 18px; color: #333;")
        self.instruction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.instruction_label)
        
        self.progress_label = QLabel("0 / 0")
        self.progress_label.setStyleSheet("font-size: 14px; color: #666;")
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.progress_label)
        
        self.hide()
    
    def _generate_points(self, width: int, height: int) -> list:
        """Generate 16-point calibration grid (4x4)."""
        margin_x = width * 0.1
        margin_y = height * 0.1
        
        points = []
        for row in range(4):
            for col in range(4):
                x = margin_x + (width - 2 * margin_x) * col / 3
                y = margin_y + (height - 2 * margin_y) * row / 3
                points.append((x, y))
        
        return points
    
    def start(self):
        """Start calibration."""
        self.current_index = 0
        self._update_display()
        
        # Get screen geometry and set window to cover it
        screen = QApplication.primaryScreen().geometry()
        self.setGeometry(screen)
        
        # Show the overlay
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()
    
    def _update_display(self):
        """Update the current calibration point display."""
        if self.current_index < len(self.points):
            self.current_point = self.points[self.current_index]
            self.progress_label.setText(f"{self.current_index + 1} / {len(self.points)}")
            self.update()
        else:
            self.calibration_done.emit()
            self.hide()
    
    def paintEvent(self, event):
        """Draw the current calibration point."""
        super().paintEvent(event)
        
        if self.current_point:
            from PyQt6.QtGui import QPainter, QBrush, QPen, QColor
            
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            
            # Draw target point
            x, y = self.current_point
            
            # Outer ring
            painter.setPen(QPen(QColor(0, 0, 0), 2))
            painter.setBrush(QBrush(QColor(0, 0, 0)))
            painter.drawEllipse(int(x) - 15, int(y) - 15, 30, 30)
            
            # Inner dot
            painter.setBrush(QBrush(QColor(255, 255, 255)))
            painter.drawEllipse(int(x) - 5, int(y) - 5, 10, 10)
    
    def keyPressEvent(self, event):
        """Handle key press to advance calibration."""
        if event.key() == Qt.Key.Key_Space:
            if self.current_point:
                self.point_clicked.emit(self.current_point[0], self.current_point[1])
                self.current_index += 1
                self._update_display()
        elif event.key() == Qt.Key.Key_Escape:
            self.hide()


class MainWindow(QMainWindow):
    """Main application window with MediaPipe gaze tracking."""
    
    def __init__(self):
        super().__init__()
        
        self.config = get_config()
        
        # Initialize components
        self.gaze_tracker = MediaPipeGazeTracker()
        self.content_mapper = ContentMapper()
        self.session_logger = SessionLogger()
        
        # LLM interface (lazy loaded)
        self.llm_interface = None
        
        # UI elements
        self.gaze_indicator = None
        self.calibration_overlay = None
        
        # Set up UI
        self._setup_ui()
        self._setup_connections()
        
        logger.info("MainWindow initialized")
    
    def _setup_ui(self):
        """Set up the user interface."""
        # Window settings
        self.setWindowTitle("Curiosity")
        self.setMinimumSize(1000, 700)
        self.resize(1200, 800)
        
        # Apply stylesheet
        self.setStyleSheet(MAIN_STYLESHEET)
        
        # Central widget
        central_widget = QWidget()
        central_widget.setObjectName("centralWidget")
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)
        
        # Left panel - Camera preview
        left_panel = QWidget()
        left_panel.setFixedWidth(300)
        left_panel.setStyleSheet("background-color: #1a1a1a;")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(16, 16, 16, 16)
        
        # Camera preview label
        self.camera_label = QLabel("Camera Preview")
        self.camera_label.setStyleSheet("color: rgba(255,255,255,0.5); font-size: 11px;")
        left_layout.addWidget(self.camera_label)
        
        # Camera view
        self.camera_view = QLabel()
        self.camera_view.setFixedSize(268, 200)
        self.camera_view.setStyleSheet("background-color: #000; border: 1px solid rgba(255,255,255,0.1);")
        self.camera_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.camera_view.setText("Camera Off")
        left_layout.addWidget(self.camera_view)
        
        # Status
        self.status_label = QLabel("Status: Ready")
        self.status_label.setStyleSheet("color: rgba(255,255,255,0.7); font-size: 12px; margin-top: 16px;")
        left_layout.addWidget(self.status_label)
        
        self.stats_label = QLabel("Fixations: 0")
        self.stats_label.setStyleSheet("color: rgba(255,255,255,0.5); font-size: 11px;")
        left_layout.addWidget(self.stats_label)
        
        # Buttons - use explicit light styling for dark background
        button_style = """
            QPushButton {
                background-color: #ffffff;
                color: #1a1a1a;
                border: none;
                padding: 10px 20px;
                font-size: 13px;
                margin-top: 8px;
            }
            QPushButton:hover {
                background-color: #e0e0e0;
            }
            QPushButton:pressed {
                background-color: #cccccc;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
        """
        
        self.start_btn = QPushButton("Start Tracking")
        self.start_btn.setStyleSheet(button_style)
        self.start_btn.clicked.connect(self._on_start_clicked)
        left_layout.addWidget(self.start_btn)
        
        self.calibrate_btn = QPushButton("Calibrate")
        self.calibrate_btn.setStyleSheet(button_style)
        self.calibrate_btn.clicked.connect(self._on_calibrate_clicked)
        self.calibrate_btn.setEnabled(False)
        left_layout.addWidget(self.calibrate_btn)
        
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setStyleSheet(button_style)
        self.stop_btn.clicked.connect(self._on_stop_clicked)
        self.stop_btn.setEnabled(False)
        left_layout.addWidget(self.stop_btn)
        
        # Eye preview labels
        eye_label_style = "color: rgba(255,255,255,0.5); font-size: 10px; margin-top: 12px;"
        
        left_eye_title = QLabel("Left Eye")
        left_eye_title.setStyleSheet(eye_label_style)
        left_layout.addWidget(left_eye_title)
        
        self.left_eye_view = QLabel()
        self.left_eye_view.setFixedSize(120, 50)
        self.left_eye_view.setStyleSheet("background-color: #000; border: 1px solid rgba(255,255,255,0.1);")
        self.left_eye_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.left_eye_view.setScaledContents(True)
        left_layout.addWidget(self.left_eye_view)
        
        right_eye_title = QLabel("Right Eye")
        right_eye_title.setStyleSheet(eye_label_style)
        left_layout.addWidget(right_eye_title)
        
        self.right_eye_view = QLabel()
        self.right_eye_view.setFixedSize(120, 50)
        self.right_eye_view.setStyleSheet("background-color: #000; border: 1px solid rgba(255,255,255,0.1);")
        self.right_eye_view.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.right_eye_view.setScaledContents(True)
        left_layout.addWidget(self.right_eye_view)
        
        # Active learning section
        learn_title = QLabel("Active Learning")
        learn_title.setStyleSheet(eye_label_style)
        left_layout.addWidget(learn_title)
        
        self.cursor_track_btn = QPushButton("Learn from Cursor")
        self.cursor_track_btn.setStyleSheet(button_style)
        self.cursor_track_btn.clicked.connect(self._on_cursor_track_clicked)
        self.cursor_track_btn.setCheckable(True)
        self.cursor_track_btn.setEnabled(False)
        left_layout.addWidget(self.cursor_track_btn)
        
        self.neural_stats_label = QLabel("Samples: 0 | Loss: --")
        self.neural_stats_label.setStyleSheet("color: rgba(255,255,255,0.5); font-size: 10px;")
        left_layout.addWidget(self.neural_stats_label)
        
        left_layout.addStretch()
        
        main_layout.addWidget(left_panel)
        
        # Right panel - Chat
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(24, 24, 24, 24)
        right_layout.setSpacing(16)
        
        # Title
        title_label = QLabel("Curiosity")
        title_label.setObjectName("titleLabel")
        right_layout.addWidget(title_label)
        
        subtitle_label = QLabel("Eye tracking + LLM attention alignment")
        subtitle_label.setObjectName("subtitleLabel")
        right_layout.addWidget(subtitle_label)
        
        # Chat display
        self.chat_display = QTextEdit()
        self.chat_display.setObjectName("chatDisplay")
        self.chat_display.setReadOnly(True)
        self.chat_display.setPlaceholderText("Start tracking and chat with the assistant...")
        right_layout.addWidget(self.chat_display)
        
        # Add welcome message
        self.chat_display.append(
            "<p style='color: #666; font-size: 11px; margin-bottom: 4px;'>ASSISTANT</p>"
            "<p>Welcome to the Curiosity Modeling System. This system tracks your eye movements "
            "while you read, helping to understand patterns of curiosity.</p>"
            "<p>Click <b>Start Tracking</b> to begin, then <b>Calibrate</b> by looking at each point.</p>"
        )
        
        # Input area
        input_layout = QHBoxLayout()
        
        self.chat_input = QLineEdit()
        self.chat_input.setObjectName("chatInput")
        self.chat_input.setPlaceholderText("Ask something...")
        self.chat_input.returnPressed.connect(self._on_send_clicked)
        input_layout.addWidget(self.chat_input)
        
        self.send_btn = QPushButton("Send")
        self.send_btn.setObjectName("primaryButton")
        self.send_btn.clicked.connect(self._on_send_clicked)
        input_layout.addWidget(self.send_btn)
        
        right_layout.addLayout(input_layout)
        
        main_layout.addWidget(right_panel)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready - Click Start Tracking to begin")
        
        # Create gaze indicator (floating)
        self.gaze_indicator = GazeIndicator()
        
        # Create calibration overlay
        self.calibration_overlay = CalibrationOverlay()
    
    def _setup_connections(self):
        """Set up signal-slot connections."""
        # Gaze tracker signals
        self.gaze_tracker.frame_ready.connect(self._on_frame_ready)
        self.gaze_tracker.gaze_event.connect(self._on_gaze_event)
        self.gaze_tracker.left_eye_ready.connect(self._on_left_eye_ready)
        self.gaze_tracker.right_eye_ready.connect(self._on_right_eye_ready)
        self.gaze_tracker.tracking_started.connect(self._on_tracking_started)
        self.gaze_tracker.tracking_stopped.connect(self._on_tracking_stopped)
        self.gaze_tracker.calibration_complete.connect(self._on_calibration_complete)
        self.gaze_tracker.error_occurred.connect(self._on_tracker_error)
        
        # Calibration overlay
        self.calibration_overlay.point_clicked.connect(self._on_calibration_point)
        self.calibration_overlay.calibration_done.connect(self._on_calibration_done)
        
        # Gaze -> Session logger
        self.gaze_tracker.gaze_event.connect(self.session_logger.log_gaze_event)
    
    # ========================
    # Button handlers
    # ========================
    
    @pyqtSlot()
    def _on_start_clicked(self):
        """Start gaze tracking."""
        # Get screen size
        screen = QApplication.primaryScreen().geometry()
        self.gaze_tracker.set_screen_size(screen.width(), screen.height())
        
        # Start session
        model_name = self.config.llm.model_name if self.llm_interface else "not_loaded"
        self.session_logger.start_session(llm_model=model_name)
        
        # Start tracker
        self.gaze_tracker.start()
        
        self.start_btn.setEnabled(False)
        self.calibrate_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.cursor_track_btn.setEnabled(True)
        self.status_label.setText("Status: Tracking (uncalibrated)")
        
        # Start cursor tracking timer for active learning
        self._cursor_timer = QTimer()
        self._cursor_timer.timeout.connect(self._update_cursor_position)
        self._cursor_timer.start(100)  # Update every 100ms
    
    @pyqtSlot()
    def _on_calibrate_clicked(self):
        """Start calibration."""
        # Get calibration points from overlay
        screen = QApplication.primaryScreen().geometry()
        points = self.calibration_overlay._generate_points(screen.width(), screen.height())
        
        # Start calibration in tracker
        self.gaze_tracker.start_calibration(points)
        
        # Show overlay
        self.calibration_overlay.start()
    
    @pyqtSlot()
    def _on_stop_clicked(self):
        """Stop gaze tracking."""
        self.gaze_tracker.stop()
        self.gaze_indicator.hide()
        
        # Stop cursor timer
        if hasattr(self, '_cursor_timer'):
            self._cursor_timer.stop()
        
        # Save calibration
        self.gaze_tracker.save_calibration()
        
        # End session
        self.session_logger.end_session()
        
        self.start_btn.setEnabled(True)
        self.calibrate_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.cursor_track_btn.setEnabled(False)
        self.cursor_track_btn.setChecked(False)
    
    @pyqtSlot()
    def _on_cursor_track_clicked(self):
        """Toggle cursor tracking for active learning."""
        enabled = self.cursor_track_btn.isChecked()
        self.gaze_tracker.enable_cursor_tracking(enabled)
        
        if enabled:
            self.cursor_track_btn.setText("Stop Learning")
            self.status_bar.showMessage("Active learning: Look at your cursor as you move it")
        else:
            self.cursor_track_btn.setText("Learn from Cursor")
            self.status_bar.showMessage("Active learning stopped")
    
    def _update_cursor_position(self):
        """Update tracker with current cursor position for active learning."""
        if self.gaze_tracker.cursor_tracking_enabled:
            try:
                import pyautogui
                pos = pyautogui.position()
                self.gaze_tracker.update_cursor_position(pos.x, pos.y)
            except Exception as e:
                logger.debug(f"Failed to get cursor position: {e}")
        
        # Update neural stats display
        if self.gaze_tracker.neural_calibrator:
            stats = self.gaze_tracker.neural_calibrator.get_statistics()
            samples = stats.get('total_samples', 0)
            loss = stats.get('current_loss', float('inf'))
            loss_str = f"{loss:.4f}" if loss < float('inf') else "--"
            self.neural_stats_label.setText(f"Samples: {samples} | Loss: {loss_str}")
    
    @pyqtSlot()
    def _on_send_clicked(self):
        """Send chat message."""
        message = self.chat_input.text().strip()
        if not message:
            return
        
        # Display user message
        self.chat_display.append(
            f"<p style='color: #666; font-size: 11px; margin-bottom: 4px;'>YOU</p>"
            f"<p style='margin-left: 40px;'>{message}</p>"
        )
        self.chat_input.clear()
        
        # Generate response (if LLM loaded)
        if self.llm_interface and self.llm_interface.is_loaded:
            self._generate_response(message)
        else:
            self.chat_display.append(
                "<p style='color: #666; font-size: 11px; margin-bottom: 4px;'>ASSISTANT</p>"
                "<p>LLM not loaded. Run without --no-llm flag to enable responses.</p>"
            )
    
    # ========================
    # Tracker event handlers
    # ========================
    
    @pyqtSlot(object)
    def _on_frame_ready(self, frame):
        """Display camera frame."""
        # Convert numpy array to QImage
        h, w, ch = frame.shape
        bytes_per_line = ch * w
        q_img = QImage(frame.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        
        # Scale to fit label
        pixmap = QPixmap.fromImage(q_img)
        scaled = pixmap.scaled(
            self.camera_view.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )
        self.camera_view.setPixmap(scaled)
    
    @pyqtSlot(object)
    def _on_left_eye_ready(self, eye_img):
        """Display left eye preview."""
        h, w, ch = eye_img.shape
        bytes_per_line = ch * w
        q_img = QImage(eye_img.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img)
        self.left_eye_view.setPixmap(pixmap)
    
    @pyqtSlot(object)
    def _on_right_eye_ready(self, eye_img):
        """Display right eye preview."""
        h, w, ch = eye_img.shape
        bytes_per_line = ch * w
        q_img = QImage(eye_img.data, w, h, bytes_per_line, QImage.Format.Format_BGR888)
        pixmap = QPixmap.fromImage(q_img)
        self.right_eye_view.setPixmap(pixmap)
    
    @pyqtSlot(object)
    def _on_gaze_event(self, event):
        """Handle gaze event - update indicator position."""
        # Update stats
        stats = self.gaze_tracker.get_statistics()
        status = "Calibrating" if self.gaze_tracker.is_calibrating else ("Calibrated" if self.gaze_tracker.is_calibrated else "Uncalibrated")
        self.stats_label.setText(f"Gaze: {stats['total_gaze_events']} | {status}")
        
        # Always show gaze indicator (both during calibration and after)
        self.gaze_indicator.move_to(event.x, event.y)
        
        # Update status bar with gaze position
        self.status_bar.showMessage(f"Gaze: ({event.x:.0f}, {event.y:.0f}) | Confidence: {event.confidence:.0%}")
    
    @pyqtSlot()
    def _on_tracking_started(self):
        """Handle tracking started."""
        self.status_bar.showMessage("Tracking active - Calibrate for accurate gaze")
        logger.info("Tracking started")
    
    @pyqtSlot()
    def _on_tracking_stopped(self):
        """Handle tracking stopped."""
        self.status_bar.showMessage("Tracking stopped")
        self.camera_view.setText("Camera Off")
        logger.info("Tracking stopped")
    
    @pyqtSlot(float, float)
    def _on_calibration_point(self, x: float, y: float):
        """Handle calibration point collected."""
        # Tell the tracker to collect samples for this point
        # The tracker will use its own thread-safe camera access
        self.gaze_tracker.current_calibration_target = (x, y)
        # Move to next point in tracker
        self.gaze_tracker.next_calibration_point()
        logger.info(f"Calibration point recorded at ({x:.0f}, {y:.0f})")
    
    @pyqtSlot()
    def _on_calibration_done(self):
        """Handle calibration overlay finished."""
        # Calibration is finished via the tracker's internal mechanism
        logger.info("Calibration overlay complete")
    
    @pyqtSlot(float)
    def _on_calibration_complete(self, quality: float):
        """Handle calibration complete."""
        self.status_label.setText(f"Status: Calibrated ({quality:.0%})")
        self.status_bar.showMessage(f"Calibration complete - Quality: {quality:.0%}")
        self.gaze_indicator.show()
        logger.info(f"Calibration complete: {quality:.0%}")
    
    @pyqtSlot(str)
    def _on_tracker_error(self, error: str):
        """Handle tracker error."""
        self.status_bar.showMessage(f"Error: {error}")
        logger.error(f"Tracker error: {error}")
    
    # ========================
    # LLM
    # ========================
    
    def _generate_response(self, prompt: str):
        """Generate LLM response in background."""
        from PyQt6.QtCore import QThread
        
        class GenerationThread(QThread):
            response_ready = pyqtSignal(str, object)
            
            def __init__(self, llm, message):
                super().__init__()
                self.llm = llm
                self.message = message
            
            def run(self):
                try:
                    result = self.llm.generate(self.message)
                    event = self.llm.create_response_event(result)
                    self.response_ready.emit(result.response, event)
                except Exception as e:
                    logger.error(f"Generation failed: {e}")
                    self.response_ready.emit(f"Error: {e}", None)
        
        self.gen_thread = GenerationThread(self.llm_interface, prompt)
        self.gen_thread.response_ready.connect(self._on_response_ready)
        self.gen_thread.start()
    
    @pyqtSlot(str, object)
    def _on_response_ready(self, response: str, event):
        """Handle LLM response."""
        if event:
            self.session_logger.log_llm_event(event)
        
        self.chat_display.append(
            "<p style='color: #666; font-size: 11px; margin-bottom: 4px;'>ASSISTANT</p>"
            f"<p>{response}</p>"
        )
    
    def load_llm(self):
        """Load the LLM in background."""
        from llm.model_interface import LLMInterface
        from PyQt6.QtCore import QThread
        
        class LoadThread(QThread):
            loaded = pyqtSignal(bool)
            
            def __init__(self, config):
                super().__init__()
                self.config = config
                self.llm = None
            
            def run(self):
                self.llm = LLMInterface()
                success = self.llm.load_model()
                self.loaded.emit(success)
        
        self.status_bar.showMessage("Loading LLM...")
        
        self.load_thread = LoadThread(self.config)
        self.load_thread.loaded.connect(self._on_llm_loaded)
        self.load_thread.start()
    
    @pyqtSlot(bool)
    def _on_llm_loaded(self, success: bool):
        """Handle LLM loaded."""
        if success:
            self.llm_interface = self.load_thread.llm
            self.status_bar.showMessage("LLM loaded - Ready")
            logger.info("LLM loaded")
        else:
            self.status_bar.showMessage("LLM failed to load")
            logger.error("LLM failed to load")
    
    def closeEvent(self, event):
        """Handle window close."""
        if self.gaze_tracker.is_running:
            self.gaze_tracker.stop()
            self.gaze_tracker.wait()
        
        self.session_logger.end_session()
        
        if self.llm_interface:
            self.llm_interface.unload_model()
        
        if self.gaze_indicator:
            self.gaze_indicator.close()
        
        logger.info("Application closing")
        event.accept()
