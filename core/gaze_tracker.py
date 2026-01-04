# Curiosity Modeling System - Gaze Tracker
# Phase 1: Proof of Concept
#
# Handles eye/gaze tracking data from WebGazer.js

import logging
from typing import Optional, Callable, List
from dataclasses import dataclass
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
import json

from data.schemas import GazeEvent, timestamp_now

logger = logging.getLogger(__name__)


@dataclass
class GazePoint:
    """Simple gaze point data."""
    x: float
    y: float
    timestamp: str
    word: Optional[str] = None
    confidence: float = 1.0


class GazeTracker(QObject):
    """Gaze tracking interface.
    
    Receives gaze data from WebGazer.js via Qt WebChannel and emits
    processed gaze events for consumption by other components.
    """
    
    # Signals
    gaze_event = pyqtSignal(object)  # Emits GazeEvent
    tracking_started = pyqtSignal()
    tracking_stopped = pyqtSignal()
    calibration_completed = pyqtSignal(float)  # quality score
    
    def __init__(self, config: dict = None):
        """Initialize gaze tracker.
        
        Args:
            config: Configuration dictionary
        """
        super().__init__()
        self.config = config or {}
        self.is_tracking = False
        self.is_calibrated = False
        self.calibration_quality = 0.0
        
        # Smoothing buffer
        self.smoothing_enabled = self.config.get('smoothing_enabled', True)
        self.smoothing_window = self.config.get('smoothing_window', 5)
        self._gaze_buffer: List[GazePoint] = []
        
        # Fixation detection
        self.fixation_threshold_ms = self.config.get('fixation_threshold_ms', 100)
        self._last_gaze: Optional[GazePoint] = None
        self._fixation_start: Optional[str] = None
        
        # Statistics
        self.total_gaze_events = 0
        self.total_fixations = 0
        
        logger.info("GazeTracker initialized")
    
    @pyqtSlot(str)
    def on_gaze_data(self, data_json: str):
        """Handle incoming gaze data from WebGazer.js.
        
        This method is called from JavaScript via Qt WebChannel.
        
        Args:
            data_json: JSON string with gaze data
        """
        try:
            data = json.loads(data_json)
            
            # Create gaze point
            gaze_point = GazePoint(
                x=data.get('x', 0),
                y=data.get('y', 0),
                timestamp=data.get('timestamp', timestamp_now()),
                word=data.get('word'),
                confidence=data.get('confidence', 1.0)
            )
            
            # Apply smoothing if enabled
            if self.smoothing_enabled:
                gaze_point = self._smooth_gaze(gaze_point)
            
            # Create gaze event
            event = GazeEvent(
                timestamp=gaze_point.timestamp,
                x=gaze_point.x,
                y=gaze_point.y,
                word_content=gaze_point.word,
                confidence=gaze_point.confidence
            )
            
            # Detect fixation
            if self._detect_fixation(gaze_point):
                self.total_fixations += 1
                event.fixation_duration = self.fixation_threshold_ms
            
            self.total_gaze_events += 1
            self._last_gaze = gaze_point
            
            # Emit event
            self.gaze_event.emit(event)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse gaze data: {e}")
        except Exception as e:
            logger.error(f"Error processing gaze data: {e}")
    
    def _smooth_gaze(self, gaze_point: GazePoint) -> GazePoint:
        """Apply smoothing to reduce jitter.
        
        Uses a simple moving average over the last N samples.
        
        Args:
            gaze_point: Current raw gaze point
            
        Returns:
            Smoothed gaze point
        """
        self._gaze_buffer.append(gaze_point)
        
        # Keep buffer size limited
        if len(self._gaze_buffer) > self.smoothing_window:
            self._gaze_buffer.pop(0)
        
        # Calculate average
        if len(self._gaze_buffer) > 1:
            avg_x = sum(g.x for g in self._gaze_buffer) / len(self._gaze_buffer)
            avg_y = sum(g.y for g in self._gaze_buffer) / len(self._gaze_buffer)
            
            return GazePoint(
                x=avg_x,
                y=avg_y,
                timestamp=gaze_point.timestamp,
                word=gaze_point.word,
                confidence=gaze_point.confidence
            )
        
        return gaze_point
    
    def _detect_fixation(self, gaze_point: GazePoint) -> bool:
        """Detect if current gaze is a fixation.
        
        A fixation is when gaze stays within a threshold distance
        for a minimum duration.
        
        Args:
            gaze_point: Current gaze point
            
        Returns:
            True if this is a fixation
        """
        if self._last_gaze is None:
            return False
        
        # Calculate distance from last gaze
        dx = gaze_point.x - self._last_gaze.x
        dy = gaze_point.y - self._last_gaze.y
        distance = (dx**2 + dy**2) ** 0.5
        
        # If gaze moved significantly, not a fixation
        fixation_radius = 50  # pixels
        if distance > fixation_radius:
            self._fixation_start = None
            return False
        
        # Track fixation start
        if self._fixation_start is None:
            self._fixation_start = gaze_point.timestamp
            return False
        
        # For now, return True if we've been in same area
        # In a more complete implementation, we'd check duration
        return True
    
    @pyqtSlot()
    def on_tracking_started(self):
        """Handle tracking started event from WebGazer."""
        self.is_tracking = True
        self.is_calibrated = True
        logger.info("Gaze tracking started")
        self.tracking_started.emit()
    
    @pyqtSlot()
    def on_tracking_stopped(self):
        """Handle tracking stopped event."""
        self.is_tracking = False
        logger.info("Gaze tracking stopped")
        self.tracking_stopped.emit()
    
    @pyqtSlot(float)
    def on_calibration_complete(self, quality: float):
        """Handle calibration completion.
        
        Args:
            quality: Calibration quality score (0-1)
        """
        self.is_calibrated = True
        self.calibration_quality = quality
        logger.info(f"Calibration completed with quality: {quality:.2%}")
        self.calibration_completed.emit(quality)
    
    def get_statistics(self) -> dict:
        """Get tracking statistics.
        
        Returns:
            Dictionary with tracking stats
        """
        return {
            'is_tracking': self.is_tracking,
            'is_calibrated': self.is_calibrated,
            'calibration_quality': self.calibration_quality,
            'total_gaze_events': self.total_gaze_events,
            'total_fixations': self.total_fixations
        }
    
    def reset(self):
        """Reset tracker state."""
        self._gaze_buffer.clear()
        self._last_gaze = None
        self._fixation_start = None
        self.total_gaze_events = 0
        self.total_fixations = 0
        logger.info("GazeTracker reset")
