# Curiosity Modeling System - Session Logger
# Phase 1: Proof of Concept
#
# Persists session data to disk

import logging
import json
from pathlib import Path
from typing import Optional, Any
from datetime import datetime
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
import threading

from data.schemas import (
    SessionMetadata, GazeEvent, ContentMappingEvent, 
    ScreenCaptureEvent, LLMResponseEvent, timestamp_now
)
from config import get_config

logger = logging.getLogger(__name__)


class SessionLogger(QObject):
    """Logs session data to disk.
    
    Creates a session folder and logs all events as JSON files.
    Uses atomic writes for crash safety.
    """
    
    # Signals
    session_started = pyqtSignal(str)  # session_id
    session_ended = pyqtSignal(str)  # session_id
    event_logged = pyqtSignal(str)  # event_type
    
    def __init__(self, session_dir: Optional[Path] = None):
        """Initialize session logger.
        
        Args:
            session_dir: Base directory for sessions, uses config default if not provided
        """
        super().__init__()
        
        config = get_config()
        self.base_dir = session_dir or config.session_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        
        self.session_metadata: Optional[SessionMetadata] = None
        self.session_folder: Optional[Path] = None
        
        # Event buffers (for batch writing)
        self._gaze_buffer: list[dict] = []
        self._llm_buffer: list[dict] = []
        self._content_buffer: list[dict] = []
        
        # Buffer settings
        self._buffer_size = 100  # Write after N events
        self._lock = threading.Lock()
        
        logger.info(f"SessionLogger initialized with base dir: {self.base_dir}")
    
    def start_session(self, llm_model: str = "") -> str:
        """Start a new logging session.
        
        Args:
            llm_model: Name of the LLM model being used
            
        Returns:
            Session ID
        """
        # Create session metadata
        self.session_metadata = SessionMetadata.create_new(llm_model=llm_model)
        
        # Create session folder
        self.session_folder = self.base_dir / self.session_metadata.session_id
        self.session_folder.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        (self.session_folder / "screenshots").mkdir(exist_ok=True)
        
        # Write initial metadata
        self._write_metadata()
        
        logger.info(f"Session started: {self.session_metadata.session_id}")
        self.session_started.emit(self.session_metadata.session_id)
        
        return self.session_metadata.session_id
    
    def end_session(self):
        """End the current session and flush all buffers."""
        if not self.session_metadata:
            logger.warning("No active session to end")
            return
        
        # Update end time
        self.session_metadata.end_time = timestamp_now()
        
        # Flush all buffers
        self._flush_gaze_buffer()
        self._flush_llm_buffer()
        self._flush_content_buffer()
        
        # Write final metadata
        self._write_metadata()
        
        session_id = self.session_metadata.session_id
        logger.info(f"Session ended: {session_id}")
        self.session_ended.emit(session_id)
        
        # Clear state
        self.session_metadata = None
        self.session_folder = None
    
    @pyqtSlot(object)
    def log_gaze_event(self, event: GazeEvent):
        """Log a gaze event.
        
        Args:
            event: GazeEvent to log
        """
        if not self.session_folder:
            return
        
        with self._lock:
            self._gaze_buffer.append(event.to_dict())
            
            if self.session_metadata:
                self.session_metadata.total_gaze_events += 1
                if event.fixation_duration:
                    self.session_metadata.total_fixations += 1
            
            if len(self._gaze_buffer) >= self._buffer_size:
                self._flush_gaze_buffer()
        
        self.event_logged.emit("gaze")
    
    @pyqtSlot(object)
    def log_llm_event(self, event: LLMResponseEvent):
        """Log an LLM response event.
        
        Args:
            event: LLMResponseEvent to log
        """
        if not self.session_folder:
            return
        
        with self._lock:
            self._llm_buffer.append(event.to_dict())
            
            if self.session_metadata:
                self.session_metadata.total_llm_interactions += 1
            
            # LLM events are less frequent, write immediately
            self._flush_llm_buffer()
        
        self.event_logged.emit("llm")
    
    @pyqtSlot(object)
    def log_content_mapping(self, event: ContentMappingEvent):
        """Log a content mapping event.
        
        Args:
            event: ContentMappingEvent to log
        """
        if not self.session_folder:
            return
        
        with self._lock:
            self._content_buffer.append(event.to_dict())
            
            if len(self._content_buffer) >= self._buffer_size:
                self._flush_content_buffer()
        
        self.event_logged.emit("content")
    
    def save_screenshot(self, image_data: bytes, timestamp: str) -> Optional[str]:
        """Save a screenshot to the session.
        
        Args:
            image_data: Raw image bytes (PNG format)
            timestamp: ISO-8601 timestamp
            
        Returns:
            Path to saved file, or None on failure
        """
        if not self.session_folder:
            return None
        
        try:
            # Create filename from timestamp
            ts_safe = timestamp.replace(":", "-").replace(".", "-")
            filename = f"screenshot_{ts_safe}.png"
            filepath = self.session_folder / "screenshots" / filename
            
            with open(filepath, 'wb') as f:
                f.write(image_data)
            
            logger.debug(f"Screenshot saved: {filepath}")
            return str(filepath)
            
        except Exception as e:
            logger.error(f"Failed to save screenshot: {e}")
            return None
    
    def _flush_gaze_buffer(self):
        """Write gaze buffer to disk."""
        if not self._gaze_buffer or not self.session_folder:
            return
        
        filepath = self.session_folder / "gaze_events.jsonl"
        self._append_jsonl(filepath, self._gaze_buffer)
        self._gaze_buffer.clear()
    
    def _flush_llm_buffer(self):
        """Write LLM buffer to disk."""
        if not self._llm_buffer or not self.session_folder:
            return
        
        filepath = self.session_folder / "llm_events.jsonl"
        self._append_jsonl(filepath, self._llm_buffer)
        self._llm_buffer.clear()
    
    def _flush_content_buffer(self):
        """Write content buffer to disk."""
        if not self._content_buffer or not self.session_folder:
            return
        
        filepath = self.session_folder / "content_mappings.jsonl"
        self._append_jsonl(filepath, self._content_buffer)
        self._content_buffer.clear()
    
    def _append_jsonl(self, filepath: Path, events: list[dict]):
        """Append events to a JSONL file.
        
        Args:
            filepath: Path to JSONL file
            events: List of event dictionaries
        """
        try:
            with open(filepath, 'a') as f:
                for event in events:
                    f.write(json.dumps(event) + '\n')
        except Exception as e:
            logger.error(f"Failed to write to {filepath}: {e}")
    
    def _write_metadata(self):
        """Write session metadata to disk."""
        if not self.session_folder or not self.session_metadata:
            return
        
        try:
            filepath = self.session_folder / "session_metadata.json"
            
            # Atomic write using temp file
            temp_path = filepath.with_suffix('.tmp')
            with open(temp_path, 'w') as f:
                f.write(self.session_metadata.to_json())
            temp_path.rename(filepath)
            
        except Exception as e:
            logger.error(f"Failed to write metadata: {e}")
    
    def get_session_path(self) -> Optional[Path]:
        """Get current session folder path."""
        return self.session_folder
    
    def get_session_id(self) -> Optional[str]:
        """Get current session ID."""
        return self.session_metadata.session_id if self.session_metadata else None


def load_session(session_folder: Path) -> dict:
    """Load a previously saved session.
    
    Args:
        session_folder: Path to session folder
        
    Returns:
        Dictionary with session data
    """
    data = {
        'metadata': None,
        'gaze_events': [],
        'llm_events': [],
        'content_mappings': []
    }
    
    # Load metadata
    metadata_path = session_folder / "session_metadata.json"
    if metadata_path.exists():
        with open(metadata_path) as f:
            data['metadata'] = json.load(f)
    
    # Load gaze events
    gaze_path = session_folder / "gaze_events.jsonl"
    if gaze_path.exists():
        with open(gaze_path) as f:
            data['gaze_events'] = [json.loads(line) for line in f]
    
    # Load LLM events
    llm_path = session_folder / "llm_events.jsonl"
    if llm_path.exists():
        with open(llm_path) as f:
            data['llm_events'] = [json.loads(line) for line in f]
    
    # Load content mappings
    content_path = session_folder / "content_mappings.jsonl"
    if content_path.exists():
        with open(content_path) as f:
            data['content_mappings'] = [json.loads(line) for line in f]
    
    return data
