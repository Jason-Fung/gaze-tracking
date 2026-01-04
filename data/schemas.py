# Curiosity Modeling System - Data Schemas
# Phase 1: Proof of Concept
#
# Data structures based on specification in curiosity_agent_specification.md

from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Optional, Literal, Any, Union, List
from uuid import uuid4
import json


def generate_id() -> str:
    """Generate a unique event ID."""
    return str(uuid4())


def timestamp_now() -> str:
    """Get current timestamp in ISO-8601 format."""
    return datetime.utcnow().isoformat() + "Z"


@dataclass
class GazeEvent:
    """Gaze/eye tracking event.
    
    Captures where the user is looking on screen and maps to content.
    """
    timestamp: str
    x: float  # Screen coordinates
    y: float
    word_index: Optional[int] = None  # Which word in text (if mapped)
    word_content: Optional[str] = None  # Actual word being looked at
    fixation_duration: Optional[float] = None  # Milliseconds
    pupil_diameter: Optional[float] = None
    confidence: float = 1.0  # Tracker confidence score
    event_id: str = field(default_factory=generate_id)
    event_type: str = "gaze"
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict())


@dataclass
class ScreenCaptureEvent:
    """Screen/window capture event.
    
    Records what was displayed when gaze was captured.
    """
    timestamp: str
    capture_type: Literal["screenshot", "video_frame"] = "screenshot"
    image_path: Optional[str] = None  # File path to saved image
    window_bounds: dict = field(default_factory=lambda: {
        "x": 0, "y": 0, "width": 0, "height": 0
    })
    scroll_position: int = 0
    content_hash: Optional[str] = None  # Detect content changes
    event_id: str = field(default_factory=generate_id)
    event_type: str = "screen_capture"
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TextElement:
    """A single text element with position."""
    text: str
    x: int
    y: int
    width: int
    height: int
    element_type: Literal["word", "ui_element", "button"] = "word"
    parent_message_id: Optional[str] = None


@dataclass
class ContentMappingEvent:
    """Content/text layout mapping.
    
    Maps screen positions to actual text content.
    """
    timestamp: str
    text_elements: list[dict] = field(default_factory=list)
    ui_elements: list[dict] = field(default_factory=list)
    event_id: str = field(default_factory=generate_id)
    event_type: str = "content_mapping"
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def add_text_element(self, element: TextElement):
        self.text_elements.append(asdict(element))


@dataclass
class LLMAttentionEvent:
    """LLM attention snapshot.
    
    Captures attention weights from transformer model.
    """
    timestamp: str
    layer: int
    head: int
    attention_weights: list[list[float]] = field(default_factory=list)  # token x token
    tokens: list[str] = field(default_factory=list)
    prompt: str = ""
    response: str = ""
    model_name: str = ""
    event_id: str = field(default_factory=generate_id)
    event_type: str = "llm_attention"
    
    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LLMResponseEvent:
    """LLM response with aggregated attention."""
    timestamp: str
    prompt: str
    response: str
    model_name: str
    tokens: list[str] = field(default_factory=list)
    # Aggregated attention across all layers/heads
    aggregated_attention: list[float] = field(default_factory=list)
    # Full attention data (optional, can be large)
    full_attention: Optional[list] = None
    generation_time_ms: float = 0.0
    event_id: str = field(default_factory=generate_id)
    event_type: str = "llm_response"
    
    def to_dict(self) -> dict:
        d = asdict(self)
        # Optionally exclude full attention to save space
        if self.full_attention is None:
            del d['full_attention']
        return d


@dataclass
class SynchronizedEventBundle:
    """Bundle of events synchronized by timestamp.
    
    Groups related events that occurred at approximately the same time.
    """
    timestamp: str
    gaze_events: list[GazeEvent] = field(default_factory=list)
    content_mapping: Optional[ContentMappingEvent] = None
    screen_capture: Optional[ScreenCaptureEvent] = None
    llm_events: list[LLMResponseEvent] = field(default_factory=list)
    bundle_id: str = field(default_factory=generate_id)
    
    def to_dict(self) -> dict:
        return {
            "bundle_id": self.bundle_id,
            "timestamp": self.timestamp,
            "gaze_events": [e.to_dict() for e in self.gaze_events],
            "content_mapping": self.content_mapping.to_dict() if self.content_mapping else None,
            "screen_capture": self.screen_capture.to_dict() if self.screen_capture else None,
            "llm_events": [e.to_dict() for e in self.llm_events]
        }


@dataclass
class SessionMetadata:
    """Session metadata.
    
    Contains information about the entire session.
    """
    session_id: str
    start_time: str
    end_time: Optional[str] = None
    participant_id: str = "default"
    screen_resolution: dict = field(default_factory=lambda: {"width": 0, "height": 0})
    eye_tracker_model: str = "webgazer"
    calibration_quality: float = 0.0
    llm_model: str = ""
    total_gaze_events: int = 0
    total_fixations: int = 0
    total_llm_interactions: int = 0
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def create_new(cls, llm_model: str = "") -> "SessionMetadata":
        """Create a new session with generated ID and current timestamp."""
        return cls(
            session_id=generate_id(),
            start_time=timestamp_now(),
            llm_model=llm_model
        )


# Type alias for any event
Event = Union[GazeEvent, ScreenCaptureEvent, ContentMappingEvent, LLMAttentionEvent, LLMResponseEvent]
