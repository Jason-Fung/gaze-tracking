# Curiosity Modeling System - Configuration
# Phase 1: Proof of Concept

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal

# Base paths
PROJECT_ROOT = Path(__file__).parent
SESSIONS_DIR = PROJECT_ROOT / "sessions"
LEGACY_DIR = PROJECT_ROOT / "legacy"

# Ensure directories exist
SESSIONS_DIR.mkdir(exist_ok=True)


@dataclass
class ScreenConfig:
    """Screen capture configuration."""
    capture_fps: int = 5  # Low framerate for efficiency
    capture_on_change: bool = True  # Also capture on content change
    save_format: str = "png"  # png for quality, jpg for size
    target_widget_only: bool = True  # Capture only chat widget, not full screen


@dataclass
class GazeConfig:
    """Eye/gaze tracking configuration."""
    tracker_type: Literal["webgazer", "mouse", "tobii", "pupil"] = "webgazer"
    sample_rate_hz: int = 30  # WebGazer typically runs at ~30Hz
    calibration_points: int = 9  # 3x3 calibration grid
    fixation_threshold_ms: int = 100  # Minimum duration to count as fixation
    smoothing_enabled: bool = True
    smoothing_window: int = 5  # Number of samples to average


@dataclass
class LLMConfig:
    """LLM configuration."""
    model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    device: str = "mps"  # Apple Silicon (Metal Performance Shaders)
    max_new_tokens: int = 512
    temperature: float = 0.7
    extract_attention: bool = True
    attention_layers: str = "all"  # "all" or specific layer indices


@dataclass
class SyncConfig:
    """Data synchronization configuration."""
    sync_tolerance_ms: int = 50  # Maximum acceptable timestamp drift
    buffer_size: int = 1000  # Events to buffer before sync


@dataclass
class UIConfig:
    """User interface configuration."""
    window_width: int = 1200
    window_height: int = 800
    theme: Literal["light", "dark"] = "light"  # Minimal glassy look
    font_family: str = "SF Pro Display, -apple-system, Helvetica Neue, sans-serif"
    font_size: int = 14
    heatmap_opacity: float = 0.3
    heatmap_decay_seconds: float = 3.0


@dataclass
class Config:
    """Main configuration container."""
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    gaze: GazeConfig = field(default_factory=GazeConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    sync: SyncConfig = field(default_factory=SyncConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    
    # Session settings
    session_dir: Path = SESSIONS_DIR
    debug_mode: bool = True
    log_level: str = "DEBUG"


# Global config instance
config = Config()


def get_config() -> Config:
    """Get the global configuration."""
    return config


def update_config(**kwargs) -> Config:
    """Update configuration values."""
    global config
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    return config
