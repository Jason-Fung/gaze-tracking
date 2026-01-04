# Curiosity Modeling System - Project Specification

## Project Title
**Dual-Stream Attention Alignment: Modeling Human Curiosity through Gaze and LLM Interaction**

## Project Vision
Build a system that captures and models human curiosity by combining eye-tracking data (biological attention) with LLM interactions (semantic engagement). The system will learn exploration patterns and create an autonomous agent that exhibits learned curiosity behaviors, while maintaining human-in-the-loop safety through permission-based exploration.

## Core Objectives

### Primary Goal
Develop a Python-based application that:
1. Tracks user eye movements while reading LLM-generated content
2. Captures user queries and semantic exploration patterns
3. Extracts and visualizes LLM attention weights alongside human gaze
4. Trains an autonomous agent to explore topics based on learned curiosity patterns
5. Implements safe, permission-based exploration with human oversight

### Research Questions to Answer
1. Can we distill human curiosity from eye movements and thought (via text)?
2. Is there correlation between human gaze attention and LLM attention weights?
3. How do temporal dynamics of both attention types evolve during deep exploration (rabbit holes)?
4. Can an agent learn to exhibit human-like curiosity patterns?

## System Architecture

### Phase 1: Data Collection Module
**Components:**
- Eye-tracking integration (Tobii SDK, Pupil Labs, or WebGazer.js)
- Screen/window recording system for content capture
- Text position mapping for gaze-content alignment
- LLM interaction interface with attention weight extraction
- Temporal synchronization system (align gaze, screen content, text, attention with timestamps)
- Data logging and storage (JSON + video format with provenance)

**Data Streams to Capture:**
- Gaze stream: fixation coordinates, durations, saccades, pupil dilation
- Screen capture stream: application window/content screenshots or video
- Content mapping stream: text positions, UI element locations, scroll state
- Interaction stream: user queries, LLM responses, conversation flow
- Attention stream: transformer attention weights (all layers, all heads)
- Permission stream: agent requests, user decisions, timing

**Screen Recording Requirements:**
- **Why needed**: Gaze coordinates (x, y) must be mapped to actual content displayed at that moment
- **What to capture**: Application window content, text layouts, scroll positions
- **Approaches**:
  - Hybrid approach (recommended): Text position mapping + periodic screenshots on content change
  - Full recording: Low framerate (5-10 fps) screen capture for comprehensive replay
  - Text-only: Pure layout mapping for text-heavy conversations (minimal storage)
- **Platform considerations**: 
  - macOS: Use native ScreenCaptureKit for M1 optimization, requires screen recording permission
  - Cross-platform: Use mss library or Qt's native screen capture
  - Storage: H.265/HEVC encoding for efficiency, sparse keyframes, compressed text layouts

### Phase 2: Visualization Module
**Real-time Dual Visualization:**
- Gaze heatmap overlay on text
- LLM attention weight visualization
- Alignment indicators (where both attend simultaneously)
- Temporal flow diagram showing evolution over conversation
- Knowledge graph showing explored topics and connections

**Visualization Modes:**
- Live mode: Real-time during interaction
- Replay mode: Review past sessions
- Comparative mode: Different sessions or users
- Analysis mode: Statistical correlations and patterns

### Phase 3: Agent Training Module
**Curiosity Model Training:**
- Feature extraction from gaze patterns (dwell time, revisits, scan entropy)
- Semantic analysis of topic transitions and depth
- Correlation learning between gaze and content features
- Preference modeling (what topics/sources get deep attention)

**AutoML Integration:** ⭐ NEW
- **Curiosity Pattern Classification**: Use AutoML to automatically discover and classify different curiosity states
  - Input features: gaze metrics, LLM interaction patterns, temporal dynamics, content features
  - Output: Curiosity type labels (e.g., "deep_exploration", "scanning", "confused", "rabbit_hole")
  - Tools: AutoGluon for tabular classification, feature importance analysis
  
- **Gaze-LLM Attention Alignment**: Predict LLM attention patterns from human gaze (and vice versa)
  - Input: Gaze features over time windows, spatial distributions, temporal dynamics
  - Output: Predicted LLM attention weight distributions across tokens
  - Tools: AutoKeras for neural architecture search, AutoGluon Multimodal for multi-modal learning
  - Enables: Personalized LLM responses, misalignment detection, attention-aware generation

**Agent Architecture:**
- Exploration policy based on learned curiosity patterns
- Topic interest prediction model (enhanced by AutoML curiosity classifier)
- Source/domain preference learning
- Depth vs. breadth exploration balance
- AutoML-powered proposal ranking (pre-filter low-quality suggestions)

### Phase 4: Safe Autonomous Exploration
**Permission System:**
- Request queue for agent exploration proposals
- User approval interface (approve/deny/defer)
- Trust level system (graduated autonomy)
- Hard safety boundaries (forbidden domains, rate limits)

**Exploration Constraints:**
- Sandboxed environment (whitelist domains, local corpus)
- No system access, no file operations
- Time and depth budgets
- Explicit consent for new topic areas

### Phase 5: Integration & Application
**End-to-End Workflow:**
1. User starts session with topic
2. System tracks gaze while user reads LLM responses
3. User asks follow-up questions
4. System logs all data streams
5. Agent learns patterns and proposes explorations
6. User approves/denies agent requests
7. Visualization shows dual-attention dynamics
8. Session produces: knowledge graph, attention logs, curiosity profile

## Technical Specifications

### Required Technologies
**Core Stack:**
- Python 3.10+
- PyQt6 (or PyQt5) for desktop application UI
- Eye-tracking: Tobii SDK / Pupil Labs / WebGazer.js (browser-based)
- Screen capture: mss (cross-platform) / Qt native screen capture / ScreenCaptureKit (macOS)
- LLM: Local models (Phi-3-mini, Llama 3.2, Qwen2.5) with attention weight access via transformers library
- Video encoding: OpenCV (cv2) with H.265/HEVC codec for efficient storage
- Visualization: matplotlib/plotly for 2D, PyQtGraph for real-time plotting
- Data processing: numpy, pandas for analysis

**AutoML Stack:** ⭐ NEW
- **AutoGluon** (primary) - For curiosity classification and tabular feature learning
- **AutoKeras** (secondary) - For gaze-attention alignment with neural architecture search
- **Featuretools** - Automated feature engineering from raw gaze/interaction events
- **tsfresh** - Time series feature extraction for temporal patterns

**Platform-Specific:**
- macOS M1: ScreenCaptureKit for hardware-accelerated capture, Metal backend for graphics
- Windows: Windows.Graphics.Capture API or mss
- Linux: mss or X11 screen capture

**Model Recommendations:**
- **Phi-3-mini (3.8B)** - Best balance of quality/size, runs on 8GB VRAM
- **Llama 3.2 (1B or 3B)** - Very fast, good for prototyping
- **Qwen2.5 (3B)** - Strong performance, efficient
- All models must support attention weight extraction via Hugging Face transformers

### Data Structures
```python
# Gaze event
{
    "timestamp": "ISO-8601",
    "x": float,  # screen coordinates
    "y": float,
    "word_index": int,  # which word in text (if mapped)
    "word_content": str,  # actual word being looked at
    "fixation_duration": float,  # milliseconds
    "pupil_diameter": float,
    "confidence": float  # tracker confidence score
}

# Screen capture event
{
    "timestamp": "ISO-8601",
    "capture_type": "screenshot" | "video_frame",
    "image_path": str,  # file path to saved image/frame
    "window_bounds": {
        "x": int,
        "y": int,
        "width": int,
        "height": int
    },
    "scroll_position": int,
    "content_hash": str  # detect content changes
}

# Content/text layout mapping
{
    "timestamp": "ISO-8601",
    "text_elements": [
        {
            "text": str,  # word or phrase
            "x": int,  # screen position
            "y": int,
            "width": int,
            "height": int,
            "element_type": "word" | "ui_element" | "button",
            "parent_message_id": str
        }
    ],
    "ui_elements": [
        {
            "element_id": str,
            "type": "button" | "input" | "panel",
            "bounds": {"x": int, "y": int, "width": int, "height": int}
        }
    ]
}

# LLM attention snapshot
{
    "timestamp": "ISO-8601",
    "layer": int,
    "head": int,
    "attention_weights": [[float]],  # token x token matrix
    "tokens": [str],
    "prompt": str,
    "response": str,
    "model_name": str
}

# Agent request
{
    "timestamp": "ISO-8601",
    "request_id": str,
    "action": "search" | "fetch" | "explore",
    "target": str,  # URL or topic
    "reasoning": str,
    "predicted_relevance": float,
    "status": "pending" | "approved" | "denied"
}

# AutoML training data - Curiosity classification
{
    "session_id": str,
    "window_id": str,  # Time window within session
    "timestamp_start": "ISO-8601",
    "timestamp_end": "ISO-8601",
    "features": {
        # Gaze features
        "avg_fixation_duration": float,
        "fixation_variance": float,
        "num_fixations": int,
        "num_saccades": int,
        "avg_saccade_amplitude": float,
        "revisit_frequency": float,  # how often return to same area
        "scan_path_entropy": float,  # randomness of gaze
        "pupil_dilation_change": float,
        "gaze_coverage_percentage": float,  # % of text fixated
        
        # Interaction features
        "time_to_response": float,  # seconds until user replies
        "question_length": int,
        "question_specificity": float,  # semantic analysis
        "topic_depth_increase": float,  # going deeper vs broader
        "scroll_speed": float,
        "re_reading_frequency": float,
        
        # LLM features
        "llm_attention_entropy": float,  # across all heads
        "llm_response_length": int,
        "llm_perplexity": float,
        
        # Alignment features
        "gaze_llm_correlation": float,  # how aligned
        "attended_word_overlap": float,  # Jaccard similarity
        "temporal_alignment_lag": float  # time offset if any
    },
    "labels": {
        "curiosity_type": "deep_exploration" | "scanning" | "confused" | "rabbit_hole" | "satisfied" | "bored",
        "engagement_level": float,  # 0-1
        "comprehension_state": "understanding" | "confused" | "skimming",
        "manual_label": bool,  # human-labeled vs inferred
        "label_confidence": float
    }
}

# AutoML training data - Gaze-attention alignment
{
    "timestamp": "ISO-8601",
    "gaze_window": {
        "duration_ms": int,  # e.g., 2000ms
        "fixation_sequence": [[float, float, float]],  # (x, y, duration)
        "spatial_heatmap": [[float]],  # 2D array
        "temporal_velocity": [float],
        "context_words": [str]  # words available in view
    },
    "llm_attention": {
        "layer": int,
        "head": int,
        "token_weights": [float],  # attention per token
        "tokens": [str],
        "aggregate_attention": [float]  # averaged across heads/layers
    },
    "alignment_score": float  # ground truth correlation
}

# Session metadata
{
    "session_id": str,
    "start_time": "ISO-8601",
    "end_time": "ISO-8601",
    "participant_id": str,
    "screen_resolution": {"width": int, "height": int},
    "eye_tracker_model": str,
    "calibration_quality": float,
    "llm_model": str,
    "total_gaze_events": int,
    "total_fixations": int,
    "total_llm_interactions": int,
    "automl_models_used": [str],  # which AutoML models were applied
    "curiosity_classification_summary": {
        "dominant_pattern": str,
        "pattern_transitions": int,
        "avg_engagement": float
    }
}
```

### Safety Requirements
**Hard Constraints:**
- NO file system access beyond designated sandbox
- NO code execution from external sources
- NO authenticated requests (no login/purchase flows)
- Rate limiting: max 10 requests/minute
- Session timeout: 2 hours max
- User can emergency stop at any time

**Permission Gates:**
- New domain access requires approval
- Topic category changes require approval
- Depth beyond 5 links requires approval
- Time extension beyond initial budget requires approval

## Development Phases

### Phase 1: Proof of Concept (Weeks 1-2)
- Basic eye-tracking integration with simple text display
- Screen/window capture system (hybrid approach: text mapping + screenshots)
- Content-to-gaze alignment (map gaze coordinates to words/UI elements)
- Local LLM (Phi-3-mini or Llama 3.2) with attention extraction
- PyQt6 desktop application with basic UI
- Simple gaze heatmap visualization
- Manual logging of all data streams

**Success Criteria:**
- Can track gaze on displayed text
- Can capture screen content (screenshots on content change or low-framerate video)
- Can map gaze coordinates to specific words in text
- Can extract LLM attention weights
- Can visualize gaze heatmap overlaid on content
- All data streams properly timestamped and synchronized
- Data persists in structured format (JSON + images/video)

### Phase 2: Core System (Weeks 3-5)
- Full data collection pipeline
- Temporal synchronization
- Interactive LLM chat interface
- Multi-modal visualization
- Basic statistical correlation analysis

**Success Criteria:**
- All data streams captured and synchronized
- Real-time visualization works smoothly
- Can compute gaze-attention correlation metrics
- System is stable for 30+ minute sessions

### Phase 3: Agent Development (Weeks 6-8)
- Curiosity feature extraction (manual features initially)
- Simple exploration agent (rule-based initially)
- Permission system implementation
- Sandboxed environment setup

**Success Criteria:**
- Agent makes sensible exploration proposals
- Permission system prevents unsafe actions
- Agent can navigate within constrained space
- Logs complete provenance trail

### Phase 4: AutoML Training (Weeks 9-11) ⭐ NEW
- **Data Preparation**: Label training data for curiosity states (manual + heuristics)
- **Feature Engineering**: 
  - Use Featuretools to auto-generate features from raw gaze/interaction events
  - Use tsfresh for time series feature extraction
  - Create feature matrix combining gaze, LLM, and interaction metrics
- **Curiosity Classification**:
  - Train AutoGluon TabularPredictor to classify curiosity states
  - Optimize for interpretability (feature importance analysis)
  - Achieve >75% validation accuracy
  - Deploy for real-time curiosity detection
- **Gaze-LLM Attention Alignment**:
  - Prepare paired training data (gaze windows → LLM attention distributions)
  - Train AutoKeras model for multi-modal alignment prediction
  - Validate correlation between predicted and actual attention
  - Integrate into LLM response generation pipeline
- **Model Integration**:
  - Real-time inference pipeline (<100ms latency)
  - Continuous learning setup for periodic retraining
  - Model versioning and A/B testing framework

**Success Criteria:**
- Curiosity classifier: >75% accuracy on validation set
- Gaze-attention model: Correlation r > 0.5 with ground truth
- Real-time inference: <100ms per prediction
- Feature importance reveals interpretable patterns
- Models improve with additional training data
- Deployed models integrate seamlessly with main application

### Phase 5: Learning & Refinement (Weeks 12-14)
- Train agent on collected data (enhanced by AutoML curiosity features)
- Implement graduated autonomy with AutoML-powered decision making
- Enhanced visualization features (display AutoML predictions in real-time)
- Integrate AutoML curiosity insights into agent proposal ranking
- User study with 3-5 participants

**Success Criteria:**
- Agent demonstrates learned preferences boosted by AutoML
- System generalizes to new users
- Visualizations show both raw data and AutoML interpretations
- AutoML models add measurable value to user experience
- Can produce session artifacts with curiosity analysis

### Phase 6: Application Development (Weeks 15-18)
- Convert to standalone application
- UI/UX polish (integrate AutoML insights into interface)
- Real-time curiosity state display in UI
- Documentation and examples (including AutoML model training guides)
- Prepare for deployment/demo

**Success Criteria:**
- Works as standalone app with integrated AutoML
- User-friendly interface showing curiosity classifications
- Complete documentation including AutoML retraining procedures
- Ready for external testing or exhibition

## Key Deliverables

### Software Artifacts
1. **Gaze-LLM Data Collector**: PyQt6 desktop application for capturing dual-stream data
   - Eye tracking module
   - Screen/window recording system
   - Content-to-gaze alignment engine
   - LLM inference with attention extraction
   - Synchronized data logging
2. **Attention Visualizer**: Real-time and replay visualization toolkit
   - Gaze heatmap overlay
   - LLM attention weight display
   - Temporal correlation plots
   - Session replay with synchronized streams
   - Real-time curiosity state visualization (AutoML predictions)
3. **AutoML Curiosity Models**: ⭐ NEW
   - Trained curiosity classification model (AutoGluon)
   - Gaze-LLM attention alignment model (AutoKeras)
   - Feature engineering pipeline (Featuretools)
   - Model retraining scripts and documentation
   - Feature importance analysis tools
4. **Curiosity Agent**: Autonomous exploration agent with safety controls
   - AutoML-enhanced proposal ranking
   - Real-time curiosity-aware exploration
5. **Analysis Tools**: Statistical correlation and pattern analysis
   - Gaze-attention alignment metrics
   - Reading pattern classification
   - Curiosity signature extraction
   - AutoML model evaluation suite

### Research Outputs
1. **Dataset**: Anonymized gaze + attention + interaction logs
2. **Curiosity Profiles**: Individual exploration pattern characterizations
3. **Correlation Analysis**: Statistical relationships between gaze and LLM attention
4. **Case Studies**: Example sessions showing different curiosity patterns

### Artistic/Exhibition Materials
1. **Live Visualization**: Real-time dual-attention display
2. **Session Replays**: Curated examples of rabbit-hole explorations
3. **Knowledge Graphs**: Visual representations of exploration paths
4. **Documentation**: Video/photo documentation of the system in use

## Success Metrics

### Technical Metrics
- Gaze tracking accuracy: >80% fixation detection
- Temporal sync precision: <50ms latency
- Attention extraction: All layers/heads accessible
- System stability: Runs for 60+ minutes without crash
- Permission response time: <2 seconds

### Research Metrics
- Gaze-attention correlation: Spearman ρ > 0.3 (exploratory baseline)
- **AutoML curiosity classification accuracy: >75%** ⭐ NEW
- **AutoML gaze-attention prediction: r > 0.5 correlation** ⭐ NEW  
- **AutoML inference latency: <100ms per prediction** ⭐ NEW
- Agent relevance: >70% of proposals rated "interesting" by user
- Exploration coherence: Agent maintains topic focus >80% of time
- Safety compliance: 0 permission violations

### User Experience Metrics
- Setup time: <5 minutes from launch to tracking
- Permission interruption: <5% of reading time spent on approvals
- User satisfaction: Qualitative feedback on "felt natural"
- Insight generation: Users report learning something about their own curiosity

## Platform-Specific Considerations

### macOS (M1/M2/M3)
**Screen Recording:**
- Requires explicit user permission in System Preferences > Privacy & Security > Screen Recording
- Use ScreenCaptureKit framework for hardware-accelerated capture
- H.265/HEVC encoding natively supported by Media Engine (very efficient)
- Metal backend for graphics acceleration

**Implementation:**
```python
# Request permission at startup
def request_macos_permissions():
    # Check screen recording permission
    # Prompt user to enable in System Preferences if needed
    pass
```

**Optimization:**
- Use Metal backend: `QApplication.setAttribute(Qt.AA_UseDesktopOpenGL)`
- Hardware-accelerated video encoding via VideoToolbox
- Efficient battery usage on Apple Silicon

### Windows
**Screen Recording:**
- Use Windows.Graphics.Capture API (Windows 10+) or mss library
- NVENC for hardware encoding on NVIDIA GPUs
- May require administrator privileges for some capture methods

### Linux
**Screen Recording:**
- X11: Use mss or python-xlib for screen capture
- Wayland: More restricted, may need specific compositor support
- FFmpeg for video encoding

### Cross-Platform Solution
**Recommended:** Use `mss` library as fallback
- Works on all platforms
- Pure Python, no external dependencies
- Fast C-optimized capture
- Easy integration with Qt

```python
from mss import mss

class CrossPlatformRecorder:
    def __init__(self):
        self.sct = mss()
        
    def capture(self):
        monitor = self.sct.monitors[1]  # Primary monitor
        screenshot = self.sct.grab(monitor)
        return np.array(screenshot)
```

### Privacy & Ethics
- All data is local-first (user owns their data)
- No telemetry or external data transmission without explicit consent
- Clear informed consent for any data collection
- Right to delete all collected data at any time

### Safety-First Design
- Human must always be in control
- Agent proposes, human disposes
- Graceful degradation (works even if components fail)
- Clear error messages and recovery paths

### Scientific Rigor
- Reproducible data collection
- Transparent methodology
- Logged provenance for all decisions
- Statistical validity in correlation claims

### Artistic Integrity
- Visualizations should be beautiful AND informative
- System should feel like collaboration, not surveillance
- Emphasis on curiosity as positive exploration
- Respects the mystery and subjectivity of interest

## Project Scope Boundaries

### In Scope
- Text-based LLM interactions (reading and writing)
- Single-user sessions
- Constrained exploration spaces (curated corpus, whitelisted web)
- Desktop/laptop environments
- Research and artistic applications

### Out of Scope (v1.0)
- Multi-user collaboration (save for future)
- Production-scale deployment
- Mobile/tablet support
- Real-time recommendation systems
- Commercial applications
- Unconstrained web access

## Next Steps for LLM Agent

When implementing this project:

1. **Start with Phase 1** - Build the minimal viable system first
2. **Prioritize safety** - Permission system is non-negotiable
3. **Log everything** - Rich data enables learning and analysis
4. **Iterate on visualization** - This is core to the artistic value
5. **User test early** - Even rough prototypes reveal issues
6. **Document decisions** - Why certain approaches were chosen
7. **Keep modularity** - Each component should work independently

## Questions to Resolve During Development

1. Which eye-tracking solution provides best accuracy/ease tradeoff?
2. Which local LLM offers best attention access + performance? (Phi-3-mini vs Llama 3.2 vs Qwen2.5)
3. Screen capture strategy: full recording vs text mapping vs hybrid?
4. How to optimize screen recording for battery life on laptops (especially M1 Macs)?
5. How to aggregate multi-head attention into single visualization?
6. What permission UI minimizes interruption while maintaining safety?
7. How to define "curiosity features" quantitatively?
8. What makes a good vs. poor exploration proposal?
9. How to visualize temporal dynamics intuitively?
10. Storage format: separate files (JSON + video) vs single container format?
11. Real-time processing: how much to process live vs post-session analysis?

## Resources & References

### Key Papers
- OASST-ETC: Eye-tracking corpus for LLM evaluation
- GazeReward: Gaze-based reward models for alignment
- "Do Transformers Show Similar Attention Patterns to Task-Specific Human Gaze?"
- Voila-A: Vision-language model gaze alignment

### Technical Resources
- Hugging Face Transformers documentation (attention extraction)
- Tobii SDK / WebGazer.js documentation
- D3.js / Three.js visualization examples
- Papers on eye-tracking metrics and analysis

### Conceptual Foundations
- Literature on curiosity in psychology and neuroscience
- Information foraging theory
- Attention mechanisms in cognition
- Human-AI collaboration frameworks

---

## Final Note

This system is **both a scientific instrument and an artwork**. Every technical decision should serve both purposes. The goal is not just to measure curiosity, but to make it visible, tangible, and beautiful. The agent is not just a tool, but a mirror reflecting how we explore and learn. The visualizations are not just data displays, but portraits of thinking itself.

Stay focused on the core vision: revealing the invisible dance between human and machine attention, and using that revelation to understand curiosity itself.
