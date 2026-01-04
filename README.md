# Eye Tracking with Neural Calibration

Real-time eye tracking using MediaPipe iris detection with neural network-based gaze calibration.

## Features

- **MediaPipe Iris Tracking**: Uses Face Mesh with iris landmarks for accurate pupil detection
- **Neural Network Calibration**: Deep MLP learns the mapping from iris position to screen coordinates
- **Active Learning**: Continuously improve accuracy by tracking your cursor
- **Real-time Visualization**: See your gaze position with a floating indicator
- **LLM Integration**: Chat with a local Llama model while tracking attention (optional)

## Requirements

- Python 3.9+
- macOS (tested on M1)
- Webcam

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/eye_tracking.git
cd eye_tracking

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run without LLM (eye tracking only)
python main.py --no-llm

# Run with LLM chat
python main.py
```

### Calibration

1. Click **Start Tracking** to open the camera
2. Click **Calibrate** and look at each dot, pressing SPACE to advance
3. After calibration, the red gaze indicator should follow your eyes
4. Click **Learn from Cursor** to continuously improve accuracy while using your computer

## Project Structure

```
eye_tracking/
├── main.py                 # Entry point
├── config.py               # Configuration
├── requirements.txt        # Dependencies
├── core/
│   ├── mediapipe_tracker.py   # Iris detection with MediaPipe
│   ├── neural_calibrator.py   # MLP for gaze prediction
│   ├── content_mapper.py      # Map gaze to text content
│   └── session_logger.py      # Data logging
├── ui/
│   ├── main_window.py      # PyQt6 main window
│   └── styles.py           # UI styling
├── llm/
│   └── model_interface.py  # Local LLM integration
└── data/
    └── schemas.py          # Data structures
```

## TODO

- [ ] Improve vertical gaze accuracy
- [ ] Add head pose compensation
- [ ] Implement saccade detection
- [ ] Add fixation heat maps
- [ ] Screen recording with gaze overlay
- [ ] VLM integration for scene understanding

## License

MIT
