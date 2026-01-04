# Curiosity Modeling System - UI Styles
# Phase 1: Proof of Concept
#
# Minimal glassy black and white aesthetic

# Main application stylesheet
MAIN_STYLESHEET = """
/* ========================================
   Minimal Glassy Theme - Black & White
   ======================================== */

/* Global */
* {
    font-family: "SF Pro Display", -apple-system, "Helvetica Neue", sans-serif;
}

QMainWindow {
    background-color: #fafafa;
}

/* Main container */
QWidget#centralWidget {
    background-color: #fafafa;
}

/* Chat area */
QTextEdit#chatDisplay {
    background-color: rgba(255, 255, 255, 0.85);
    border: 1px solid rgba(0, 0, 0, 0.1);
    border-radius: 0px;
    padding: 16px;
    font-size: 14px;
    line-height: 1.6;
    color: #1a1a1a;
    selection-background-color: rgba(0, 0, 0, 0.1);
}

QTextEdit#chatDisplay:focus {
    border: 1px solid rgba(0, 0, 0, 0.2);
}

/* Input field */
QLineEdit#chatInput {
    background-color: rgba(255, 255, 255, 0.9);
    border: 1px solid rgba(0, 0, 0, 0.15);
    border-radius: 0px;
    padding: 12px 16px;
    font-size: 14px;
    color: #1a1a1a;
}

QLineEdit#chatInput:focus {
    border: 1px solid rgba(0, 0, 0, 0.3);
    background-color: #ffffff;
}

QLineEdit#chatInput::placeholder {
    color: rgba(0, 0, 0, 0.4);
}

/* Buttons */
QPushButton {
    background-color: transparent;
    border: 1px solid rgba(0, 0, 0, 0.2);
    border-radius: 0px;
    padding: 8px 20px;
    font-size: 13px;
    font-weight: 400;
    color: #1a1a1a;
    min-width: 80px;
}

QPushButton:hover {
    background-color: rgba(0, 0, 0, 0.05);
    border-color: rgba(0, 0, 0, 0.3);
}

QPushButton:pressed {
    background-color: rgba(0, 0, 0, 0.1);
}

QPushButton:disabled {
    color: rgba(0, 0, 0, 0.3);
    border-color: rgba(0, 0, 0, 0.1);
}

QPushButton#primaryButton {
    background-color: #1a1a1a;
    color: #ffffff;
    border: none;
}

QPushButton#primaryButton:hover {
    background-color: #333333;
}

QPushButton#primaryButton:pressed {
    background-color: #000000;
}

/* Status bar */
QStatusBar {
    background-color: rgba(255, 255, 255, 0.9);
    border-top: 1px solid rgba(0, 0, 0, 0.1);
    font-size: 12px;
    color: rgba(0, 0, 0, 0.6);
    padding: 4px 12px;
}

/* Labels */
QLabel {
    color: #1a1a1a;
    font-size: 13px;
}

QLabel#titleLabel {
    font-size: 18px;
    font-weight: 300;
    letter-spacing: 0.5px;
    color: #1a1a1a;
}

QLabel#subtitleLabel {
    font-size: 12px;
    font-weight: 400;
    color: rgba(0, 0, 0, 0.5);
    letter-spacing: 0.3px;
}

QLabel#statusLabel {
    font-size: 11px;
    color: rgba(0, 0, 0, 0.5);
}

/* Separator lines */
QFrame#separator {
    background-color: rgba(0, 0, 0, 0.1);
    max-height: 1px;
}

/* Scroll bars */
QScrollBar:vertical {
    background-color: transparent;
    width: 8px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background-color: rgba(0, 0, 0, 0.2);
    border-radius: 4px;
    min-height: 30px;
}

QScrollBar::handle:vertical:hover {
    background-color: rgba(0, 0, 0, 0.3);
}

QScrollBar::add-line:vertical,
QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical,
QScrollBar::sub-page:vertical {
    background: none;
    height: 0;
}

QScrollBar:horizontal {
    background-color: transparent;
    height: 8px;
}

QScrollBar::handle:horizontal {
    background-color: rgba(0, 0, 0, 0.2);
    border-radius: 4px;
    min-width: 30px;
}

/* Group boxes for sections */
QGroupBox {
    border: 1px solid rgba(0, 0, 0, 0.1);
    border-radius: 0px;
    margin-top: 16px;
    padding: 16px;
    background-color: rgba(255, 255, 255, 0.5);
}

QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 8px;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    color: rgba(0, 0, 0, 0.5);
}

/* Checkboxes */
QCheckBox {
    font-size: 13px;
    color: #1a1a1a;
    spacing: 8px;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid rgba(0, 0, 0, 0.3);
    border-radius: 0px;
    background-color: #ffffff;
}

QCheckBox::indicator:checked {
    background-color: #1a1a1a;
    border-color: #1a1a1a;
}

QCheckBox::indicator:hover {
    border-color: rgba(0, 0, 0, 0.5);
}

/* Progress indicator */
QProgressBar {
    border: none;
    background-color: rgba(0, 0, 0, 0.1);
    height: 2px;
    border-radius: 1px;
}

QProgressBar::chunk {
    background-color: #1a1a1a;
    border-radius: 1px;
}

/* Menu bar (if used) */
QMenuBar {
    background-color: rgba(255, 255, 255, 0.95);
    border-bottom: 1px solid rgba(0, 0, 0, 0.1);
    padding: 4px;
}

QMenuBar::item {
    padding: 6px 12px;
    background: transparent;
}

QMenuBar::item:selected {
    background-color: rgba(0, 0, 0, 0.05);
}

/* Tooltips */
QToolTip {
    background-color: #1a1a1a;
    color: #ffffff;
    border: none;
    padding: 6px 10px;
    font-size: 12px;
}
"""

# CSS for the embedded web view (WebGazer + chat display)
WEB_STYLES = """
:root {
    --bg-primary: #fafafa;
    --bg-secondary: rgba(255, 255, 255, 0.85);
    --border-color: rgba(0, 0, 0, 0.1);
    --text-primary: #1a1a1a;
    --text-secondary: rgba(0, 0, 0, 0.5);
    --accent: #1a1a1a;
}

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

body {
    font-family: "SF Pro Display", -apple-system, "Helvetica Neue", sans-serif;
    background-color: var(--bg-primary);
    color: var(--text-primary);
    font-size: 14px;
    line-height: 1.6;
    -webkit-font-smoothing: antialiased;
}

/* Container */
.container {
    max-width: 800px;
    margin: 0 auto;
    padding: 24px;
}

/* Chat messages */
.chat-container {
    display: flex;
    flex-direction: column;
    gap: 16px;
    padding: 20px;
}

.message {
    padding: 16px 20px;
    background: var(--bg-secondary);
    border: 1px solid var(--border-color);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
}

.message.user {
    margin-left: 40px;
    background: rgba(0, 0, 0, 0.03);
}

.message.assistant {
    margin-right: 40px;
}

.message-role {
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    color: var(--text-secondary);
    margin-bottom: 8px;
}

.message-content {
    font-size: 14px;
    line-height: 1.7;
}

/* Highlighted words (for gaze visualization) */
.word {
    display: inline;
    transition: background-color 0.3s ease;
}

.word.gazed {
    background-color: rgba(0, 0, 0, 0.1);
}

.word.fixated {
    background-color: rgba(0, 0, 0, 0.2);
}

/* Input area */
.input-container {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    padding: 16px 24px;
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-top: 1px solid var(--border-color);
}

.input-wrapper {
    max-width: 800px;
    margin: 0 auto;
    display: flex;
    gap: 12px;
}

input[type="text"] {
    flex: 1;
    padding: 12px 16px;
    font-size: 14px;
    border: 1px solid var(--border-color);
    background: #ffffff;
    color: var(--text-primary);
    outline: none;
    transition: border-color 0.2s;
}

input[type="text"]:focus {
    border-color: rgba(0, 0, 0, 0.3);
}

input[type="text"]::placeholder {
    color: var(--text-secondary);
}

button {
    padding: 12px 24px;
    font-size: 13px;
    font-weight: 400;
    background: var(--accent);
    color: #ffffff;
    border: none;
    cursor: pointer;
    transition: background-color 0.2s;
}

button:hover {
    background: #333333;
}

button:active {
    background: #000000;
}

button.secondary {
    background: transparent;
    color: var(--text-primary);
    border: 1px solid var(--border-color);
}

button.secondary:hover {
    background: rgba(0, 0, 0, 0.05);
}

/* Status indicator */
.status-bar {
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    padding: 8px 24px;
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-bottom: 1px solid var(--border-color);
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--text-secondary);
}

.status-indicator {
    display: flex;
    align-items: center;
    gap: 6px;
}

.status-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: rgba(0, 0, 0, 0.3);
}

.status-dot.active {
    background: #1a1a1a;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.5; }
}

/* Gaze indicator (floating dot) */
#gaze-indicator {
    position: fixed;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: rgba(0, 0, 0, 0.3);
    border: 2px solid rgba(255, 255, 255, 0.8);
    box-shadow: 0 0 10px rgba(0, 0, 0, 0.2);
    pointer-events: none;
    transform: translate(-50%, -50%);
    transition: left 0.05s, top 0.05s;
    z-index: 9999;
}

/* Calibration overlay */
.calibration-overlay {
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: rgba(250, 250, 250, 0.98);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    z-index: 10000;
}

.calibration-point {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: #1a1a1a;
    position: absolute;
    transform: translate(-50%, -50%);
    cursor: pointer;
    transition: transform 0.2s, opacity 0.3s;
}

.calibration-point:hover {
    transform: translate(-50%, -50%) scale(1.2);
}

.calibration-point.completed {
    opacity: 0.3;
}

.calibration-instructions {
    position: absolute;
    bottom: 80px;
    text-align: center;
    font-size: 14px;
    color: var(--text-secondary);
}

/* Heatmap canvas */
#heatmap-canvas {
    position: fixed;
    top: 0;
    left: 0;
    pointer-events: none;
    opacity: 0.4;
    z-index: 9998;
}
"""
