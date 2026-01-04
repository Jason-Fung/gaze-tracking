#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Curiosity Modeling System - Main Entry Point
Phase 1: Proof of Concept

Dual-Stream Attention Alignment: Modeling Human Curiosity
through Gaze and LLM Interaction

This system captures and models human curiosity by combining:
- Eye-tracking data (biological attention)
- LLM interactions (semantic engagement)
- Attention weight analysis (machine attention)

Usage:
    python main.py [--no-llm] [--debug]

Options:
    --no-llm    Run without loading the LLM (demo mode)
    --debug     Enable debug logging
"""

import sys
import logging
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def setup_logging(debug: bool = False):
    """Configure logging for the application.
    
    Args:
        debug: Enable debug level logging
    """
    level = logging.DEBUG if debug else logging.INFO
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%H:%M:%S'
    )
    
    # Reduce noise from some libraries
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('transformers').setLevel(logging.WARNING)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Curiosity Modeling System - Eye Tracking + LLM Attention'
    )
    parser.add_argument(
        '--no-llm',
        action='store_true',
        help='Run without loading the LLM (demo mode)'
    )
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug logging'
    )
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Override the LLM model name'
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Set up logging
    setup_logging(debug=args.debug)
    logger = logging.getLogger(__name__)
    
    logger.info("=" * 60)
    logger.info("  Curiosity Modeling System")
    logger.info("  Phase 1: Proof of Concept")
    logger.info("=" * 60)
    
    # Import Qt components
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        logger.error("PyQt6 not installed. Run: pip install PyQt6")
        sys.exit(1)
    
    # Create Qt application
    app = QApplication(sys.argv)
    app.setApplicationName("Curiosity")
    app.setOrganizationName("CuriosityLab")
    
    # Update config if model specified
    if args.model:
        from config import update_config, LLMConfig
        update_config(llm=LLMConfig(model_name=args.model))
        logger.info(f"Using model: {args.model}")
    
    # Create main window
    from ui.main_window import MainWindow
    window = MainWindow()
    
    # Load LLM unless --no-llm flag
    if not args.no_llm:
        logger.info("Loading LLM in background...")
        window.load_llm()
    else:
        logger.info("Running in demo mode (no LLM)")
    
    # Show window
    window.show()
    
    logger.info("Application started")
    logger.info("Click 'Start Tracking' in the UI to begin eye tracking calibration")
    
    # Run event loop
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
