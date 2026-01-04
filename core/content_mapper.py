# Curiosity Modeling System - Content Mapper
# Phase 1: Proof of Concept
#
# Maps gaze coordinates to text content

import logging
from typing import Optional
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
import json

from data.schemas import ContentMappingEvent, TextElement, GazeEvent, timestamp_now

logger = logging.getLogger(__name__)


class ContentMapper(QObject):
    """Maps gaze coordinates to text content.
    
    Receives content layout information from the web UI and uses it
    to determine which words/elements are being looked at.
    """
    
    # Signals
    content_updated = pyqtSignal(object)  # Emits ContentMappingEvent
    word_gazed = pyqtSignal(str, float, float)  # word, x, y
    
    def __init__(self):
        """Initialize content mapper."""
        super().__init__()
        self.text_elements: list[dict] = []
        self.ui_elements: list[dict] = []
        self.last_mapping_timestamp: Optional[str] = None
        
        logger.info("ContentMapper initialized")
    
    @pyqtSlot(str)
    def on_content_mapping(self, mapping_json: str):
        """Handle content mapping update from web UI.
        
        This is called from JavaScript when the content layout changes.
        
        Args:
            mapping_json: JSON string with content mapping data
        """
        try:
            data = json.loads(mapping_json)
            
            self.text_elements = data.get('text_elements', [])
            self.ui_elements = data.get('ui_elements', [])
            self.last_mapping_timestamp = data.get('timestamp', timestamp_now())
            
            # Create event
            event = ContentMappingEvent(
                timestamp=self.last_mapping_timestamp,
                text_elements=self.text_elements,
                ui_elements=self.ui_elements
            )
            
            logger.debug(f"Content mapping updated: {len(self.text_elements)} text elements")
            self.content_updated.emit(event)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse content mapping: {e}")
        except Exception as e:
            logger.error(f"Error processing content mapping: {e}")
    
    def find_word_at_position(self, x: float, y: float) -> Optional[dict]:
        """Find the word at given screen coordinates.
        
        Args:
            x: X coordinate in screen pixels
            y: Y coordinate in screen pixels
            
        Returns:
            Word data dictionary if found, None otherwise
        """
        for element in self.text_elements:
            el_x = element.get('x', 0)
            el_y = element.get('y', 0)
            el_width = element.get('width', 0)
            el_height = element.get('height', 0)
            
            if (el_x <= x <= el_x + el_width and
                el_y <= y <= el_y + el_height):
                return element
        
        return None
    
    def enrich_gaze_event(self, gaze_event: GazeEvent) -> GazeEvent:
        """Enrich gaze event with word mapping.
        
        Args:
            gaze_event: Raw gaze event
            
        Returns:
            Gaze event with word mapping added
        """
        word_data = self.find_word_at_position(gaze_event.x, gaze_event.y)
        
        if word_data:
            gaze_event.word_content = word_data.get('text')
            gaze_event.word_index = word_data.get('index')
            self.word_gazed.emit(
                word_data.get('text', ''),
                gaze_event.x,
                gaze_event.y
            )
        
        return gaze_event
    
    def get_content_summary(self) -> dict:
        """Get summary of current content mapping.
        
        Returns:
            Summary dictionary
        """
        words = [el.get('text', '') for el in self.text_elements]
        return {
            'total_words': len(self.text_elements),
            'total_ui_elements': len(self.ui_elements),
            'last_update': self.last_mapping_timestamp,
            'sample_words': words[:10] if words else []
        }
    
    def get_words_in_region(self, x: float, y: float, width: float, height: float) -> list[dict]:
        """Get all words within a rectangular region.
        
        Args:
            x: Left edge of region
            y: Top edge of region
            width: Width of region
            height: Height of region
            
        Returns:
            List of word data dictionaries in the region
        """
        words_in_region = []
        
        for element in self.text_elements:
            el_x = element.get('x', 0)
            el_y = element.get('y', 0)
            el_width = element.get('width', 0)
            el_height = element.get('height', 0)
            
            # Check if element overlaps with region
            if (el_x + el_width >= x and el_x <= x + width and
                el_y + el_height >= y and el_y <= y + height):
                words_in_region.append(element)
        
        return words_in_region
    
    def clear(self):
        """Clear current content mapping."""
        self.text_elements = []
        self.ui_elements = []
        self.last_mapping_timestamp = None
        logger.info("ContentMapper cleared")
