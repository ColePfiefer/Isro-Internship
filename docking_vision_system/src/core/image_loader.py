import numpy as np
import cv2
from typing import Optional, Tuple, Union
import logging
from pathlib import Path

class ImageLoader:
    """
    Robust image loading and validation for ISS docking vision system
    """
    def __init__(self, logger: Optional[logging.Logger] = None):
        self.logger = logger or logging.getLogger(__name__)
        self.supported_formats = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    
    def load_image(self, image_path: Union[str, Path]) -> Optional[np.ndarray]:
        """
        Load and validate image with comprehensive error handling
        """
        try:
            image_path = Path(image_path)
            
            if not image_path.exists():
                self.logger.error(f"Image file not found: {image_path}")
                return None
            
            if image_path.suffix.lower() not in self.supported_formats:
                self.logger.error(f"Unsupported format: {image_path.suffix}")
                return None
            
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            
            if image is None:
                self.logger.error(f"Failed to load image: {image_path}")
                return None
            
            # Validate image properties for space application
            if not self._validate_image_properties(image):
                return None
            
            self.logger.info(f"Successfully loaded image: {image.shape}")
            return image
            
        except Exception as e:
            self.logger.error(f"Error loading image: {str(e)}")
            return None
    
    def _validate_image_properties(self, image: np.ndarray) -> bool:
        """Validate image meets minimum requirements for processing"""
        height, width = image.shape[:2]
        
        # Minimum resolution requirements for space docking
        if height < 480 or width < 640:
            self.logger.error(f"Image resolution too low: {width}x{height}")
            return False
        
        # Check if image is not corrupted
        if np.all(image == 0) or np.all(image == 255):
            self.logger.error("Image appears corrupted (all black or white)")
            return False
        
        return True
