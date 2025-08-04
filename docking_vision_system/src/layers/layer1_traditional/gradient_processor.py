import numpy as np
import cv2
from typing import Tuple, Dict, Any
import logging

class GradientProcessor:
    """
    Advanced gradient manipulation for ISS docking pattern detection
    Implements your original approach with enhanced mathematical rigor
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Gradient calculation parameters
        self.sobel_ksize = config.get('sobel_kernel_size', 3)
        self.gradient_threshold_low = config.get('gradient_threshold_low', 50)
        self.gradient_threshold_high = config.get('gradient_threshold_high', 150)
        
    def calculate_gradients(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate gradient magnitude and direction using Sobel operators
        
        Mathematical Foundation:
        Gx = Sobel_X ⊗ Image
        Gy = Sobel_Y ⊗ Image  
        Magnitude = √(Gx² + Gy²)
        Direction = arctan2(Gy, Gx)
        """
        # Sobel gradient calculation
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=self.sobel_ksize)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=self.sobel_ksize)
        
        # Gradient magnitude and direction
        magnitude = cv2.magnitude(grad_x, grad_y)
        direction = cv2.phase(grad_x, grad_y, angleInDegrees=True)
        
        # Normalize magnitude to 0-255 range
        magnitude_normalized = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
        
        # Enhanced gradient using morphological operations
        enhanced_magnitude = self._enhance_gradient_morphologically(magnitude_normalized)
        
        return {
            'gradient_x': grad_x,
            'gradient_y': grad_y, 
            'magnitude': magnitude_normalized,
            'direction': direction,
            'enhanced_magnitude': enhanced_magnitude
        }
    
    def _enhance_gradient_morphologically(self, magnitude: np.ndarray) -> np.ndarray:
        """
        Enhance gradient magnitude using morphological operations
        to better highlight circular and linear features
        """
        # Define morphological kernels
        circular_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        linear_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1))
        
        # Morphological closing to connect broken edges
        closed = cv2.morphologyEx(magnitude, cv2.MORPH_CLOSE, circular_kernel)
        
        # Morphological opening to remove noise
        enhanced = cv2.morphologyEx(closed, cv2.MORPH_OPEN, circular_kernel)
        
        return enhanced
    
    def apply_color_inversion_strategy(self, image: np.ndarray) -> Tuple[np.ndarray, bool]:
        """
        Implement your proposed color inversion strategy
        Analyze if inversion improves circle detection
        """
        # Calculate image statistics
        mean_intensity = np.mean(image)
        std_intensity = np.std(image)
        
        # Decision criterion: if image is predominantly dark, invert
        inversion_threshold = 128  # Middle gray value
        should_invert = mean_intensity < inversion_threshold
        
        if should_invert:
            inverted_image = 255 - image
            self.logger.info(f"Applied color inversion. Original mean: {mean_intensity:.2f}")
            return inverted_image, True
        else:
            self.logger.info(f"No inversion needed. Image mean: {mean_intensity:.2f}")
            return image, False
    
    def extract_edges_canny(self, image: np.ndarray) -> np.ndarray:
        """
        Adaptive Canny edge detection with automatic threshold calculation
        """
        # Calculate Otsu threshold for adaptive Canny
        _, otsu_thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Canny thresholds based on Otsu
        low_threshold = int(0.5 * otsu_thresh)
        high_threshold = int(2.0 * otsu_thresh)
        
        # Apply Canny edge detection
        edges = cv2.Canny(image, low_threshold, high_threshold)
        
        return edges
