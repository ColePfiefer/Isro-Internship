import numpy as np
import cv2
from typing import Dict, Any, Tuple

class ImagePreprocessor:
    """
    Advanced image preprocessing pipeline for optimal feature extraction
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.processing_params = {
            'gaussian_kernel': config.get('gaussian_kernel', 5),
            'gaussian_sigma': config.get('gaussian_sigma', 0.8),
            'clahe_clip_limit': config.get('clahe_clip_limit', 2.0),
            'clahe_tile_size': config.get('clahe_tile_size', (8, 8)),
            'bilateral_d': config.get('bilateral_d', 9),
            'bilateral_sigma_color': config.get('bilateral_sigma_color', 75),
            'bilateral_sigma_space': config.get('bilateral_sigma_space', 75)
        }
    
    def preprocess_image(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Complete preprocessing pipeline returning multiple enhanced versions
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Step 1: Noise reduction with Gaussian blur
        gaussian_blurred = cv2.GaussianBlur(
            gray, 
            (self.processing_params['gaussian_kernel'], 
             self.processing_params['gaussian_kernel']),
            self.processing_params['gaussian_sigma']
        )
        
        # Step 2: Contrast enhancement with CLAHE
        clahe = cv2.createCLAHE(
            clipLimit=self.processing_params['clahe_clip_limit'],
            tileGridSize=self.processing_params['clahe_tile_size']
        )
        clahe_enhanced = clahe.apply(gray)
        
        # Step 3: Edge-preserving smoothing with bilateral filter
        bilateral_filtered = cv2.bilateralFilter(
            gray,
            self.processing_params['bilateral_d'],
            self.processing_params['bilateral_sigma_color'],
            self.processing_params['bilateral_sigma_space']
        )
        
        # Step 4: Combined enhancement
        # Weighted combination for optimal feature preservation
        alpha, beta, gamma = 0.4, 0.4, 0.2
        combined_enhanced = cv2.addWeighted(
            cv2.addWeighted(gray, alpha, clahe_enhanced, beta, 0),
            1.0, bilateral_filtered, gamma, 0
        )
        
        # Step 5: Multi-scale pyramid generation
        pyramid_levels = self._generate_image_pyramid(combined_enhanced, levels=4)
        
        return {
            'original_gray': gray,
            'gaussian_blurred': gaussian_blurred,
            'clahe_enhanced': clahe_enhanced,
            'bilateral_filtered': bilateral_filtered,
            'combined_enhanced': combined_enhanced,
            'pyramid_levels': pyramid_levels
        }
    
    def _generate_image_pyramid(self, image: np.ndarray, levels: int = 4) -> Dict[int, np.ndarray]:
        """Generate multi-scale image pyramid for scale-invariant detection"""
        pyramid = {0: image}
        
        for i in range(1, levels):
            scaled_image = cv2.pyrDown(pyramid[i-1])
            pyramid[i] = scaled_image
        
        return pyramid
