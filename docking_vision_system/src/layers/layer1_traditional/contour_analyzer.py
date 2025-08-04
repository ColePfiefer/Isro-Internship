import numpy as np
import cv2
from typing import List, Dict, Any, Tuple
import logging

class ContourAnalyzer:
    """
    Advanced contour analysis for geometric shape detection
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Contour filtering parameters
        self.min_contour_area = config.get('min_contour_area', 100)
        self.max_contour_area = config.get('max_contour_area', 10000)
        self.min_perimeter = config.get('min_perimeter', 50)
        
    def extract_and_filter_contours(self, binary_image: np.ndarray) -> List[np.ndarray]:
        """
        Extract contours and apply geometric filtering
        """
        # Find contours
        contours, hierarchy = cv2.findContours(
            binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter contours by geometric properties
        filtered_contours = []
        
        for contour in contours:
            # Calculate basic geometric properties
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # Apply filtering criteria
            if (self.min_contour_area <= area <= self.max_contour_area and 
                perimeter >= self.min_perimeter):
                
                # Additional shape validation
                if self._validate_contour_shape(contour):
                    filtered_contours.append(contour)
        
        self.logger.info(f"Found {len(contours)} contours, filtered to {len(filtered_contours)}")
        return filtered_contours
    
    def _validate_contour_shape(self, contour: np.ndarray) -> bool:
        """
        Validate if contour could represent a meaningful shape
        """
        # Calculate shape descriptors
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        # Avoid division by zero
        if perimeter == 0:
            return False
        
        # Compactness test (circles have high compactness)
        compactness = 4 * np.pi * area / (perimeter ** 2)
        
        # Convexity test  
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        convexity = area / hull_area if hull_area > 0 else 0
        
        # Accept shapes with reasonable compactness and convexity
        return (compactness > 0.3 and convexity > 0.7)
    
    def analyze_contour_properties(self, contours: List[np.ndarray]) -> List[Dict[str, Any]]:
        """
        Comprehensive analysis of contour geometric properties
        """
        contour_properties = []
        
        for i, contour in enumerate(contours):
            # Basic geometric properties
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # Moments for centroid calculation
            moments = cv2.moments(contour)
            if moments['m00'] != 0:
                cx = int(moments['m10'] / moments['m00'])
                cy = int(moments['m01'] / moments['m00'])
            else:
                cx, cy = 0, 0
            
            # Bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h
            
            # Minimum enclosing circle
            (circle_x, circle_y), radius = cv2.minEnclosingCircle(contour)
            
            # Fit ellipse (if contour has enough points)
            ellipse_params = None
            if len(contour) >= 5:
                ellipse = cv2.fitEllipse(contour)
                ellipse_params = ellipse
            
            # Compile properties
            properties = {
                'contour_id': i,
                'area': area,
                'perimeter': perimeter,
                'centroid': (cx, cy),
                'bounding_rect': (x, y, w, h),
                'aspect_ratio': aspect_ratio,
                'min_enclosing_circle': ((circle_x, circle_y), radius),
                'ellipse_fit': ellipse_params,
                'compactness': 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0,
                'contour_points': contour
            }
            
            contour_properties.append(properties)
        
        return contour_properties
