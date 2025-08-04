import numpy as np
import cv2
from typing import List, Dict, Any, Tuple
import logging
from scipy import spatial

class CircleDetector:
    """
    Advanced circle detection implementing your proposed methodology
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Circle validation parameters
        self.circularity_threshold = config.get('circularity_threshold', 0.15)
        self.min_radius = config.get('min_circle_radius', 10)
        self.max_radius = config.get('max_circle_radius', 100)
        self.aspect_ratio_tolerance = config.get('aspect_ratio_tolerance', 0.1)
        
    def detect_circles_from_contours(self, contour_properties: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Implement your advanced circle detection methodology using contour analysis
        
        Your Method:
        1. Calculate distances from contour points to assumed center
        2. Compute mean and standard deviation of distances  
        3. Use circularity ratio = std_deviation / mean_distance
        4. Validate with additional geometric constraints
        """
        detected_circles = []
        
        for contour_data in contour_properties:
            contour = contour_data['contour_points']
            
            # Your proposed circle validation method
            circle_validation_result = self._validate_circle_advanced(contour)
            
            if circle_validation_result['is_circle']:
                # Extract circle parameters
                circle_info = {
                    'center': circle_validation_result['center'],
                    'radius': circle_validation_result['radius'],
                    'confidence': circle_validation_result['confidence'],
                    'circularity_ratio': circle_validation_result['circularity_ratio'],
                    'area': contour_data['area'],
                    'perimeter': contour_data['perimeter'],
                    'bounding_rect': contour_data['bounding_rect'],
                    'validation_metrics': circle_validation_result['metrics']
                }
                detected_circles.append(circle_info)
        
        # Apply additional validation and filtering
        validated_circles = self._apply_pattern_constraints(detected_circles)
        
        self.logger.info(f"Detected {len(detected_circles)} potential circles, validated {len(validated_circles)}")
        return validated_circles
    
    def _validate_circle_advanced(self, contour: np.ndarray) -> Dict[str, Any]:
        """
        Your proposed advanced circle validation method
        
        Method:
        1. Calculate contour center using moments
        2. Measure distances from all contour points to center
        3. Calculate circularity ratio = std(distances) / mean(distances)
        4. Apply additional geometric tests
        """
        # Step 1: Calculate center using moments (more robust than centroid)
        moments = cv2.moments(contour)
        if moments['m00'] == 0:
            return {'is_circle': False, 'reason': 'Invalid moments'}
        
        center_x = moments['m10'] / moments['m00']
        center_y = moments['m01'] / moments['m00']
        center = (center_x, center_y)
        
        # Step 2: Calculate distances from center to all contour points
        contour_points = contour.reshape(-1, 2)
        distances = np.sqrt(np.sum((contour_points - np.array(center))**2, axis=1))
        
        # Step 3: Statistical analysis of distances
        mean_radius = np.mean(distances)
        std_radius = np.std(distances)
        
        # Handle edge case
        if mean_radius == 0:
            return {'is_circle': False, 'reason': 'Zero mean radius'}
        
        circularity_ratio = std_radius / mean_radius
        
        # Step 4: Your circularity threshold test
        is_circle_by_ratio = circularity_ratio < self.circularity_threshold
        
        # Additional geometric validation tests
        validation_metrics = self._additional_circle_tests(contour, center, mean_radius)
        
        # Combined validation decision
        is_circle = (is_circle_by_ratio and 
                    validation_metrics['area_perimeter_test'] and
                    validation_metrics['convexity_test'] and 
                    validation_metrics['aspect_ratio_test'] and
                    self.min_radius <= mean_radius <= self.max_radius)
        
        # Calculate confidence score
        confidence = self._calculate_circle_confidence(
            circularity_ratio, validation_metrics, mean_radius
        )
        
        return {
            'is_circle': is_circle,
            'center': center,
            'radius': mean_radius,
            'circularity_ratio': circularity_ratio,
            'confidence': confidence,
            'metrics': validation_metrics,
            'distances': distances
        }
    
    def _additional_circle_tests(self, contour: np.ndarray, center: Tuple[float, float], radius: float) -> Dict[str, bool]:
        """
        Additional geometric tests for robust circle validation
        """
        # Test 1: Area-Perimeter Circularity
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        if perimeter > 0:
            area_perimeter_circularity = 4 * np.pi * area / (perimeter ** 2)
            area_perimeter_test = area_perimeter_circularity > 0.7  # Threshold for circular shapes
        else:
            area_perimeter_test = False
        
        # Test 2: Convexity Test
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area > 0:
            convexity = area / hull_area
            convexity_test = convexity > 0.8  # Circles should be highly convex
        else:
            convexity_test = False
        
        # Test 3: Aspect Ratio Test
        x, y, w, h = cv2.boundingRect(contour)
        if h > 0:
            aspect_ratio = w / h
            aspect_ratio_test = abs(aspect_ratio - 1.0) <= self.aspect_ratio_tolerance
        else:
            aspect_ratio_test = False
        
        # Test 4: Expected vs Actual Area Test
        expected_area = np.pi * radius ** 2
        area_ratio = min(area, expected_area) / max(area, expected_area)
        area_test = area_ratio > 0.7
        
        return {
            'area_perimeter_test': area_perimeter_test,
            'convexity_test': convexity_test,
            'aspect_ratio_test': aspect_ratio_test,
            'area_consistency_test': area_test,
            'area_perimeter_circularity': area_perimeter_circularity if perimeter > 0 else 0,
            'convexity_ratio': convexity if hull_area > 0 else 0,
            'aspect_ratio': aspect_ratio if h > 0 else 0
        }
        
    def _calculate_circle_confidence(self, circularity_ratio: float, metrics: Dict[str, Any], radius: float) -> float:
        """
        Fixed circle confidence calculation with proper scalar handling
        """
        try:
            # Ensure all inputs are proper scalars
            if hasattr(circularity_ratio, '__len__') and not isinstance(circularity_ratio, str):
                circularity_ratio = float(circularity_ratio[0]) if len(circularity_ratio) > 0 else 0.0
            else:
                circularity_ratio = float(circularity_ratio)
                
            radius = float(radius)
            
            # Extract metrics with safe scalar conversion
            area_perimeter_score = float(metrics.get('area_perimeter_circularity', 0))
            convexity_score = float(metrics.get('convexity_ratio', 0))
            aspect_ratio = float(metrics.get('aspect_ratio', 1.0))
            area_consistency_score = 1.0 if metrics.get('area_consistency_test', False) else 0.0
            
        except (ValueError, TypeError, IndexError) as e:
            self.logger.error(f"Error in confidence calculation: {str(e)}, using fallback values")
            # Fallback to safe defaults
            circularity_ratio = 0.5  # Neutral value
            area_perimeter_score = 0.5
            convexity_score = 0.5
            aspect_ratio = 1.0
            area_consistency_score = 0.5
        
        # Weight factors for different metrics
        weights = {
            'circularity': 0.4,
            'area_perimeter': 0.2,
            'convexity': 0.2,
            'aspect_ratio': 0.1,
            'area_consistency': 0.1
        }
        
        # Individual scores (normalized to 0-1)
        circularity_score = max(0.0, 1.0 - (circularity_ratio / self.circularity_threshold))
        aspect_ratio_score = max(0.0, 1.0 - abs(aspect_ratio - 1.0) / self.aspect_ratio_tolerance)
        
        # Weighted combination
        confidence = (
            weights['circularity'] * circularity_score +
            weights['area_perimeter'] * area_perimeter_score +
            weights['convexity'] * convexity_score +
            weights['aspect_ratio'] * aspect_ratio_score +
            weights['area_consistency'] * area_consistency_score
        )
        
        return min(float(confidence), 1.0)

    def _apply_pattern_constraints(self, detected_circles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Apply ISS docking pattern-specific constraints to filter false positives
        """
        if len(detected_circles) < 3:  # Need minimum circles for pattern
            return detected_circles
        
        # Sort by confidence
        sorted_circles = sorted(detected_circles, key=lambda x: x['confidence'], reverse=True)
        
        # Remove circles that are too close to each other (likely duplicates)
        filtered_circles = []
        min_distance_threshold = 30  # Minimum distance between circle centers
        
        for circle in sorted_circles:
            is_duplicate = False
            for existing_circle in filtered_circles:
                distance = np.sqrt(
                    (circle['center'][0] - existing_circle['center'][0])**2 +
                    (circle['center'][1] - existing_circle['center'][1])**2
                )
                if distance < min_distance_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                filtered_circles.append(circle)
        
        return filtered_circles
    
    def detect_circles_hough_backup(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Backup Hough Circle Transform method for comparison and validation
        """
        # Apply Hough Circle Transform with optimized parameters
        circles = cv2.HoughCircles(
            image,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=int(self.min_radius * 2),
            param1=50,
            param2=30,
            minRadius=self.min_radius,
            maxRadius=self.max_radius
        )
        
        detected_circles = []
        if circles is not None:
            circles = np.round(circles[0, :]).astype("int")
            for (x, y, r) in circles:
                circle_info = {
                    'center': (float(x), float(y)),
                    'radius': float(r),
                    'confidence': 0.8,  # Default confidence for Hough
                    'method': 'hough_transform'
                }
                detected_circles.append(circle_info)
        
        return detected_circles
