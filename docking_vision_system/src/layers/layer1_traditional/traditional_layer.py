import numpy as np
from typing import Dict, List, Any, Optional
import logging
import time
import cv2
from .gradient_processor import GradientProcessor
from .contour_analyzer import ContourAnalyzer  
from .circle_detector import CircleDetector
from .line_detector import LineDetector

class TraditionalCVLayer:
    """
    Layer 1: Traditional Computer Vision Processing
    Implements gradient manipulation, contour analysis, and geometric feature detection
    """
    def __init__(self, config: Dict[str, Any]):
        self.name = "Layer1_Traditional_CV"
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize sub-components
        self.gradient_processor = GradientProcessor(config.get('gradient_config', {}))
        self.contour_analyzer = ContourAnalyzer(config.get('contour_config', {}))
        self.circle_detector = CircleDetector(config.get('circle_config', {}))
        self.line_detector = LineDetector(config.get('line_config', {}))
        
        # Layer configuration
        self.confidence_weight = config.get('confidence_weight', 0.25)
        self.enable_color_inversion = config.get('enable_color_inversion', True)
        
    def process(self, preprocessed_images: Dict[str, np.ndarray]) -> Dict[str, Any]:
        """
        Main processing pipeline for Layer 1 with debug-informed fixes
        """
        start_time = time.time()
        
        try:
            # Step 1: Select optimal image (now uses binary inverse thresholding)
            working_image = self._select_optimal_image(preprocessed_images)
            
            # Step 2: Skip gradient analysis on binary image, go straight to contour detection
            edges = working_image.copy()  # Binary image is already edge-like
            
            # Step 3: Contour Detection and Analysis
            contours = self.contour_analyzer.extract_and_filter_contours(edges)
            contour_properties = self.contour_analyzer.analyze_contour_properties(contours)
            
            self.logger.info(f"Found {len(contours)} valid contours")
            
            # Step 4: Circle Detection using your advanced method
            detected_circles = self.circle_detector.detect_circles_from_contours(contour_properties)
            
            # Step 5: Line Detection (on original edges)
            # For lines, use Canny on original grayscale
            original_gray = preprocessed_images.get('original_gray', working_image)
            canny_edges = cv2.Canny(original_gray, 50, 150)
            detected_lines = self.line_detector.detect_lines(canny_edges)
            line_relationships = self.line_detector.analyze_line_relationships(detected_lines)
            
            # Step 6: Calculate overall confidence
            layer_confidence = self._calculate_layer_confidence(
                detected_circles, detected_lines, contour_properties
            )
            
            # Compile results
            results = {
                'layer_name': self.name,
                'processing_time': time.time() - start_time,
                'confidence': layer_confidence,
                'circles': detected_circles,
                'lines': detected_lines,
                'line_relationships': line_relationships,
                'contours': contour_properties,
                'edges': edges,
                'working_image': working_image,
                'processing_metadata': {
                    'color_inverted': False,  # We use binary inverse instead
                    'binary_thresholding_applied': True,
                    'num_contours_found': len(contours),
                    'num_circles_detected': len(detected_circles),
                    'num_lines_detected': len(detected_lines)
                }
            }
            
            self.logger.info(f"Layer 1 processing completed in {results['processing_time']:.3f}s")
            self.logger.info(f"Detected: {len(detected_circles)} circles, {len(detected_lines)} lines")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error in Layer 1 processing: {str(e)}")
            import traceback
            traceback.print_exc()
            return {
                'layer_name': self.name,
                'processing_time': time.time() - start_time,
                'confidence': 0.0,
                'error': str(e),
                'circles': [],
                'lines': [],
                'contours': []
            }

    def _select_optimal_image(self, preprocessed_images: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Select the best preprocessed image variant for feature detection
        """
        # Priority order for image selection
        preference_order = [
            'combined_enhanced',
            'clahe_enhanced', 
            'bilateral_filtered',
            'gaussian_blurred',
            'original_gray'
        ]
        
        for image_type in preference_order:
            if image_type in preprocessed_images:
                self.logger.info(f"Selected {image_type} for Layer 1 processing")
                return preprocessed_images[image_type]
        
        # Fallback to any available image
        available_images = list(preprocessed_images.keys())
        if available_images:
            selected = available_images[0]
            self.logger.warning(f"Using fallback image: {selected}")
            return preprocessed_images[selected]
        
        raise ValueError("No preprocessed images available")
    
    def _calculate_layer_confidence(self, 
                                  circles: List[Dict[str, Any]], 
                                  lines: List[Dict[str, Any]], 
                                  contours: List[Dict[str, Any]]) -> float:
        """
        Calculate overall confidence score for Layer 1 results
        """
        if not circles and not lines:
            return 0.0
        
        # Expected pattern: 5 circles + some lines for ISS docking target
        expected_circles = 5
        expected_lines = 2  # Minimum expected lines
        
        # Circle detection score
        circle_count_score = min(len(circles) / expected_circles, 1.0)
        
        # Average circle confidence
        if circles:
            avg_circle_confidence = np.mean([c['confidence'] for c in circles])
        else:
            avg_circle_confidence = 0.0
        
        # Line detection score
        line_count_score = min(len(lines) / expected_lines, 1.0)
        
        # Average line quality (based on length)
        if lines:
            avg_line_length = np.mean([line['length'] for line in lines])
            line_quality_score = min(avg_line_length / 50.0, 1.0)  # Normalize by expected length
        else:
            line_quality_score = 0.0
        
        # Geometric consistency bonus
        geometry_bonus = 0.0
        if len(circles) >= 3:  # Can form geometric patterns
            geometry_bonus = 0.1
        
        # Weighted combination
        confidence = (
            0.4 * circle_count_score +
            0.3 * avg_circle_confidence +
            0.2 * line_count_score +
            0.1 * line_quality_score +
            geometry_bonus
        )
        
        return min(confidence, 1.0)
    
    def analyze_pattern_geometry(self, circles: List[Dict[str, Any]], lines: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze the geometric relationships within detected patterns
        """
        if len(circles) < 3:
            return {'valid_pattern': False, 'reason': 'Insufficient circles for pattern analysis'}
        
        # Calculate circle center coordinates
        circle_centers = [circle['center'] for circle in circles]
        
        # Calculate inter-circle distances
        distance_matrix = np.zeros((len(circles), len(circles)))
        for i, center1 in enumerate(circle_centers):
            for j, center2 in enumerate(circle_centers):
                if i != j:
                    distance = np.sqrt((center1[0]-center2[0])**2 + (center1[1]-center2[1])**2)
                    distance_matrix[i][j] = distance
        
        # Analyze geometric properties
        pattern_analysis = {
            'circle_count': len(circles),
            'line_count': len(lines),
            'circle_centers': circle_centers,
            'distance_matrix': distance_matrix.tolist(),
            'average_inter_circle_distance': np.mean(distance_matrix[distance_matrix > 0]),
            'pattern_centroid': self._calculate_pattern_centroid(circle_centers),
            'pattern_bounding_box': self._calculate_pattern_bounding_box(circle_centers),
            'geometric_regularity': self._assess_geometric_regularity(circle_centers)
        }
        
        return pattern_analysis
    
    def _calculate_pattern_centroid(self, centers: List[tuple]) -> tuple:
        """Calculate the centroid of all detected circles"""
        if not centers:
            return (0, 0)
        
        x_coords = [center[0] for center in centers]
        y_coords = [center[1] for center in centers]
        
        return (np.mean(x_coords), np.mean(y_coords))
    
    def _calculate_pattern_bounding_box(self, centers: List[tuple]) -> tuple:
        """Calculate bounding box of the pattern"""
        if not centers:
            return (0, 0, 0, 0)
        
        x_coords = [center[0] for center in centers]
        y_coords = [center[1] for center in centers]
        
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)
        
        return (min_x, min_y, max_x - min_x, max_y - min_y)
    
    def _assess_geometric_regularity(self, centers: List[tuple]) -> float:
        """Assess how regular/symmetric the detected pattern is"""
        if len(centers) < 3:
            return 0.0
        
        # Calculate distances from pattern centroid
        centroid = self._calculate_pattern_centroid(centers)
        distances_to_centroid = []
        
        for center in centers:
            dist = np.sqrt((center[0] - centroid[0])**2 + (center[1] - centroid[1])**2)
            distances_to_centroid.append(dist)
        
        # Regular patterns have low variation in distances to centroid
        if len(distances_to_centroid) > 1:
            std_distances = np.std(distances_to_centroid)
            mean_distance = np.mean(distances_to_centroid)
            
            if mean_distance > 0:
                regularity = 1.0 - min(std_distances / mean_distance, 1.0)
            else:
                regularity = 0.0
        else:
            regularity = 1.0
        
        return regularity
    def _apply_binary_thresholding(self, image: np.ndarray) -> np.ndarray:
        """
        Apply binary inversion thresholding as detected by debug version
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Apply OTSU binary inverse thresholding (what worked in debug)
        _, binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        self.logger.info("Applied binary inverse thresholding for circle detection")
        return binary_inv

    def _select_optimal_image(self, preprocessed_images: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Select and modify image for optimal detection based on debug results
        """
        # Get the base image
        if 'original_gray' in preprocessed_images:
            base_image = preprocessed_images['original_gray']
        elif 'combined_enhanced' in preprocessed_images:
            base_image = preprocessed_images['combined_enhanced']
        else:
            # Fallback to any available image
            available_images = list(preprocessed_images.keys())
            if available_images:
                base_image = preprocessed_images[available_images[0]]
            else:
                raise ValueError("No preprocessed images available")
        
        # Apply binary inverse thresholding (what debug showed works)
        optimal_image = self._apply_binary_thresholding(base_image)
        
        self.logger.info("Selected binary inverse thresholded image for Layer 1 processing")
        return optimal_image
