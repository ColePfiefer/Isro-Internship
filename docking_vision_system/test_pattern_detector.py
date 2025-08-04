#!/usr/bin/env python3
"""
Test Image Pattern Detector
Detects learned ISS docking pattern in test images with scale/rotation/translation invariance
"""

import cv2
import numpy as np
import pickle
import json
from pathlib import Path

# Import Layer 1 components
from src.core.image_loader import ImageLoader
from src.core.preprocessor import ImagePreprocessor
from src.layers.layer1_traditional.traditional_layer import TraditionalCVLayer

class PatternDetector:
    def __init__(self, template_path="data/templates/iss_docking_pattern_template.pkl"):
        # Load pattern template
        with open(template_path, 'rb') as f:
            self.template = pickle.load(f)
        
        # Initialize Layer 1 components
        self.config = self._load_config()
        self.image_loader = ImageLoader()
        self.preprocessor = ImagePreprocessor(self.config['preprocessing_config'])
        self.layer1 = TraditionalCVLayer(self.config)
        
        print(f"Loaded pattern template: {self.template['num_circles']} circles, {self.template['num_lines']} lines")
    
    def detect_pattern_in_image(self, test_image_path):
        """Detect learned pattern in test image"""
        
        # Load and process test image
        image = self.image_loader.load_image(test_image_path)
        if image is None:
            return None
        
        preprocessed = self.preprocessor.preprocess_image(image)
        layer1_results = self.layer1.process(preprocessed)
        
        # Extract detected features
        detected_circles = layer1_results.get('circles', [])
        detected_lines = layer1_results.get('lines', [])
        
        if len(detected_circles) < self.template['matching_thresholds']['min_circles_match']:
            return {
                'pattern_found': False,
                'reason': f'Insufficient circles detected: {len(detected_circles)}',
                'detection_results': layer1_results
            }
        
        # Find pattern matches
        pattern_matches = self._find_pattern_matches(detected_circles, detected_lines)
        
        if pattern_matches:
            # Calculate transformation parameters
            best_match = pattern_matches[0]  # Highest confidence match
            transformation = self._calculate_transformation(best_match)
            
            return {
                'pattern_found': True,
                'confidence': best_match['confidence'],
                'num_patterns_detected': len(pattern_matches),
                'best_match': {
                    'circle_centers': best_match['matched_circles'],
                    'transformation_matrix': transformation['matrix'],
                    'scale_factor': transformation['scale'],
                    'rotation_angle': transformation['rotation'],
                    'translation_vector': transformation['translation'],
                    'pattern_center': transformation['pattern_center']
                },
                'all_matches': pattern_matches,
                'detection_results': layer1_results
            }
        else:
            return {
                'pattern_found': False,
                'reason': 'No matching pattern found',
                'detection_results': layer1_results
            }
    
    def _find_pattern_matches(self, detected_circles, detected_lines):
        """Find all instances of the learned pattern"""
        
        if len(detected_circles) < self.template['num_circles']:
            return []
        
        template_positions = np.array(self.template['invariant_features']['normalized_positions'])
        template_distances = np.array(self.template['invariant_features']['distance_ratios'])
        
        matches = []
        
        # Try all combinations of detected circles
        from itertools import combinations
        
        for circle_combo in combinations(detected_circles, self.template['num_circles']):
            match_result = self._test_circle_combination(circle_combo, template_positions, template_distances)
            
            if match_result['is_match']:
                matches.append(match_result)
        
        # Sort by confidence
        matches.sort(key=lambda x: x['confidence'], reverse=True)
        
        return matches
    
    def _test_circle_combination(self, circles, template_positions, template_distances):
        """Test if a combination of circles matches the template"""
        
        # Extract circle centers
        centers = np.array([circle['center'] for circle in circles])
        
        # Calculate pattern center and scale
        pattern_center = np.mean(centers, axis=0)
        distances_from_center = np.linalg.norm(centers - pattern_center, axis=1)
        pattern_scale = np.mean(distances_from_center[distances_from_center > 0])
        
        if pattern_scale == 0:
            return {'is_match': False, 'confidence': 0.0}
        
        # Normalize positions
        normalized_positions = (centers - pattern_center) / pattern_scale
        
        # Calculate distance matrix and ratios
        detected_distances = self._calculate_distance_matrix(centers)
        max_distance = np.max(detected_distances)
        detected_ratios = detected_distances / max_distance if max_distance > 0 else detected_distances
        
        # Compare with template
        position_match = self._compare_positions(normalized_positions, template_positions)
        distance_match = self._compare_distance_ratios(detected_ratios, template_distances)
        
        # Calculate overall confidence
        confidence = (position_match + distance_match) / 2.0
        
        is_match = confidence > 0.7  # 70% similarity threshold
        
        return {
            'is_match': is_match,
            'confidence': confidence,
            'matched_circles': [circle['center'] for circle in circles],
            'pattern_center': pattern_center.tolist(),
            'pattern_scale': pattern_scale,
            'position_similarity': position_match,
            'distance_similarity': distance_match
        }
    
    def _compare_positions(self, detected_pos, template_pos):
        """Compare normalized positions with rotation invariance"""
        
        best_similarity = 0.0
        
        # Try different rotations (every 15 degrees)
        for angle in range(0, 360, 15):
            angle_rad = np.radians(angle)
            rotation_matrix = np.array([
                [np.cos(angle_rad), -np.sin(angle_rad)],
                [np.sin(angle_rad), np.cos(angle_rad)]
            ])
            
            rotated_template = np.dot(template_pos, rotation_matrix.T)
            
            # Find best assignment of detected to template positions
            similarity = self._hungarian_assignment(detected_pos, rotated_template)
            best_similarity = max(best_similarity, similarity)
        
        return best_similarity
    
    def _hungarian_assignment(self, detected_pos, template_pos):
        """Use Hungarian algorithm for optimal position assignment"""
        from scipy.spatial.distance import cdist
        
        # Calculate distance matrix
        distances = cdist(detected_pos, template_pos)
        
        # Use Hungarian algorithm (simplified version)
        # For now, use greedy assignment
        total_distance = 0
        used_template = set()
        
        for i, det_pos in enumerate(detected_pos):
            best_dist = float('inf')
            best_j = -1
            
            for j, temp_pos in enumerate(template_pos):
                if j not in used_template:
                    dist = distances[i][j]
                    if dist < best_dist:
                        best_dist = dist
                        best_j = j
            
            if best_j != -1:
                total_distance += best_dist
                used_template.add(best_j)
        
        # Convert to similarity (0-1 scale)
        max_distance = np.sqrt(2)  # Maximum possible distance in normalized space
        avg_distance = total_distance / len(detected_pos)
        similarity = max(0, 1 - (avg_distance / max_distance))
        
        return similarity
    
    def _compare_distance_ratios(self, detected_ratios, template_ratios):
        """Compare distance ratio matrices"""
        
        # Flatten matrices and compare
        detected_flat = detected_ratios.flatten()
        template_flat = np.array(template_ratios).flatten()
        
        # Calculate correlation coefficient
        correlation = np.corrcoef(detected_flat, template_flat)[0, 1]
        
        # Convert to similarity (handle NaN)
        if np.isnan(correlation):
            return 0.0
        
        return max(0, correlation)
    
    def _calculate_transformation(self, match_result):
        """Calculate transformation matrix from template to detected pattern"""
        
        # Get template and detected centers
        template_centers = np.array(self.template['reference_data']['circle_centers'])
        detected_centers = np.array(match_result['matched_circles'])
        
        # Calculate centroids
        template_centroid = np.mean(template_centers, axis=0)
        detected_centroid = np.mean(detected_centers, axis=0)
        
        # Calculate scale
        template_scale = self.template['reference_data']['pattern_scale']
        detected_scale = match_result['pattern_scale']
        scale_factor = detected_scale / template_scale
        
        # Estimate rotation (simplified - using first two points)
        if len(template_centers) >= 2 and len(detected_centers) >= 2:
            template_vec = template_centers[1] - template_centers[0]
            detected_vec = detected_centers[1] - detected_centers[0]
            
            template_angle = np.arctan2(template_vec[1], template_vec[0])
            detected_angle = np.arctan2(detected_vec[1], detected_vec[0])
            
            rotation_angle = detected_angle - template_angle
        else:
            rotation_angle = 0.0
        
        # Translation vector
        translation = detected_centroid - template_centroid
        
        # Transformation matrix (2D affine)
        cos_rot = np.cos(rotation_angle)
        sin_rot = np.sin(rotation_angle)
        
        transformation_matrix = np.array([
            [scale_factor * cos_rot, -scale_factor * sin_rot, translation[0]],
            [scale_factor * sin_rot, scale_factor * cos_rot, translation[1]],
            [0, 0, 1]
        ])
        
        return {
            'matrix': transformation_matrix.tolist(),
            'scale': scale_factor,
            'rotation': np.degrees(rotation_angle),
            'translation': translation.tolist(),
            'pattern_center': detected_centroid.tolist()
        }
    
    def _calculate_distance_matrix(self, centers):
        """Calculate pairwise distance matrix"""
        n = len(centers)
        distances = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i+1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                distances[i][j] = distances[j][i] = dist
        
        return distances
    
    def _load_config(self):
        """Load Layer 1 configuration"""
        return {
            'gradient_config': {'sobel_kernel_size': 3, 'gradient_threshold_low': 30, 'gradient_threshold_high': 100},
            'contour_config': {'min_contour_area': 3000, 'max_contour_area': 40000, 'min_perimeter': 300},
            'circle_config': {'circularity_threshold': 0.01, 'min_circle_radius': 60, 'max_circle_radius': 120, 'aspect_ratio_tolerance': 0.1},
            'line_config': {'rho_resolution': 1, 'theta_resolution': np.pi/180, 'hough_threshold': 40, 'min_line_length': 50, 'max_line_gap': 15, 'angle_tolerance': 8, 'distance_tolerance': 15},
            'preprocessing_config': {'gaussian_kernel': 3, 'gaussian_sigma': 0.6, 'clahe_clip_limit': 3.0, 'clahe_tile_size': (16, 16), 'bilateral_d': 7, 'bilateral_sigma_color': 50, 'bilateral_sigma_space': 50},
            'confidence_weight': 0.25,
            'enable_color_inversion': False
        }

# Usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python test_pattern_detector.py <test_image_path>")
        sys.exit(1)
    
    detector = PatternDetector()
    results = detector.detect_pattern_in_image(sys.argv[1])
    
    print("\n" + "="*60)
    print("PATTERN DETECTION RESULTS")
    print("="*60)
    
    if results['pattern_found']:
        print(f"✅ PATTERN FOUND!")
        print(f"Confidence: {results['confidence']:.3f}")
        print(f"Number of patterns detected: {results['num_patterns_detected']}")
        
        best_match = results['best_match']
        print(f"\nBest Match Details:")
        print(f"Scale factor: {best_match['scale_factor']:.3f}")
        print(f"Rotation angle: {best_match['rotation_angle']:.1f}°")
        print(f"Translation: ({best_match['translation_vector'][0]:.1f}, {best_match['translation_vector'][1]:.1f})")
        print(f"Pattern center: ({best_match['pattern_center'][0]:.1f}, {best_match['pattern_center'][1]:.1f})")
        
        print(f"\nCircle Centers:")
        for i, center in enumerate(best_match['circle_centers']):
            print(f"  Circle {i+1}: ({center[0]:.1f}, {center[1]:.1f})")
            
    else:
        print(f"❌ NO PATTERN FOUND")
        print(f"Reason: {results['reason']}")
