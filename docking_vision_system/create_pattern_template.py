#!/usr/bin/env python3
"""
Pattern Template Generator for ISS Docking Vision System
Creates a learned pattern template from successful Layer 1 detection
"""

import json
import numpy as np
from pathlib import Path
import pickle

class PatternTemplateGenerator:
    def __init__(self):
        self.pattern_template = None
        
    def create_template_from_results(self, layer1_results_path):
        """Create pattern template from Layer 1 JSON results"""
        
        # Load Layer 1 results
        with open(layer1_results_path, 'r') as f:
            results = json.load(f)
        
        circles = results.get('circles', [])
        lines = results.get('lines', [])
        
        if len(circles) < 3:
            raise ValueError("Insufficient circles for pattern template")
        
        # Create pattern template
        template = self._create_normalized_template(circles, lines)
        
        # Save template
        template_path = "data/templates/iss_docking_pattern_template.pkl"
        Path(template_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(template_path, 'wb') as f:
            pickle.dump(template, f)
        
        print(f"Pattern template created: {template_path}")
        return template
    
    def _create_normalized_template(self, circles, lines):
        """Create scale and rotation invariant pattern template"""
        
        # Extract circle centers
        circle_centers = np.array([circle['center'] for circle in circles])
        circle_radii = np.array([circle['radius'] for circle in circles])
        
        # Calculate pattern centroid
        pattern_center = np.mean(circle_centers, axis=0)
        
        # Normalize positions relative to centroid
        normalized_positions = circle_centers - pattern_center
        
        # Calculate pattern scale (average distance from center)
        distances_from_center = np.linalg.norm(normalized_positions, axis=1)
        pattern_scale = np.mean(distances_from_center[distances_from_center > 0])
        
        # Scale-normalized positions
        scale_normalized_positions = normalized_positions / pattern_scale
        
        # Create invariant descriptors
        inter_circle_distances = self._calculate_distance_matrix(circle_centers)
        relative_angles = self._calculate_relative_angles(circle_centers, pattern_center)
        
        template = {
            'pattern_type': 'iss_docking_target',
            'num_circles': len(circles),
            'num_lines': len(lines),
            'reference_data': {
                'circle_centers': circle_centers.tolist(),
                'circle_radii': circle_radii.tolist(),
                'pattern_center': pattern_center.tolist(),
                'pattern_scale': float(pattern_scale)
            },
            'invariant_features': {
                'normalized_positions': scale_normalized_positions.tolist(),
                'inter_circle_distances': inter_circle_distances.tolist(),
                'relative_angles': relative_angles.tolist(),
                'distance_ratios': self._calculate_distance_ratios(inter_circle_distances),
                'geometric_hash': self._create_geometric_hash(scale_normalized_positions)
            },
            'line_features': {
                'line_orientations': [line['angle'] for line in lines],
                'line_lengths': [line['length'] for line in lines],
                'dominant_orientations': self._get_dominant_orientations(lines)
            },
            'matching_thresholds': {
                'position_tolerance': 0.1,      # 10% tolerance
                'scale_tolerance': 0.3,         # 30% scale variation
                'angle_tolerance': 15.0,        # 15 degrees
                'min_circles_match': 3          # Minimum circles to confirm pattern
            }
        }
        
        return template
    
    def _calculate_distance_matrix(self, centers):
        """Calculate pairwise distances between all circles"""
        n = len(centers)
        distances = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i+1, n):
                dist = np.linalg.norm(centers[i] - centers[j])
                distances[i][j] = distances[j][i] = dist
        
        return distances
    
    def _calculate_relative_angles(self, centers, pattern_center):
        """Calculate angles of each circle relative to pattern center"""
        relative_vectors = centers - pattern_center
        angles = np.arctan2(relative_vectors[:, 1], relative_vectors[:, 0])
        return np.degrees(angles)
    
    def _calculate_distance_ratios(self, distance_matrix):
        """Create scale-invariant distance ratios"""
        max_distance = np.max(distance_matrix)
        if max_distance > 0:
            return (distance_matrix / max_distance).tolist()
        return distance_matrix.tolist()
    
    def _create_geometric_hash(self, normalized_positions):
        """Create a geometric hash for fast pattern matching"""
        # Simple hash based on relative positions
        sorted_positions = sorted(normalized_positions.tolist())
        hash_string = str(sorted_positions)
        return hash(hash_string) % (10**8)  # 8-digit hash
    
    def _get_dominant_orientations(self, lines):
        """Extract dominant line orientations"""
        angles = [line['angle'] for line in lines]
        
        # Round to nearest 15 degrees for grouping
        rounded_angles = [round(angle / 15) * 15 for angle in angles]
        
        # Find most common orientations
        from collections import Counter
        angle_counts = Counter(rounded_angles)
        dominant = [angle for angle, count in angle_counts.most_common(2)]
        
        return dominant

# Usage
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python create_pattern_template.py <layer1_results.json>")
        sys.exit(1)
    
    generator = PatternTemplateGenerator()
    template = generator.create_template_from_results(sys.argv[1])
    
    print("Pattern Template Created Successfully!")
    print(f"Circles: {template['num_circles']}")
    print(f"Lines: {template['num_lines']}")
    print(f"Pattern Scale: {template['reference_data']['pattern_scale']:.1f}")
    print(f"Geometric Hash: {template['invariant_features']['geometric_hash']}")
