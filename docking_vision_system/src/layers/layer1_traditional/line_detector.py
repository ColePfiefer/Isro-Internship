import numpy as np
import cv2
from typing import List, Dict, Any, Tuple
import logging

class LineDetector:
    """
    Advanced line detection for ISS docking pattern analysis
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Hough Line parameters
        self.rho_resolution = config.get('rho_resolution', 1)
        self.theta_resolution = config.get('theta_resolution', np.pi/180)
        self.hough_threshold = config.get('hough_threshold', 50)
        self.min_line_length = config.get('min_line_length', 30)
        self.max_line_gap = config.get('max_line_gap', 10)
        
        # Line clustering parameters
        self.angle_tolerance = config.get('angle_tolerance', 5)  # degrees
        self.distance_tolerance = config.get('distance_tolerance', 10)  # pixels
    
    def detect_lines(self, edges: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect lines using Probabilistic Hough Line Transform
        """
        # Detect line segments
        lines = cv2.HoughLinesP(
            edges,
            rho=self.rho_resolution,
            theta=self.theta_resolution,
            threshold=self.hough_threshold,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )
        
        if lines is None:
            self.logger.warning("No lines detected")
            return []
        
        # Convert to line segment format
        line_segments = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # Calculate line properties
            length = np.sqrt((x2-x1)**2 + (y2-y1)**2)
            angle = np.arctan2(y2-y1, x2-x1) * 180.0 / np.pi
            if angle < 0:
                angle += 180  # Normalize to 0-180
            
            # Line equation: ax + by + c = 0
            a, b, c = self._line_equation_from_points((x1, y1), (x2, y2))
            
            line_info = {
                'start_point': (x1, y1),
                'end_point': (x2, y2),
                'length': length,
                'angle': angle,
                'equation_coefficients': (a, b, c),
                'midpoint': ((x1+x2)/2, (y1+y2)/2)
            }
            line_segments.append(line_info)
        
        # Cluster and merge similar lines
        clustered_lines = self._cluster_and_merge_lines(line_segments)
        
        self.logger.info(f"Detected {len(lines)} line segments, clustered to {len(clustered_lines)} lines")
        return clustered_lines
    
    def _line_equation_from_points(self, p1: Tuple[int, int], p2: Tuple[int, int]) -> Tuple[float, float, float]:
        """
        Calculate line equation coefficients ax + by + c = 0 from two points
        """
        x1, y1 = p1
        x2, y2 = p2
        
        # Handle vertical line case
        if x2 == x1:
            a, b, c = 1.0, 0.0, -x1
        else:
            # Standard form: y = mx + b -> mx - y + b = 0
            m = (y2 - y1) / (x2 - x1)
            b_intercept = y1 - m * x1
            a, b, c = m, -1.0, b_intercept
        
        # Normalize coefficients
        norm = np.sqrt(a*a + b*b)
        if norm > 0:
            a, b, c = a/norm, b/norm, c/norm
        
        return (a, b, c)
    
    def _cluster_and_merge_lines(self, line_segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Cluster parallel lines and merge collinear segments
        """
        if not line_segments:
            return []
        
        # Group lines by similar angles
        angle_groups = {}
        for line in line_segments:
            angle = line['angle']
            
            # Find matching angle group
            group_key = None
            for existing_angle in angle_groups.keys():
                if abs(angle - existing_angle) <= self.angle_tolerance:
                    group_key = existing_angle
                    break
            
            if group_key is None:
                group_key = angle
                angle_groups[group_key] = []
            
            angle_groups[group_key].append(line)
        
        # Merge lines within each angle group
        merged_lines = []
        for angle, group_lines in angle_groups.items():
            merged_group_lines = self._merge_collinear_lines(group_lines)
            merged_lines.extend(merged_group_lines)
        
        return merged_lines
    
    def _merge_collinear_lines(self, lines: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Merge collinear line segments into longer lines
        """
        if len(lines) <= 1:
            return lines
        
        merged_lines = []
        used_indices = set()
        
        for i, line1 in enumerate(lines):
            if i in used_indices:
                continue
            
            # Start with current line
            merged_start = line1['start_point']
            merged_end = line1['end_point']
            total_length = line1['length']
            used_indices.add(i)
            
            # Check for mergeable lines
            for j, line2 in enumerate(lines):
                if j <= i or j in used_indices:
                    continue
                
                # Check if lines are collinear and close
                if self._are_lines_collinear_and_close(line1, line2):
                    # Extend the merged line
                    all_points = [merged_start, merged_end, line2['start_point'], line2['end_point']]
                    
                    # Find extremal points
                    x_coords = [p[0] for p in all_points]
                    y_coords = [p[1] for p in all_points]
                    
                    # Determine new start and end points
                    if abs(max(x_coords) - min(x_coords)) > abs(max(y_coords) - min(y_coords)):
                        # More horizontal line
                        min_x_idx = x_coords.index(min(x_coords))
                        max_x_idx = x_coords.index(max(x_coords))
                        merged_start = all_points[min_x_idx]
                        merged_end = all_points[max_x_idx]
                    else:
                        # More vertical line
                        min_y_idx = y_coords.index(min(y_coords))
                        max_y_idx = y_coords.index(max(y_coords))
                        merged_start = all_points[min_y_idx]
                        merged_end = all_points[max_y_idx]
                    
                    total_length = np.sqrt((merged_end[0]-merged_start[0])**2 + (merged_end[1]-merged_start[1])**2)
                    used_indices.add(j)
            
            # Create merged line
            angle = np.arctan2(merged_end[1]-merged_start[1], merged_end[0]-merged_start[0]) * 180.0 / np.pi
            if angle < 0:
                angle += 180
            
            a, b, c = self._line_equation_from_points(merged_start, merged_end)
            
            merged_line = {
                'start_point': merged_start,
                'end_point': merged_end,
                'length': total_length,
                'angle': angle,
                'equation_coefficients': (a, b, c),
                'midpoint': ((merged_start[0]+merged_end[0])/2, (merged_start[1]+merged_end[1])/2),
                'merged_from': len([i for i in used_indices if i in range(len(lines))])
            }
            merged_lines.append(merged_line)
        
        return merged_lines
    
    def _are_lines_collinear_and_close(self, line1: Dict[str, Any], line2: Dict[str, Any]) -> bool:
        """
        Check if two lines are collinear and close enough to merge
        """
        # Check angle similarity (already done in clustering, but double-check)
        angle_diff = abs(line1['angle'] - line2['angle'])
        if angle_diff > self.angle_tolerance:
            return False
        
        # Check if lines are close by measuring distance between endpoints
        points1 = [line1['start_point'], line1['end_point']]
        points2 = [line2['start_point'], line2['end_point']]
        
        min_distance = float('inf')
        for p1 in points1:
            for p2 in points2:
                dist = np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)
                min_distance = min(min_distance, dist)
        
        return min_distance <= self.distance_tolerance
    
    def analyze_line_relationships(self, lines: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Analyze geometric relationships between detected lines
        """
        if len(lines) < 2:
            return {'parallel_pairs': [], 'perpendicular_pairs': [], 'intersections': []}
        
        parallel_pairs = []
        perpendicular_pairs = []
        intersections = []
        
        for i, line1 in enumerate(lines):
            for j, line2 in enumerate(lines):
                if j <= i:
                    continue
                
                angle1, angle2 = line1['angle'], line2['angle']
                angle_diff = abs(angle1 - angle2)
                
                # Check for parallel lines (similar angles)
                if angle_diff <= self.angle_tolerance or abs(angle_diff - 180) <= self.angle_tolerance:
                    distance = self._distance_between_parallel_lines(line1, line2)
                    parallel_pairs.append({
                        'line1_idx': i,
                        'line2_idx': j,
                        'distance': distance,
                        'angle_difference': angle_diff
                    })
                
                # Check for perpendicular lines
                elif abs(angle_diff - 90) <= self.angle_tolerance:
                    intersection = self._find_line_intersection(line1, line2)
                    if intersection:
                        perpendicular_pairs.append({
                            'line1_idx': i,
                            'line2_idx': j,
                            'intersection': intersection,
                            'angle_difference': angle_diff
                        })
                
                # General intersections
                intersection = self._find_line_intersection(line1, line2)
                if intersection:
                    intersections.append({
                        'line1_idx': i,
                        'line2_idx': j,
                        'intersection': intersection,
                        'angle_between_lines': angle_diff
                    })
        
        return {
            'parallel_pairs': parallel_pairs,
            'perpendicular_pairs': perpendicular_pairs,
            'intersections': intersections
        }
    
    def _distance_between_parallel_lines(self, line1: Dict[str, Any], line2: Dict[str, Any]) -> float:
        """
        Calculate distance between two parallel lines
        """
        a1, b1, c1 = line1['equation_coefficients']
        a2, b2, c2 = line2['equation_coefficients']
        
        # Distance formula: |c1 - c2| / sqrt(a² + b²)
        distance = abs(c1 - c2) / np.sqrt(a1*a1 + b1*b1)
        return distance
    
    def _find_line_intersection(self, line1: Dict[str, Any], line2: Dict[str, Any]) -> Tuple[float, float]:
        """
        Find intersection point of two lines
        """
        a1, b1, c1 = line1['equation_coefficients']
        a2, b2, c2 = line2['equation_coefficients']
        
        # Solve system: a1*x + b1*y + c1 = 0, a2*x + b2*y + c2 = 0
        determinant = a1*b2 - a2*b1
        
        if abs(determinant) < 1e-10:  # Lines are parallel
            return None
        
        x = (b1*c2 - b2*c1) / determinant
        y = (a2*c1 - a1*c2) / determinant
        
        return (x, y)
