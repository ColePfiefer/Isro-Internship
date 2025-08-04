import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import moment
from sklearn.cluster import DBSCAN
import cv2
from matplotlib import pyplot as plt

class AdvancedPatternAnalyzer:
    def __init__(self):
        self.invariant_descriptors = {}
        self.statistical_properties = {}
        
    def create_mathematical_pattern_template(self, circle_centers, circle_radii):
        """
        Create mathematically rigorous pattern template using invariant descriptors
        
        Mathematical Framework:
        1. Distance-based invariants (scale invariant)
        2. Statistical moments (shape descriptors)
        3. Geometric hash (topological invariant)
        4. Spectral descriptors (eigenvalue-based)
        """
        
        centers = np.array(circle_centers)
        radii = np.array(circle_radii)
        n_points = len(centers)
        
        # === 1. DISTANCE-BASED INVARIANTS ===
        
        # Pairwise distance matrix
        distances = squareform(pdist(centers, metric='euclidean'))
        
        # Normalized distance ratios (scale invariant)
        max_distance = np.max(distances)
        distance_ratios = distances / max_distance if max_distance > 0 else distances
        
        # Distance statistics
        distance_stats = {
            'mean_distance': np.mean(distances[distances > 0]),
            'std_distance': np.std(distances[distances > 0]),
            'distance_skewness': moment(distances[distances > 0], moment=3),
            'distance_kurtosis': moment(distances[distances > 0], moment=4)
        }
        
        # === 2. CENTROIDAL ANALYSIS ===
        
        # Pattern centroid
        centroid = np.mean(centers, axis=0)
        
        # Centroidal distances
        centroidal_distances = np.linalg.norm(centers - centroid, axis=1)
        
        # Centroidal statistics (highly invariant)
        centroidal_stats = {
            'mean_centroidal_distance': np.mean(centroidal_distances),
            'std_centroidal_distance': np.std(centroidal_distances),
            'centroidal_variance': np.var(centroidal_distances),
            'centroidal_moment_2': np.sum(centroidal_distances**2),
            'centroidal_moment_3': np.sum(centroidal_distances**3),
            'centroidal_moment_4': np.sum(centroidal_distances**4)
        }
        
        # Normalized centroidal ratios
        max_centroidal = np.max(centroidal_distances)
        centroidal_ratios = centroidal_distances / max_centroidal if max_centroidal > 0 else centroidal_distances
        
        # === 3. CROSS-RATIO INVARIANTS ===
        
        # Calculate cross-ratios for all 4-point combinations
        cross_ratios = []
        if n_points >= 4:
            from itertools import combinations
            for quad in combinations(range(n_points), 4):
                i, j, k, l = quad
                # Cross ratio: (AC·BD)/(AD·BC)
                ac = distances[i][k]
                bd = distances[j][l] 
                ad = distances[i][l]
                bc = distances[j][k]
                
                if ad * bc != 0:
                    cr = (ac * bd) / (ad * bc)
                    cross_ratios.append(cr)
        
        cross_ratio_stats = {
            'cross_ratios': cross_ratios,
            'mean_cross_ratio': np.mean(cross_ratios) if cross_ratios else 0,
            'std_cross_ratio': np.std(cross_ratios) if cross_ratios else 0
        }
        
        # === 4. SPECTRAL DESCRIPTORS ===
        
        # Gram matrix (inner product matrix)
        centered_points = centers - centroid
        gram_matrix = np.dot(centered_points, centered_points.T)
        
        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(gram_matrix)
        eigenvalues = np.sort(eigenvalues)[::-1]  # Sort descending
        
        spectral_descriptors = {
            'eigenvalues': eigenvalues.tolist(),
            'spectral_norm': np.linalg.norm(eigenvalues),
            'spectral_ratio': eigenvalues[1] / eigenvalues[0] if eigenvalues[0] != 0 else 0,
            'trace': np.trace(gram_matrix),
            'determinant': np.linalg.det(gram_matrix)
        }
        
        # === 5. AREA-BASED INVARIANTS ===
        
        triangle_areas = []
        if n_points >= 3:
            for triple in combinations(range(n_points), 3):
                i, j, k = triple
                # Triangle area using cross product
                v1 = centers[j] - centers[i]
                v2 = centers[k] - centers[i]
                area = 0.5 * abs(np.cross(v1, v2))
                triangle_areas.append(area)
        
        # Convex hull area
        if n_points >= 3:
            try:
                from scipy.spatial import ConvexHull
                hull = ConvexHull(centers)
                convex_area = hull.volume  # 2D area
            except:
                convex_area = 0
        else:
            convex_area = 0
        
        area_stats = {
            'triangle_areas': triangle_areas,
            'total_triangle_area': sum(triangle_areas),
            'convex_hull_area': convex_area,
            'area_variance': np.var(triangle_areas) if triangle_areas else 0
        }
        
        # === 6. RADIUS-BASED DESCRIPTORS ===
        
        radius_stats = {
            'mean_radius': np.mean(radii),
            'std_radius': np.std(radii),
            'radius_ratios': (radii / np.max(radii)).tolist(),
            'radius_uniformity': 1.0 - (np.std(radii) / np.mean(radii)) if np.mean(radii) > 0 else 0
        }
        
        # === 7. TOPOLOGICAL DESCRIPTORS ===
        
        # Create adjacency matrix based on distance threshold
        adjacency_threshold = np.median(distances[distances > 0]) * 1.5
        adjacency_matrix = (distances < adjacency_threshold).astype(int)
        np.fill_diagonal(adjacency_matrix, 0)
        
        # Graph properties
        degree_sequence = np.sum(adjacency_matrix, axis=1)
        topological_stats = {
            'degree_sequence': degree_sequence.tolist(),
            'max_degree': np.max(degree_sequence),
            'mean_degree': np.mean(degree_sequence),
            'degree_variance': np.var(degree_sequence)
        }
        
        # === 8. GEOMETRIC HASH ===
        
        # Create rotation-invariant hash
        sorted_ratios = np.sort(distance_ratios.flatten())
        hash_components = [
            np.round(sorted_ratios[::len(sorted_ratios)//10], 3).tolist(),  # Sample key ratios
            round(centroidal_stats['std_centroidal_distance'], 3),
            round(spectral_descriptors['spectral_ratio'], 3),
            round(radius_stats['radius_uniformity'], 3)
        ]
        
        geometric_hash = hash(str(hash_components)) % (10**8)
        
        # === COMPILE COMPLETE TEMPLATE ===
        
        template = {
            'mathematical_descriptors': {
                'distance_ratios': distance_ratios.tolist(),
                'distance_statistics': distance_stats,
                'centroidal_statistics': centroidal_stats, 
                'centroidal_ratios': centroidal_ratios.tolist(),
                'cross_ratio_statistics': cross_ratio_stats,
                'spectral_descriptors': spectral_descriptors,
                'area_statistics': area_stats,
                'radius_statistics': radius_stats,
                'topological_statistics': topological_stats,
                'geometric_hash': geometric_hash
            },
            'reference_data': {
                'circle_centers': centers.tolist(),
                'circle_radii': radii.tolist(),
                'pattern_centroid': centroid.tolist(),
                'bounding_box': [np.min(centers, axis=0).tolist(), np.max(centers, axis=0).tolist()]
            },
            'matching_thresholds': {
                'distance_ratio_tolerance': 0.05,    # 5% tolerance on distance ratios
                'centroidal_tolerance': 0.1,         # 10% tolerance on centroidal properties
                'spectral_tolerance': 0.15,          # 15% tolerance on spectral descriptors
                'cross_ratio_tolerance': 0.2,        # 20% tolerance on cross ratios
                'overall_similarity_threshold': 0.75  # 75% overall similarity required
            }
        }
        
        return template

class RobustPatternMatcher:
    def __init__(self, template):
        self.template = template
        self.template_descriptors = template['mathematical_descriptors']
        # Updated thresholds - more lenient
        self.thresholds = {
            'distance_ratio_tolerance': 0.08,        # Increased from 0.05
            'centroidal_tolerance': 0.15,            # Increased from 0.1
            'spectral_tolerance': 0.2,               # Increased from 0.15
            'cross_ratio_tolerance': 0.25,           # Increased from 0.2
            'overall_similarity_threshold': 0.60     # Lowered from 0.75
        }
    
    def match_pattern_advanced(self, detected_circles):
        """
        Advanced pattern matching using multiple mathematical invariants
        
        Matching Strategy:
        1. Multi-scale descriptor comparison
        2. Statistical significance testing
        3. Geometric consistency verification
        4. Transformation estimation via least squares
        """
        
        if len(detected_circles) < len(self.template['reference_data']['circle_centers']):
            return {'match_found': False, 'reason': 'Insufficient circles', 'confidence': 0.0}
        
        # Extract detected data
        detected_centers = np.array([c['center'] for c in detected_circles])
        detected_radii = np.array([c['radius'] for c in detected_circles])
        
        # Test all possible combinations
        from itertools import combinations
        
        n_template = len(self.template['reference_data']['circle_centers'])
        best_match = None
        best_score = 0.0
        
        for circle_combo in combinations(range(len(detected_circles)), n_template):
            # Select subset of detected circles
            subset_centers = detected_centers[list(circle_combo)]
            subset_radii = detected_radii[list(circle_combo)]
            
            # Calculate descriptors for this subset
            subset_descriptors = self._calculate_descriptors(subset_centers, subset_radii)
            
            # Compare with template
            match_scores = self._compare_descriptors(subset_descriptors, self.template_descriptors)
            
            # Overall similarity score
            overall_score = self._calculate_overall_similarity(match_scores)
            
            if overall_score > best_score:
                best_score = overall_score
                best_match = {
                    'circle_indices': circle_combo,
                    'centers': subset_centers,
                    'radii': subset_radii,
                    'descriptors': subset_descriptors,
                    'match_scores': match_scores,
                    'overall_score': overall_score
                }
        
        # Determine if match is valid
        is_match = best_score >= self.thresholds['overall_similarity_threshold']
        
        if is_match and best_match:
            # Calculate transformation
            transformation = self._estimate_transformation(
                np.array(self.template['reference_data']['circle_centers']),
                best_match['centers']
            )
            
            return {
                'match_found': True,
                'confidence': best_score,
                'matched_circles': best_match['centers'].tolist(),
                'transformation': transformation,
                'match_analysis': best_match['match_scores'],
                'geometric_verification': self._verify_geometric_consistency(best_match)
            }
        else:
            return {
                'match_found': False,
                'reason': f'Best similarity {best_score:.3f} below threshold {self.thresholds["overall_similarity_threshold"]}',
                'confidence': best_score,
                'best_attempt': best_match['match_scores'] if best_match else None
            }
    
    def _calculate_descriptors(self, centers, radii):
        """Calculate mathematical descriptors for detected pattern"""
        # Use same calculation as in template creation
        analyzer = AdvancedPatternAnalyzer()
        template = analyzer.create_mathematical_pattern_template(centers.tolist(), radii.tolist())
        return template['mathematical_descriptors']
    
    def _compare_descriptors(self, detected_desc, template_desc):
        """Compare descriptors using multiple mathematical measures"""
        
        scores = {}
        
        # 1. Distance ratio comparison
        detected_ratios = np.array(detected_desc['distance_ratios'])
        template_ratios = np.array(template_desc['distance_ratios'])
        
        # Frobenius norm similarity
        ratio_diff = np.linalg.norm(detected_ratios - template_ratios, 'fro')
        max_norm = max(np.linalg.norm(detected_ratios, 'fro'), np.linalg.norm(template_ratios, 'fro'))
        scores['distance_ratio_similarity'] = 1.0 - (ratio_diff / max_norm) if max_norm > 0 else 0.0
        
        # 2. Centroidal statistics comparison
        detected_centroidal = detected_desc['centroidal_statistics']
        template_centroidal = template_desc['centroidal_statistics']
        
        centroidal_scores = []
        for key in ['std_centroidal_distance', 'centroidal_variance']:
            if key in detected_centroidal and key in template_centroidal:
                d_val = detected_centroidal[key]
                t_val = template_centroidal[key]
                if t_val != 0:
                    score = 1.0 - abs(d_val - t_val) / abs(t_val)
                    centroidal_scores.append(max(0, score))
        
        scores['centroidal_similarity'] = np.mean(centroidal_scores) if centroidal_scores else 0.0
        
        # 3. Spectral descriptor comparison
        detected_spectral = detected_desc['spectral_descriptors']
        template_spectral = template_desc['spectral_descriptors']
        
        # Compare eigenvalue ratios
        d_eigenvals = np.array(detected_spectral['eigenvalues'])
        t_eigenvals = np.array(template_spectral['eigenvalues'])
        
        # Normalize eigenvalues
        d_eigenvals_norm = d_eigenvals / np.sum(d_eigenvals) if np.sum(d_eigenvals) > 0 else d_eigenvals
        t_eigenvals_norm = t_eigenvals / np.sum(t_eigenvals) if np.sum(t_eigenvals) > 0 else t_eigenvals
        
        eigenval_similarity = 1.0 - np.linalg.norm(d_eigenvals_norm - t_eigenvals_norm)
        scores['spectral_similarity'] = max(0, eigenval_similarity)
        
        # 4. Cross-ratio comparison
        detected_cr = detected_desc['cross_ratio_statistics']
        template_cr = template_desc['cross_ratio_statistics']
        
        if detected_cr['cross_ratios'] and template_cr['cross_ratios']:
            # Compare cross-ratio distributions using KS test
            from scipy.stats import ks_2samp
            ks_stat, p_value = ks_2samp(detected_cr['cross_ratios'], template_cr['cross_ratios'])
            scores['cross_ratio_similarity'] = 1.0 - ks_stat  # Higher p-value = more similar
        else:
            scores['cross_ratio_similarity'] = 0.5  # Neutral score
        
        # 5. Radius uniformity comparison
        detected_radius = detected_desc['radius_statistics']['radius_uniformity']
        template_radius = template_desc['radius_statistics']['radius_uniformity']
        
        if template_radius != 0:
            radius_score = 1.0 - abs(detected_radius - template_radius) / abs(template_radius)
            scores['radius_similarity'] = max(0, radius_score)
        else:
            scores['radius_similarity'] = 0.5
        
        return scores
    
    def _calculate_overall_similarity(self, match_scores):
        """Calculate weighted overall similarity score with adjusted weights"""
        
        weights = {
            'distance_ratio_similarity': 0.25,    # Reduced emphasis
            'centroidal_similarity': 0.30,        # Increased importance
            'spectral_similarity': 0.20,          
            'cross_ratio_similarity': 0.15,       
            'radius_similarity': 0.10             
        }
        
        weighted_score = 0.0
        total_weight = 0.0
        
        for metric, score in match_scores.items():
            if metric in weights:
                weighted_score += weights[metric] * score
                total_weight += weights[metric]
        
        return weighted_score / total_weight if total_weight > 0 else 0.0

    def _estimate_transformation(self, template_points, detected_points):
        """
        Estimate 2D affine transformation using least squares
        
        Transformation model: [x'] = [a b tx] [x]
                             [y']   [c d ty] [y]
                             [1 ]           [1]
        """
        
        # Set up least squares system
        n = len(template_points)
        A = np.zeros((2*n, 6))
        b = np.zeros(2*n)
        
        for i in range(n):
            # x' = ax + by + tx
            A[2*i] = [template_points[i][0], template_points[i][1], 0, 0, 1, 0]
            b[2*i] = detected_points[i][0]
            
            # y' = cx + dy + ty  
            A[2*i+1] = [0, 0, template_points[i][0], template_points[i][1], 0, 1]
            b[2*i+1] = detected_points[i][1]
        
        # Solve least squares: A * params = b
        try:
            params, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
            
            # Extract transformation parameters
            a, b_coeff, c, d, tx, ty = params
            
            # Construct transformation matrix
            transform_matrix = np.array([
                [a, b_coeff, tx],
                [c, d, ty],
                [0, 0, 1]
            ])
            
            # Calculate transformation properties
            scale_x = np.sqrt(a**2 + c**2)
            scale_y = np.sqrt(b_coeff**2 + d**2) 
            rotation = np.arctan2(c, a)
            skew = np.arctan2(b_coeff, d) - rotation
            
            return {
                'matrix': transform_matrix.tolist(),
                'scale': [scale_x, scale_y],
                'rotation_degrees': np.degrees(rotation),
                'skew_degrees': np.degrees(skew),
                'translation': [tx, ty],
                'residual_error': np.sum(residuals) if len(residuals) > 0 else 0.0,
                'condition_number': np.max(s) / np.min(s) if len(s) > 0 and np.min(s) > 0 else float('inf')
            }
            
        except np.linalg.LinAlgError:
            return {
                'matrix': np.eye(3).tolist(),
                'error': 'Transformation estimation failed'
            }
    
    def _verify_geometric_consistency(self, match_data):
        """Verify geometric consistency of the match"""
        
        # Check if transformation preserves relative distances
        template_centers = np.array(self.template['reference_data']['circle_centers'])
        detected_centers = match_data['centers']
        
        # Template distances
        template_distances = squareform(pdist(template_centers))
        detected_distances = squareform(pdist(detected_centers))
        
        # Compare distance preservation
        distance_errors = []
        for i in range(len(template_centers)):
            for j in range(i+1, len(template_centers)):
                template_dist = template_distances[i][j]
                detected_dist = detected_distances[i][j]
                
                if template_dist > 0:
                    relative_error = abs(detected_dist - template_dist) / template_dist
                    distance_errors.append(relative_error)
        
        geometric_consistency = {
            'mean_distance_error': np.mean(distance_errors) if distance_errors else 0,
            'max_distance_error': np.max(distance_errors) if distance_errors else 0,
            'distance_preservation_score': 1.0 - np.mean(distance_errors) if distance_errors else 1.0
        }
        
        return geometric_consistency
