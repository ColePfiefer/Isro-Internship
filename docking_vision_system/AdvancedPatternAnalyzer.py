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
