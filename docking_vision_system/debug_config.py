#!/usr/bin/env python3
"""
Debug Configuration for ISS Docking Vision System
"""
import numpy as np

# Layer 1 Debug Configuration - Very Relaxed for Testing
DEBUG_LAYER1_CONFIG = {
    'gradient_config': {
        'sobel_kernel_size': 3,
        'gradient_threshold_low': 10,     # Very low
        'gradient_threshold_high': 60     # Very low
    },
    'contour_config': {
        'min_contour_area': 500,          # Very low
        'max_contour_area': 80000,        
        'min_perimeter': 50               # Very low
    },
    'circle_config': {
        'circularity_threshold': 0.05,    # Very relaxed
        'min_circle_radius': 20,          # Very low
        'max_circle_radius': 200,         # Very high
        'aspect_ratio_tolerance': 0.2     # Very relaxed
    },
    'line_config': {
        'rho_resolution': 1,
        'theta_resolution': np.pi/180,
        'hough_threshold': 20,            # Very low
        'min_line_length': 20,            # Very low
        'max_line_gap': 30,               # Very high
        'angle_tolerance': 15,            # Very relaxed
        'distance_tolerance': 25          # Very high
    },
    'preprocessing_config': {
        'gaussian_kernel': 3,
        'gaussian_sigma': 0.6,
        'clahe_clip_limit': 3.0,
        'clahe_tile_size': (16, 16),
        'bilateral_d': 7,
        'bilateral_sigma_color': 50,
        'bilateral_sigma_space': 50
    },
    'confidence_weight': 0.25,
    'enable_color_inversion': False
}

# Matching Debug Configuration - Very Lenient
DEBUG_MATCHING_THRESHOLDS = {
    'distance_ratio_tolerance': 0.12,
    'centroidal_tolerance': 0.2,
    'spectral_tolerance': 0.3,
    'cross_ratio_tolerance': 0.35,
    'overall_similarity_threshold': 0.50  # Very low
}
