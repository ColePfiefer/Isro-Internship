#!/usr/bin/env python3
"""
Complete Advanced Pattern Recognition Workflow
ISS Docking Vision System
"""

import json
import pickle
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Import your custom classes
from AdvancedPatternAnalyzer import AdvancedPatternAnalyzer
from RobustPatternMatcher import RobustPatternMatcher
from PatternVisualizationSystem import PatternVisualizationSystem

# Import Layer 1 components
from src.core.image_loader import ImageLoader
from src.core.preprocessor import ImagePreprocessor
from src.layers.layer1_traditional.traditional_layer import TraditionalCVLayer

class AdvancedPatternRecognitionSystem:
    def __init__(self):
        self.analyzer = AdvancedPatternAnalyzer()
        self.matcher = None
        self.visualizer = PatternVisualizationSystem()
        self.template = None
        
        # Layer 1 components for detecting circles in test images
        self.config = self._load_layer1_config()
        self.image_loader = ImageLoader()
        self.preprocessor = ImagePreprocessor(self.config['preprocessing_config'])
        self.layer1 = TraditionalCVLayer(self.config)
    
    def learn_pattern_from_json(self, layer1_results_path):
        """
        Step 1: Learn pattern template from Layer 1 JSON results
        """
        print("Step 1: Learning pattern template...")
        
        # Load Layer 1 results
        with open(layer1_results_path, 'r') as f:
            layer1_results = json.load(f)
        
        # Extract circle data
        circles = layer1_results.get('circles', [])
        if len(circles) < 3:
            raise ValueError(f"Insufficient circles for pattern learning: {len(circles)}")
        
        # Extract centers and radii
        circle_centers = [circle['center'] for circle in circles]
        circle_radii = [circle['radius'] for circle in circles]
        
        print(f"Learning from {len(circles)} circles:")
        for i, (center, radius) in enumerate(zip(circle_centers, circle_radii)):
            print(f"  Circle {i+1}: Center=({center[0]:.1f}, {center[1]:.1f}), Radius={radius:.1f}")
        
        # Create mathematical template
        self.template = self.analyzer.create_mathematical_pattern_template(
            circle_centers, circle_radii
        )
        
        # Save template
        template_path = "data/templates/advanced_pattern_template.pkl"
        Path(template_path).parent.mkdir(parents=True, exist_ok=True)
        
        with open(template_path, 'wb') as f:
            pickle.dump(self.template, f)
        
        # Initialize matcher
        self.matcher = RobustPatternMatcher(self.template)
        
        print(f"✅ Pattern template created and saved: {template_path}")
        print(f"   Pattern Scale: {self.template['mathematical_descriptors']['centroidal_statistics']['mean_centroidal_distance']:.1f}")
        print(f"   Geometric Hash: {self.template['mathematical_descriptors']['geometric_hash']}")
        
        return self.template
    
    def load_existing_template(self, template_path="data/templates/advanced_pattern_template.pkl"):
        """
        Load previously created pattern template
        """
        print("Loading existing pattern template...")
        
        with open(template_path, 'rb') as f:
            self.template = pickle.load(f)
        
        self.matcher = RobustPatternMatcher(self.template)
        
        print(f"✅ Template loaded: {len(self.template['reference_data']['circle_centers'])} circles")
        return self.template
    
    def detect_pattern_in_test_image(self, test_image_path, create_visualization=True):
        """
        Step 2: Detect learned pattern in test image
        """
        print(f"\nStep 2: Testing pattern detection on {test_image_path}")
        
        if self.matcher is None:
            raise ValueError("No pattern template loaded. Run learn_pattern_from_json() first.")
        
        # Load and process test image with Layer 1
        image = self.image_loader.load_image(test_image_path)
        if image is None:
            raise ValueError(f"Failed to load test image: {test_image_path}")
        
        print(f"Loaded test image: {image.shape}")
        
        # Process with Layer 1 to detect circles
        preprocessed = self.preprocessor.preprocess_image(image)
        layer1_results = self.layer1.process(preprocessed)
        
        detected_circles = layer1_results.get('circles', [])
        print(f"Layer 1 detected {len(detected_circles)} circles in test image")
        
        if len(detected_circles) < 3:
            return {
                'pattern_found': False,
                'reason': f'Layer 1 detected only {len(detected_circles)} circles (need ≥3)',
                'layer1_results': layer1_results
            }
        
        # Advanced pattern matching
        match_result = self.matcher.match_pattern_advanced(detected_circles)
        
        # Add original image and layer1 results for visualization
        match_result['original_image'] = image
        match_result['layer1_results'] = layer1_results
        
        # Print results
        self._print_detection_results(match_result)
        
        # Create visualization if requested
        if create_visualization and match_result['match_found']:
            timestamp = Path(test_image_path).stem
            viz_path = f"outputs/advanced_analysis_{timestamp}.png"
            
            self.visualizer.create_comprehensive_visualization(
                image, self.template, match_result, viz_path
            )
        
        return match_result
    
    def batch_test_images(self, test_images_dir):
        """
        Test pattern detection on multiple images
        """
        print(f"\nStep 3: Batch testing on images in {test_images_dir}")
        
        test_dir = Path(test_images_dir)
        if not test_dir.exists():
            print(f"Test directory does not exist: {test_dir}")
            return
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        test_images = []
        
        for ext in image_extensions:
            test_images.extend(test_dir.glob(f'*{ext}'))
            test_images.extend(test_dir.glob(f'*{ext.upper()}'))
        
        print(f"Found {len(test_images)} test images")
        
        results_summary = []
        
        for img_path in test_images:
            print(f"\n--- Testing: {img_path.name} ---")
            
            try:
                result = self.detect_pattern_in_test_image(str(img_path), create_visualization=True)
                
                summary = {
                    'image': img_path.name,
                    'pattern_found': result['match_found'],
                    'confidence': result.get('confidence', 0.0),
                    'num_circles_detected': len(result['layer1_results'].get('circles', [])),
                }
                
                if result['match_found']:
                    trans = result['transformation']
                    summary.update({
                        'scale_x': trans['scale'][0],
                        'scale_y': trans['scale'][1], 
                        'rotation': trans['rotation_degrees'],
                        'skew': trans['skew_degrees']
                    })
                
                results_summary.append(summary)
                
            except Exception as e:
                print(f"Error processing {img_path.name}: {str(e)}")
                results_summary.append({
                    'image': img_path.name,
                    'pattern_found': False,
                    'error': str(e)
                })
        
        # Save batch results
        batch_results_path = "outputs/batch_test_results.json"
        with open(batch_results_path, 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        print(f"\n✅ Batch testing complete. Results saved: {batch_results_path}")
        
        # Print summary
        successful = sum(1 for r in results_summary if r.get('pattern_found', False))
        print(f"Success Rate: {successful}/{len(results_summary)} ({100*successful/len(results_summary):.1f}%)")
        
        return results_summary
    
    def _print_detection_results(self, match_result):
        """Print detailed detection results"""
        print("\n" + "="*60)
        print("ADVANCED PATTERN DETECTION RESULTS")
        print("="*60)
        
        if match_result['match_found']:
            print(f"✅ PATTERN FOUND!")
            print(f"Confidence: {match_result['confidence']:.3f}")
            
            # Transformation details
            trans = match_result['transformation']
            print(f"\nTransformation Analysis:")
            print(f"  Scale: [{trans['scale'][0]:.3f}, {trans['scale'][1]:.3f}]")
            print(f"  Rotation: {trans['rotation_degrees']:.1f}°")
            print(f"  Skew: {trans['skew_degrees']:.1f}°")
            print(f"  Translation: [{trans['translation'][0]:.1f}, {trans['translation'][1]:.1f}]")
            print(f"  Residual Error: {trans['residual_error']:.6f}")
            
            # Circle centers
            print(f"\nMatched Circle Centers:")
            for i, center in enumerate(match_result['matched_circles']):
                print(f"  Circle {i+1}: ({center[0]:.1f}, {center[1]:.1f})")
            
            # Mathematical analysis
            print(f"\nMathematical Descriptor Scores:")
            for metric, score in match_result['match_analysis'].items():
                print(f"  {metric}: {score:.3f}")
            
        else:
            print(f"❌ NO PATTERN FOUND")
            print(f"Reason: {match_result['reason']}")
            print(f"Best Confidence Achieved: {match_result['confidence']:.3f}")
    
    def _load_layer1_config(self):
        """Load Layer 1 configuration"""
        return {
            'gradient_config': {
                'sobel_kernel_size': 3,
                'gradient_threshold_low': 30,
                'gradient_threshold_high': 100
            },
            'contour_config': {
                'min_contour_area': 3000,
                'max_contour_area': 40000,
                'min_perimeter': 300
            },
            'circle_config': {
                'circularity_threshold': 0.01,
                'min_circle_radius': 60,
                'max_circle_radius': 120,
                'aspect_ratio_tolerance': 0.1
            },
            'line_config': {
                'rho_resolution': 1,
                'theta_resolution': np.pi/180,
                'hough_threshold': 40,
                'min_line_length': 50,
                'max_line_gap': 15,
                'angle_tolerance': 8,
                'distance_tolerance': 15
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

# Usage Script
if __name__ == "__main__":
    import sys
    
    # Create directories
    Path("data/templates").mkdir(parents=True, exist_ok=True)
    Path("outputs").mkdir(parents=True, exist_ok=True)
    
    # Initialize system
    system = AdvancedPatternRecognitionSystem()
    
    # Step 1: Learn pattern from your successful Layer 1 results
    print("=== ADVANCED PATTERN RECOGNITION SYSTEM ===")
    
    try:
        # Learn pattern from your Layer 1 JSON results
        layer1_json_path = "outputs/results/layer1_results_20250804_163731.json"
        template = system.learn_pattern_from_json(layer1_json_path)
        
        # Step 2: Test on the original target image (should find with confidence 1.0)
        print("\n--- Testing on Original Target ---")
        result = system.detect_pattern_in_test_image("data/target_images/Final_Target.jpg")
        
        # Step 3: Test on other images if they exist
        if Path("data/test_images").exists():
            system.batch_test_images("data/test_images")
        else:
            print("\nCreate 'data/test_images' directory and add test images for batch testing")
        
    except FileNotFoundError as e:
        print(f"Error: {str(e)}")
        print("Make sure you have run Layer 1 successfully and have the JSON results file")
    except Exception as e:
        print(f"Error: {str(e)}")
