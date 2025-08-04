#!/usr/bin/env python3
"""
Complete ISS Docking Vision System
End-to-End Pattern Recognition with User Interface
"""

import json
import pickle
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import os
import time

# Import all components
from AdvancedPatternAnalyzer import AdvancedPatternAnalyzer
from RobustPatternMatcher import RobustPatternMatcher
from PatternVisualizationSystem import PatternVisualizationSystem

# Import Layer 1 components
from src.core.image_loader import ImageLoader
from src.core.preprocessor import ImagePreprocessor
from src.layers.layer1_traditional.traditional_layer import TraditionalCVLayer

class CompleteISSDockinSystem:
    def __init__(self):
        """Initialize complete ISS docking vision system"""
        self.analyzer = AdvancedPatternAnalyzer()
        self.matcher = None
        self.visualizer = PatternVisualizationSystem()
        self.template = None
        self.template_path = "data/templates/iss_docking_template.pkl"
        
        # Layer 1 components
        self.config = self._load_layer1_config()
        self.image_loader = ImageLoader()
        self.preprocessor = ImagePreprocessor(self.config['preprocessing_config'])
        self.layer1 = TraditionalCVLayer(self.config)
        
        # Create directories
        self._create_directories()
        
        print("🚀 ISS Docking Vision System Initialized")
        print("=" * 50)
    
    def _create_directories(self):
        """Create necessary directories"""
        dirs = [
            "data/templates",
            "data/target_images", 
            "data/test_images",
            "outputs/results",
            "outputs/visualizations",
            "outputs/logs"
        ]
        
        for dir_path in dirs:
            Path(dir_path).mkdir(parents=True, exist_ok=True)
    
    def learn_pattern_from_target_image(self, target_image_path):
        """
        Step 1: Learn pattern from target image using Layer 1
        """
        print(f"\n📚 STEP 1: Learning Pattern from Target Image")
        print(f"Target: {target_image_path}")
        print("-" * 50)
        
        # Check if image exists
        if not Path(target_image_path).exists():
            raise FileNotFoundError(f"Target image not found: {target_image_path}")
        
        # Process with Layer 1
        print("🔍 Processing target image with Layer 1...")
        image = self.image_loader.load_image(target_image_path)
        preprocessed = self.preprocessor.preprocess_image(image)
        layer1_results = self.layer1.process(preprocessed)
        
        # Extract circles
        circles = layer1_results.get('circles', [])
        if len(circles) < 3:
            raise ValueError(f"Insufficient circles detected: {len(circles)} (need ≥3)")
        
        print(f"✅ Layer 1 detected {len(circles)} circles:")
        for i, circle in enumerate(circles):
            print(f"   Circle {i+1}: Center=({circle['center'][0]:.1f}, {circle['center'][1]:.1f}), "
                  f"Radius={circle['radius']:.1f}, Confidence={circle['confidence']:.3f}")
        
        # Create advanced mathematical template
        print("🧮 Creating advanced mathematical pattern template...")
        circle_centers = [circle['center'] for circle in circles]
        circle_radii = [circle['radius'] for circle in circles]
        
        self.template = self.analyzer.create_mathematical_pattern_template(
            circle_centers, circle_radii
        )
        
        # Save template
        with open(self.template_path, 'wb') as f:
            pickle.dump(self.template, f)
        
        # Initialize matcher
        self.matcher = RobustPatternMatcher(self.template)
        
        # Save Layer 1 results for reference
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        layer1_path = f"outputs/results/layer1_template_learning_{timestamp}.json"
        
    def make_serializable(obj):
        """Recursively convert all numpy types to Python native types for JSON serialization"""
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(i) for i in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.bool_):  # This was missing - causing the error
            return bool(obj)
        elif isinstance(obj, (bool, int, float, str, type(None))):
            return obj
        else:
            return str(obj)  # Convert anything else to string

    
    def load_existing_template(self):
        """Load existing pattern template if available"""
        if Path(self.template_path).exists():
            print(f"📂 Loading existing pattern template...")
            
            with open(self.template_path, 'rb') as f:
                self.template = pickle.load(f)
            
            self.matcher = RobustPatternMatcher(self.template)
            
            print(f"✅ Template loaded: {len(self.template['reference_data']['circle_centers'])} circles")
            print(f"   Pattern Scale: {self.template['mathematical_descriptors']['centroidal_statistics']['mean_centroidal_distance']:.1f}")
            
            return True
        else:
            print(f"❌ No existing template found at: {self.template_path}")
            return False
    
    def test_pattern_detection(self, test_image_path, create_detailed_viz=True):
        """
        Step 2: Test pattern detection on test image with robust error handling
        """
        print(f"\n🔍 STEP 2: Testing Pattern Detection")
        print(f"Test Image: {test_image_path}")
        print("-" * 50)
        
        if self.matcher is None:
            raise ValueError("No pattern template loaded! Run learn_pattern_from_target_image() first.")
        
        # Check if test image exists
        if not Path(test_image_path).exists():
            raise FileNotFoundError(f"Test image not found: {test_image_path}")
        
        # Process with Layer 1
        print("🔍 Processing test image with Layer 1...")
        start_time = time.time()
        
        try:
            image = self.image_loader.load_image(test_image_path)
            preprocessed = self.preprocessor.preprocess_image(image)
            layer1_results = self.layer1.process(preprocessed)
            
            detected_circles = layer1_results.get('circles', [])
            layer1_time = time.time() - start_time
            
            print(f"✅ Layer 1 completed in {layer1_time:.3f}s")
            print(f"   Detected {len(detected_circles)} circles")
            
            # Debug: Log zero detection cases
            if len(detected_circles) == 0:
                print(f"⚠️  WARNING: Zero circles detected in {test_image_path}")
                # Save problem image for analysis
                problem_path = f"outputs/debug/zero_detection_{Path(test_image_path).stem}.png"
                Path(problem_path).parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(problem_path, image)
                print(f"   Problem image saved: {problem_path}")
            
            if len(detected_circles) < 3:
                return {
                    'success': False,
                    'match_found': False,
                    'reason': f'Layer 1 detected only {len(detected_circles)} circles (need ≥3)',
                    'layer1_results': layer1_results,
                    'processing_times': {
                        'layer1': layer1_time,
                        'pattern_matching': 0.0,
                        'total': layer1_time
                    },
                    'confidence': 0.0
                }
            
            # Advanced pattern matching
            print("🧮 Running advanced pattern matching...")
            match_start = time.time()
            
            match_result = self.matcher.match_pattern_advanced(detected_circles)
            match_time = time.time() - match_start
            
            # Ensure all required keys are present
            match_result['layer1_results'] = layer1_results
            match_result['processing_times'] = {
                'layer1': layer1_time,
                'pattern_matching': match_time,
                'total': layer1_time + match_time
            }
            match_result['original_image'] = image
            match_result['test_image_path'] = test_image_path
            
            # Ensure match_analysis exists for visualization
            if 'match_analysis' not in match_result:
                match_result['match_analysis'] = {
                    'distance_ratio_similarity': 0.0,
                    'centroidal_similarity': 0.0,
                    'spectral_similarity': 0.0,
                    'cross_ratio_similarity': 0.0,
                    'radius_similarity': 0.0
                }
            
            # Print results
            self._print_detection_results(match_result)
            
            # Create visualization
            if create_detailed_viz:
                print("📊 Creating detailed visualization...")
                
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                image_name = Path(test_image_path).stem
                viz_path = f"outputs/visualizations/pattern_detection_{image_name}_{timestamp}.png"
                
                try:
                    self.visualizer.create_comprehensive_visualization(
                        image, self.template, match_result, viz_path
                    )
                    match_result['visualization_path'] = viz_path
                    print(f"✅ Visualization saved: {viz_path}")
                except Exception as e:
                    print(f"⚠️  Visualization error: {str(e)}")
                    # Don't fail the entire process due to visualization error
            
            return match_result
            
        except Exception as e:
            print(f"❌ Error in pattern detection: {str(e)}")
            return {
                'success': False,
                'match_found': False,
                'reason': f'Processing error: {str(e)}',
                'processing_times': {
                    'layer1': time.time() - start_time,
                    'pattern_matching': 0.0,
                    'total': time.time() - start_time
                },
                'confidence': 0.0
            }

    def batch_test_multiple_images(self, test_images_directory):
        """
        Step 3: Batch test multiple images
        """
        print(f"\n📁 STEP 3: Batch Testing Multiple Images")
        print(f"Directory: {test_images_directory}")
        print("-" * 50)
        
        test_dir = Path(test_images_directory)
        if not test_dir.exists():
            print(f"❌ Test directory does not exist: {test_dir}")
            return []
        
        # Find all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        test_images = []
        
        for ext in image_extensions:
            test_images.extend(test_dir.glob(f'*{ext}'))
            test_images.extend(test_dir.glob(f'*{ext.upper()}'))
        
        if not test_images:
            print(f"❌ No image files found in {test_dir}")
            return []
        
        print(f"📸 Found {len(test_images)} test images")
        
        # Process each image
        results_summary = []
        successful_detections = 0
        
        for i, img_path in enumerate(test_images, 1):
            print(f"\n--- Testing {i}/{len(test_images)}: {img_path.name} ---")
            
            try:
                result = self.test_pattern_detection(str(img_path), create_detailed_viz=True)
                
                summary = {
                    'image': img_path.name,
                    'pattern_found': result.get('match_found', False),
                    'confidence': result.get('confidence', 0.0),
                    'processing_time': result['processing_times']['total'],
                    'circles_detected': len(result['layer1_results'].get('circles', []))
                }
                
                if result.get('match_found', False):
                    successful_detections += 1
                    trans = result['transformation']
                    summary.update({
                        'scale_x': trans['scale'][0],
                        'scale_y': trans['scale'][1],
                        'rotation_deg': trans['rotation_degrees'],
                        'skew_deg': trans['skew_degrees'],
                        'translation_x': trans['translation'][0],
                        'translation_y': trans['translation'][1]
                    })
                else:
                    summary['failure_reason'] = result.get('reason', 'Unknown')
                
                results_summary.append(summary)
                
            except Exception as e:
                print(f"❌ Error processing {img_path.name}: {str(e)}")
                results_summary.append({
                    'image': img_path.name,
                    'pattern_found': False,
                    'error': str(e)
                })
        
        # Save batch results
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        batch_results_path = f"outputs/results/batch_test_results_{timestamp}.json"
        
        with open(batch_results_path, 'w') as f:
            json.dump(results_summary, f, indent=2)
        
        # Print summary
        success_rate = (successful_detections / len(test_images)) * 100
        print(f"\n🎯 BATCH TESTING SUMMARY")
        print("=" * 30)
        print(f"Total Images: {len(test_images)}")
        print(f"Successful Detections: {successful_detections}")
        print(f"Success Rate: {success_rate:.1f}%")
        print(f"Results saved: {batch_results_path}")
        
        return results_summary
    
    def interactive_testing_mode(self):
        """Interactive mode for continuous testing"""
        print(f"\n🎮 INTERACTIVE TESTING MODE")
        print("=" * 30)
        print("Commands:")
        print("  'test <image_path>' - Test pattern detection on image")
        print("  'batch <directory>' - Batch test all images in directory") 
        print("  'status' - Show template status")
        print("  'quit' - Exit")
        print("-" * 30)
        
        while True:
            try:
                command = input("\n> ").strip().lower()
                
                if command == 'quit':
                    print("👋 Goodbye!")
                    break
                elif command == 'status':
                    if self.template:
                        print(f"✅ Template loaded: {len(self.template['reference_data']['circle_centers'])} circles")
                        print(f"   Scale: {self.template['mathematical_descriptors']['centroidal_statistics']['mean_centroidal_distance']:.1f}")
                    else:
                        print("❌ No template loaded")
                elif command.startswith('test '):
                    image_path = command[5:].strip()
                    try:
                        result = self.test_pattern_detection(image_path)
                        if result.get('match_found', False):
                            print(f"✅ Pattern found with confidence {result['confidence']:.3f}")
                        else:
                            print(f"❌ Pattern not found: {result.get('reason', 'Unknown')}")
                    except Exception as e:
                        print(f"❌ Error: {str(e)}")
                elif command.startswith('batch '):
                    directory = command[6:].strip()
                    try:
                        results = self.batch_test_multiple_images(directory)
                        successful = sum(1 for r in results if r.get('pattern_found', False))
                        print(f"✅ Batch complete: {successful}/{len(results)} successful")
                    except Exception as e:
                        print(f"❌ Error: {str(e)}")
                else:
                    print("❓ Unknown command. Type 'quit' to exit.")
                    
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"❌ Error: {str(e)}")
    
    def _print_detection_results(self, match_result):
        """Print detailed detection results"""
        print("\n" + "🎯 PATTERN DETECTION RESULTS")
        print("=" * 40)
        
        timing = match_result['processing_times']
        print(f"⏱️  Processing Time: {timing['total']:.3f}s (Layer1: {timing['layer1']:.3f}s, Matching: {timing['pattern_matching']:.3f}s)")
        
        if match_result.get('match_found', False):
            print(f"✅ PATTERN FOUND!")
            print(f"   Confidence: {match_result['confidence']:.3f}")
            
            # Transformation details
            trans = match_result['transformation']
            print(f"\n📐 Transformation Analysis:")
            print(f"   Scale: [{trans['scale'][0]:.3f}, {trans['scale'][1]:.3f}]")
            print(f"   Rotation: {trans['rotation_degrees']:.1f}°")
            print(f"   Skew: {trans['skew_degrees']:.1f}°")
            print(f"   Translation: [{trans['translation'][0]:.1f}, {trans['translation'][1]:.1f}]")
            
            # Circle centers
            print(f"\n⭕ Matched Circle Centers:")
            for i, center in enumerate(match_result['matched_circles']):
                print(f"   Circle {i+1}: ({center[0]:.1f}, {center[1]:.1f})")
            
        else:
            print(f"❌ NO PATTERN FOUND")
            print(f"   Reason: {match_result.get('reason', 'Unknown')}")
            print(f"   Best Confidence: {match_result.get('confidence', 0.0):.3f}")
    
    def _load_layer1_config(self):
        """Load Layer 1 configuration with relaxed thresholds"""
        return {
            'gradient_config': {
                'sobel_kernel_size': 3,
                'gradient_threshold_low': 20,     # Lowered from 30
                'gradient_threshold_high': 80     # Lowered from 100
            },
            'contour_config': {
                'min_contour_area': 800,          # Lowered from 3000
                'max_contour_area': 50000,        
                'min_perimeter': 80               # Lowered from 300
            },
            'circle_config': {
                'circularity_threshold': 0.03,    # Relaxed from 0.01
                'min_circle_radius': 30,          # Lowered from 60
                'max_circle_radius': 150,         # Increased from 120
                'aspect_ratio_tolerance': 0.15    # Relaxed from 0.1
            },
            'line_config': {
                'rho_resolution': 1,
                'theta_resolution': np.pi/180,
                'hough_threshold': 30,            # Lowered from 40
                'min_line_length': 30,            # Lowered from 50
                'max_line_gap': 20,               # Increased from 15
                'angle_tolerance': 10,            # Relaxed from 8
                'distance_tolerance': 20          # Increased from 15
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

def main():
    """Main execution function"""
    print("🚀 ISS DOCKING VISION SYSTEM")
    print("=" * 50)
    
    # Initialize system
    system = CompleteISSDockinSystem()
    
    # Check for existing template
    template_exists = system.load_existing_template()
    
    if not template_exists:
        # Learn pattern from target image
        target_image = "data/target_images/Final_Target.jpg"
        
        if Path(target_image).exists():
            print(f"📚 Learning pattern from: {target_image}")
            system.learn_pattern_from_target_image(target_image)
        else:
            print(f"❌ Target image not found: {target_image}")
            print(f"Please place your target image at: {target_image}")
            return
    
    # Test on original target (should be perfect match)
    target_image = "data/target_images/Final_Target.jpg"
    if Path(target_image).exists():
        print(f"\n🎯 Testing on original target image...")
        result = system.test_pattern_detection(target_image)
    
    # Check for test images and batch process
    test_dir = Path("data/test_images")
    if test_dir.exists() and any(test_dir.iterdir()):
        print(f"\n📁 Found test images directory...")
        system.batch_test_multiple_images(str(test_dir))
    
    # Interactive mode
    print(f"\n🎮 Entering interactive mode...")
    system.interactive_testing_mode()

if __name__ == "__main__":
    main()
