#!/usr/bin/env python3
"""
Test script for Layer 1 Traditional CV implementation
ISS Docking Vision System
"""
import json, os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import logging
import time
from pathlib import Path

# Import our Layer 1 components
from src.core.image_loader import ImageLoader
from src.core.preprocessor import ImagePreprocessor
from src.layers.layer1_traditional.traditional_layer import TraditionalCVLayer

def setup_logging():
    """Setup logging configuration"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('outputs/logs/layer1_test.log'),
            logging.StreamHandler()
        ]
    )

def create_directories():
    """Create necessary directories"""
    dirs = [
        'outputs/results',
        'outputs/logs', 
        'outputs/visualizations',
        'data/target_images',
        'data/test_images'
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
def load_config():
    """Load configuration optimized for binary inverse detection"""
    return {
        'gradient_config': {
            'sobel_kernel_size': 3,
            'gradient_threshold_low': 30,
            'gradient_threshold_high': 100
        },
        'contour_config': {
            'min_contour_area': 3000,        # Based on debug results
            'max_contour_area': 40000,       # Based on debug results  
            'min_perimeter': 300             # Based on debug results
        },
        'circle_config': {
            'circularity_threshold': 0.01,   # Very strict (debug showed 0.000-0.005)
            'min_circle_radius': 60,         # Based on debug: 71-104 range
            'max_circle_radius': 120,        # Based on debug: 71-104 range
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
        'enable_color_inversion': False    # Using binary inverse instead
    }

def visualize_results(original_image, results, output_path):
    """
    Create comprehensive visualization of Layer 1 results
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Layer 1 Traditional CV Results', fontsize=16)
    
    # Original image
    axes[0, 0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Original Image')
    axes[0, 0].axis('off')
    
    # Edges
    if 'edges' in results:
        axes[0, 1].imshow(results['edges'], cmap='gray')
        axes[0, 1].set_title('Detected Edges')
        axes[0, 1].axis('off')
    
    # Gradient magnitude
    if 'gradient_analysis' in results:
        gradient_mag = results['gradient_analysis'].get('magnitude', np.zeros_like(original_image[:,:,0]))
        axes[0, 2].imshow(gradient_mag, cmap='hot')
        axes[0, 2].set_title('Gradient Magnitude')
        axes[0, 2].axis('off')
    
    # Detected circles
    circles_image = original_image.copy()
    if 'circles' in results:
        for i, circle in enumerate(results['circles']):
            center = (int(circle['center'][0]), int(circle['center'][1]))
            radius = int(circle['radius'])
            confidence = circle['confidence']
            
            # Draw circle
            cv2.circle(circles_image, center, radius, (0, 255, 0), 2)
            cv2.circle(circles_image, center, 3, (0, 0, 255), -1)
            
            # Add confidence text
            cv2.putText(circles_image, f'{confidence:.2f}', 
                       (center[0]+10, center[1]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    
    axes[1, 0].imshow(cv2.cvtColor(circles_image, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f'Detected Circles ({len(results.get("circles", []))})')
    axes[1, 0].axis('off')
    
    # Detected lines
    lines_image = original_image.copy()
    if 'lines' in results:
        for line in results['lines']:
            start_point = (int(line['start_point'][0]), int(line['start_point'][1]))
            end_point = (int(line['end_point'][0]), int(line['end_point'][1]))
            cv2.line(lines_image, start_point, end_point, (255, 0, 0), 2)
    
    axes[1, 1].imshow(cv2.cvtColor(lines_image, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f'Detected Lines ({len(results.get("lines", []))})')
    axes[1, 1].axis('off')
    
    # Combined results
    combined_image = original_image.copy()
    
    # Draw circles
    if 'circles' in results:
        for circle in results['circles']:
            center = (int(circle['center'][0]), int(circle['center'][1]))
            radius = int(circle['radius'])
            cv2.circle(combined_image, center, radius, (0, 255, 0), 2)
            cv2.circle(combined_image, center, 3, (0, 0, 255), -1)
    
    # Draw lines
    if 'lines' in results:
        for line in results['lines']:
            start_point = (int(line['start_point'][0]), int(line['start_point'][1]))
            end_point = (int(line['end_point'][0]), int(line['end_point'][1]))
            cv2.line(combined_image, start_point, end_point, (255, 0, 0), 2)
    
    axes[1, 2].imshow(cv2.cvtColor(combined_image, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title('Combined Detection Results')
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to: {output_path}")

def _to_serialisable(obj):
    """Convert numpy scalars/arrays into plain Python types so json.dump never fails."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: _to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serialisable(v) for v in obj]
    return obj                     # already serialisable

def save_results_json(results, output_path):
    """Save results to JSON file with comprehensive numpy handling"""
    
    def make_serializable(obj):
        """Recursively convert all numpy types to Python native types"""
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.integer, np.int8, np.int16, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float16, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, dict):
            return {key: make_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(item) for item in obj]
        elif hasattr(obj, '__dict__'):
            # Handle custom objects by converting to dict
            return make_serializable(obj.__dict__)
        else:
            try:
                # Test if object is JSON serializable
                json.dumps(obj)
                return obj
            except (TypeError, ValueError):
                # If not serializable, convert to string representation
                return str(obj)
    
    # Create output directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Convert results to serializable format
    try:
        serializable_results = make_serializable(results)
        
        # Write to JSON file
        with open(output_path, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        print(f"Results saved to: {output_path}")
        
    except Exception as e:
        print(f"Error saving JSON: {str(e)}")
        # Save a simplified version as backup
        simplified_results = {
            'layer_name': str(results.get('layer_name', 'Unknown')),
            'processing_time': float(results.get('processing_time', 0)),
            'confidence': float(results.get('confidence', 0)),
            'num_circles': len(results.get('circles', [])),
            'num_lines': len(results.get('lines', [])),
            'error_note': 'Simplified due to serialization issues'
        }
        
        with open(output_path, 'w') as f:
            json.dump(simplified_results, f, indent=2)
        
        print(f"Simplified results saved to: {output_path}")

def print_results_summary(results):
    """Print comprehensive summary of results"""
    print("\n" + "="*60)
    print("LAYER 1 TRADITIONAL CV RESULTS SUMMARY")
    print("="*60)
    
    print(f"Processing Time: {results.get('processing_time', 0):.3f} seconds")
    print(f"Layer Confidence: {results.get('confidence', 0):.3f}")
    print(f"Layer Name: {results.get('layer_name', 'Unknown')}")
    
    # Circle detection results
    circles = results.get('circles', [])
    print(f"\nCIRCLE DETECTION:")
    print(f"  Total circles detected: {len(circles)}")
    
    if circles:
        print("  Circle Details:")
        for i, circle in enumerate(circles):
            print(f"    Circle {i+1}:")
            print(f"      Center: ({circle['center'][0]:.1f}, {circle['center'][1]:.1f})")
            print(f"      Radius: {circle['radius']:.1f} pixels")
            print(f"      Confidence: {circle['confidence']:.3f}")
            print(f"      Circularity Ratio: {circle.get('circularity_ratio', 'N/A')}")
    
    # Line detection results
    lines = results.get('lines', [])
    print(f"\nLINE DETECTION:")
    print(f"  Total lines detected: {len(lines)}")
    
    if lines:
        print("  Line Details:")
        for i, line in enumerate(lines):
            print(f"    Line {i+1}:")
            print(f"      Start: ({line['start_point'][0]:.1f}, {line['start_point'][1]:.1f})")
            print(f"      End: ({line['end_point'][0]:.1f}, {line['end_point'][1]:.1f})")
            print(f"      Length: {line['length']:.1f} pixels")
            print(f"      Angle: {line['angle']:.1f}°")
    
    # Processing metadata
    metadata = results.get('processing_metadata', {})
    print(f"\nPROCESSING METADATA:")
    print(f"  Color Inverted: {metadata.get('color_inverted', False)}")
    print(f"  Contours Found: {metadata.get('num_contours_found', 0)}")
    print(f"  Circles Detected: {metadata.get('num_circles_detected', 0)}")
    print(f"  Lines Detected: {metadata.get('num_lines_detected', 0)}")
    
    # Pattern analysis (if available)
    if len(circles) >= 3:
        print(f"\nPATTERN ANALYSIS:")
        print(f"  Pattern appears to have sufficient circles for geometric analysis")
        print(f"  Ready for 6-DoF pose estimation input")
    else:
        print(f"\nPATTERN ANALYSIS:")
        print(f"  Insufficient circles detected for complete pattern recognition")
        print(f"  May need parameter tuning or different input image")

def test_layer1(image_path):
    """
    Main test function for Layer 1
    """
    print("Starting Layer 1 Traditional CV Test...")
    print(f"Input image: {image_path}")
    
    # Setup
    setup_logging()
    create_directories()
    logger = logging.getLogger(__name__)
    
    # Load configuration
    config = load_config()
    
    # Initialize components
    image_loader = ImageLoader(logger)
    preprocessor = ImagePreprocessor(config['preprocessing_config'])
    layer1 = TraditionalCVLayer(config)
    
    # Load image
    print("\n1. Loading image...")
    image = image_loader.load_image(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")
        return
    
    print(f"Image loaded successfully: {image.shape}")
    
    # Preprocess image
    print("\n2. Preprocessing image...")
    preprocessed_images = preprocessor.preprocess_image(image)
    print(f"Generated {len(preprocessed_images)} preprocessed variants")
    
    # Process with Layer 1
    print("\n3. Processing with Layer 1...")
    start_time = time.time()
    results = layer1.process(preprocessed_images)
    processing_time = time.time() - start_time
    
    print(f"Layer 1 processing completed in {processing_time:.3f} seconds")
    
    # Generate outputs
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    
    # Save visualization
    print("\n4. Generating visualization...")
    viz_path = f"outputs/visualizations/layer1_results_{timestamp}.png"
    visualize_results(image, results, viz_path)
    
    # Save JSON results
    print("\n5. Saving results...")
    json_path = f"outputs/results/layer1_results_{timestamp}.json"
    save_results_json(results, json_path)
    
    # Print summary
    print_results_summary(results)
    
    print(f"\n" + "="*60)
    print("TEST COMPLETED SUCCESSFULLY")
    print(f"Check outputs in:")
    print(f"  - Visualization: {viz_path}")
    print(f"  - JSON Results: {json_path}")
    print(f"  - Log File: outputs/logs/layer1_test.log")
    print("="*60)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python test_layer1.py <path_to_image>")
        print("Example: python test_layer1.py data/target_images/Final_Target.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    test_layer1(image_path)
