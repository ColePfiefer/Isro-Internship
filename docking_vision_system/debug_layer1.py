#!/usr/bin/env python3
"""
Debug version of Layer 1 test with detailed diagnostics
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import logging
import time
from pathlib import Path

def debug_preprocessing(image, output_dir="outputs/debug"):
    """Debug preprocessing pipeline with visualizations"""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()
    
    print(f"Image stats - Mean: {np.mean(gray):.1f}, Std: {np.std(gray):.1f}")
    print(f"Image range - Min: {np.min(gray)}, Max: {np.max(gray)}")
    
    # Apply different thresholding methods
    _, thresh_binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, thresh_binary_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Edge detection
    edges_canny = cv2.Canny(gray, 50, 150)
    
    # Save debug images
    cv2.imwrite(f"{output_dir}/01_original_gray.png", gray)
    cv2.imwrite(f"{output_dir}/02_thresh_binary.png", thresh_binary)
    cv2.imwrite(f"{output_dir}/03_thresh_binary_inv.png", thresh_binary_inv)
    cv2.imwrite(f"{output_dir}/04_edges_canny.png", edges_canny)
    
    print(f"Debug images saved to {output_dir}/")
    
    return {
        'gray': gray,
        'thresh_binary': thresh_binary,
        'thresh_binary_inv': thresh_binary_inv,
        'edges': edges_canny
    }

def debug_contour_detection(binary_image, original_image, output_dir="outputs/debug"):
    """Debug contour detection"""
    # Find contours
    contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"Found {len(contours)} contours")
    
    # Analyze each contour
    debug_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2BGR) if len(original_image.shape) == 2 else original_image.copy()
    
    valid_contours = []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        
        print(f"Contour {i}: Area={area:.1f}, Perimeter={perimeter:.1f}")
        
        # Filter by size
        if area > 500 and perimeter > 80:  # Adjusted thresholds
            valid_contours.append(contour)
            # Draw contour
            cv2.drawContours(debug_image, [contour], -1, (0, 255, 0), 2)
            # Add label
            x, y, w, h = cv2.boundingRect(contour)
            cv2.putText(debug_image, f"C{i}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
    
    cv2.imwrite(f"{output_dir}/05_contours_detected.png", debug_image)
    print(f"Valid contours: {len(valid_contours)}")
    
    return valid_contours

def debug_circle_detection(contours, original_image, output_dir="outputs/debug"):
    """Debug circle detection with detailed analysis"""
    debug_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2BGR) if len(original_image.shape) == 2 else original_image.copy()
    
    detected_circles = []
    
    for i, contour in enumerate(contours):
        # Calculate center
        moments = cv2.moments(contour)
        if moments['m00'] == 0:
            continue
            
        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        
        # Calculate distances
        points = contour.reshape(-1, 2)
        distances = np.sqrt(np.sum((points - np.array([cx, cy]))**2, axis=1))
        
        mean_radius = np.mean(distances)
        std_radius = np.std(distances)
        circularity_ratio = std_radius / mean_radius if mean_radius > 0 else float('inf')
        
        # Additional tests
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        area_perimeter_circularity = 4 * np.pi * area / (perimeter ** 2) if perimeter > 0 else 0
        
        print(f"Circle candidate {i}:")
        print(f"  Center: ({cx:.1f}, {cy:.1f})")
        print(f"  Mean radius: {mean_radius:.1f}")
        print(f"  Circularity ratio: {circularity_ratio:.3f}")
        print(f"  Area-perimeter circularity: {area_perimeter_circularity:.3f}")
        
        # Test if it's a circle (relaxed threshold)
        if circularity_ratio < 0.25 and area_perimeter_circularity > 0.5:
            detected_circles.append({
                'center': (cx, cy),
                'radius': mean_radius,
                'circularity_ratio': circularity_ratio,
                'area_perimeter_circularity': area_perimeter_circularity
            })
            
            # Draw circle
            cv2.circle(debug_image, (int(cx), int(cy)), int(mean_radius), (0, 255, 0), 2)
            cv2.circle(debug_image, (int(cx), int(cy)), 3, (0, 0, 255), -1)
            cv2.putText(debug_image, f"R={mean_radius:.0f}", 
                       (int(cx)+10, int(cy)-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
    
    cv2.imwrite(f"{output_dir}/06_circles_detected.png", debug_image)
    print(f"Detected {len(detected_circles)} circles")
    
    return detected_circles

def test_layer1_debug(image_path):
    """
    Debug version of Layer 1 test
    """
    print("="*60)
    print("LAYER 1 DEBUG MODE")
    print("="*60)
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Failed to load image: {image_path}")
        return
    
    print(f"Loaded image: {image.shape}")
    
    # Debug preprocessing
    print("\n1. DEBUGGING PREPROCESSING...")
    debug_results = debug_preprocessing(image)
    
    # Test both binary and binary_inv
    for thresh_name, thresh_image in [('binary', debug_results['thresh_binary']), 
                                     ('binary_inv', debug_results['thresh_binary_inv'])]:
        print(f"\n2. TESTING CONTOUR DETECTION ON {thresh_name.upper()}...")
        
        contours = debug_contour_detection(thresh_image, debug_results['gray'], 
                                         f"outputs/debug/{thresh_name}")
        
        if contours:
            print(f"\n3. TESTING CIRCLE DETECTION ON {thresh_name.upper()}...")
            circles = debug_circle_detection(contours, debug_results['gray'], 
                                           f"outputs/debug/{thresh_name}")
            
            if circles:
                print(f"\n✅ SUCCESS with {thresh_name}: Found {len(circles)} circles!")
                for i, circle in enumerate(circles):
                    print(f"  Circle {i+1}: Center=({circle['center'][0]:.1f}, {circle['center'][1]:.1f}), "
                          f"Radius={circle['radius']:.1f}")
            else:
                print(f"❌ No circles detected with {thresh_name}")
        else:
            print(f"❌ No valid contours found with {thresh_name}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) != 2:
        print("Usage: python debug_layer1.py <path_to_image>")
        sys.exit(1)
    
    test_layer1_debug(sys.argv[1])
