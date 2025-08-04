#!/usr/bin/env python3
"""
Small Test Dataset Generator - Creates 45 images for quick testing
"""

import cv2
import numpy as np
import os
import time
from pathlib import Path

class SmallTestDatasetGenerator:
    def __init__(self, reference_path='data/target_images/Final_Target.jpg', 
                 output_dir='data/test_images'):
        self.reference_path = Path(reference_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load reference image
        if not self.reference_path.exists():
            raise FileNotFoundError(f"Reference image not found: {reference_path}")
        
        self.reference_image = cv2.imread(str(self.reference_path))
        if self.reference_image is None:
            raise ValueError(f"Could not load reference image: {reference_path}")
        
        print(f"📸 Loaded reference: {self.reference_path}")
        print(f"📁 Output directory: {self.output_dir}")
    
    def transform_image(self, img, scale=1.0, angle=0, tx=0, ty=0, shear=0.0, flip=False):
        """Apply geometric transformation to image"""
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        
        # Rotation + Scale matrix
        M_rot_scale = cv2.getRotationMatrix2D(center, angle, scale)
        M = np.vstack([M_rot_scale, [0, 0, 1]])
        
        # Shear matrix
        S = np.array([[1, shear, 0], [0, 1, 0], [0, 0, 1]])
        
        # Translation matrix
        T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]])
        
        # Combine transformations
        M_combined = T @ S @ M
        
        # Apply flip
        if flip:
            img = cv2.flip(img, 1)
        
        # Apply warp
        warp_matrix = M_combined[:2, :]
        transformed = cv2.warpAffine(img, warp_matrix, (w, h), 
                                   borderValue=(255, 255, 255))
        
        return transformed
    
    def generate_systematic_15(self):
        """Generate 15 systematic variations"""
        print("🔄 Generating 15 systematic variations...")
        
        systematic_params = [
            # Scale variations
            {"scale": 0.5, "angle": 0, "tx": 0, "ty": 0, "note": "small"},
            {"scale": 0.7, "angle": 0, "tx": 0, "ty": 0, "note": "medium_small"},
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": 0, "note": "original"},
            {"scale": 1.3, "angle": 0, "tx": 0, "ty": 0, "note": "medium_large"},
            {"scale": 1.6, "angle": 0, "tx": 0, "ty": 0, "note": "large"},
            
            # Rotation variations
            {"scale": 1.0, "angle": 30, "tx": 0, "ty": 0, "note": "rot30"},
            {"scale": 1.0, "angle": 45, "tx": 0, "ty": 0, "note": "rot45"},
            {"scale": 1.0, "angle": 90, "tx": 0, "ty": 0, "note": "rot90"},
            {"scale": 1.0, "angle": 180, "tx": 0, "ty": 0, "note": "rot180"},
            
            # Translation variations
            {"scale": 1.0, "angle": 0, "tx": 100, "ty": 0, "note": "trans_right"},
            {"scale": 1.0, "angle": 0, "tx": -100, "ty": 0, "note": "trans_left"},
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": 100, "note": "trans_down"},
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": -100, "note": "trans_up"},
            
            # Combined transformations
            {"scale": 0.8, "angle": 45, "tx": 50, "ty": -30, "note": "combo1"},
            {"scale": 1.2, "angle": -30, "tx": -50, "ty": 50, "note": "combo2"},
        ]
        
        count = 0
        for params in systematic_params:
            note = params.pop('note')
            transformed = self.transform_image(self.reference_image, **params)
            
            timestamp = int(time.time() * 1000) % 100000
            filename = f"systematic_{note}_{timestamp}.png"
            filepath = self.output_dir / filename
            
            cv2.imwrite(str(filepath), transformed)
            count += 1
        
        print(f"✅ Generated {count} systematic images")
        return count
    
    def generate_edge_15(self):
        """Generate 15 edge case variations"""
        print("⚠️ Generating 15 edge cases...")
        
        edge_params = [
            # Extreme scales
            {"scale": 0.2, "angle": 0, "tx": 0, "ty": 0, "note": "tiny"},
            {"scale": 0.3, "angle": 45, "tx": 0, "ty": 0, "note": "tiny_rot"},
            {"scale": 2.5, "angle": 0, "tx": 0, "ty": 0, "note": "huge"},
            {"scale": 2.0, "angle": 30, "tx": 0, "ty": 0, "note": "huge_rot"},
            
            # Extreme rotations
            {"scale": 1.0, "angle": 135, "tx": 0, "ty": 0, "note": "rot135"},
            {"scale": 1.0, "angle": 225, "tx": 0, "ty": 0, "note": "rot225"},
            {"scale": 1.0, "angle": 315, "tx": 0, "ty": 0, "note": "rot315"},
            
            # Extreme translations
            {"scale": 1.0, "angle": 0, "tx": 200, "ty": 150, "note": "far_corner"},
            {"scale": 1.0, "angle": 0, "tx": -200, "ty": -150, "note": "far_opposite"},
            
            # Shear/skew transformations
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": 0, "shear": 0.3, "note": "skew_right"},
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": 0, "shear": -0.3, "note": "skew_left"},
            
            # Flipped versions
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": 0, "flip": True, "note": "flipped"},
            {"scale": 0.8, "angle": 45, "tx": 0, "ty": 0, "flip": True, "note": "flip_scale_rot"},
            
            # Complex combinations
            {"scale": 0.6, "angle": 67, "tx": 80, "ty": -60, "shear": 0.2, "note": "complex1"},
            {"scale": 1.4, "angle": 123, "tx": -90, "ty": 70, "shear": -0.15, "note": "complex2"},
        ]
        
        count = 0
        for params in edge_params:
            note = params.pop('note')
            transformed = self.transform_image(self.reference_image, **params)
            
            timestamp = int(time.time() * 1000) % 100000
            filename = f"edge_{note}_{timestamp}.png"
            filepath = self.output_dir / filename
            
            cv2.imwrite(str(filepath), transformed)
            count += 1
        
        print(f"✅ Generated {count} edge case images")
        return count
    
    def generate_perfect_15(self):
        """Generate 15 perfect/near-perfect matches"""
        print("✨ Generating 15 perfect matches...")
        
        perfect_params = [
            # Exact matches
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": 0, "note": "exact"},
            {"scale": 1.0, "angle": 0, "tx": 1, "ty": 0, "note": "pixel_shift1"},
            {"scale": 1.0, "angle": 0, "tx": 0, "ty": 1, "note": "pixel_shift2"},
            
            # Near-perfect scale
            {"scale": 0.99, "angle": 0, "tx": 0, "ty": 0, "note": "scale_99"},
            {"scale": 1.01, "angle": 0, "tx": 0, "ty": 0, "note": "scale_101"},
            {"scale": 0.98, "angle": 0, "tx": 0, "ty": 0, "note": "scale_98"},
            {"scale": 1.02, "angle": 0, "tx": 0, "ty": 0, "note": "scale_102"},
            
            # Near-perfect rotation
            {"scale": 1.0, "angle": 1, "tx": 0, "ty": 0, "note": "rot_1deg"},
            {"scale": 1.0, "angle": -1, "tx": 0, "ty": 0, "note": "rot_neg1deg"},
            {"scale": 1.0, "angle": 2, "tx": 0, "ty": 0, "note": "rot_2deg"},
            {"scale": 1.0, "angle": -2, "tx": 0, "ty": 0, "note": "rot_neg2deg"},
            
            # Near-perfect combinations
            {"scale": 0.99, "angle": 1, "tx": 2, "ty": -1, "note": "near_perfect1"},
            {"scale": 1.01, "angle": -1, "tx": -2, "ty": 1, "note": "near_perfect2"},
            {"scale": 0.995, "angle": 0.5, "tx": 1, "ty": 1, "note": "near_perfect3"},
            {"scale": 1.005, "angle": -0.5, "tx": -1, "ty": -1, "note": "near_perfect4"},
        ]
        
        count = 0
        for params in perfect_params:
            note = params.pop('note')
            transformed = self.transform_image(self.reference_image, **params)
            
            timestamp = int(time.time() * 1000) % 100000
            filename = f"perfect_{note}_{timestamp}.png"
            filepath = self.output_dir / filename
            
            cv2.imwrite(str(filepath), transformed)
            count += 1
        
        print(f"✅ Generated {count} perfect match images")
        return count
    
    def generate_small_dataset(self):
        """Generate complete small test dataset (45 images total)"""
        print("🚀 Generating Small Test Dataset (45 images)")
        print("=" * 50)
        
        start_time = time.time()
        
        systematic_count = self.generate_systematic_15()
        edge_count = self.generate_edge_15()
        perfect_count = self.generate_perfect_15()
        
        total_count = systematic_count + edge_count + perfect_count
        total_time = time.time() - start_time
        
        print("\n🎯 SMALL DATASET GENERATION COMPLETE")
        print("=" * 40)
        print(f"Total images: {total_count}")
        print(f"  - Systematic: {systematic_count}")
        print(f"  - Edge cases: {edge_count}")
        print(f"  - Perfect matches: {perfect_count}")
        print(f"Generation time: {total_time:.2f} seconds")
        print(f"Output directory: {self.output_dir}")
        
        return total_count

def main():
    """Generate small test dataset"""
    generator = SmallTestDatasetGenerator()
    total = generator.generate_small_dataset()
    print(f"\n✅ Ready for testing with {total} synthetic images!")

if __name__ == "__main__":
    main()
