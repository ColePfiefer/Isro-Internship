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
class PatternVisualizationSystem:
    def __init__(self):
        self.colors = {
            'template': (0, 255, 0),      # Green
            'detected': (255, 0, 0),      # Red  
            'matched': (0, 255, 255),     # Cyan
            'vectors': (255, 255, 0),     # Yellow
            'centroid': (255, 0, 255)     # Magenta
        }
    
    def create_comprehensive_visualization(self, original_image, template, match_result, output_path):
        """Create detailed visualization showing matching process and mathematical analysis"""
        
        fig, axes = plt.subplots(2, 3, figsize=(20, 14))
        fig.suptitle('Advanced Pattern Recognition Analysis', fontsize=16)
        
        # 1. Original image with detections
        self._plot_detections(axes[0,0], original_image, match_result, "Original with Detections")
        
        # 2. Template pattern
        self._plot_template_pattern(axes[0,1], template, "Learned Template Pattern")
        
        # 3. Geometric vectors and relationships
        self._plot_geometric_analysis(axes[0,2], template, match_result, "Geometric Analysis")
        
        # 4. Distance matrix comparison
        self._plot_distance_matrices(axes[1,0], template, match_result, "Distance Matrix Comparison")
        
        # 5. Statistical descriptor comparison
        self._plot_descriptor_comparison(axes[1,1], template, match_result, "Mathematical Descriptors")
        
        # 6. Transformation visualization
        self._plot_transformation(axes[1,2], template, match_result, "Estimated Transformation")
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Comprehensive visualization saved: {output_path}")
        
        # Also create detailed mathematical analysis report
        self._create_mathematical_report(template, match_result, output_path.replace('.png', '_analysis.txt'))
    
    def _plot_detections(self, ax, image, match_result, title):
        """Plot original image with detected circles and matching results"""
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        if match_result['match_found']:
            matched_centers = match_result['matched_circles']
            
            # Draw matched circles
            for i, center in enumerate(matched_centers):
                circle = plt.Circle(center, 20, fill=False, color='red', linewidth=3)
                ax.add_patch(circle)
                ax.text(center[0]+25, center[1], f'C{i+1}', color='red', fontweight='bold', fontsize=12)
            
            # Draw pattern centroid
            centroid = np.mean(matched_centers, axis=0)  # FIXED: use matched_centers variable
            ax.plot(centroid[0], centroid[1], 'rx', markersize=15, markeredgewidth=4)
            ax.text(centroid[0]+30, centroid[1], 'Centroid', color='red', fontweight='bold')
        
        ax.set_title(title)
        ax.set_aspect('equal')
    
    def _plot_template_pattern(self, ax, template, title):
        """Visualize the learned template pattern with mathematical annotations"""
        
        template_centers = np.array(template['reference_data']['circle_centers'])
        template_centroid = np.array(template['reference_data']['pattern_centroid'])
        
        # Plot template circles
        for i, center in enumerate(template_centers):
            circle = plt.Circle(center, 30, fill=False, color='green', linewidth=2)
            ax.add_patch(circle)
            ax.text(center[0]+35, center[1], f'T{i+1}', color='green', fontweight='bold')
        
        # Plot centroid
        ax.plot(template_centroid[0], template_centroid[1], 'gx', markersize=12, markeredgewidth=3)
        
        # Draw distance vectors from centroid
        for center in template_centers:
            ax.plot([template_centroid[0], center[0]], [template_centroid[1], center[1]], 
                   'g--', alpha=0.7, linewidth=1)
        
        # Add mathematical annotations
        descriptors = template['mathematical_descriptors']
        info_text = f"Pattern Scale: {descriptors['centroidal_statistics']['mean_centroidal_distance']:.1f}\n"
        info_text += f"Std Dev: {descriptors['centroidal_statistics']['std_centroidal_distance']:.1f}\n"
        info_text += f"Spectral Ratio: {descriptors['spectral_descriptors']['spectral_ratio']:.3f}"
        
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_title(title)
        ax.set_aspect('equal')
    
    def _create_mathematical_report(self, template, match_result, report_path):
        """Generate detailed mathematical analysis report"""
        
        with open(report_path, 'w') as f:
            f.write("="*80 + "\n")
            f.write("ADVANCED PATTERN RECOGNITION - MATHEMATICAL ANALYSIS REPORT\n")
            f.write("="*80 + "\n\n")
            
            # Template analysis
            f.write("1. TEMPLATE PATTERN ANALYSIS\n")
            f.write("-"*40 + "\n")
            
            template_desc = template['mathematical_descriptors']
            
            f.write(f"Distance Statistics:\n")
            for key, value in template_desc['distance_statistics'].items():
                f.write(f"  {key}: {value:.6f}\n")
            
            f.write(f"\nCentroidal Statistics:\n")
            for key, value in template_desc['centroidal_statistics'].items():
                f.write(f"  {key}: {value:.6f}\n")
            
            f.write(f"\nSpectral Descriptors:\n")
            for key, value in template_desc['spectral_descriptors'].items():
                if isinstance(value, list):
                    f.write(f"  {key}: {[round(x, 6) for x in value]}\n")
                else:
                    f.write(f"  {key}: {value:.6f}\n")
            
            # Match analysis
            if match_result['match_found']:
                f.write(f"\n2. PATTERN MATCH ANALYSIS\n")
                f.write("-"*40 + "\n")
                f.write(f"Overall Confidence: {match_result['confidence']:.6f}\n\n")
                
                f.write("Individual Descriptor Scores:\n")
                for metric, score in match_result['match_analysis'].items():
                    f.write(f"  {metric}: {score:.6f}\n")
                
                f.write(f"\nTransformation Analysis:\n")
                transform = match_result['transformation']
                f.write(f"  Scale: [{transform['scale'][0]:.6f}, {transform['scale'][1]:.6f}]\n")
                f.write(f"  Rotation: {transform['rotation_degrees']:.3f}°\n")
                f.write(f"  Skew: {transform['skew_degrees']:.3f}°\n")
                f.write(f"  Translation: [{transform['translation'][0]:.3f}, {transform['translation'][1]:.3f}]\n")
                f.write(f"  Residual Error: {transform['residual_error']:.6f}\n")
                f.write(f"  Condition Number: {transform['condition_number']:.3f}\n")
                
                f.write(f"\nGeometric Consistency:\n")
                geo_check = match_result['geometric_verification']
                f.write(f"  Mean Distance Error: {geo_check['mean_distance_error']:.6f}\n")
                f.write(f"  Max Distance Error: {geo_check['max_distance_error']:.6f}\n")
                f.write(f"  Distance Preservation Score: {geo_check['distance_preservation_score']:.6f}\n")
            else:
                f.write(f"\n2. NO PATTERN MATCH FOUND\n")
                f.write("-"*40 + "\n")
                f.write(f"Reason: {match_result['reason']}\n")
                f.write(f"Best Confidence Achieved: {match_result['confidence']:.6f}\n")
        
        print(f"Mathematical analysis report saved: {report_path}")
    def _plot_geometric_analysis(self, ax, template, match_result, title):
        """Plot geometric vectors and relationships"""
        ax.clear()
        ax.set_title(title)
        
        # Template pattern analysis
        template_centers = np.array(template['reference_data']['circle_centers'])
        template_centroid = np.array(template['reference_data']['pattern_centroid'])
        
        # Plot template circles and centroid
        for i, center in enumerate(template_centers):
            circle = plt.Circle(center, 15, fill=False, color='green', linewidth=2)
            ax.add_patch(circle)
            ax.text(center[0]+20, center[1], f'T{i+1}', color='green', fontweight='bold')
            
            # Draw vectors from centroid to circles
            ax.plot([template_centroid[0], center[0]], [template_centroid[1], center[1]], 
                'g--', alpha=0.7, linewidth=1)
        
        # Plot template centroid
        ax.plot(template_centroid[0], template_centroid[1], 'gx', markersize=12, markeredgewidth=3)
        ax.text(template_centroid[0]+25, template_centroid[1], 'Template\nCentroid', 
            color='green', fontweight='bold')
        
        # If pattern found, overlay matched pattern
        if match_result.get('match_found', False):
            matched_centers = np.array(match_result['matched_circles'])
            matched_centroid = np.mean(matched_centers, axis=0)
            
            # Plot matched circles and centroid
            for i, center in enumerate(matched_centers):
                circle = plt.Circle(center, 15, fill=False, color='red', linewidth=2, linestyle='--')
                ax.add_patch(circle)
                ax.text(center[0]-30, center[1], f'M{i+1}', color='red', fontweight='bold')
                
                # Draw vectors from matched centroid
                ax.plot([matched_centroid[0], center[0]], [matched_centroid[1], center[1]], 
                    'r-', alpha=0.8, linewidth=1)
            
            ax.plot(matched_centroid[0], matched_centroid[1], 'rx', markersize=12, markeredgewidth=3)
            ax.text(matched_centroid[0]-40, matched_centroid[1], 'Matched\nCentroid', 
                color='red', fontweight='bold')
        
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

    def _plot_distance_matrices(self, ax, template, match_result, title):
        """Plot distance matrix comparison"""
        ax.clear()
        ax.set_title(title)
        
        # Get template distance ratios
        template_ratios = np.array(template['mathematical_descriptors']['distance_ratios'])
        
        # Create visualization
        im = ax.imshow(template_ratios, cmap='viridis', aspect='auto')
        ax.set_xlabel('Circle Index')
        ax.set_ylabel('Circle Index')
        
        # Add values as text
        for i in range(template_ratios.shape[0]):
            for j in range(template_ratios.shape[1]):
                text = ax.text(j, i, f'{template_ratios[i, j]:.2f}',
                            ha="center", va="center", color="white", fontsize=8)
        
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    def _plot_descriptor_comparison(self, ax, template, match_result, title):
        """Plot mathematical descriptor comparison with error handling"""
        ax.clear()
        ax.set_title(title)
        
        if match_result.get('match_found', False):
            # Get similarity scores with fallback
            scores = match_result.get('match_analysis', {})
            
            # Ensure we have valid scores
            if not scores or not any(scores.values()):
                scores = {
                    'distance_ratio_similarity': 0.0,
                    'centroidal_similarity': 0.0,
                    'spectral_similarity': 0.0,
                    'cross_ratio_similarity': 0.0,
                    'radius_similarity': 0.0
                }
            
            metrics = list(scores.keys())
            values = [scores.get(metric, 0.0) for metric in metrics]
            
            # Create horizontal bar chart
            bars = ax.barh(metrics, values, color='teal', alpha=0.7)
            
            # Add value labels
            for i, (bar, value) in enumerate(zip(bars, values)):
                ax.text(value + 0.02, i, f'{value:.3f}', 
                    va='center', fontweight='bold')
            
            ax.set_xlim(0, 1.1)
            ax.set_xlabel('Similarity Score')
            ax.grid(True, alpha=0.3, axis='x')
            
            # Add threshold line
            threshold = 0.60  # Updated threshold
            ax.axvline(x=threshold, color='red', linestyle='--', alpha=0.7, 
                    label=f'Threshold ({threshold})')
            ax.legend()
        else:
            ax.text(0.5, 0.5, 'No Pattern Match Found', 
                ha='center', va='center', fontsize=14, color='red',
                transform=ax.transAxes)
        
        ax.set_ylim(-0.5, len(scores) - 0.5 if scores else 0.5)

    def _plot_transformation(self, ax, template, match_result, title):
        """Plot transformation analysis"""
        ax.clear()
        ax.set_title(title)
        ax.axis('off')
        
        if match_result.get('match_found', False):
            transform = match_result.get('transformation', {})
            
            # Create transformation summary text
            text_lines = [
                f"Transformation Matrix:",
                f"[{transform['matrix'][0][0]:.3f}  {transform['matrix'][0][1]:.3f}  {transform['matrix'][0][2]:.1f}]",
                f"[{transform['matrix'][1][0]:.3f}  {transform['matrix'][1][1]:.3f}  {transform['matrix'][1][2]:.1f}]",
                f"[{transform['matrix'][2][0]:.3f}  {transform['matrix'][2][1]:.3f}  {transform['matrix'][2][2]:.3f}]",
                "",
                f"Scale: [{transform['scale'][0]:.3f}, {transform['scale'][1]:.3f}]",
                f"Rotation: {transform['rotation_degrees']:.2f}°",
                f"Skew: {transform['skew_degrees']:.2f}°",
                f"Translation: [{transform['translation'][0]:.1f}, {transform['translation'][1]:.1f}]",
                "",
                f"Residual Error: {transform['residual_error']:.6f}",
                f"Condition Number: {transform.get('condition_number', 'N/A')}"
            ]
            
            full_text = '\n'.join(text_lines)
            
            ax.text(0.1, 0.9, full_text, transform=ax.transAxes, 
                fontfamily='monospace', fontsize=10, 
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
        else:
            ax.text(0.5, 0.5, 'No Transformation\n(Pattern Not Found)', 
                ha='center', va='center', fontsize=14, color='red',
                transform=ax.transAxes)
