#!/usr/bin/env python3
"""
Batch Image Comparison Tool
Compares multiple starter images to a single completed image using LPIPS similarity.
"""

import os
import sys
import argparse
import json
import glob
from pathlib import Path
import torch
import torchvision.transforms as transforms
from PIL import Image
import lpips
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

def load_lpips_model():
    """Load LPIPS model for perceptual similarity."""
    try:
        # Use Alex network as backbone (alternatives: 'vgg', 'squeeze')
        model = lpips.LPIPS(net='alex')
        if torch.cuda.is_available():
            model = model.cuda()
        return model
    except Exception as e:
        print(f"Error loading LPIPS model: {e}")
        return None

def preprocess_image_for_lpips(image_path):
    """Preprocess image for LPIPS input."""
    try:
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        # LPIPS expects images to be in range [-1, 1]
        transform = transforms.Compose([
            transforms.Resize((256, 256)),  # Standard size for LPIPS
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Scale to [-1, 1]
        ])
        
        tensor = transform(image).unsqueeze(0)  # Add batch dimension
        return tensor
    except Exception as e:
        print(f"Error preprocessing {image_path}: {e}")
        return None

def calculate_lpips_similarity(img1_path, img2_path, model):
    """Calculate LPIPS similarity between two images."""
    if model is None:
        return None
    
    try:
        # Preprocess both images
        img1_tensor = preprocess_image_for_lpips(img1_path)
        img2_tensor = preprocess_image_for_lpips(img2_path)
        
        if img1_tensor is None or img2_tensor is None:
            return None
        
        # Move to GPU if available
        if torch.cuda.is_available():
            img1_tensor = img1_tensor.cuda()
            img2_tensor = img2_tensor.cuda()
        
        # Calculate LPIPS distance
        with torch.no_grad():
            lpips_distance = model(img1_tensor, img2_tensor).item()
        
        # LPIPS returns distance (lower is more similar)
        # Convert to similarity score (higher is more similar)
        similarity_score = 1.0 - lpips_distance
        
        return {
            'lpips_distance': float(lpips_distance),
            'similarity_score': float(similarity_score)
        }
        
    except Exception as e:
        print(f"Error calculating LPIPS between {img1_path} and {img2_path}: {e}")
        return None

def find_images(directory_or_pattern):
    """Find all image files in a directory or matching a pattern."""
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
    
    if os.path.isdir(directory_or_pattern):
        # Directory provided, find all images
        images = []
        for ext in image_extensions:
            images.extend(glob.glob(os.path.join(directory_or_pattern, f"*{ext}")))
            images.extend(glob.glob(os.path.join(directory_or_pattern, f"*{ext.upper()}")))
        return sorted(images)
    else:
        # Pattern provided, use glob
        return sorted(glob.glob(directory_or_pattern))

def main():
    parser = argparse.ArgumentParser(
        description='Batch compare multiple starter images to a completed image using LPIPS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python batch_imgcmp.py completed.png starter*.png
  python batch_imgcmp.py target.jpg ./starters/ --json
  python batch_imgcmp.py completed.png starter*.png --acceptance 0.5
  python batch_imgcmp.py target.jpg ./images/ --acceptance 0.5 --json
        """
    )
    
    parser.add_argument('completed_image', help='Path to the completed/target image')
    parser.add_argument('starter_images', nargs='+', 
                       help='Starter image paths, directories, or patterns (e.g., starter*.png)')
    parser.add_argument('--json', action='store_true',
                       help='Output results in JSON format')
    parser.add_argument('--sort', action='store_true',
                       help='Sort results by LPIPS distance (lowest first)')
    parser.add_argument('--threshold', type=float, default=0.0,
                       help='Only show results with LPIPS distance below this threshold (default: 0.0)')
    parser.add_argument('--acceptance', type=float,
                       help='Acceptance criteria: images with LPIPS distance <= this value will PASS (e.g., 0.5)')
    parser.add_argument('--output', help='Save results to file (JSON format)')
    
    args = parser.parse_args()
    
    # Check if completed image exists
    if not os.path.exists(args.completed_image):
        print(f"Error: Completed image '{args.completed_image}' not found")
        sys.exit(1)
    
    # Load LPIPS model
    print("Loading LPIPS model...")
    lpips_model = load_lpips_model()
    if lpips_model is None:
        print("Error: Failed to load LPIPS model")
        sys.exit(1)
    print("LPIPS model loaded successfully")
    
    # Collect all starter images
    all_starter_images = []
    for starter_arg in args.starter_images:
        found_images = find_images(starter_arg)
        if found_images:
            all_starter_images.extend(found_images)
        elif os.path.exists(starter_arg):
            all_starter_images.append(starter_arg)
        else:
            print(f"Warning: No images found for '{starter_arg}'")
    
    if not all_starter_images:
        print("Error: No starter images found")
        sys.exit(1)
    
    # Remove duplicates and sort
    all_starter_images = sorted(list(set(all_starter_images)))
    
    # Process all images
    results = []
    print(f"Comparing {len(all_starter_images)} starter images to {args.completed_image}")
    print()
    
    for i, starter_image in enumerate(all_starter_images, 1):
        print(f"Processing {i}/{len(all_starter_images)}: {os.path.basename(starter_image)}")
        
        similarity_data = calculate_lpips_similarity(starter_image, args.completed_image, lpips_model)
        
        if similarity_data is not None:
            # Determine pass/fail status if acceptance criteria is set
            pass_status = None
            if args.acceptance is not None:
                pass_status = similarity_data['lpips_distance'] <= args.acceptance
            
            result = {
                'starter_image': starter_image,
                'completed_image': args.completed_image,
                'lpips_distance': similarity_data['lpips_distance'],
                'similarity_score': similarity_data['similarity_score']
            }
            
            # Add pass/fail status to result if acceptance criteria is set
            if pass_status is not None:
                result['pass'] = pass_status
                result['acceptance_criteria'] = args.acceptance
            
            # Apply threshold filter (for LPIPS, lower distance means more similar)
            if args.threshold == 0.0 or similarity_data['lpips_distance'] <= args.threshold:
                results.append(result)
        else:
            print(f"  Failed to process {starter_image}")
    
    # Sort results if requested (by LPIPS distance, lower is better)
    if args.sort:
        results.sort(key=lambda x: x['lpips_distance'])
    
    # Output results
    if args.json:
        output_data = {
            'completed_image': args.completed_image,
            'total_comparisons': len(results),
            'threshold': args.threshold,
            'results': results
        }
        
        # Add acceptance criteria info if set
        if args.acceptance is not None:
            output_data['acceptance_criteria'] = args.acceptance
            passed_count = sum(1 for r in results if r.get('pass', False))
            failed_count = len(results) - passed_count
            output_data['pass_summary'] = {
                'passed': passed_count,
                'failed': failed_count,
                'total': len(results)
            }
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(output_data, f, indent=2)
            print(f"Results saved to {args.output}")
        else:
            print(json.dumps(output_data, indent=2))
    else:
        print(f"\n{'='*80}")
        print(f"BATCH COMPARISON RESULTS (LPIPS)")
        print(f"{'='*80}")
        print(f"Completed image: {args.completed_image}")
        print(f"Total comparisons: {len(results)}")
        if args.threshold > 0:
            print(f"Threshold applied: ≤ {args.threshold}")
        if args.acceptance is not None:
            print(f"Acceptance criteria: ≤ {args.acceptance}")
            passed_count = sum(1 for r in results if r.get('pass', False))
            failed_count = len(results) - passed_count
            print(f"PASSED: {passed_count}, FAILED: {failed_count}")
        print()
        
        if results:
            # Print header
            header = f"{'Rank':<5} {'Image':<40} {'LPIPS Dist':<12} {'Similarity':<12}"
            if args.acceptance is not None:
                header += f" {'Status':<6}"
            print(header)
            print("-" * (80 + (7 if args.acceptance is not None else 0)))
            
            for rank, result in enumerate(results, 1):
                image_name = os.path.basename(result['starter_image'])
                
                line = (f"{rank:<5} {image_name:<40} "
                       f"{result['lpips_distance']:.6f}      "
                       f"{result['similarity_score']:.6f}")
                
                if args.acceptance is not None:
                    status = "PASS" if result.get('pass', False) else "FAIL"
                    line += f"      {status}"
                
                print(line)
            
            print()
            best_image = min(results, key=lambda x: x['lpips_distance'])
            print(f"Best match: {os.path.basename(best_image['starter_image'])} "
                  f"(LPIPS distance: {best_image['lpips_distance']:.6f})")
        else:
            print("No results within threshold.")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())