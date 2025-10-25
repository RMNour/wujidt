"""
Main script to run SAM + YOLO segmentation
Enhanced with batch processing and skip logic
"""

import os
import sys
import argparse
import yaml

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sense.segment.segmentation import ObjectSegmenter
from sense.segment.utils import get_image_files, clean_output_directory

def load_config(config_path: str):
    """Load configuration from YAML file"""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(
        description="SAM + YOLO Object Segmentation with Batch Processing",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all images (skip already processed)
  python scripts/run_segmentation.py
  
  # Force reprocess all images
  python scripts/run_segmentation.py --no-skip
  
  # Use custom config
  python scripts/run_segmentation.py --config custom_config.yaml
  
  # Use better models
  python scripts/run_segmentation.py --sam-model vit_h --yolo-model yolov8x.pt
        """
    )
    
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                       help='Path to config file')
    parser.add_argument('--device', type=str, choices=['cuda', 'cpu'],
                       help='Device to use (overrides config)')
    parser.add_argument('--sam-model', type=str, 
                       help='SAM model type: vit_b, vit_l, vit_h')
    parser.add_argument('--yolo-model', type=str,
                       help='YOLO model: yolov8n.pt, yolov8x.pt, etc.')
    parser.add_argument('--confidence', type=float,
                       help='YOLO confidence threshold (0-1)')
    parser.add_argument('--no-skip', action='store_true',
                       help='Process all images (don\'t skip processed ones)')
    parser.add_argument('--clean', action='store_true',
                       help='Clean all outputs before processing')
    
    args = parser.parse_args()
    
    # Load config
    if not os.path.exists(args.config):
        print(f"❌ Config file not found: {args.config}")
        return
    
    config = load_config(args.config)
    print(f"✓ Loaded config from: {args.config}\n")
    
    # Override config with command line arguments
    if args.device:
        config['sam']['device'] = args.device
    if args.sam_model:
        config['sam']['model_type'] = args.sam_model
    if args.yolo_model:
        config['yolo']['model_name'] = args.yolo_model
    if args.confidence:
        config['yolo']['confidence'] = args.confidence
    
    # Paths
    input_dir = config['paths']['input_dir']
    output_dir = config['paths']['output_dir']
    sam_model_path = config['sam']['model_path']
    
    # Check SAM model exists
    if not os.path.exists(sam_model_path):
        print(f"❌ SAM model not found: {sam_model_path}")
        print("\nDownload SAM weights:")
        print("ViT-B: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth")
        print("ViT-L: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth")
        print("ViT-H: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")
        print("\nPlace the downloaded file in the models/ directory")
        input("\nPress Enter to exit...")
        return
    
    # Create input directory if needed
    if not os.path.exists(input_dir):
        os.makedirs(input_dir)
        print(f"Created {input_dir}/ directory")
        print("Please add images and run again")
        input("\nPress Enter to exit...")
        return
    
    # Get images
    image_files = get_image_files(input_dir)
    if not image_files:
        print(f"❌ No images found in {input_dir}/")
        print("Please add images (.jpg, .png, etc.)")
        input("\nPress Enter to exit...")
        return
    
    # Print summary
    print("=" * 70)
    print("  SAM + YOLO Object Segmentation")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  SAM Model:  {config['sam']['model_type']}")
    print(f"  YOLO Model: {config['yolo']['model_name']}")
    print(f"  Device:     {config['sam']['device']}")
    print(f"  Confidence: {config['yolo']['confidence']}")
    print(f"\nInput:")
    print(f"  Directory: {input_dir}")
    print(f"  Images: {len(image_files)}")
    for idx, img in enumerate(image_files[:5], 1):
        print(f"    {idx}. {img}")
    if len(image_files) > 5:
        print(f"    ... and {len(image_files) - 5} more")
    print(f"\nOutput: {output_dir}/")
    print(f"Skip processed: {'No' if args.no_skip else 'Yes'}")
    print("=" * 70)
    print()
    
    # Clean old outputs if requested
    if args.clean:
        clean_output_directory(output_dir, ask=True)
        print()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize segmenter
    try:
        segmenter = ObjectSegmenter(
            sam_model_path=sam_model_path,
            sam_model_type=config['sam']['model_type'],
            yolo_model=config['yolo']['model_name'],
            yolo_confidence=config['yolo']['confidence'],
            device=config['sam']['device']
        )
    except Exception as e:
        print(f"❌ Error initializing models: {e}")
        import traceback
        traceback.print_exc()
        input("\nPress Enter to exit...")
        return
    
    # Process batch
    try:
        segmenter.process_batch(
            input_dir=input_dir,
            output_dir=output_dir,
            skip_processed=not args.no_skip,
            verbose=config['logging']['verbose']
        )
    except Exception as e:
        print(f"❌ Error during processing: {e}")
        import traceback
        traceback.print_exc()
    
    input("\nPress Enter to exit...")

if __name__ == "__main__":
    main()