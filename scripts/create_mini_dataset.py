#!/usr/bin/env python3
"""
Create a mini dataset by extracting first N samples from a JSON file.

Usage:
    python scripts/create_mini_dataset.py input.json output.json --num_samples 10
"""

import json
import argparse
import sys


def create_mini_dataset(input_file, output_file, num_samples=10):
    """Extract first N samples from JSON array."""
    
    print(f"Reading {input_file}...")
    
    try:
        with open(input_file, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"ERROR: File not found: {input_file}")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"ERROR: Invalid JSON: {e}")
        sys.exit(1)
    
    if not isinstance(data, list):
        print(f"ERROR: Expected JSON array, got {type(data).__name__}")
        sys.exit(1)
    
    total_samples = len(data)
    print(f"Total samples: {total_samples}")
    
    # Extract first N samples
    mini_data = data[:num_samples]
    actual_samples = len(mini_data)
    
    print(f"Extracting {actual_samples} samples...")
    
    # Write mini dataset
    with open(output_file, 'w') as f:
        json.dump(mini_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Created mini dataset: {output_file}")
    print(f"  Samples: {actual_samples}/{total_samples}")
    
    # Show first sample info
    if mini_data:
        first_sample = mini_data[0]
        print(f"\nFirst sample keys: {list(first_sample.keys())}")
        if 'id' in first_sample:
            print(f"  ID: {first_sample['id']}")
        if 'scene_id' in first_sample:
            print(f"  Scene ID: {first_sample['scene_id']}")


def main():
    parser = argparse.ArgumentParser(
        description='Create mini dataset from JSON file'
    )
    parser.add_argument(
        'input_file',
        help='Input JSON file'
    )
    parser.add_argument(
        'output_file',
        help='Output mini JSON file'
    )
    parser.add_argument(
        '--num_samples', '-n',
        type=int,
        default=10,
        help='Number of samples to extract (default: 10)'
    )
    
    args = parser.parse_args()
    
    create_mini_dataset(
        args.input_file,
        args.output_file,
        args.num_samples
    )


if __name__ == '__main__':
    main()
