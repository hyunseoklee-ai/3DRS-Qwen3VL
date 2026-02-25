#!/usr/bin/env python3
"""
Check VG-LLM-Data annotation format and compatibility.

This script downloads a sample and checks if the current dataset loader
needs modification.
"""

import json
import sys

def check_annotation_format(annotation_file):
    """Check annotation format and extract key information."""
    
    print(f"\n{'='*80}")
    print(f"Checking annotation format: {annotation_file}")
    print(f"{'='*80}\n")
    
    with open(annotation_file, 'r') as f:
        data = json.load(f)
    
    print(f"Total samples: {len(data)}")
    
    if len(data) == 0:
        print("ERROR: Empty annotation file!")
        return False
    
    # Check first sample
    sample = data[0]
    print(f"\nFirst sample keys: {list(sample.keys())}")
    print(f"\nSample structure:")
    print(json.dumps(sample, indent=2, ensure_ascii=False)[:1000] + "...")
    
    # Check required fields
    required_fields = ['scene_id']
    optional_fields = ['id', 'object_id', 'video', 'conversations', 'caption']
    
    print(f"\n{'='*80}")
    print("Field Check:")
    print(f"{'='*80}\n")
    
    for field in required_fields:
        if field in sample:
            print(f"✓ {field}: {sample[field]}")
        else:
            print(f"✗ {field}: MISSING (required)")
    
    for field in optional_fields:
        if field in sample:
            value = sample[field]
            if isinstance(value, str):
                print(f"✓ {field}: {value[:50]}..." if len(value) > 50 else f"✓ {field}: {value}")
            else:
                print(f"✓ {field}: {type(value).__name__}")
        else:
            print(f"○ {field}: not present (optional)")
    
    # Check if conversations format
    if 'conversations' in sample:
        print(f"\n{'='*80}")
        print("Conversation Format Check:")
        print(f"{'='*80}\n")
        
        convs = sample['conversations']
        print(f"Number of turns: {len(convs)}")
        
        for i, conv in enumerate(convs):
            role = conv.get('role', conv.get('from'))
            content = conv.get('content', conv.get('value'))
            print(f"Turn {i}: role='{role}', content_type={type(content).__name__}")
            
            if isinstance(content, list):
                print(f"  Content items: {len(content)}")
                for item in content[:3]:
                    print(f"    - type: {item.get('type', 'unknown')}")
    
    # Check video field (frame paths)
    if 'video' in sample:
        print(f"\n{'='*80}")
        print("Video/Frame Information:")
        print(f"{'='*80}\n")
        
        video = sample['video']
        print(f"Video field: {video[:100]}..." if len(video) > 100 else f"Video field: {video}")
    
    print(f"\n{'='*80}")
    print("✓ Format check complete!")
    print(f"{'='*80}\n")
    
    # Check compatibility with current dataset loader
    print("Compatibility Check:")
    print("-" * 80)
    
    compatibility_ok = True
    
    if 'scene_id' not in sample:
        print("⚠ WARNING: 'scene_id' field missing - dataset loader needs modification")
        compatibility_ok = False
    
    if 'conversations' in sample:
        print("✓ Uses 'conversations' format - compatible with current loader")
    elif 'caption' in sample:
        print("⚠ Uses 'caption' format - loader will handle this")
    else:
        print("✗ ERROR: No 'conversations' or 'caption' field - loader needs modification")
        compatibility_ok = False
    
    if 'video' in sample:
        print("✓ Has 'video' field for frame paths")
    else:
        print("⚠ WARNING: No 'video' field - may need to construct from scene_id")
    
    print("-" * 80)
    
    if compatibility_ok:
        print("✓ Current dataset loader should work with minor adjustments")
    else:
        print("✗ Dataset loader needs modification")
    
    return compatibility_ok


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python check_annotation_format.py <annotation_file.json>")
        sys.exit(1)
    
    annotation_file = sys.argv[1]
    check_annotation_format(annotation_file)
