#!/usr/bin/env python3
"""
Smoke test for Qwen3-VL-2B-Instruct model loading and forward pass.
Verifies that the model can be loaded and processes a single image successfully.
"""

import os
import sys
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

# Add parent directory to path to import from qwen3_ref
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

QWEN3_REF_DIR = os.path.expanduser("~/3DRS/qwen3_ref")


def smoke_test():
    """Run smoke test for Qwen3-VL model."""
    
    print("=" * 80)
    print("Qwen3-VL-2B-Instruct Smoke Test")
    print("=" * 80)
    
    # Step 1: Load processor and model
    print("\n[1/4] Loading AutoProcessor...")
    model_id = "Qwen/Qwen3-VL-2B-Instruct"
    
    try:
        processor = AutoProcessor.from_pretrained(model_id)
        print("✓ Processor loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load processor: {e}")
        return False
    
    print("\n[2/4] Loading Qwen3VLForConditionalGeneration...")
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        print(f"✓ Model loaded successfully on device: {model.device}")
        print(f"  Model dtype: {model.dtype}")
        print(f"  Config: {model.config}")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return False
    
    # Step 2: Create a dummy image
    print("\n[3/4] Creating dummy image for testing...")
    try:
        # Create a simple RGB image (224x224)
        dummy_image = Image.new('RGB', (224, 224), color='red')
        print("✓ Dummy image created (224x224, RGB)")
    except Exception as e:
        print(f"✗ Failed to create dummy image: {e}")
        return False
    
    # Step 3: Process image and run forward pass
    print("\n[4/4] Running forward pass...")
    try:
        # Prepare inputs
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Describe this image."}
                ]
            }
        ]
        
        # Process with processor
        text = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(
            text=[text],
            images=[dummy_image],
            return_tensors="pt"
        )
        
        # Move inputs to model device
        inputs = {k: v.to(model.device) if isinstance(v, torch.Tensor) else v 
                 for k, v in inputs.items()}
        
        print(f"  Input keys: {list(inputs.keys())}")
        print(f"  input_ids shape: {inputs['input_ids'].shape}")
        if 'pixel_values' in inputs:
            print(f"  pixel_values shape: {inputs['pixel_values'].shape}")
        if 'image_grid_thw' in inputs:
            print(f"  image_grid_thw: {inputs['image_grid_thw']}")
        
        # Forward pass
        with torch.no_grad():
            outputs = model(**inputs)
        
        print(f"✓ Forward pass successful!")
        print(f"  Output logits shape: {outputs.logits.shape}")
        
        # Try generation
        print("\n[Bonus] Testing generation...")
        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=20
            )
        
        generated_text = processor.batch_decode(
            generated_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )[0]
        
        print(f"✓ Generation successful!")
        print(f"  Generated text: {generated_text[:100]}...")
        
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n" + "=" * 80)
    print("✓ All smoke tests passed!")
    print("=" * 80)
    return True


if __name__ == "__main__":
    success = smoke_test()
    sys.exit(0 if success else 1)
