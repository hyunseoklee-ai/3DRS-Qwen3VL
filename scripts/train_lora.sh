#!/bin/bash
# LoRA training example for Qwen3-VL + REPA

python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_lora \
    --use_lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --lora_dropout 0.05 \
    --lora_target_modules "q_proj,k_proj,v_proj,o_proj" \
    --epochs 3 \
    --batch_size 4 \
    --lr 2e-4 \
    --max_frames 16 \
    --gradient_accumulation_steps 2 \
    --log_every 10 \
    --save_every 500
