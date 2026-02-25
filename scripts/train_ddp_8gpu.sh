#!/bin/bash
# Multi-GPU training with torchrun (DDP) - 8 GPUs

NUM_GPUS=8
MASTER_PORT=29500

# Set visible GPUs (adjust based on your available GPUs)
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# Calculate effective batch size
BATCH_SIZE_PER_GPU=2
GRADIENT_ACCUM=2
# Effective batch size = 8 GPUs × 2 per_gpu × 2 accum = 32

torchrun --nnodes=1 --nproc_per_node=${NUM_GPUS} --master_port ${MASTER_PORT} \
    tools/train_qwen3_scan2cap.py \
    --ddp \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_ddp_8gpu \
    --epochs 3 \
    --batch_size ${BATCH_SIZE_PER_GPU} \
    --gradient_accumulation_steps ${GRADIENT_ACCUM} \
    --max_frames 16 \
    --lr 2e-5 \
    --warmup_steps 100 \
    --log_every 10 \
    --save_every 500
