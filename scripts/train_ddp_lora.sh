#!/bin/bash
# Multi-GPU training with torchrun + LoRA

NUM_GPUS=2
MASTER_PORT=29500

export CUDA_VISIBLE_DEVICES=0,1

BATCH_SIZE_PER_GPU=1  # LoRA allows larger batch size
GRADIENT_ACCUM=1
# Effective batch size = 4 GPUs × 4 per_gpu × 1 accum = 16

torchrun --nnodes=1 --nproc_per_node=${NUM_GPUS} --master_port ${MASTER_PORT} \
    tools/train_qwen3_scan2cap.py \
    --deepspeed scripts/zero2_offload.json \
    --use_lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_lora_ddp \
    --epochs 1 \
    --batch_size ${BATCH_SIZE_PER_GPU} \
    --gradient_accumulation_steps ${GRADIENT_ACCUM} \
    --max_frames 8 \
    --lr 1e-4 \
    --warmup_steps 10 \
    --log_every 1 \
    --save_every 500
