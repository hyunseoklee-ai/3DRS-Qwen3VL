#!/bin/bash                                                                                                                                                  
#SBATCH --job-name=train_3DRS                                                                                                                          
#SBATCH --output=/home/hyunseoki/slurm-logs/test-%j.out                                                                                                  
#SBATCH --error=/home/hyunseoki/slurm-logs/test-%j.err                                                                                              
#SBATCH --nodes=1                                                                                                                          
#SBATCH --gres=gpu:a6000:2
#SBATCH --cpus-per-task=16                                                                                                                                                                                                         
#SBATCH --time=24:00:00   


source /home/hyunseoki/anaconda3/bin/activate verl_math
cd /home/hyunseoki/3DRS

NUM_GPUS=2
MASTER_PORT=39500

# Set visible GPUs
export CUDA_VISIBLE_DEVICES=0,1

BATCH_SIZE_PER_GPU=1
GRADIENT_ACCUM=1

torchrun --nnodes=1 --nproc_per_node=${NUM_GPUS} --master_port ${MASTER_PORT} \
    tools/train_qwen3_scan2cap.py \
    --deepspeed \
    --deepspeed_config scripts/zero3_offload.json \
    --use_lora \
    --lora_rank 8 \
    --lora_alpha 16 \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --ann_train data/scan2cap_train_mini.json \
    --posed_images_root data/posed_images \
    --vggt_root data/posed_images_3d_feature_vggt \
    --output_dir checkpoints/qwen3_deepspeed_zero3 \
    --epochs 3 \
    --batch_size ${BATCH_SIZE_PER_GPU} \
    --gradient_accumulation_steps ${GRADIENT_ACCUM} \
    --max_frames 4 \
    --lr 2e-4 \
    --warmup_steps 10 \
    --log_every 1 \
    --save_every 500

    # --use_lora \
    # --lora_rank 8 \
    # --lora_alpha 16 \