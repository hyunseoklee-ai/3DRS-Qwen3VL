# Quick Start: Qwen3-VL + REPA for Scan2Cap

**VG-LLM-Data를 사용한 4단계 시작 가이드 (10분)**

## Prerequisites Check

```bash
# 1. Check Python version (need 3.10+)
python --version

# 2. Check transformers version (need 4.57.6)
python -c "import transformers; print(transformers.__version__)"

# 3. Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## Step 0: Download Data (5-10 minutes) ⭐ NEW

### 0-1. VG-LLM-Data Annotations

VG-LLM-Data의 Scan2Cap annotation을 다운로드합니다:

```bash
cd /home/hyunseoki/3DRS

# 자동 다운로드 (권장)
bash scripts/download_scan2cap_data.sh
```

**다운로드되는 파일:**
- `data/scan2cap_train_32frames.json` (87.2 MB) - 학습용
- `data/scan2cap_val_32frames.json` (16.7 MB) - 검증용

### 0-2. Posed Images (필수) ⭐ 중요

**⚠️ 주의:** HuggingFace에서 posed_images는 **5개 파트로 분할**되어 있습니다:
- `posed_images_part_aa`, `part_ab`, `part_ac`, `part_ad`, `part_ae` (총 ~50GB)

**Option 1: 자동 스크립트 사용 (강력 권장)**

```bash
cd /home/hyunseoki/3DRS

# 자동 다운로드 및 추출
bash scripts/download_posed_images.sh

# 이 스크립트는:
# 1. git-lfs 설치 (필요시)
# 2. 5개 파트 다운로드 (posed_images_part_aa ~ ae)
# 3. 파트 결합: cat part_* > posed_images.tar.gz
# 4. 압축 해제: tar -xzf posed_images.tar.gz
# 5. 임시 파일 정리
```

**Option 2: 수동 다운로드 (스크립트 실패 시)**

```bash
cd /home/hyunseoki/3DRS

# 1. git-lfs 설치
git lfs install

# 2. sparse checkout으로 파트만 다운로드
mkdir -p data/temp_download
cd data/temp_download
git clone --no-checkout https://huggingface.co/datasets/zd11024/Video-3D-LLM_data
cd Video-3D-LLM_data
git sparse-checkout init --cone
git sparse-checkout set posed_images_part_*
git checkout main
cd ../../..

# 3. 파트 결합 및 압축 해제
cat data/temp_download/Video-3D-LLM_data/posed_images_part_* > posed_images.tar.gz
tar -xzf posed_images.tar.gz -C data/

# 4. 정리
rm -rf data/temp_download posed_images.tar.gz
```

**Option 3: 기존 posed_images 사용**

```bash
# 이미 다운로드된 posed_images가 있다면 심볼릭 링크
ln -s /path/to/your/posed_images data/posed_images
```

**디렉토리 구조 확인:**

```bash
# 압축 해제 후 구조 확인
ls data/posed_images/

# 예상 출력:
# scene0000_00/  scene0000_01/  scene0011_00/ ...
# 또는
# scannet_frames_25k/

# 이미지 파일 확인
find data/posed_images -name "*.jpg" | head -20

# Scene 디렉토리 개수 확인
find data/posed_images -maxdepth 2 -type d -name "scene*" | wc -l
# 예상: 700+ scenes
```

✅ **예상 디렉토리 구조 (Option A):**
```
data/
├── scan2cap_train_32frames.json
├── scan2cap_val_32frames.json
└── posed_images/
    ├── scene0000_00/
    │   ├── 
    │       ├── 0.jpg
    │       ├── 15.jpg
    │       └── ...
    ├── scene0000_01/
    └── ...
```

✅ **예상 디렉토리 구조 (Option B):**
```
data/
├── scan2cap_train_32frames.json
├── scan2cap_val_32frames.json
└── posed_images/
    └── posed_images/
        ├── scene0000_00/
        │   ├── 00000.jpg
        │   ├── 00000.png
        │   ├── 00000.txt
        │       ├── 15.jpg
        │       └── ...
        ├── scene0000_01/
        └── ...
```

**⚠️ 참고:** 데이터셋에 따라 posed_images 바로 아래에 scene 폴더가 있거나,
`posed_images/posed_images/` 중첩 디렉토리가 있을 수 있습니다. Dataset loader는 두 구조 모두 자동 처리합니다.

---

## Step 1: Smoke Test (1 minute)

모델이 정상적으로 로드되는지 확인:

```bash
cd /home/hyunseoki/3DRS
python tools/smoke_qwen3.py
```

**✅ Success if you see:** `✓ All smoke tests passed!`

---

## Step 2: Quick Training Test (5 minutes, 10 samples)

VG-LLM-Data로 빠른 학습 테스트:

```bash
# Mini dataset 생성 (10 samples)
# ⚠️ JSON 배열이므로 Python 스크립트 사용 (head는 작동 안함)
python scripts/create_mini_dataset.py \
    data/scan2cap_train_32frames.json \
    data/scan2cap_train_mini.json \
    --num_samples 10

# 학습 (VG-LLM-Data 사용)
python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --ann_train data/scan2cap_train_mini.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/quick_test \
    --epochs 1 \
    --batch_size 1 \
    --max_frames 8 \
    --log_every 1
```

**✅ Success if:**
- Training completes without errors
- Dataset loader detects VG-LLM-Data format
- Checkpoint saved to `checkpoints/quick_test/final/`

---

## Step 3: Quick Evaluation (2 minutes, 10 samples)

Caption 생성 테스트:

```bash
# Mini eval set 생성
python scripts/create_mini_dataset.py \
    data/scan2cap_val_32frames.json \
    data/scan2cap_val_mini.json \
    --num_samples 10

# 평가
python tools/eval_qwen3_scan2cap.py \
    --model_path checkpoints/quick_test/final \
    --ann_eval data/scan2cap_val_mini.json \
    --posed_images_root data/posed_images \
    --output_file results/quick_test.jsonl \
    --batch_size 1 \
    --max_frames 8
```

**✅ Success if:**
- 10 predictions generated
- Metrics displayed (CIDEr, BLEU-4, METEOR, ROUGE)

---

## Full Training (VG-LLM-Data 사용)

Quick test 성공 후 전체 데이터로 학습:

### Option 1: Single GPU

```bash
# 1 epoch, ~1-2 hours (LM-only, no VGGT)
python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_vgllm_lm \
    --epochs 1 \
    --batch_size 2 \
    --max_frames 16
```

### Option 2: Multi-GPU with Torchrun + DeepSpeed (권장) ⭐

```bash
# 4 GPUs + DeepSpeed ZeRO-2 (3D-RS 스타일)
bash scripts/train_deepspeed_zero2.sh

# 4 GPUs + DeepSpeed ZeRO-3 (메모리 최적화)
bash scripts/train_deepspeed_zero3.sh

# 8 GPUs + DeepSpeed ZeRO-3
bash scripts/train_deepspeed_zero3_8gpu.sh
```

**Torchrun + DeepSpeed 장점:**
- ✅ 3D-RS `train_multi.sh`와 동일한 방식
- ✅ Torchrun의 안정성 + DeepSpeed의 메모리 효율
- ✅ 2B-4B 모델에 최적

📚 자세한 내용: `TORCHRUN_GUIDE.md` 참조

### Option 3: Multi-GPU with Torchrun + DDP (순수 PyTorch)

```bash
# 4 GPUs - 가장 빠르고 간단한 multi-GPU 학습
bash scripts/train_ddp.sh

# 8 GPUs
bash scripts/train_ddp_8gpu.sh

# LoRA + Multi-GPU (메모리 효율적)
bash scripts/train_ddp_lora.sh
```

**Torchrun + DDP 장점:**
- ✅ 가장 빠른 multi-GPU 학습
- ✅ 설정 가장 간단 (PyTorch 기본 기능)
- ✅ DeepSpeed 불필요

📚 자세한 내용: `TORCHRUN_GUIDE.md` 참조

### Option 4: DeepSpeed Launcher (대안)

```bash
# DeepSpeed CLI 사용 (torchrun 대신)
deepspeed --num_gpus=4 tools/train_qwen3_scan2cap.py \
    --deepspeed \
    --deepspeed_config scripts/zero2.json \
    --model_name Qwen/Qwen3-VL-2B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_ds \
    --epochs 3
```

**DeepSpeed CLI 장점:**
- 간단한 명령어
- DeepSpeed에 특화된 기능

📚 자세한 내용: `DEEPSPEED_GUIDE.md` 참조

### Option 5: With REPA (VGGT features 필요)

```bash
# 1 epoch, ~1-2 hours
python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --vggt_root data/vggt_features \
    --output_dir checkpoints/qwen3_vgllm_repa \
    --epochs 1 \
    --batch_size 2 \
    --max_frames 32 \
    --lambda_repa 0.1
```

### Full Evaluation

```bash
python tools/eval_qwen3_scan2cap.py \
    --model_path checkpoints/qwen3_vgllm_repa/final \
    --ann_eval data/scan2cap_val_32frames.json \
    --posed_images_root data/posed_images \
    --output_file results/qwen3_vgllm_repa.jsonl \
    --max_frames 32
```

---

## Troubleshooting

### Problem: Annotation 다운로드 실패

```bash
# 수동 다운로드
wget -O data/scan2cap_train_32frames.json \
    https://huggingface.co/datasets/zd11024/VG-LLM-Data/resolve/main/train/scan2cap_train_32frames.json

wget -O data/scan2cap_val_32frames.json \
    https://huggingface.co/datasets/zd11024/VG-LLM-Data/resolve/main/evaluation/scan2cap/scan2cap_val_32frames.json
```

### Problem: OOM Error

```bash
# GPU 메모리에 맞게 조정
python tools/train_qwen3_scan2cap.py \
    --batch_size 1 \
    --max_frames 8 \
    --gradient_accumulation_steps 4 \
    ...
```

**GPU별 권장 설정:**
- V100 (32GB): `--batch_size 2 --max_frames 16`
- A100 (40GB): `--batch_size 2 --max_frames 32`
- A100 (80GB): `--batch_size 4 --max_frames 32`

### Problem: Frame 경로 오류

```bash
# 디렉토리 구조 확인
ls data/posed_images/posed_images/scene0000_00/

# 첫 샘플의 video 필드 확인
python scripts/check_annotation_format.py data/scan2cap_train_32frames.json
```

### Problem: Enhanced Loader가 적용 안됨

```bash
# Loader가 제대로 교체되었는지 확인
head -5 threeds/data/scan2cap_qwen3.py | grep "VG-LLM"

# 다시 교체
cp threeds/data/scan2cap_qwen3_vgllm.py threeds/data/scan2cap_qwen3.py
```

---

## Expected Metrics

VG-LLM-Data로 1 epoch 학습 후:

- **CIDEr**: 45-55 (competitive with 3D-RS)
- **BLEU-4**: 23-28
- **METEOR**: 19-24
- **ROUGE**: 40-46

---

## Full Documentation

- **TORCHRUN_GUIDE.md** - Torchrun (DDP) multi-GPU 가이드 ⭐ NEW
- **DEEPSPEED_GUIDE.md** - DeepSpeed multi-GPU 가이드
- **LORA_TRAINING_GUIDE.md** - LoRA fine-tuning 가이드
- **VG_LLM_DATA_GUIDE.md** - VG-LLM-Data 완전 가이드 (한글)
- **RUN.md** - Complete usage guide
- **IMPLEMENTATION_SUMMARY.md** - Technical details
- **VERIFICATION_CHECKLIST.md** - Testing checklist

---

## Quick Command Reference

```bash
# 0. 데이터 준비
bash scripts/download_scan2cap_data.sh
bash scripts/download_posed_images.sh
cp threeds/data/scan2cap_qwen3_vgllm.py threeds/data/scan2cap_qwen3.py

# 1. Smoke test
python tools/smoke_qwen3.py

# 2. Quick test (10 samples)
python scripts/create_mini_dataset.py \
    data/scan2cap_train_32frames.json \
    data/train_mini.json -n 10
python tools/train_qwen3_scan2cap.py \
    --ann_train data/train_mini.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/test --epochs 1 --batch_size 1

# 3. Full training
python tools/train_qwen3_scan2cap.py \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_vgllm \
    --epochs 1 --batch_size 2 --max_frames 32
```

---

**VG-LLM-Data로 준비 완료! Step 0부터 시작하세요! 🚀**
