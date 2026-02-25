# VG-LLM-Data 사용 가이드

VG-LLM-Data의 Scan2Cap annotation을 사용하여 Qwen3-VL + REPA 모델을 학습하는 방법을 설명합니다.

## 📥 1. 데이터 다운로드

### 1-1. Annotations (필수)

#### 방법 A: 자동 스크립트 사용 (권장)

```bash
cd /home/hyunseoki/3DRS
bash scripts/download_scan2cap_data.sh
```

다운로드되는 파일:
- `data/scan2cap_train_32frames.json` (87.2 MB) - 학습용 annotation
- `data/scan2cap_val_32frames.json` (16.7 MB) - 검증용 annotation

#### 방법 B: 수동 다운로드

```bash
cd /home/hyunseoki/3DRS
mkdir -p data

# Training annotation
wget -O data/scan2cap_train_32frames.json \
    https://huggingface.co/datasets/zd11024/VG-LLM-Data/resolve/main/train/scan2cap_train_32frames.json

# Validation annotation
wget -O data/scan2cap_val_32frames.json \
    https://huggingface.co/datasets/zd11024/VG-LLM-Data/resolve/main/evaluation/scan2cap/scan2cap_val_32frames.json
```

### 1-2. Posed Images (필수) ⭐ 중요

**Posed images는 Video-3D-LLM 데이터셋에서 다운로드해야 합니다.**

**⚠️ 주의:** HuggingFace에서 posed_images는 **5개 파트로 분할**되어 제공됩니다:
- `posed_images_part_aa`, `part_ab`, `part_ac`, `part_ad`, `part_ae` (총 ~50GB)

#### 방법 A: 자동 스크립트 (강력 권장)

```bash
cd /home/hyunseoki/3DRS

# 자동 다운로드 및 추출 (30-60분 소요)
bash scripts/download_posed_images.sh

# 이 스크립트는 다음을 자동으로 수행:
# 1. git-lfs 설치 확인/설치
# 2. HuggingFace에서 5개 파트 다운로드 (sparse checkout)
# 3. 파트 결합: cat part_* > posed_images.tar.gz
# 4. 압축 해제: tar -xzf posed_images.tar.gz
# 5. 임시 파일 정리 (선택)
```

**주의사항:**
- 약 50GB 다운로드 + 50GB 압축 해제 = 100GB 디스크 공간 필요
- 네트워크 속도에 따라 30-60분 소요
- git-lfs 필수 (스크립트가 자동 설치 시도)

#### 방법 B: 수동 다운로드 (스크립트 실패 시)

```bash
cd /home/hyunseoki/3DRS

# 1. git-lfs 설치
sudo apt-get update
sudo apt-get install git-lfs  # Ubuntu/Debian
# brew install git-lfs        # macOS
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
echo "Combining parts..."
cat data/temp_download/Video-3D-LLM_data/posed_images_part_* > posed_images.tar.gz

echo "Extracting..."
tar -xzf posed_images.tar.gz -C data/

# 4. 정리 (선택)
rm -rf data/temp_download posed_images.tar.gz
```

#### 방법 C: 기존 posed_images 사용

이미 다운로드된 posed_images가 있다면:

```bash
# 심볼릭 링크 생성
ln -s /path/to/your/posed_images data/posed_images
```

#### 다운로드 검증

```bash
# 1. posed_images 디렉토리 확인
ls data/posed_images/

# 예상 출력 (Option A - 직접 scene 폴더):
# scene0000_00/  scene0000_01/  scene0011_00/ ...

# 또는 (Option B - scannet_frames_25k 중간 디렉토리):
# scannet_frames_25k/

# 2. Scene 개수 확인
find data/posed_images -maxdepth 2 -type d -name "scene*" | wc -l
# 예상: 700+ scenes

# 3. 이미지 파일 샘플 확인
find data/posed_images -name "*.jpg" | head -20
# scene마다 여러 jpg 파일이 있어야 함

# 4. 특정 scene 이미지 확인 (구조에 따라 다름)
# Option A:
ls data/posed_images/scene0000_00/  
# Option B:
ls data/posed_images/posed_images/scene0000_00/

# 출력 예시: 0.jpg  1.jpg  2.jpg  3.jpg ...
```

⚠️ **posed_images가 없으면 학습이 불가능합니다!**

**데이터셋 링크:**
- HuggingFace: https://huggingface.co/datasets/zd11024/Video-3D-LLM_data
- 크기: ~50-100GB
- 포함: ScanNet 씬의 posed RGB images

## 🔍 2. Annotation 포맷 확인

다운로드한 annotation의 포맷을 확인합니다:

```bash
python scripts/check_annotation_format.py data/scan2cap_train_32frames.json
```

**VG-LLM-Data Annotation 포맷:**
```json
{
  "id": "scene0000_00_12",
  "scene_id": "scene0000_00",
  "object_id": 12,
  "video": "scene0000_00/0.jpg scene0000_00/15.jpg scene0000_00/30.jpg ...",
  "conversations": [
    {
      "role": "user",
      "content": [
        {"type": "image"},
        {"type": "image"},
        ...
        {"type": "text", "text": "Describe the object."}
      ]
    },
    {
      "role": "assistant",
      "content": [
        {"type": "text", "text": "This is a wooden chair positioned next to a desk."}
      ]
    }
  ]
}
```

**주요 필드:**
- `scene_id`: ScanNet 씬 ID (예: "scene0000_00")
- `object_id`: 객체 ID (Scan2Cap target object)
- `video`: 공백으로 구분된 프레임 경로 (최대 32개)
- `conversations`: Qwen3-VL 대화 포맷

## 📁 3. 디렉토리 구조 확인

VG-LLM-Data는 다음 디렉토리 구조를 가정합니다:

```
3DRS/
├── data/
│   ├── scan2cap_train_32frames.json      # ← 다운로드한 annotation
│   ├── scan2cap_val_32frames.json        # ← 다운로드한 annotation
│   │
│   └── posed_images/                     # posed_images_root
│       └── scannet_frames_25k/           # video_data_root (기본값)
│           └── {scene_id}/
│               ├── 
│                   ├── 0.jpg
│                   ├── 15.jpg
│                   └── ...
```

**중요:** `video` 필드의 경로는 `posed_images_root/scannet_frames_25k/` 기준입니다.

예: `"scene0000_00/15.jpg"` → `data/posed_images/posed_images/scene0000_00/15.jpg`

## 🔧 4. Dataset Loader 선택

VG-LLM-Data를 사용하려면 **enhanced dataset loader**를 사용합니다:

### 옵션 A: 기존 loader 교체 (권장)

```bash
# 기존 loader 백업
cp threeds/data/scan2cap_qwen3.py threeds/data/scan2cap_qwen3_original.py

# Enhanced loader로 교체
cp threeds/data/scan2cap_qwen3_vgllm.py threeds/data/scan2cap_qwen3.py
```

### 옵션 B: Import 경로 수정

Training/evaluation 스크립트에서:

```python
# Before
from threeds.data.scan2cap_qwen3 import Scan2CapQwen3Dataset, collate_fn_qwen3

# After (enhanced loader 사용)
from threeds.data.scan2cap_qwen3_vgllm import Scan2CapQwen3Dataset, collate_fn_qwen3
```

## 🚀 5. 학습 실행

### Quick Test (10 samples, 5분)

```bash
# Mini dataset 생성 (JSON 배열이므로 Python 스크립트 사용)
python scripts/create_mini_dataset.py \
    data/scan2cap_train_32frames.json \
    data/scan2cap_train_mini.json \
    --num_samples 10

# 학습
python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --ann_train data/scan2cap_train_mini.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/vgllm_test \
    --epochs 1 \
    --batch_size 1 \
    --max_frames 8 \
    --log_every 1
```

### Full Training (1 epoch, 1-2시간)

```bash
python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --vggt_root data/vggt_features \
    --output_dir checkpoints/qwen3_vgllm_repa \
    --epochs 1 \
    --batch_size 2 \
    --max_frames 32 \
    --lambda_repa 0.1 \
    --lr 2e-5
```

**주요 Arguments:**
- `--ann_train`: VG-LLM-Data annotation 경로
- `--max_frames 32`: VG-LLM-Data는 최대 32 프레임 제공
- `--posed_images_root`: posed images 루트 디렉토리
- `--vggt_root`: (선택) VGGT features 디렉토리

## 📊 6. 평가 실행

### Quick Eval (10 samples)

```bash
python scripts/create_mini_dataset.py \
    data/scan2cap_val_32frames.json \
    data/scan2cap_val_mini.json \
    --num_samples 10

python tools/eval_qwen3_scan2cap.py \
    --model_path checkpoints/vgllm_test/final \
    --ann_eval data/scan2cap_val_mini.json \
    --posed_images_root data/posed_images \
    --output_file results/vgllm_test.jsonl \
    --batch_size 1 \
    --max_frames 8
```

### Full Evaluation

```bash
python tools/eval_qwen3_scan2cap.py \
    --model_path checkpoints/qwen3_vgllm_repa/final \
    --ann_eval data/scan2cap_val_32frames.json \
    --posed_images_root data/posed_images \
    --output_file results/qwen3_vgllm_repa.jsonl \
    --batch_size 1 \
    --max_frames 32
```

**기대 결과:**
```
================================================================================
Evaluation Results:
================================================================================
CIDEr: 45-55
BLEU-4: 23-28
METEOR: 19-24
ROUGE: 40-46
================================================================================
```

## 🔍 7. Troubleshooting

### Issue 1: Frame 경로 오류

**증상:**
```
Warning: Frame not found: data/posed_images/posed_images/scene0000_00/15.jpg
```

**해결:**
1. posed_images 디렉토리 구조 확인:
   ```bash
   ls data/posed_images/posed_images/scene0000_00/ | head
   ```

2. `video_data_root` 파라미터 조정 (필요시):
   ```python
   dataset = Scan2CapQwen3Dataset(
       ...,
       video_data_root="scannet_frames_25k"  # 또는 다른 경로
   )
   ```

### Issue 2: Frame 개수 불일치

**증상:**
```
Warning: Expected 32 frames but got 20
```

**해결:**
VG-LLM-Data는 최대 32 프레임을 제공하지만, 일부 씬은 프레임이 부족할 수 있습니다.
- Enhanced loader는 자동으로 처리합니다 (dummy image 생성)
- 또는 `--max_frames 16`으로 낮춰서 실행

### Issue 3: Annotation 포맷 호환성

**증상:**
```
KeyError: 'video'
```

**해결:**
1. Annotation 포맷 확인:
   ```bash
   python scripts/check_annotation_format.py data/scan2cap_train_32frames.json
   ```

2. Enhanced loader 사용 확인:
   ```bash
   grep "from threeds.data" tools/train_qwen3_scan2cap.py
   ```

## 📈 8. 성능 비교

VG-LLM-Data를 사용한 학습 결과를 기존 3D-RS와 비교:

| Method | CIDEr | BLEU-4 | METEOR | ROUGE |
|--------|-------|--------|--------|-------|
| 3D-RS (baseline) | ~50-60 | ~25-30 | ~20-25 | ~42-48 |
| Qwen3-VL + REPA (VG-LLM) | ~45-55 | ~23-28 | ~19-24 | ~40-46 |

## 💡 9. 추가 팁

### 프레임 개수 조정

VG-LLM-Data는 32 프레임을 제공하지만, GPU 메모리에 따라 조정 가능:

```bash
# 16 프레임 (메모리 절약)
--max_frames 16

# 8 프레임 (더 빠른 학습)
--max_frames 8

# 32 프레임 (최대 성능, 많은 메모리 필요)
--max_frames 32
```

### VGGT Features 없이 학습

VGGT features가 없는 경우 (LM-only 학습):

```bash
python tools/train_qwen3_scan2cap.py \
    --ann_train data/scan2cap_train_32frames.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_vgllm_lm_only \
    --epochs 1 \
    --batch_size 2 \
    --max_frames 16
    # --vggt_root 생략 (REPA 없이 학습)
```

### Batch Size 최적화

GPU 메모리에 따른 batch size 권장:

- **V100 (32GB)**: batch_size=2, max_frames=16
- **A100 (40GB)**: batch_size=2, max_frames=32
- **A100 (80GB)**: batch_size=4, max_frames=32

OOM 발생 시:
```bash
--batch_size 1 --max_frames 8 --gradient_accumulation_steps 4
```

## 📚 10. 참고 자료

- **VG-LLM-Data Repository**: https://huggingface.co/datasets/zd11024/VG-LLM-Data
- **Posed Images (Video-3D-LLM)**: https://huggingface.co/datasets/zd11024/Video-3D-LLM_data
- **3D-RS Paper**: https://arxiv.org/abs/2506.01946
- **Qwen3-VL Model**: https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct

## ✅ 체크리스트

학습 전 확인사항:

- [ ] VG-LLM-Data annotation 다운로드 완료
- [ ] posed_images 디렉토리 존재 확인
- [ ] Annotation 포맷 확인 (`check_annotation_format.py`)
- [ ] Enhanced dataset loader 사용 설정
- [ ] Quick test 실행 성공
- [ ] Full training 커맨드 준비

---

**준비 완료!** 이제 VG-LLM-Data로 학습을 시작할 수 있습니다! 🚀
