# Qwen3-VL + REPA Implementation Verification Checklist

Use this checklist to verify the implementation is working correctly.

## Prerequisites

- [ ] transformers==4.57.6 installed
- [ ] PyTorch with CUDA support installed
- [ ] posed_images downloaded to `data/posed_images/scannet_frames_25k/`
- [ ] Scan2Cap annotations downloaded to `data/`

## Step 1: Smoke Test (5 minutes)

**Goal:** Verify Qwen3-VL model loading and basic forward pass

```bash
cd /home/hyunseoki/3DRS
python tools/smoke_qwen3.py
```

**Expected Output:**
```
================================================================================
Qwen3-VL-4B-Instruct Smoke Test
================================================================================

[1/4] Loading AutoProcessor...
✓ Processor loaded successfully

[2/4] Loading Qwen3VLForConditionalGeneration...
✓ Model loaded successfully on device: cuda:0

[3/4] Creating dummy image for testing...
✓ Dummy image created (224x224, RGB)

[4/4] Running forward pass...
✓ Forward pass successful!

[Bonus] Testing generation...
✓ Generation successful!

================================================================================
✓ All smoke tests passed!
================================================================================
```

**Verification:**
- [ ] All 4 steps pass
- [ ] No errors or warnings
- [ ] Generation produces text output

**If fails:**
- Check transformers version: `pip show transformers`
- Check CUDA available: `python -c "import torch; print(torch.cuda.is_available())"`
- Check disk space: `df -h`

---

## Step 2: Dataset Loading Test (Optional, 2 minutes)

**Goal:** Verify dataset loader works correctly

Create test script:
```python
# test_dataset.py
import sys
sys.path.insert(0, '.')

from transformers import AutoProcessor
from threeds.data.scan2cap_qwen3 import Scan2CapQwen3Dataset

# Load processor
processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")

# Create dataset (without VGGT for now)
dataset = Scan2CapQwen3Dataset(
    annotation_file="data/scan2cap_train_qwen3.json",
    posed_images_root="data/posed_images",
    vggt_root=None,
    processor=processor,
    max_frames=8
)

print(f"Dataset size: {len(dataset)}")
print(f"Loading sample 0...")

# Load first sample
sample = dataset[0]

print(f"Sample keys: {sample.keys()}")
print(f"Scene ID: {sample['scene_id']}")
print(f"Object ID: {sample['object_id']}")
print(f"Num images: {len(sample['images'])}")
print(f"Caption: {sample['caption'][:100]}...")
print(f"VGGT feat: {sample['vggt_feat']}")

print("\n✓ Dataset loading test passed!")
```

Run:
```bash
python test_dataset.py
```

**Verification:**
- [ ] Dataset size > 0
- [ ] Sample loads without errors
- [ ] Images are PIL.Image objects
- [ ] Caption is non-empty string
- [ ] VGGT feat is None (if vggt_root=None)

---

## Step 3: Training Test (1-2 hours, or 5 minutes for quick test)

### Option A: Quick Training Test (5 minutes, few samples)

**Goal:** Verify training loop runs without errors

```bash
# Create small subset for quick test
head -10 data/scan2cap_train_qwen3.json > data/scan2cap_train_mini.json

python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --ann_train data/scan2cap_train_mini.json \
    --posed_images_root data/posed_images \
    --output_dir checkpoints/qwen3_quick_test \
    --epochs 1 \
    --batch_size 1 \
    --log_every 1 \
    --save_every 5
```

**Expected Output:**
```
================================================================================
Training Qwen3-VL + REPA on Scan2Cap
================================================================================
...
[Qwen3VLWithREPA] Initialized with:
  lambda_repa: 0.1
  vggt_dim: 2048
  qwen_hidden_dim: 3584
  spatial_merge_size: 2

Trainable parameters:
  total: 8,388,608 (8.39M)
  vggt_projector: 7,340,032 (7.34M)
  ...

Loading dataset from data/scan2cap_train_mini.json...
Loaded 10 samples...

================================================================================
Starting training
================================================================================

Epoch 0: 100%|████████| 10/10 [00:15<00:00, 1.50s/it, loss=2.3456, ...]

Step 1/10: loss=2.4567, lm_loss=2.2345, repa_loss=0.0000
...
Epoch 0 completed. Average loss: 2.1234
Saved checkpoint to checkpoints/qwen3_quick_test/epoch-0

================================================================================
Training completed! Model saved to checkpoints/qwen3_quick_test/final
================================================================================
```

**Verification:**
- [ ] Training starts without errors
- [ ] Loss is logged every step
- [ ] Loss decreases (or stays stable for 10 samples)
- [ ] Checkpoint saved successfully
- [ ] Final model saved to `checkpoints/qwen3_quick_test/final/`

**If training hangs:**
- Check GPU memory: `nvidia-smi`
- Reduce batch_size to 1
- Reduce max_frames to 2

### Option B: Full Training (1-2 hours)

```bash
python tools/train_qwen3_scan2cap.py \
    --model_name Qwen/Qwen3-VL-4B-Instruct \
    --ann_train data/scan2cap_train_qwen3.json \
    --posed_images_root data/posed_images \
    --vggt_root data/vggt_features \
    --output_dir checkpoints/qwen3_scan2cap_repa \
    --epochs 1 \
    --batch_size 2 \
    --lr 2e-5 \
    --lambda_repa 0.1 \
    --max_frames 8
```

**Verification:**
- [ ] Training completes 1 epoch
- [ ] LM loss decreases
- [ ] REPA loss is non-zero (if VGGT features available)
- [ ] Final checkpoint saved

---

## Step 4: Evaluation Test (10-30 minutes)

**Goal:** Verify evaluation generates captions and computes metrics

### Option A: Quick Eval Test (5 minutes, few samples)

```bash
# Create small eval subset
head -10 data/scan2cap_val_qwen3.json > data/scan2cap_val_mini.json

python tools/eval_qwen3_scan2cap.py \
    --model_path checkpoints/qwen3_quick_test/final \
    --ann_eval data/scan2cap_val_mini.json \
    --posed_images_root data/posed_images \
    --output_file results/qwen3_quick_test.jsonl \
    --batch_size 1 \
    --max_new_tokens 128
```

**Expected Output:**
```
================================================================================
Evaluating Qwen3-VL + REPA on Scan2Cap
================================================================================
...
Loading dataset from data/scan2cap_val_mini.json...
Loaded 10 samples...

Generating captions...
100%|████████| 10/10 [00:20<00:00, 2.00s/it]

Saved predictions to results/qwen3_quick_test.jsonl

Computing metrics from results/qwen3_quick_test.jsonl...

================================================================================
Evaluation Results:
================================================================================
CIDEr: XX.XX
BLEU-4: XX.XX
METEOR: XX.XX
ROUGE: XX.XX
================================================================================

Saved metrics to results/qwen3_quick_test_metrics.json

Evaluation completed!
```

**Verification:**
- [ ] All 10 samples processed
- [ ] Predictions saved to JSONL file
- [ ] Metrics computed and displayed
- [ ] Metrics JSON file created

**Check predictions:**
```bash
head -3 results/qwen3_quick_test.jsonl
```

Should see JSON lines like:
```json
{"sample_id": "...", "scene_id": "scene0000_00", "object_id": 12, "pred_response": "A wooden chair...", "gt_response": ["..."]}
```

### Option B: Full Evaluation (10-30 minutes)

```bash
python tools/eval_qwen3_scan2cap.py \
    --model_path checkpoints/qwen3_scan2cap_repa/final \
    --ann_eval data/scan2cap_val_qwen3.json \
    --posed_images_root data/posed_images \
    --output_file results/qwen3_scan2cap_repa.jsonl \
    --batch_size 1 \
    --max_new_tokens 128
```

**Verification:**
- [ ] All val samples processed
- [ ] CIDEr score reasonable (e.g., 30-60 range)
- [ ] Other metrics reasonable
- [ ] Predictions look sensible (sample a few)

---

## Step 5: REPA Verification (if using VGGT features)

**Goal:** Verify REPA loss is actually computed and contributes to training

**Method 1: Check training logs**

Look for REPA loss in training output:
```bash
grep "repa_loss" checkpoints/qwen3_scan2cap_repa/train.log
```

Expected: `repa_loss=0.2XXX` (non-zero)

**Method 2: Check gradient flow**

Add debug code to `train_qwen3_scan2cap.py`:

```python
# After optimizer.step()
if step == 0:
    for name, param in model.named_parameters():
        if 'vggt_projector' in name and param.grad is not None:
            print(f"{name} grad norm: {param.grad.norm().item():.4f}")
```

Expected: Non-zero gradient norms for vggt_projector parameters

**Method 3: Compare with LM-only baseline**

Train two models:
1. With REPA (`--vggt_root data/vggt_features`)
2. Without REPA (no `--vggt_root`)

Compare final metrics:
- REPA model should have slightly better CIDEr/BLEU (if VGGT features are good)
- Loss curves should differ

---

## Common Issues & Solutions

### Issue 1: Import Error

**Symptom:**
```
ModuleNotFoundError: No module named 'threeds'
```

**Solution:**
```bash
cd /home/hyunseoki/3DRS
python -c "import sys; sys.path.insert(0, '.'); from threeds.models.qwen3_vl_repa import Qwen3VLForCaptioningWithREPA; print('OK')"
```

### Issue 2: CUDA OOM

**Symptom:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
- Reduce `--batch_size 1`
- Reduce `--max_frames 4`
- Use gradient accumulation: `--gradient_accumulation_steps 4`

### Issue 3: VGGT features not found

**Symptom:**
```
Warning: VGGT features not found: data/vggt_features/scene0000_00/12/features.pt
```

**Solution:**
- Check VGGT root path: `ls data/vggt_features/`
- Extract VGGT features first (see RUN.md)
- Or train without REPA (omit `--vggt_root`)

### Issue 4: Slow data loading

**Symptom:**
Training stuck at "Loading batch..."

**Solution:**
- Reduce `--num_workers 0`
- Check posed_images path: `ls data/posed_images/scannet_frames_25k/scene0000_00/color/ | head`
- Ensure fast storage (SSD, not network drive)

---

## Final Verification Checklist

- [ ] Smoke test passes
- [ ] Dataset loads correctly
- [ ] Training runs for at least 10 steps without errors
- [ ] Evaluation generates predictions
- [ ] Metrics (CIDEr, BLEU-4, METEOR, ROUGE) are computed
- [ ] Predictions look reasonable (sample inspection)
- [ ] (Optional) REPA loss is non-zero and affects training

**If all checks pass: ✅ Implementation is working correctly!**

**If any check fails: See troubleshooting section in RUN.md or contact for support**

---

## Next Steps After Verification

1. **Full Training**
   - Train for 1 full epoch on complete dataset
   - Monitor loss curves
   - Save best checkpoint based on val metrics

2. **Hyperparameter Tuning** (optional)
   - Try different `lambda_repa` values (0.05, 0.1, 0.2)
   - Try different learning rates
   - Try different max_frames (4, 8, 16)

3. **Comparison with 3D-RS**
   - Compare CIDEr scores
   - Analyze failure cases
   - Document findings

4. **Publication/Reporting**
   - Include metrics in paper/report
   - Cite 3D-RS and Qwen3-VL
   - Mention fair comparison setup (no 3D pos encoding)

---

**Good luck with your experiments! 🚀**
