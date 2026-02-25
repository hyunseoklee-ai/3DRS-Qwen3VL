#!/bin/bash
# Download Scan2Cap annotations from VG-LLM-Data

set -e

echo "============================================================"
echo "Downloading Scan2Cap Annotations from VG-LLM-Data"
echo "============================================================"

# Create data directory
DATA_DIR="data"
mkdir -p $DATA_DIR

echo ""
echo "[1/2] Downloading training annotation (scan2cap_train_32frames.json)..."
echo "File size: ~87.2 MB"
wget -O $DATA_DIR/scan2cap_train_32frames.json \
    https://huggingface.co/datasets/zd11024/VG-LLM-Data/resolve/main/train/scan2cap_train_32frames.json

echo ""
echo "[2/2] Downloading validation annotation (scan2cap_val_32frames.json)..."
echo "File size: ~16.7 MB"
wget -O $DATA_DIR/scan2cap_val_32frames.json \
    https://huggingface.co/datasets/zd11024/VG-LLM-Data/resolve/main/evaluation/scan2cap/scan2cap_val_32frames.json

echo ""
echo "============================================================"
echo "✓ Download complete!"
echo "============================================================"
echo ""
echo "Files downloaded to:"
echo "  - $DATA_DIR/scan2cap_train_32frames.json"
echo "  - $DATA_DIR/scan2cap_val_32frames.json"
echo ""
echo "Next steps:"
echo "1. Check annotation format: head -20 $DATA_DIR/scan2cap_train_32frames.json"
echo "2. Update dataset paths in training script"
echo "3. Run training: python tools/train_qwen3_scan2cap.py --ann_train $DATA_DIR/scan2cap_train_32frames.json ..."
echo ""
