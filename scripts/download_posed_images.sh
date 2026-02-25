#!/bin/bash
# Download and extract posed_images from Video-3D-LLM_data HuggingFace dataset
# Files are provided as 5 split parts: posed_images_part_aa ~ posed_images_part_ae

set -e

DATASET_REPO="zd11024/Video-3D-LLM_data"
DATA_DIR="data"
POSED_DIR="$DATA_DIR/posed_images"
TEMP_DIR="$DATA_DIR/temp_download"

echo "============================================================"
echo "Posed Images Download & Extract Script"
echo "============================================================"
echo ""
echo "⚠️  This will download ~50GB of data in 5 parts!"
echo "   Make sure you have enough disk space (>100GB recommended)."
echo ""
echo "Dataset: https://huggingface.co/datasets/$DATASET_REPO"
echo ""

# Ask for confirmation
read -p "Continue? (y/N) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "Download cancelled."
    exit 0
fi

echo ""
echo "============================================================"
echo "Step 1: Check/Install git-lfs"
echo "============================================================"

if ! command -v git-lfs &> /dev/null; then
    echo "git-lfs not found. Installing..."
    
    if [[ "$OSTYPE" == "linux-gnu"* ]]; then
        if command -v apt-get &> /dev/null; then
            sudo apt-get update
            sudo apt-get install -y git-lfs
        elif command -v yum &> /dev/null; then
            sudo yum install -y git-lfs
        else
            echo "ERROR: Cannot install git-lfs automatically."
            echo "Please install from: https://git-lfs.github.com/"
            exit 1
        fi
    elif [[ "$OSTYPE" == "darwin"* ]]; then
        if command -v brew &> /dev/null; then
            brew install git-lfs
        else
            echo "ERROR: Homebrew not found."
            echo "Please install git-lfs from: https://git-lfs.github.com/"
            exit 1
        fi
    else
        echo "ERROR: Unsupported OS."
        echo "Please install git-lfs from: https://git-lfs.github.com/"
        exit 1
    fi
    
    git lfs install
else
    echo "✓ git-lfs is already installed"
    git lfs install
fi

echo ""
echo "============================================================"
echo "Step 2: Download posed_images parts (5 files, ~50GB)"
echo "============================================================"

mkdir -p "$TEMP_DIR"
cd "$TEMP_DIR"

# Check if already cloned
if [ ! -d "Video-3D-LLM_data" ]; then
    echo "Cloning repository with sparse checkout..."
    git clone --no-checkout https://huggingface.co/datasets/$DATASET_REPO
    cd Video-3D-LLM_data
    
    # Sparse checkout: only download posed_images parts
    git sparse-checkout init --cone
    git sparse-checkout set posed_images_part_*
    git checkout main
else
    echo "Repository already exists, pulling latest..."
    cd Video-3D-LLM_data
    git lfs pull --include="posed_images_part_*"
fi

cd ../..

echo ""
echo "============================================================"
echo "Step 3: Verify downloaded parts"
echo "============================================================"

PARTS=(aa ab ac ad ae)
ALL_FOUND=true

for part in "${PARTS[@]}"; do
    FILE="$TEMP_DIR/Video-3D-LLM_data/posed_images_part_$part"
    if [ -f "$FILE" ]; then
        SIZE=$(du -h "$FILE" | cut -f1)
        echo "✓ Found: posed_images_part_$part ($SIZE)"
    else
        echo "✗ Missing: posed_images_part_$part"
        ALL_FOUND=false
    fi
done

if [ "$ALL_FOUND" = false ]; then
    echo ""
    echo "ERROR: Some parts are missing. Download incomplete."
    exit 1
fi

echo ""
echo "============================================================"
echo "Step 4: Combine and extract posed_images"
echo "============================================================"

echo "Combining parts into posed_images.tar.gz..."
cat "$TEMP_DIR/Video-3D-LLM_data"/posed_images_part_* > "$TEMP_DIR/posed_images.tar.gz"

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to combine parts"
    exit 1
fi

echo "Extracting posed_images.tar.gz (this may take 10-20 minutes)..."
mkdir -p "$DATA_DIR"
tar -xzf "$TEMP_DIR/posed_images.tar.gz" -C "$DATA_DIR/"

if [ $? -ne 0 ]; then
    echo "ERROR: Failed to extract archive"
    exit 1
fi

echo ""
echo "============================================================"
echo "Step 5: Verify extraction"
echo "============================================================"

# Check for expected structure
if [ -d "$POSED_DIR" ]; then
    # Count scenes
    SCENE_COUNT=$(find "$POSED_DIR" -maxdepth 2 -type d -name "scene*" | wc -l)
    echo "✓ Extraction complete!"
    echo "  Found $SCENE_COUNT scene directories"
    
    # Check sample scene
    SAMPLE=$(find "$POSED_DIR" -maxdepth 2 -type d -name "scene*" | head -1)
    if [ -d "$SAMPLE" ]; then
        echo "  Sample scene: $SAMPLE"
        IMG_COUNT=$(find "$SAMPLE" -name "*.jpg" -o -name "*.png" | wc -l)
        echo "  Sample images: $IMG_COUNT"
    fi
else
    echo "✗ ERROR: posed_images directory not found after extraction"
    exit 1
fi

echo ""
echo "============================================================"
echo "Step 6: Cleanup"
echo "============================================================"

read -p "Remove temporary files to save disk space? (y/N) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Removing temporary files..."
    rm -rf "$TEMP_DIR"
    echo "✓ Cleanup complete"
else
    echo "○ Keeping temporary files in $TEMP_DIR"
fi

echo ""
echo "============================================================"
echo "✓ Download & Extraction Complete!"
echo "============================================================"
echo ""
echo "Directory structure:"
echo "  $POSED_DIR/{scene_id}/color/*.jpg"
echo ""
echo "Next steps:"
echo "1. Verify: ls $POSED_DIR/*/color/ | head"
echo "2. Train: python tools/train_qwen3_scan2cap.py ..."
echo ""
