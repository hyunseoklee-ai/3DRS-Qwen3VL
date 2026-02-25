#!/bin/bash
# Download metadata and mask files from Video-3D-LLM_data HuggingFace dataset

set -e

DATASET_REPO="zd11024/Video-3D-LLM_data"
DATA_DIR="data"
TEMP_DIR="$DATA_DIR/temp_download"

echo "============================================================"
echo "Metadata & Auxiliary Files Download Script"
echo "============================================================"
echo ""
echo "This will download:"
echo "  - metadata.zip (~38MB)"
echo "  - mask.zip (~52MB)"
echo "  - pcd_with_object_aabbs.tar.gz (~7GB)"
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
echo "Step 1: Check git-lfs"
echo "============================================================"

if ! command -v git-lfs &> /dev/null; then
    echo "ERROR: git-lfs not found. Please run:"
    echo "  bash scripts/download_posed_images.sh"
    echo "to install git-lfs first."
    exit 1
else
    echo "✓ git-lfs is installed"
fi

echo ""
echo "============================================================"
echo "Step 2: Clone/Update repository"
echo "============================================================"

mkdir -p "$TEMP_DIR"
cd "$TEMP_DIR"

if [ ! -d "Video-3D-LLM_data" ]; then
    echo "Cloning repository..."
    git clone --no-checkout https://huggingface.co/datasets/$DATASET_REPO
    cd Video-3D-LLM_data
    git sparse-checkout init --cone
    git sparse-checkout set metadata.zip mask.zip pcd_with_object_aabbs.tar.gz
    git checkout main
else
    echo "Repository exists, pulling..."
    cd Video-3D-LLM_data
    git lfs pull --include="metadata.zip,mask.zip,pcd_with_object_aabbs.tar.gz"
fi

cd ../..

echo ""
echo "============================================================"
echo "Step 3: Extract files"
echo "============================================================"

# Extract metadata
if [ -f "$TEMP_DIR/Video-3D-LLM_data/metadata.zip" ]; then
    echo "Extracting metadata.zip..."
    unzip -q "$TEMP_DIR/Video-3D-LLM_data/metadata.zip" -d "$DATA_DIR/"
    echo "✓ metadata extracted to $DATA_DIR/metadata/"
else
    echo "⚠ metadata.zip not found"
fi

# Extract mask
if [ -f "$TEMP_DIR/Video-3D-LLM_data/mask.zip" ]; then
    echo "Extracting mask.zip..."
    unzip -q "$TEMP_DIR/Video-3D-LLM_data/mask.zip" -d "$DATA_DIR/"
    echo "✓ mask extracted to $DATA_DIR/mask/"
else
    echo "⚠ mask.zip not found"
fi

# Extract pcd
if [ -f "$TEMP_DIR/Video-3D-LLM_data/pcd_with_object_aabbs.tar.gz" ]; then
    echo "Extracting pcd_with_object_aabbs.tar.gz (this may take a while)..."
    tar -xzf "$TEMP_DIR/Video-3D-LLM_data/pcd_with_object_aabbs.tar.gz" -C "$DATA_DIR/"
    echo "✓ pcd_with_object_aabbs extracted to $DATA_DIR/pcd_with_object_aabbs/"
else
    echo "⚠ pcd_with_object_aabbs.tar.gz not found"
fi

echo ""
echo "============================================================"
echo "Step 4: Cleanup"
echo "============================================================"

read -p "Remove temporary files? (y/N) " -n 1 -r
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
echo "✓ Download Complete!"
echo "============================================================"
echo ""
echo "Downloaded directories:"
echo "  - $DATA_DIR/metadata/"
echo "  - $DATA_DIR/mask/"
echo "  - $DATA_DIR/pcd_with_object_aabbs/"
echo ""
