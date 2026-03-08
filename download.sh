#!/bin/bash

# ============================================
# Habitat dataset one-click downloader (aria2c version)
# Downloads:
#   - habitat_humanoids
#   - hab3_bench_assets
#   - hab_spot_arm
# ============================================

DATA_DIR="./data"
mkdir -p "$DATA_DIR"

echo "============================================"
echo " Habitat Dataset Downloader"
echo " Target directory: $DATA_DIR"
echo "============================================"

# Download URLs
HUMANOIDS_URL="https://dl.fbaipublicfiles.com/habitat/data/habitat_humanoids/habitat_humanoids_v0.0.1.zip"
HAB3_ASSETS_URL="https://dl.fbaipublicfiles.com/habitat/data/hab3/hab3_bench_assets_v1.0.0.zip"
SPOT_ARM_URL="https://dl.fbaipublicfiles.com/habitat/data/hab_spot_arm/hab_spot_arm_v0.0.1.zip"

echo "Downloading datasets..."
echo ""

aria2c -x 16 -s 16 -k 1M \
  "$HUMANOIDS_URL" \
  "$HAB3_ASSETS_URL" \
  "$SPOT_ARM_URL"

echo ""
echo "Download finished."
echo "Moving zip files to $DATA_DIR ..."
mv *.zip "$DATA_DIR"

echo "Unzipping..."
cd "$DATA_DIR"

for f in *.zip; do
    echo "Unzipping $f ..."
    unzip -o "$f"
done

echo ""
echo "Cleaning up zip files..."
rm -f *.zip

echo ""
echo "============================================"
echo " All datasets downloaded and extracted!"
echo " Path: $DATA_DIR"
echo " You can now use Habitat Simulator normally."
echo "============================================"
