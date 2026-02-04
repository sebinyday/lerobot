#!/bin/bash

# Recording script for xArm7 pushing block dataset
# Make sure:
# 1. xArm7 is connected at 192.168.1.218
# 2. RealSense camera is connected
# 3. Teleop server is running on your phone

# Get script directory to find record_config_full.yaml
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
CONFIG_FILE="$SCRIPT_DIR/record_config_full.yaml"

# Add timestamp to dataset name
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
DATASET_NAME="sebin/xarm7_pushing_block_${TIMESTAMP}"

echo "Dataset will be saved as: $DATASET_NAME"
echo

lerobot-record --config_path "$CONFIG_FILE" --dataset.repo_id="$DATASET_NAME"
