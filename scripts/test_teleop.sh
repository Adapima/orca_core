#!/bin/bash
# Quick test script for MediaPipe teleop functionality

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== OrcaHand Teleop Test Script ===${NC}"
echo ""

# Check if we're in the correct directory
if [ ! -f "data_hand_a010.py" ]; then
    echo -e "${RED}Error: data_hand_a010.py not found${NC}"
    echo "Please run this script from: ~/orca_ws/src/orca_core/scripts/"
    exit 1
fi

# Configuration
PORT="${PORT:-/dev/ttyUSB0}"
BAUD="${BAUD:-921600}"
HAND_MODEL="${HAND_MODEL:-../../orca_core/models/orcahand_v1_right}"
URDF_PATH="${URDF_PATH:-../../orcahand_description/models/urdf/orcahand_right.urdf}"

echo "Configuration:"
echo "  Serial Port: $PORT"
echo "  Baud Rate: $BAUD"
echo "  Hand Model: $HAND_MODEL"
echo "  URDF Path: $URDF_PATH"
echo ""

# Check for serial port
if [ ! -e "$PORT" ]; then
    echo -e "${YELLOW}Warning: Serial port $PORT not found${NC}"
    echo "Continuing anyway (sensor may not work)"
fi

# Check for webcam
if [ ! -e "/dev/video0" ]; then
    echo -e "${RED}Error: No webcam found at /dev/video0${NC}"
    echo "MediaPipe requires a webcam for hand tracking"
    exit 1
fi

echo -e "${GREEN}✓ Webcam detected${NC}"

# Check dependencies
echo ""
echo "Checking Python dependencies..."

python3 -c "import orca_core" 2>/dev/null && echo -e "${GREEN}✓ orca_core${NC}" || echo -e "${RED}✗ orca_core not installed${NC}"
python3 -c "import orca_teleop" 2>/dev/null && echo -e "${GREEN}✓ orca_teleop${NC}" || echo -e "${RED}✗ orca_teleop not installed${NC}"
python3 -c "import mediapipe" 2>/dev/null && echo -e "${GREEN}✓ mediapipe${NC}" || echo -e "${RED}✗ mediapipe not installed${NC}"
python3 -c "import cv2" 2>/dev/null && echo -e "${GREEN}✓ opencv${NC}" || echo -e "${RED}✗ opencv not installed${NC}"

echo ""
echo "Select test mode:"
echo "  1) Teleop only (no recording, no sensor)"
echo "  2) Teleop + ToF sensor visualization"
echo "  3) Full setup (Teleop + Sensor + Recording)"
echo "  4) Custom command"
read -p "Choice [1-4]: " choice

case $choice in
    1)
        echo -e "${GREEN}Running: Teleop only${NC}"
        python3 data_hand_a010.py \
            --hand-model-path "$HAND_MODEL" \
            --teleop \
            --urdf-path "$URDF_PATH" \
            --show
        ;;
    2)
        echo -e "${GREEN}Running: Teleop + Sensor${NC}"
        python3 data_hand_a010.py \
            --port "$PORT" \
            --baud "$BAUD" \
            --show \
            --hand-model-path "$HAND_MODEL" \
            --teleop \
            --urdf-path "$URDF_PATH"
        ;;
    3)
        echo -e "${GREEN}Running: Full setup${NC}"
        echo "Demonstrations will be saved to: ./test_demonstrations"
        mkdir -p ./test_demonstrations
        python3 data_hand_a010.py \
            --port "$PORT" \
            --baud "$BAUD" \
            --show \
            --record \
            --output-dir ./test_demonstrations \
            --hand-model-path "$HAND_MODEL" \
            --teleop \
            --urdf-path "$URDF_PATH"
        ;;
    4)
        echo ""
        echo "Example custom command:"
        echo "python3 data_hand_a010.py --port $PORT --baud $BAUD --show --teleop --hand-model-path $HAND_MODEL --urdf-path $URDF_PATH"
        echo ""
        read -p "Enter your command: " custom_cmd
        eval "$custom_cmd"
        ;;
    *)
        echo -e "${RED}Invalid choice${NC}"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}Test completed${NC}"
