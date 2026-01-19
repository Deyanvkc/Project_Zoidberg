#!/bin/bash
# Complete Pipeline Runner for Pneumonia Detection CAD System

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}========================================${NC}"
echo -e "${BLUE}  Pneumonia Detection CAD Pipeline${NC}"
echo -e "${BLUE}========================================${NC}"

# Check if virtual environment exists
if [ -d ".venv" ]; then
    echo -e "${GREEN}Using virtual environment: .venv${NC}"
    PYTHON=".venv/bin/python3"
elif [ -d "venv" ]; then
    echo -e "${GREEN}Using virtual environment: venv${NC}"
    PYTHON="venv/bin/python3"
else
    echo -e "${YELLOW}Warning: No virtual environment found. Using system Python.${NC}"
    PYTHON="python3"
fi

# Check for CUDA
if $PYTHON -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
    GPU_NAME=$($PYTHON -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "Unknown")
    echo -e "${GREEN}GPU Detected: ${GPU_NAME}${NC}"
else
    echo -e "${YELLOW}No CUDA GPU detected. DL training will be skipped or slow.${NC}"
fi

echo ""
echo "Running pipeline..."
echo -e "${YELLOW}TIP: Run 'make dashboard' in another terminal for live training visualization${NC}"
echo ""

$PYTHON scripts/main_pipeline.py "$@"

EXIT_CODE=$?

if [ $EXIT_CODE -eq 0 ]; then
    echo ""
    echo -e "${GREEN}========================================${NC}"
    echo -e "${GREEN}  Pipeline completed successfully!${NC}"
    echo -e "${GREEN}========================================${NC}"
    echo ""
    echo "Next steps:"
    echo "  - Check metrics: artifacts/metrics/"
    echo "  - Check models:  artifacts/models/"
    echo "  - Run inference: python inference.py --image <path> --model <model_path>"
else
    echo ""
    echo -e "${RED}Pipeline failed with exit code: $EXIT_CODE${NC}"
    exit $EXIT_CODE
fi
