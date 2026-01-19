.PHONY: help install pipeline pipeline-quick pipeline-classical train-classical train-dl dashboard clean

# Logic to determine python/streamlit/ruff paths
# Always prefer local .venv if it exists
PYTHON := $(shell if [ -d ".venv" ]; then echo ".venv/bin/python3"; elif [ -d "venv" ]; then echo "venv/bin/python3"; else echo "python3"; fi)
STREAMLIT := $(shell if [ -d ".venv" ]; then echo ".venv/bin/streamlit"; elif [ -d "venv" ]; then echo "venv/bin/streamlit"; else echo "streamlit"; fi)
RUFF := $(shell if [ -d ".venv" ]; then echo ".venv/bin/ruff"; elif [ -d "venv" ]; then echo "venv/bin/ruff"; else echo "ruff"; fi)
PYTEST := $(shell if [ -d ".venv" ]; then echo ".venv/bin/pytest"; elif [ -d "venv" ]; then echo "venv/bin/pytest"; else echo "pytest"; fi)

help:
	@echo "=============================================="
	@echo "Pneumonia Detection CAD Pipeline"
	@echo "=============================================="
	@echo ""
	@echo "QUICK START:"
	@echo "  make pipeline          - Run complete pipeline (classical + DL)"
	@echo "  make dashboard         - Open live training dashboard"
	@echo ""
	@echo "TRAINING COMMANDS:"
	@echo "  make pipeline          - Full pipeline (classical ML + deep learning)"
	@echo "  make pipeline-classical - Classical ML only (no GPU needed)"
	@echo "  make pipeline-quick    - Quick test run (limited data)"
	@echo "  make train-classical   - Train only best classical model"
	@echo "  make train-dl          - Train only deep learning model"
	@echo "  make train-dl-dashboard - Train DL with live dashboard"
	@echo ""
	@echo "DASHBOARD:"
	@echo "  make dashboard         - Start Streamlit dashboard (separate terminal)"
	@echo ""
	@echo "SETUP:"
	@echo "  make install           - Install dependencies"
	@echo "  make clean             - Clean generated artifacts"
	@echo ""
	@echo "GPU OPTIONS (for train-dl):"
	@echo "  GPU_MEMORY=0.9         - Use 90% GPU memory (default)"
	@echo "  EPOCHS=20              - Number of epochs (default)"
	@echo "  BATCH_SIZE=32          - Batch size (default)"
	@echo ""

# Default values for DL training
GPU_MEMORY ?= 0.9
EPOCHS ?= 20
BATCH_SIZE ?= 32
MAX_SAMPLES ?= 1500

install:
	@echo "Installing dependencies..."
	$(PYTHON) -m pip install -r requirements.txt
	@echo "Done!"

pipeline:
	@echo "Running complete pipeline (classical ML + deep learning)..."
	@echo "TIP: Run 'make dashboard' in another terminal for live visualization"
	@./run.sh --gpu-memory $(GPU_MEMORY) --dl-epochs $(EPOCHS) --dl-batch-size $(BATCH_SIZE)

pipeline-quick:
	@echo "Running quick pipeline test..."
	@./run.sh --quick --max-samples 500 --skip-dl

pipeline-classical:
	@echo "Running classical ML pipeline only (no GPU)..."
	@./run.sh --skip-dl

train-classical:
	@echo "Training classical ML models..."
	$(PYTHON) train_save_best.py

train-dl:
	@echo "Training deep learning model..."
	@echo "GPU Memory: $(GPU_MEMORY) | Epochs: $(EPOCHS) | Batch: $(BATCH_SIZE)"
	$(PYTHON) train_with_dashboard.py --gpu-memory $(GPU_MEMORY) --epochs $(EPOCHS) --batch-size $(BATCH_SIZE)

train-dl-dashboard:
	@echo "=============================================="
	@echo "Starting Deep Learning Training with Dashboard"
	@echo "=============================================="
	@echo ""
	@echo "1. Dashboard will open in your browser"
	@echo "2. Training will start automatically"
	@echo ""
	@# Start dashboard in background, then run training
	@$(STREAMLIT) run dashboard.py &
	@sleep 3
	$(PYTHON) train_with_dashboard.py --gpu-memory $(GPU_MEMORY) --epochs $(EPOCHS) --batch-size $(BATCH_SIZE)

dashboard:
	@echo "Starting Streamlit dashboard..."
	@echo "Open http://localhost:8501 in your browser"
	@echo ""
	$(STREAMLIT) run dashboard.py


test:
	@echo "Running tests..."
	$(PYTEST) tests/

check:
	@echo "Running lint check..."
	$(RUFF) check .
	@echo "Running tests..."
	$(PYTEST) tests/

format:
	@echo "Formatting code..."
	$(RUFF) format .

clean:
	@echo "Cleaning generated artifacts..."
	@rm -rf artifacts/models/*
	@rm -rf artifacts/metrics/*
	@rm -rf artifacts/figures/*
	@rm -rf data/processed/preprocessed_cache/*
	@rm -rf data/processed/feature_cache/*
	@rm -rf logs/*
	@echo "Clean complete!"
