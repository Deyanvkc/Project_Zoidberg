.PHONY: help install pipeline pipeline-quick pipeline-classical train-classical train-dl dashboard gradio clean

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
	@echo "Running full pipeline..."
	$(PYTHON) scripts/main_pipeline.py

pipeline-quick:
	@echo "Running quick pipeline test..."
	$(PYTHON) scripts/main_pipeline.py --quick

pipeline-classical:
	@echo "Running classical ML pipeline only..."
	$(PYTHON) scripts/main_pipeline.py --skip-dl

train-classical:
	@echo "Training best classical model..."
	$(PYTHON) scripts/training/train_classical.py

train-dl:
	@echo "Training deep learning model..."
	$(PYTHON) scripts/training/train_dl.py --gpu-memory $(GPU_MEMORY) --epochs $(EPOCHS) --batch-size $(BATCH_SIZE)

train-dl-dashboard:
	@echo "=============================================="
	@echo "Starting Dashboard + Training"
	@echo "=============================================="
	@echo "1. Dashboard will open at http://localhost:8501"
	@echo "2. Training will start automatically"
	@echo ""
	@# Start dashboard in background, then run training
	@$(STREAMLIT) run scripts/viz/dashboard.py &
	@sleep 3
	$(PYTHON) scripts/training/train_dl.py --gpu-memory $(GPU_MEMORY) --epochs $(EPOCHS) --batch-size $(BATCH_SIZE)

dashboard:
	@echo "Starting dashboard..."
	@echo "Ensure you have trained a model or are training one."
	@echo ""
	$(STREAMLIT) run scripts/viz/dashboard.py

gradio:
	@echo "Starting Gradio demo at http://localhost:7860 ..."
	@echo "Requires a trained classical model (make train-classical)."
	$(PYTHON) scripts/viz/gradio_app.py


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
