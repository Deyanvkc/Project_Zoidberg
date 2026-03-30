#!/bin/bash
echo "======================================"
echo "    Pneumonia Baseline OOP Runner"
echo "======================================"

echo ""
echo ">>> [1/2] Starting Baseline Training..."
.venv/bin/python3 conception/baseline_fs/trainer.py

echo ""
echo ">>> [2/2] Starting Baseline Evaluation..."
.venv/bin/python3 conception/baseline_fs/tester.py

echo ""
echo ">>> Pipeline Completed Successfully."
