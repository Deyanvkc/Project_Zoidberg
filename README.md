# Pneumonia Detection - Baseline Model

This project implements a simple logistic regression (Baseline Model) from scratch using an Object-Oriented Programming (OOP) architecture to detect pneumonia from Chest X-Ray images.

## 📁 Repository Structure

```text
├── data/                   # Dataset storage
│   └── chest_Xray/         # Image datasets (test, train, val divisions)
├── conception/             # Core Object-Oriented Logic
│   ├── baseline_fs/        # Baseline OOP Implementation
│   │   ├── baseline_model.py # Logistic Regression Baseline Class
│   │   ├── trainer.py      # Script to launch matrix algorithm training
│   │   └── tester.py       # Script to evaluate accuracy of saved model
│   └── utils/              # Auxiliary Utilities
│       └── data_loader.py  # DataLoader Class for matrix slicing & conversion
└── models/                 # Cached output structure 
    └── baseline/           # Saved model weights (.json files)
```

## 🚀 How to Run

Make sure your virtual environment (`.venv`) is set up and the images are located internally under `data/chest_Xray`. 

### Option A: Using the provided quick-run scripts

You can launch both the Training & the Testing back-to-back using the automation scripts at the root of the project:

**If on Windows:**
```cmd
.\run.bat
```

**If on Linux/macOS:**
```bash
bash run.sh
```

### Option B: Running steps manually

**1. Train the model:**
This command opens the images inside `train/`, iterates through the Gradient Descent process, and saves the final weights to a JSON file.
```bash
.venv/Scripts/python.exe conception/baseline_fs/trainer.py
```

**2. Test the model's accuracy:**
This command applies the newly generated weights on the `test/` subset to compute identical metrics and print out your global percentage accuracy.
```bash
.venv/Scripts/python.exe conception/baseline_fs/tester.py
```

## 🧠 Model Specifications

- **Architecture:** Procedural single-neuron (Logistic regression) implemented without deep learning frameworks.
- **Image Preprocessing:** 64x64 Greyscale conversion, rescaled to scalar range `0` and `1`.
- **Activation Function:** Custom Native Sigmoid.
- **Loss Calculation:** Binary Cross Entropy natively solved.
- **Optimizer:** Native Gradient Descent algorithm (`epochs=120`, `learning_rate=0.003`).
