# Continuum Manipulator — Data-Driven Inverse Kinematics

Data-driven inverse kinematics (IK) pipeline for a continuum manipulator, covering trajectory/workspace preprocessing, classical regression, tree-based ensembles, PyTorch neural networks, payload-capacity tests, hardware execution helpers, and 3D validation plots.

## Repository Structure

```text
CONTINUUM MANIPULATOR/
├── data/                                # Raw and cleaned experimental CSV datasets (e.g., payload tests)
├── Figures/                             # Exported trajectory, workspace, and validation plots
├── best_He_Compact_Model_1e-3.pth       # PyTorch checkpoint (He init, compact architecture, lr=1e-3)
├── best_He_Model_1e-3.pth               # PyTorch checkpoint (He init, lr=1e-3)
├── best_He_Model_1e-4.pth               # PyTorch checkpoint (He init, lr=1e-4)
├── best_HeCompact_Model_1e-3.pth        # PyTorch checkpoint (alternate compact He naming)
├── best_Xavier_Model_1e-3.pth           # PyTorch checkpoint (Xavier init, lr=1e-3)
├── best_Xavier_Model_1e-4.pth           # PyTorch checkpoint (Xavier init, lr=1e-4)
├── He_Model_1e-3_predictions.csv        # Saved evaluation predictions from He (1e-3) model
├── data_preprocessing.ipynb             # Outlier filtering, smoothing, and dataset cleaning
├── regression_models.ipynb              # Baseline / classical regression IK models
├── tree_models.ipynb                    # Decision Tree, Random Forest, and XGBoost IK models
├── model.ipynb                          # Neural network training, initialization ablations, and export
├── payload_capacity.ipynb               # Payload deflection (0g–65g) and workspace analysis
├── validation.ipynb                     # Single- and multi-waypoint 3D validation plots & error metrics
├── hobot_goto.py                        # Robot/actuator command & motion helper utilities
└── normalize_motors.py                  # Motor command normalization / scaling helpers
```
## Pipeline Overview

1. **Data Preprocessing (`data_preprocessing.ipynb`)**
   - Cleans raw end-effector coordinate logs and removes impulse/burst outliers (e.g., reference-corridor checks, two-pass Hampel filtering, interpolation, and Savitzky-Golay smoothing).
2. **Motor & Hardware Utilities (`normalize_motors.py`, `hobot_goto.py`)**
   - Handles motor-space normalization and target-pose execution routines.
3. **Model Training (`regression_models.ipynb`, `tree_models.ipynb`, `model.ipynb`)**
   - **Regression:** Classical regression baselines mapping target poses to actuator/motor inputs.
   - **Tree Models:** Decision Tree, Random Forest, and XGBoost regressors.
   - **Neural Networks:** PyTorch models comparing weight initializations (He vs. Xavier), compact variants, and learning rates (`1e-3`, `1e-4`), saving `.pth` weights and predictions (`He_Model_1e-3_predictions.csv`).
4. **Payload & Workspace Studies (`payload_capacity.ipynb`)**
   - Evaluates trajectory shifts across payloads (e.g., No Load through 65g) and uniform workspace envelopes.
5. **Validation (`validation.ipynb`)**
   - Generates 3D and projection plots comparing desired vs. drift-aligned actual trajectories, waypoint error vectors, and uniform axis ticks.

## Quick Start

1. Install dependencies:
   ```bash
   pip install numpy pandas scipy matplotlib scikit-learn xgboost torch jupyter
