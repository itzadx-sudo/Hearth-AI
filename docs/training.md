# Training

[Back to README](../README.md)

Run commands from the repository root with the virtual environment activated. Both Stage-1 (`hearth_tabnet.pth`) and Stage-2 (`hearth_risk_tabnet.pth`) checkpoints are committed in the project root and loaded directly from there, so training is optional.

## Standalone commands

1. Stop Hearth with **Ctrl+C** in the launcher terminal.
2. Train both Stage-1 and Stage-2 models (generating fresh synthetic data automatically, or passing `--reuse-db` to reuse an existing database) and install the checkpoints into the project root directory:

```bash
python train_colab.py --stage both --patients 200 --days 60 --readings-per-hour 12 --install
```

To generate data separately first and train each stage individually:

```bash
python -m data.generator
python -m model.engine --sensor-db data/hearth_sensor.db --epochs 30 --batch-size 2048 --max-samples 500000
python -m model.predictor --sensor-db data/hearth_sensor.db --epochs 40 --batch-size 256
```

`train_colab.py` writes checkpoints to `./trained_models/` by default; `--install` copies them into the project root (`hearth_tabnet.pth` and `hearth_risk_tabnet.pth`).

3. After training completes, restart Hearth:

```bash
python main.py
```

The AI server loads the saved Stage-1 and Stage-2 runtime checkpoints at startup.

## Launcher training

If no Stage-1 checkpoint is available, `python main.py` offers **T** to generate synthetic data and train both Stage-1 and Stage-2 models, or **Q** to quit. The launcher asks for the patient count, days, and readings per hour.

## Dashboard retraining

Dashboard training is disabled. The System page's **Help** button shows the bundled-model option and standalone two-stage training command.

`POST /api/retrain` returns HTTP 410 for admins without generating data or starting training. `/api/training_status` reports `enabled: false` and `training: false`. Both endpoints require an admin session.
