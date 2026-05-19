# EdgeCamAdaptive

EdgeCamAdaptive is an adaptive edge AI camera pipeline for real-time object detection under changing latency budgets. It combines YOLO-based detection with rule-based, learned, RL, and selector-driven controllers to switch model tiers, estimate latency, and simulate local, fog, and cloud offloading decisions.

## Included

- Real-time demo and GUI launcher
- Controller, selector, RL, and latency prediction code
- Training scripts and config files
- Analysis scripts for policy comparison and offload behavior

## Not Included

This upload-ready version excludes local virtual environments, trained artifacts, logs, and YOLO weight files so the repository stays lightweight and GitHub-friendly.

## Setup

```bash
pip install -r requirements.txt
```

Download the YOLO weight files you want to use, place them in the project root, and regenerate any training artifacts in `logs/` before running the full demo workflow.
