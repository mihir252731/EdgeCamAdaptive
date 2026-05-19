# Iterate a validation set to log latency & dump predictions (COCO JSON writing added Day 2)
import json, os, time
from pathlib import Path
from models.yolo_wrapper import YoloTier
from control.controller import LAController, ControllerParams
from utils.latency_monitor import LatencyMonitor


# For Day 1 we keep this simple. Day 2 adds COCO JSON & pycocotools eval.