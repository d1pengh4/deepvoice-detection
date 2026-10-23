"""Load the exact submission LOFO module and run one offline forward pass."""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, "/content/submit_smoke")

import numpy as np
import torch
from lofo_detector import fuse, load_detector, predict

model = load_detector("/content/submit_smoke/model", torch.device("cuda"))
silence = np.zeros(64600, np.float32)
noise = np.random.default_rng(236749).normal(0, .01, 64600).astype(np.float32)
values = {"silence": predict(model, silence, torch.device("cuda")),
          "noise": predict(model, noise, torch.device("cuda")),
          "fusion": fuse(.2, .8)}
assert all(np.isfinite(x) and 0 <= x <= 1 for x in values.values())
print(values)
