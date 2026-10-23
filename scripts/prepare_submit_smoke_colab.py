from pathlib import Path
import shutil

root = Path("/content/submit_smoke")
(root / "model/lofo_xlsr300m").mkdir(parents=True, exist_ok=True)
shutil.copy2("/content/lofo_detector.py", root / "lofo_detector.py")
shutil.copy2("/content/lofo_config.json", root / "model/lofo_xlsr300m/config.json")
shutil.copy2("/content/hardgate_v4_lofo/epoch_0.pt", root / "model/lofo_epoch_0.pt")
print("prepared", root)
