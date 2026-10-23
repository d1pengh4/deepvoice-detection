"""Probe the Colab runtime: GPU, torch/CUDA, and which audio/ML libs are preinstalled.
Run via:  colab run --gpu L4 scripts/colab_probe.py   (self-cleaning one-shot)."""
import importlib, platform, subprocess, sys

print("python:", sys.version.split()[0], "| platform:", platform.platform())

try:
    import torch
    print("torch:", torch.__version__, "| cuda_available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("gpu:", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        print(f"vram: {props.total_memory/1e9:.1f} GB | capability: {props.major}.{props.minor}")
except Exception as e:
    print("torch: MISSING", e)

for mod in ["transformers", "librosa", "soundfile", "torchaudio", "demucs",
            "panns_inference", "sklearn", "pandas", "numpy", "yaml"]:
    try:
        m = importlib.import_module(mod)
        print(f"  {mod:16s} {getattr(m, '__version__', '?')}")
    except Exception:
        print(f"  {mod:16s} MISSING")

# disk + a quick nvidia-smi
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
except Exception as e:
    print("nvidia-smi:", e)
print("PROBE DONE")
