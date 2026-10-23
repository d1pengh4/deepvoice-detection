"""Read-only inventory for an unexpected/shared Colab runtime."""
from pathlib import Path
import subprocess

print("files")
for path in sorted(Path("/content").glob("*")):
    try:
        print(path, path.stat().st_size)
    except OSError:
        pass
print("processes")
print(subprocess.run(["ps", "-eo", "pid=,etime=,args="],
                     capture_output=True, text=True).stdout[-8000:])
print("gpu")
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout[-4000:])
