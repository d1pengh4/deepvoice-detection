"""Stop only the active LOFO worker while preserving its Colab VM/cache."""
import os
import signal
import subprocess

needle = "/content/scripts/colab_finetune_v4_lofo.py"
stopped = []
for line in subprocess.check_output(["ps", "-eo", "pid=,args="], text=True).splitlines():
    pid_text, _, command = line.strip().partition(" ")
    if needle in command and int(pid_text) != os.getpid():
        os.kill(int(pid_text), signal.SIGTERM)
        stopped.append(int(pid_text))
print({"stopped": stopped})
