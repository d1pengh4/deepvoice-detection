"""Keep the oldest paired-evaluation worker and stop accidental duplicates."""
import os
import signal
import subprocess

needle = "/content/scripts/colab_eval_dfa_lofo_pair.py"
pids = []
for line in subprocess.check_output(["ps", "-eo", "pid=,args="], text=True).splitlines():
    pid_text, _, command = line.strip().partition(" ")
    if needle in command and int(pid_text) != os.getpid():
        pids.append(int(pid_text))
for pid in sorted(pids)[1:]:
    os.kill(pid, signal.SIGTERM)
print({"kept": min(pids) if pids else None, "stopped": sorted(pids)[1:]})
