"""Keep a client attached to the running Colab session without touching training.

Prints the status file every 10 minutes and exits once the training process is no
longer running. It never starts, stops or restarts anything.
"""
import time
from pathlib import Path

STATUS = Path("/content/max_status.txt")

while True:
    text = STATUS.read_text() if STATUS.exists() else ""
    print(text.strip().replace("\n", " | ")[:300], flush=True)
    if text and "process: running" not in text:
        break
    time.sleep(600)
