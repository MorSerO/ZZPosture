import sys, importlib, subprocess
sys.path.insert(0, "/content/max/colab")
import vm
importlib.reload(vm)
# The start command may be sent twice when the first one seems lost: never start a second trainer.
if subprocess.run(["pgrep", "-f", "--", "-m pose69 (resume|train)"], capture_output=True).returncode == 0:
    print("Training is already running; nothing started")
else:
    vm.train()
