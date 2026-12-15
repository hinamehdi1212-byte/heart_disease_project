# main.py
# Run this file to do everything: clean -> train -> evaluate

import subprocess
import sys
import os

src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")

for script in ["clean_data.py", "train_model.py", "evaluate_model.py"]:
    print("\n========== Running", script, "==========")
    result = subprocess.run([sys.executable, script], cwd=src)
    if result.returncode != 0:
        print("Stopped because", script, "had an error.")
        break

print("\nAll done! Check the data, model and figures folders.")
