"""Step 3: machine learning (Airbnb price prediction)."""
import os
import warnings

# Tells the parallel-processing library how many CPU cores to use; without it,
# it prints a long, harmless warning on some Windows machines.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
