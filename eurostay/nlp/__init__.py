"""Step 4: natural language processing on hotel reviews."""
import os
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
