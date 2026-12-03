import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
# isolate the API's checkpoint DB before runway_sentinel.api is imported
os.environ.setdefault("CHECKPOINT_DB", os.path.join(tempfile.mkdtemp(), "test-checkpoints.sqlite"))
