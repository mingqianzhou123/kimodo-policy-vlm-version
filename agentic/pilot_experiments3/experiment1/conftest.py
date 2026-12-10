"""Make the shared package, the shared scripts and experiment 3-5's scripts (which this experiment reuses) importable."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
AGENTIC = HERE.parents[1]
PILOTS2 = AGENTIC/'pilot_experiments2'
for path in (AGENTIC.parent, AGENTIC, AGENTIC/'scripts', PILOTS2/'experiment3', PILOTS2/'experiment4',
             PILOTS2/'experiment5', HERE):
    sys.path.insert(0, str(path))
