"""Dam bao project root nam trong sys.path de test co the `import scripts.xxx` / `import src.xxx`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
