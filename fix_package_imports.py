#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
from datetime import datetime
import shutil

ROOT = Path.cwd()

# 1. Make lib and model explicit Python packages
for d in ["lib", "model"]:
    init_file = ROOT / d / "__init__.py"
    init_file.touch(exist_ok=True)
    print(f"[OK] touched {init_file}")

# 2. Patch train.py import path before importing lib.*
train_path = ROOT / "model" / "train.py"
backup_path = train_path.with_suffix(
    train_path.suffix + ".bak_path_" + datetime.now().strftime("%Y%m%d_%H%M%S")
)
shutil.copy2(train_path, backup_path)
print(f"[BACKUP] {train_path} -> {backup_path}")

text = train_path.read_text(encoding="utf-8")

if "from pathlib import Path" not in text:
    text = text.replace("import os\n", "import os\nfrom pathlib import Path\n")

patch = '''# Robust project-root import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

'''

marker = "from lib.utils import ("

if "PROJECT_ROOT = Path(__file__).resolve().parents[1]" not in text:
    if marker not in text:
        raise RuntimeError("Cannot find marker: from lib.utils import (")
    text = text.replace(marker, patch + marker)

train_path.write_text(text, encoding="utf-8")
print("[OK] train.py patched.")

# 3. Check import
import sys
sys.path.insert(0, str(ROOT))
import lib.utils
print("[OK] import lib.utils:", lib.utils.__file__)
