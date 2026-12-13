"""Build the CPU libraries for the simulator tests, entry checks and lot study."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/"src"
BUILD = ROOT/"build"


def build():
    targets = {"ledger_kernel.cu": BUILD/"ledger_features.so",
               "ledger_v2.cu": SRC/"ledger_v2.so",
               "sp_tree_v2.cpp": BUILD/"sp_tree_v2.so",
               "replacement_tree.cpp": BUILD/"replacement_tree.so",
               "hetero_tree.cpp": BUILD/"hetero_tree.so"}
    BUILD.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as scratch:
        for source, target in targets.items():
            obj = Path(scratch)/target.name
            subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-fPIC",
                            "-shared", "-x", "c++", SRC/source, "-o", obj], check=True)
        for target in targets.values():
            (Path(scratch)/target.name).replace(target)
            print("Built", target.relative_to(ROOT))


if __name__ == "__main__":
    build()
