"""Build optional packing kernels for the enhanced strategies with GCC."""
from pathlib import Path
import subprocess
import sys


if __name__ == "__main__":
    src = Path(__file__).resolve().parent / "src"
    windows = sys.platform == "win32"
    library = src / ("_packing.dll" if windows else "_packing.so")
    flags = ["-static"] if windows else ["-fPIC"]
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-shared", *flags,
                    str(src / "packing.cpp"), "-o", str(library)], check=True)
    print(library)
