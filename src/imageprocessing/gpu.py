"""WSL-only CUDA workaround. Call `fix_wsl_cuda()` BEFORE importing torch / ultralytics.

The Linux NVIDIA driver packages installed inside this WSL distro (550.x) shadow the PTX JIT library shipped with the
Windows driver, and torch aborts with "free(): invalid pointer" as soon as CUDA starts. Loading the Windows driver's
own library first fixes it. Does nothing outside WSL.
"""
import ctypes
import glob
import os
from pathlib import Path


def fix_wsl_cuda():
    libs = sorted(glob.glob("/usr/lib/wsl/drivers/*/libnvidia-ptxjitcompiler.so.1"), key=os.path.getmtime)
    if not libs:
        return False
    ctypes.CDLL(libs[-1], mode=ctypes.RTLD_GLOBAL)  # this process
    extra = f"{Path(libs[-1]).parent}:/usr/lib/wsl/lib"  # child processes (data-loader workers)
    old = os.environ.get("LD_LIBRARY_PATH", "")
    if extra not in old:
        os.environ["LD_LIBRARY_PATH"] = f"{extra}:{old}" if old else extra
    return True
