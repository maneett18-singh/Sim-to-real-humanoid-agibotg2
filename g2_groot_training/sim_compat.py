"""Load Ruckig before Kit to avoid C++ regex symbol interposition with renderer libs.

The saved Genie runtime initializes Ruckig even when replay/DP3 does not use it.
Loading after Kit caused CloudClient's regex constructor to request invalid memory.
This affects library binding only; it changes no robot limits or controller math.
"""
import os
import sys

def preload_ruckig():
    previous=sys.getdlopenflags()
    try:
        sys.setdlopenflags(os.RTLD_NOW|os.RTLD_DEEPBIND)
        import ruckig
        # Resolve constructor symbols before the renderer loads its C++ libraries.
        warmup=ruckig.Ruckig(1,1/60)
    finally:
        sys.setdlopenflags(previous)
