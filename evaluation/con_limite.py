"""Esegue uno script (per esempio quelli di valutazione upstream) con il limite di memoria GPU di common/gpu.py.
Uso: python evaluation/con_limite.py <script.py> [argomenti...]   (stesso comportamento di `python <script.py> ...`)."""
import importlib.util
import os
import runpy
import sys

_qui = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("ncm_gpu", os.path.join(os.path.dirname(_qui), "common", "gpu.py"))
gpu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpu)
gpu.applica()
script = os.path.abspath(sys.argv[1])
sys.argv = sys.argv[1:]
sys.path[0] = os.path.dirname(script)      # come con `python script.py`
runpy.run_path(script, run_name="__main__")
