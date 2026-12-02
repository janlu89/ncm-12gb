"""Limite di memoria della scheda video per i processi NCM (2026-11-27).

La GPU può essere condivisa con altri lavori. Il limite si legge, in ordine, dalla variabile d'ambiente
NCM_GPU_MEM_GB oppure da `gpu_mem_gb` in configs/locale.yaml (impostazioni di questo PC). È il totale che il processo
può occupare come lo vede nvidia-smi: memoria gestita da PyTorch + contesto CUDA (stimato CONTESTO_GB).
Senza limite impostato non cambia nulla.
`eval_batch_max` (stesso file o NCM_EVAL_BATCH) abbassa il batch della valutazione dentro il training: la loss di
validazione non cambia, cambia solo la memoria usata (con batch 64 la valutazione arrivava a 7,0 GB contro i 5,8 del training).
Questo file non importa nulla dal progetto: si può caricare anche da solo (evaluation/con_limite.py).
"""
import os

CONTESTO_GB = 0.6
_QUI = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _locale():
    p = os.path.join(_QUI, "configs", "locale.yaml")
    if not os.path.exists(p):
        return {}
    try:
        import yaml
        return yaml.safe_load(open(p, encoding="utf-8")) or {}
    except Exception:
        return {}


def limite_gb():
    v = os.environ.get("NCM_GPU_MEM_GB") or _locale().get("gpu_mem_gb")
    return float(v) if v else None


def eval_batch_max():
    v = os.environ.get("NCM_EVAL_BATCH") or _locale().get("eval_batch_max")
    return int(v) if v else None


def applica(verbose=True):
    """Imposta il tetto alla memoria che PyTorch può riservare in questo processo. Idempotente."""
    gb = limite_gb()
    if not gb:
        return None
    import torch
    if not torch.cuda.is_available():
        return None
    tot = torch.cuda.get_device_properties(0).total_memory
    frac = max(0.05, min(1.0, (gb - CONTESTO_GB) * 1024 ** 3 / tot))
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    if verbose:
        print(f"[gpu] limite di memoria: {gb:.1f} GB in tutto ({gb - CONTESTO_GB:.1f} GB per PyTorch)", flush=True)
    return gb
