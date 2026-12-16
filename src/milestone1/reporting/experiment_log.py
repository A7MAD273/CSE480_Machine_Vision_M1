"""Append-only experiment log: results/milestone1/metrics/experiment_log.jsonl.
docs/milestone1/experiment_log.md is regenerated from it, so every number in the docs
comes from an actual run."""
import json
import platform
import time

from src import config

LOG = config.METRICS_DIR / "experiment_log.jsonl"


def log(stage, what, **data):
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "stage": stage, "what": what, **data}
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=config._default) + "\n")
    print(f"[{stage}] {what}", {k: v for k, v in data.items() if not isinstance(v, (list, dict))})


def read():
    if not LOG.exists():
        return []
    return [json.loads(l) for l in open(LOG, encoding="utf-8") if l.strip()]


def hardware():
    import os
    import numpy as np
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "processor": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
            "numpy": np.__version__}
    try:
        import psutil
        info["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:
        pass
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    info["cpu_model"] = line.split(":", 1)[1].strip(); break
    except Exception:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU only)"
    except Exception:
        info["gpu"] = "unknown"
    return info
