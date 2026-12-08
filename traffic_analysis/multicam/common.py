import json
import threading
import time
from pathlib import Path

import numpy as np


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def timing(values):
    if not values:
        return dict(n=0, mean_s=None, p50_s=None, p95_s=None)
    return dict(n=len(values), mean_s=float(np.mean(values)),
                p50_s=float(np.percentile(values, 50)), p95_s=float(np.percentile(values, 95)))


class GPUMonitor:
    """Sample this process's NVML GPU memory, without counting other users' jobs."""
    def __init__(self):
        self.samples = []
        self.stop_event = threading.Event()

    def start(self):
        import os
        import pynvml as nv
        nv.nvmlInit()
        self.nv = nv
        self.pid = os.getpid()
        self.handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        while not self.stop_event.is_set():
            sample = {}
            for h in self.handles:
                try:
                    used = sum(p.usedGpuMemory for p in self.nv.nvmlDeviceGetComputeRunningProcesses(h)
                               if p.pid == self.pid and p.usedGpuMemory < 2**60)
                    if used:
                        sample[self.nv.nvmlDeviceGetUUID(h)] = int(used)
                except self.nv.NVMLError:
                    pass
            self.samples.append(dict(monotonic=time.perf_counter(), memory=sample))
            self.stop_event.wait(.2)

    def stop(self):
        self.stop_event.set()
        self.thread.join()
        peaks = {}
        for s in self.samples:
            for gpu, value in s['memory'].items():
                peaks[gpu] = max(value, peaks.get(gpu, 0))
        self.nv.nvmlShutdown()
        return dict(sampling_interval_s=.2, process_pid=self.pid, peak_process_bytes_by_gpu=peaks,
                    peak_process_total_bytes=max((sum(s['memory'].values()) for s in self.samples), default=0),
                    samples=self.samples)
