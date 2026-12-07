from threading import Lock
from time import monotonic

import psutil
import pynvml


class SystemResources:
    def __init__(self):
        self.lock = Lock()
        self.cached = None
        self.expires_at = 0.0
        try:
            pynvml.nvmlInit()
        except pynvml.NVMLError:
            self.nvml_ready = False
        else:
            self.nvml_ready = True

    def close(self):
        if self.nvml_ready:
            try:
                pynvml.nvmlShutdown()
            except pynvml.NVMLError:
                pass
            self.nvml_ready = False

    def gpu_percent(self):
        if not self.nvml_ready:
            return None
        try:
            count = pynvml.nvmlDeviceGetCount()
        except pynvml.NVMLError:
            return None
        readings = []
        for index in range(count):
            try:
                device = pynvml.nvmlDeviceGetHandleByIndex(index)
                readings.append(pynvml.nvmlDeviceGetUtilizationRates(device).gpu)
            except pynvml.NVMLError:
                continue
        return max(readings, default=None)

    def sample(self):
        # Share a short sample across browsers instead of measuring per request.
        with self.lock:
            if self.cached is None or monotonic() >= self.expires_at:
                self.cached = {
                    "cpu_percent": psutil.cpu_percent(interval=0.1),
                    "ram_percent": psutil.virtual_memory().percent,
                    "gpu_percent": self.gpu_percent(),
                }
                self.expires_at = monotonic() + 3
            return self.cached
