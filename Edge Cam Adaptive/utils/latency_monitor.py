import time
import numpy as np # [RED] numpy (docs: https://numpy.org/doc/)


class LatencyMonitor:
    def __init__(self, alpha=0.3):
        self.alpha = alpha
        self.ewma = None
        self.hist = []
        self.t0 = None


    def tick(self):
        self.t0 = time.perf_counter() # [RED] time.perf_counter (Py stdlib)


    def tock(self):
        dt_ms = (time.perf_counter() - self.t0) * 1000.0
        self.hist.append(dt_ms)
        self.ewma = dt_ms if self.ewma is None else self.alpha*dt_ms + (1-self.alpha)*self.ewma
        return dt_ms, self.ewma


    def p99(self):
        if not self.hist: return None
        return float(np.percentile(self.hist, 99))