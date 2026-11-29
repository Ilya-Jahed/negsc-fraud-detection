"""Phase timing, allocator peaks, and optional process VRAM samples."""
from contextlib import contextmanager
import os, subprocess, threading, time
import torch

class Profile:
    def __init__(self,device):
        self.device=torch.device(device);self.phases=[];self.samples=[];self.stop=threading.Event();self.started=time.perf_counter()
        self.hardware={'device':str(self.device),'pid':os.getpid()}
        if self.device.type=='cuda':
            free,total=torch.cuda.mem_get_info(self.device)
            self.hardware.update(name=torch.cuda.get_device_name(self.device),visible_total_bytes=total,initial_free_bytes=free)
            self.thread=threading.Thread(target=self._sample,daemon=True);self.thread.start()
        else:self.thread=None
    def _sample(self):
        while not self.stop.is_set():
            try:
                p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
                for line in p.stdout.splitlines():
                    parts=[x.strip() for x in line.split(',')]
                    if len(parts)==2 and parts[0]==str(os.getpid()):
                        try:self.samples.append({'elapsed_seconds':time.perf_counter()-self.started,'process_used_mib':float(parts[1])})
                        except ValueError:pass
            except (OSError,subprocess.TimeoutExpired):pass
            self.stop.wait(1.)
    @contextmanager
    def phase(self,name):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device);torch.cuda.reset_peak_memory_stats(self.device)
        start=time.perf_counter()
        try:yield
        finally:
            row={'name':name,'wall_seconds':time.perf_counter()-start,'peak_gpu_allocated_bytes':None,'peak_gpu_reserved_bytes':None}
            if self.device.type=='cuda':
                torch.cuda.synchronize(self.device)
                row.update(wall_seconds=time.perf_counter()-start,
                    peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(self.device),peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(self.device))
            self.phases.append(row)
    def finish(self):
        self.stop.set()
        if self.thread:self.thread.join(timeout=4)
        return {'hardware':self.hardware,'wall_seconds':time.perf_counter()-self.started,'phases':self.phases,
            'peak_gpu_allocated_bytes':max((x['peak_gpu_allocated_bytes'] or 0 for x in self.phases),default=0) if self.device.type=='cuda' else None,
            'peak_gpu_reserved_bytes':max((x['peak_gpu_reserved_bytes'] or 0 for x in self.phases),default=0) if self.device.type=='cuda' else None,
            'driver_sampled_process_peak_mib':max((x['process_used_mib'] for x in self.samples),default=None),
            'driver_samples':self.samples,'driver_note':'Optional process samples can miss short peaks or be unavailable under MIG. Torch peaks are measured per phase; no parent-card 80GB capacity claim.'}
