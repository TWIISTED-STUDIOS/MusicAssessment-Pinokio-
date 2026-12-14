"""Optional local NVIDIA utilisation samples and per-run PyTorch allocation peak."""
import os,shutil,subprocess,threading,time
import torch

class Run:
    def __init__(self,device,task):
        self.start=time.monotonic()
        self.info=dict(task=task,device=device,release='6.2')
        self.samples=[]
        self.stop=threading.Event()
        if device!='cuda':return
        self.info['gpu']=torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
        tool=os.path.join(os.environ.get('SystemRoot','C:\\Windows'),'System32','nvidia-smi.exe') if os.name=='nt' else shutil.which('nvidia-smi')
        if tool and os.path.isfile(tool):
            gpu=str(getattr(torch.cuda.get_device_properties(0),'uuid',None) or '0')
            if gpu!='0' and not gpu.startswith('GPU-'):gpu='GPU-'+gpu
            threading.Thread(target=self.sample,args=(tool,gpu),daemon=True).start()

    def sample(self,tool,gpu):
        while not self.stop.is_set():
            try:
                data=subprocess.check_output([tool,'-i',gpu,'--query-gpu=utilization.gpu','--format=csv,noheader,nounits'],
                    timeout=3,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                value=int(data.strip())
                if 0<=value<=100:self.samples.append(value)
            except (OSError,ValueError,subprocess.SubprocessError):return
            self.stop.wait(3)

    def finish(self):
        self.stop.set()
        info=self.info
        info['seconds']=round(time.monotonic()-self.start,2)
        if info['device']=='cuda':
            info['peakTorchMiB']=round(torch.cuda.max_memory_allocated()/1048576)
            samples=list(self.samples)
            info['samples']=len(samples)
            if samples:info.update(meanGpuPercent=round(sum(samples)/len(samples),1),peakGpuPercent=max(samples))
        return info
