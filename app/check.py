import sys
from pathlib import Path
import torch,torchaudio
from pipeline import DATA, ROOT, MODELS, WEIGHTS, weight
import fastapi,uvicorn,multipart,whisper,parselmouth,mido,onnxruntime
from pocketsphinx import Decoder
from beat_this.inference import Audio2Beats
from demucs.apply import apply_model
from demucs.states import load_model
import imageio_ffmpeg as ff
print('Python',sys.version,'| PyTorch',torch.__version__,'| CUDA runtime',torch.version.cuda)
print('FFmpeg',ff.get_ffmpeg_version())
if torch.cuda.is_available():
    print('GPU',torch.cuda.get_device_name(0),'| VRAM',round(torch.cuda.get_device_properties(0).total_memory/2**30,1),'GiB')
    print('CUDA tensor check',float((torch.ones(8,device='cuda')*2).sum()))
else:
    print('CPU mode. For RTX acceleration update your NVIDIA driver, restart Pinokio and run this check again.')
print('English dictionary',Decoder(loglevel='FATAL').lookup_word('music'))
for sub in ('projects','models'):(DATA/sub).mkdir(exist_ok=True,parents=True)
print('Local data',DATA)
if '--install' in sys.argv:
    import time
    from tqdm import tqdm
    # Use the same filenames and SHA256 values as Whisper's official cache.
    for key in ['turbo','base.en','small.en']:
        url=whisper._MODELS[key]
        WEIGHTS[url.split('/')[-1]]=(url,url.split('/')[-2])
    for name in WEIGHTS:
        for attempt in range(3):
            try:
                weight(name,lambda msg:print(msg,flush=True))
                print('Verified',name,flush=True)
                break
            except Exception as e:
                if attempt==2:raise
                print('Download interrupted. Retrying.',str(e),flush=True)
                time.sleep(4)
    (ROOT/'.installed').write_text('6.5')
print('Soundmark checks complete')
