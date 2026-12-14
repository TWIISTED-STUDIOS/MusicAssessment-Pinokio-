"""Local inference. Audio always enters the timeline at decoded sample zero."""
from pathlib import Path
import os, re, json, gc, subprocess, hashlib, shutil, urllib.request, time
import numpy as np
import scipy.signal as sig
import soundfile as sf
import imageio_ffmpeg

ROOT=Path(__file__).resolve().parent
DATA=ROOT.parent/'data'
MODELS=DATA/'models'
SR=48000
SOURCES=['vocals','drums','bass','other']
WEIGHTS={
 'singing.pt':('https://raw.githubusercontent.com/schufo/lyrics-aligner/72be8a14b9126c201e0b8920513764c44ccd3f9e/model_parameters.pth','cf907661b6e3c477b24cf61f0bdf2a08aa1cfdc1e326f112861559a81785469e'),
 'phones.pt':('https://huggingface.co/charsiu/en_w2v2_tiny_fc_10ms/resolve/8272e6ec07582696d212c2b15bdd271c92ae64ee/pytorch_model.bin','a5b59d8cc3c548382dbc38c48d537b0bb520b9a67d2fafef2afee7740f9ce0c7'),
 'english-g2p.whl':('https://files.pythonhosted.org/packages/d7/d9/b77dc634a7a0c0c97716ba97dd0a28cbfa6267c96f359c4f27ed71cbd284/g2p_en-2.1.0-py3-none-any.whl','2a7aabf1fc7f270fcc3349881407988c9245173c2413debbe5432f4a4f31319f'),
 'english-ctc.pt':('https://download.pytorch.org/torchaudio/models/wav2vec2_fairseq_base_ls960_asr_ls960.pth','488fd4f16de84438ffc945334278c1b9fb9b7159a806c1080b16111a958c945d'),
 'camp.onnx':('https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx','e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25'),
 'demucs.th':('https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th','8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4'),
 'final0.ckpt':('https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt','8c328b45f59d8dd3dff219253ff6a8d6482be57d0133a29140e2febbf8eb8331')}
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def weight(name, progress=print):
    MODELS.mkdir(exist_ok=True,parents=True)
    url,sha=WEIGHTS[name]
    dst=MODELS/name
    if dst.exists() and digest(dst)==sha:return dst
    progress('Downloading '+name)
    temp=dst.with_suffix('.partial')
    with urllib.request.urlopen(url,timeout=90) as response,temp.open('wb') as f:
        from tqdm import tqdm
        total=int(response.headers.get('Content-Length') or 0) or None
        with tqdm(total=total,unit='B',unit_scale=True,mininterval=1) as bar:
            while chunk:=response.read(1024*1024):
                f.write(chunk)
                bar.update(len(chunk))
    if digest(temp)!=sha:raise ValueError('Weight verification failed for '+name+'. Retry the download.')
    temp.replace(dst)
    return dst

def write_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    tmp.replace(path)

def decode(folder):
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-nostdin','-v','error','-y','-protocol_whitelist','file,pipe',
         '-i',str(folder/'source'),'-map','0:a:0','-vn','-ac','2','-ar',str(SR),'-t','901','-c:a','pcm_f32le',str(folder/'mix.wav')]
    run=subprocess.run(cmd,capture_output=True,timeout=240)
    if run.returncode:raise ValueError('Could not decode this audio. Try WAV, FLAC or MP3.')
    info=sf.info(folder/'mix.wav')
    if not 2<=info.duration<=900:raise ValueError('Choose a track between 2 seconds and 15 minutes.')
    x=sf.read(folder/'mix.wav',dtype='float32')[0]
    if not np.isfinite(x).all() or abs(x).max()<1e-6:raise ValueError('No usable audio detected.')
    return x

def separate(folder,x,device,progress):
    import torch
    from demucs.apply import apply_model
    from demucs.states import load_model
    path=weight('demucs.th',progress)
    model=load_model(path).eval()
    t=torch.from_numpy(sig.resample_poly(x,147,160,axis=0).T.copy())
    ref=t.mean(0)
    scale=ref.std().clamp_min(1e-6)
    progress('Separating vocals, drums, bass and other')
    with torch.inference_mode():
        y=apply_model(model,((t-ref.mean())/scale)[None],shifts=0,overlap=.25,device=device,progress=True)[0].cpu()*scale+ref.mean()
    residual=x.copy()
    for name,z in zip(model.sources,y):
        if name=='other':continue
        data=sig.resample_poly(z.numpy().T,160,147,axis=0)[:len(x)]
        residual-=data
        sf.write(folder/(name+'.wav'),data,SR,subtype='FLOAT')
    sf.write(folder/'other.wav',residual,SR,subtype='FLOAT')

def pulse(mono,device,progress):
    from beat_this.inference import Audio2Beats
    path=weight('final0.ckpt',progress)
    progress('Tracking beats and downbeats')
    b,d=Audio2Beats(str(path),device=device)(mono,SR)
    return [round(float(t),3) for t in b if 0<=t<len(mono)/SR],[round(float(t),3) for t in d if 0<=t<len(mono)/SR]

def whisper_pass(model,audio,progress,label,**options):
    # Count actual decoder work without splitting phrases or patching Whisper.
    count=0
    def tick(module,args,output):
        nonlocal count
        count+=1
        if count==1 or count%25==0:
            progress(f'{label} · {str(model.device).upper()} · decoder step {count}')
    hook=model.decoder.register_forward_hook(tick)
    try:return model.transcribe(audio,**options)
    finally:hook.remove()

def transcribe(folder,model_name,device,progress,fast=False):
    import whisper
    progress('Loading Whisper '+model_name+' · first use downloads weights')
    MODELS.mkdir(parents=True,exist_ok=True)
    model=whisper.load_model(model_name,device=device,download_root=str(MODELS))
    path=folder/'vocals.wav'
    audio=sf.read(path if path.exists() else folder/'mix.wav',dtype='float32')[0].mean(1)
    progress('Transcribing lyrics and estimating word times')
    opts=dict(word_timestamps=not fast,condition_on_previous_text=False,fp16=device=='cuda',
              verbose=False,temperature=0.0,language='en' if fast or model_name.endswith('.en') else None)
    def suspect(s):
        return s['end']-s['start']>14 or s.get('compression_ratio',0)>3.2 or len(s['text'])>175
    def run(y,start=0,retry=True):
        label='Transcribing' if retry else f'Rechecking {start:.1f}s'
        result=whisper_pass(model,y,progress,label+' · '+model_name,**opts)
        cues=[]
        for seg in result['segments']:
            a=round(start+seg['start'],3);b=round(start+seg['end'],3)
            if b<=a or not seg['text'].strip():continue
            if suspect(seg):
                if retry:
                    progress(f'Rechecking lyrics at {a:.1f}s')
                    mix=sf.read(folder/'mix.wav',start=round(a*SR),stop=round(b*SR),dtype='float32')[0].mean(1)
                    for j in range(0,len(mix),10*SR):
                        piece=mix[j:j+10*SR]
                        if len(piece)<SR*.35:continue
                        cues.extend(run(sig.resample_poly(piece,1,3),a+j/SR,False))
                else:cues.append(dict(start=a,end=b,text='[Review audio]',words=[]))
                continue
            words=[dict(text=w['word'].strip(),start=round(start+w['start'],3),end=round(start+w['end'],3)) for w in seg.get('words',[]) if w['end']>w['start']]
            cues.append(dict(start=a,end=b,text=seg['text'].strip(),words=words))
        return cues
    cues=run(sig.resample_poly(audio,1,3))
    return cues

def db(x):
    return np.round(10*np.log10(np.maximum(x,1e-10)),2)

def captions(text):
    def seconds(t):
        parts=t.replace(',','.').split(':')
        return round(sum(float(n)*60**i for i,n in enumerate(reversed(parts))),3)
    lines=text.replace('\r','').strip().split('\n')
    cues=[]
    for i,line in enumerate(lines):
        match=re.match(r'\s*([\d.,:]+)\s*-->\s*([\d.,:]+)',line)
        if not match:continue
        words=[]
        for t in lines[i+1:]:
            if not t.strip() or '-->' in t:break
            words.append(re.sub('<[^>]+>','',t.strip()))
        if words:cues.append(dict(start=seconds(match[1]),end=seconds(match[2]),text=' '.join(words)))
    if any(not 0<=r["start"]<r["end"]<=901 for r in cues):raise ValueError("Invalid caption range")
    cues.sort(key=lambda row:row["start"])
    if not cues:raise ValueError('No timed captions found. Choose a valid VTT or SRT file.')
    return cues

def track_features(x,label):
    y=x.mean(1)
    # About 90 waveform columns per second. Keep peaks visible when zoomed out.
    peaks=np.abs(y[:len(y)//512*512].reshape(-1,512)).max(1)
    peaks=np.rint(peaks/max(.0001,peaks.max())*255).astype('uint8').tolist()
    level=db(np.add.reduceat(y*y,np.arange(0,len(y),4800))/4800).tolist()
    hits=[]
    for lo,hi,kind in [(32,115,'Kick'),(1050,5300,'Bright hit')] if label in ['mix','drums'] else [(32,150,'Bass')] if label=='bass' else []:
        z=sig.sosfilt(sig.butter(3,[lo,hi],fs=SR,btype='band',output='sos').astype('float32'),y)
        env=np.sqrt(np.mean(z[:len(z)//480*480].reshape(-1,480)**2,1))
        scale=np.percentile(env,99)
        if scale<1e-4:continue
        for i in sig.find_peaks(env,distance=14,prominence=.28*scale,height=.43*scale)[0]:
            hits.append(dict(time=round(i*.01,3),kind=kind,strength=round(float(env[i]/scale),2)))
    return dict(peaks=peaks,levels=level),hits

NOTES='C C# D D# E F F# G G# A A# B'.split()
def harmony(mono,beats):
    # Place local spectral maxima into octave-independent pitch classes.
    y=sig.resample_poly(mono,1,8)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,1024),2048)[::600]
    chroma=np.zeros((len(frames),12))
    for i in range(0,len(frames),240):
        mag=abs(np.fft.rfft(frames[i:i+240]*np.hanning(2048),4096))[:,:1100]
        rows,bins=np.where((mag[:,1:-1]>mag[:,:-2])&(mag[:,1:-1]>mag[:,2:])&(mag[:,1:-1]>.05*mag.max(1)[:,None]))
        bins+=1
        keep=bins>32
        bins,rows=bins[keep],rows[keep]
        pc=np.rint(69+12*np.log2(bins*6000/4096/440)).astype(int)%12
        np.add.at(chroma,(rows+i,pc),mag[rows,bins]**.65)
    total=chroma.sum(0)
    profiles=[[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],
              [6.33,2.68,3.52,5.38,2.6,3.53,2.54,4.75,3.98,2.69,3.34,3.17]]
    key='Unknown'
    if total.std()>1e-6:
        key=max((np.corrcoef(total,np.roll(p,j))[0,1],n+mode) for p,mode in zip(profiles,[' major',' minor']) for j,n in enumerate(NOTES))[1]
    cuts=beats[::2] if len(beats)>3 else np.arange(0,len(mono)/SR,1).tolist()
    # Weak keys and borrowed chords still have to be explainable by the audio.
    prior=set()
    if key!='Unknown':
        tonic=NOTES.index(key.split()[0])
        scale=[(0,3),(3,4),(5,3),(7,4),(8,4),(10,4)] if key.endswith('minor') else [(0,4),(2,3),(4,3),(5,4),(7,4),(9,3)]
        prior={((tonic+root)%12,k) for root,k in scale}
    chords=[]
    for a,b in zip(cuts,cuts[1:]+[len(mono)/SR]):
        c=chroma[round(a*10):max(round(a*10)+1,round(b*10))].sum(0)
        score,name=max((float(c[j]+.85*c[(j+k)%12]+.85*c[(j+7)%12]+(.12*c.sum() if (j,k) in prior else 0)),n+typ) for j,n in enumerate(NOTES) for k,typ in [(3,'m'),(4,'')])
        chords.append(dict(start=a,end=round(b,3),label=name if score>.001 else 'N'))
    return key,chords,chroma

def sections(tracks,chroma,down,duration):
    from scipy.ndimage import uniform_filter1d
    n=min(len(chroma),len(tracks['mix']['levels']))
    x=np.column_stack([np.clip(t['levels'][:n],-55,0) for t in tracks.values()]+[chroma[:n]])
    x=(x-x.mean(0))/(x.std(0)+.001)
    sm=uniform_filter1d(x,40,axis=0)
    diff=np.linalg.norm(np.roll(sm,20,0)-np.roll(sm,-20,0),axis=1)
    diff[:48]=0;diff[-48:]=0
    cuts=[0.]
    for i in sig.find_peaks(diff,distance=54,prominence=max(.5,np.percentile(diff,75)*.36))[0]:
        t=i/10
        if down and abs(min(down,key=lambda a:abs(a-t))-t)<1.1:t=min(down,key=lambda a:abs(a-t))
        if t-cuts[-1]>5 and duration-t>4:cuts.append(t)
    if 'vocals' in tracks:
        v=np.array(tracks['vocals']['levels'])
        quiet=v<max(-50,np.percentile(v,90)-15)
        edges=np.flatnonzero(np.diff(np.r_[0,quiet,0]))
        for start,end in edges.reshape(-1,2):
            if end-start<28:continue
            for t in [start/10,end/10]:
                if t<duration-2 and min(abs(t-c) for c in cuts)>2.5:cuts.append(float(t))
        cuts.sort()
    out=[]
    for i,(a,b) in enumerate(zip(cuts,cuts[1:]+[duration])):
        def level(k):return float(db(np.mean(10**(np.array(tracks[k]['levels'][round(a*10):round(b*10)])/10))))
        e=level('mix')
        label='Passage '+str(i+1)
        if 'vocals' in tracks:
            if level('vocals')<e-18:label='Instrumental'
            elif level('drums')<e-11:label='Break'
            elif e>np.percentile(tracks['mix']['levels'],60):label='High energy'
            else:label='Vocal'
        out.append(dict(start=a,end=b,label=label))
    return out

def voices(y,cues,count,encoder=None):
    import parselmouth
    from scipy.fft import dct
    from scipy.cluster.vq import kmeans2
    y=sig.resample_poly(y,1,3)
    pitch=parselmouth.Sound(y,16000).to_pitch_ac(time_step=.02,pitch_floor=72,pitch_ceiling=730,silence_threshold=.045)
    hz=pitch.selected_array['frequency'];ts=pitch.xs()
    features=[];valid=[]
    for c in cues:
        a,b=c['start'],c['end']
        v=hz[(ts>=a)&(ts<b)&(hz>0)]
        c['role']='Unassigned'
        if len(v)<6:continue
        c['medianHz']=round(float(np.median(v)),1)
        z=y[round(a*16000):round(b*16000)]
        if len(z)<512:continue
        f,psd=sig.welch(z,16000,nperseg=512)
        spec=np.log(1e-10+np.array([psd[(f>=l)&(f<h)].mean() for l,h in zip(np.geomspace(90,7500,15)[:-1],np.geomspace(90,7500,15)[1:])]))
        features.append([np.log2(np.median(v)),*dct(spec,norm='ortho')[1:7]])
        if encoder is not None:
            speaker=encoder(z)
            features[-1]=speaker
        valid.append(c)
    if count and len(valid)>=count:
        x=np.asarray(features)
        if encoder is None:
            x=(x-x.mean(0))/(x.std(0)+1e-7);x[:,0]*=2
        if count==1:labels=np.zeros(len(x),dtype=int)
        else:
            # Prefer longer, voiced examples when fitting speaker centroids.
            reliable=np.array([c['end']-c['start']>=1.15 for c in valid])
            fit=x[reliable] if encoder is not None and reliable.sum()>=count*3 else x
            def cluster(seed):
                centers,_=kmeans2(fit,count,minit='++',seed=seed,iter=20)
                distances=np.linalg.norm(fit[:,None,:]-centers[None,:,:],axis=2)
                return float(np.sum(distances.min(1)**2)),centers
            _,best=min((cluster(seed) for seed in (17,23,37,59)),key=lambda r:r[0])
            labels=np.argmin(np.linalg.norm(x[:,None,:]-best[None,:,:],axis=2),axis=1)
        centers=np.array([x[labels==i].mean(0) if np.any(labels==i) else np.zeros(x.shape[1]) for i in range(count)])
        for c,label,feature in zip(valid,labels,x):
            c['role']='Voice '+chr(65+label)
            if count>1:
                distances=np.sort(np.linalg.norm(centers-feature,axis=1))
                c['voiceMargin']=round(float((distances[1]-distances[0])/max(1e-8,distances[1])),3)
    return [[round(float(a),3),round(float(b),1)] for a,b in zip(ts,hz) if b>0]

def speaker_encoder(progress):
    import onnxruntime as ort,torch,torchaudio
    opt=ort.SessionOptions();opt.intra_op_num_threads=2
    session=ort.InferenceSession(str(weight('camp.onnx',progress)),opt,providers=['CPUExecutionProvider'])
    def encode(z):
        z=z[:96000]
        if len(z)<16000:z=np.tile(z,1+16000//len(z))[:16000]
        fb=torchaudio.compliance.kaldi.fbank(torch.from_numpy(z)[None],num_mel_bins=80,sample_frequency=16000,dither=0)
        data=(fb-fb.mean(0))[None].numpy()
        vec=session.run(None,{session.get_inputs()[0].name:data})[0].flatten()
        return vec/max(np.linalg.norm(vec),1e-8)
    return encode

def analyse(folder,title,full,model,device,count,meter,progress,fast=False):
    import torch
    progress('Decoding audio')
    x=decode(folder)
    duration=round(len(x)/SR,3)
    mono=x.mean(1)
    errors=[]
    def release():
        gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    def attempt(fn,default):
        for where in ([device,'cpu'] if device=='cuda' else ['cpu']):
            try:return fn(where)
            except Exception as e:
                errors.append(f'{where} · {type(e).__name__} · {str(e)[:300]}')
                print(errors[-1],flush=True)
            release()
            if where=='cuda':progress('Retrying on CPU')
        return default
    beats,raw=attempt(lambda d:pulse(mono,d,progress),([],[]))
    release()
    down=raw
    if raw and meter:
        phase=np.bincount([int(np.argmin(np.abs(np.asarray(beats)-a)))%meter for a in raw]).argmax() if beats else 0
        down=beats[phase::meter]
    if full:
        attempt(lambda d:separate(folder,x,d,progress),None)
        release()
    stems=full and all((folder/(s+'.wav')).exists() for s in SOURCES)
    tracks={};hits=[]
    for k in ['mix']+(SOURCES if stems else []):
        progress('Measuring '+k)
        z=x if k=='mix' else sf.read(folder/(k+'.wav'),dtype='float32')[0]
        tracks[k],h=track_features(z,k)
        if k!='mix' or not stems:hits+=h
    del z
    progress('Estimating key, chords and section changes')
    harm=mono
    if stems:
        harm=sum(sf.read(folder/(k+'.wav'),dtype='float32')[0].mean(1) for k in ['bass','other'])
    key,chords,chroma=harmony(harm,beats)
    secs=sections(tracks,chroma,down,duration)
    sub=folder/'captions.txt'
    cues=[]
    if sub.exists():cues=captions(sub.read_text('utf-8-sig'))
    elif model!='off':
        cues=attempt(lambda d:transcribe(folder,model,d,progress,fast),[])
        release()
    cues=[c for c in cues if 0<=c['start']<min(c['end'],duration)]
    for c in cues:c['end']=min(c['end'],duration)
    progress('Measuring pitch and comparing voices')
    y=sf.read(folder/'vocals.wav',dtype='float32')[0].mean(1) if stems else mono
    enc=None
    if cues and count>1 and stems:
        try:enc=speaker_encoder(progress)
        except Exception as e:errors.append('Speaker model unavailable. Using pitch and spectral features. '+str(e)[:180])
    pitch=voices(y,cues,count,enc)
    progress('Measuring loudness')
    ff=subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-i',str(folder/'mix.wav'),'-af','ebur128=peak=true','-f','null','-'],capture_output=True)
    report=ff.stderr.decode(errors='replace').split('Summary:')[-1]
    def number(regex):
        m=re.search(regex,report)
        return float(m[1]) if m else None
    bpm=round(60/float(np.median(np.diff(beats))),1) if len(beats)>1 else None
    if len(beats)>9:bpm=round(480/float(np.median(np.array(beats[8:])-beats[:-8])),1)
    return dict(grouping="CAMPPlus" if enc else "Pitch and spectrum",title=title,duration=duration,device=device,bpm=bpm,key=key,meter=meter,
        lufs=number(r'I:\s*([-\d.]+) LUFS'),lra=number(r'LRA:\s*([\d.]+)'),truePeak=number(r'Peak:\s*([-\d.]+)'),
        rms=float(db(np.mean(x*x))),correlation=round(float(np.corrcoef(x.T)[0,1]),4) if min(x.std(0))>0 else None,
        tracks=tracks,beats=beats,downbeats=down,rawDownbeats=raw,chords=chords,sections=secs,pitch=pitch,cues=cues,
        events=sorted(hits,key=lambda a:a['time']),errors=errors,transcript='Imported' if sub.exists() else model)
