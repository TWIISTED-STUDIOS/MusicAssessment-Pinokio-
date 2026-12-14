"""On-demand local Qwen3 ForcedAligner. Never send song data to a model host."""
import os,time
import numpy as np
from pipeline import WEIGHTS,weight
from timing import tokens

BASE='https://huggingface.co/Younicorn/Qwen3-ForcedAligner-0.6B-ONNX/resolve/c24fd3b7d76dbdb85bc994587b7a985ed16ba613/'
FILES={
 'tokenizer.json':'cadfb9cbd9ff8f4e309075ec6a71b063295ff796afb4b5dbc0fd2873fbb301f2',
 'audio_encoder_q8.onnx':'81fc0d63d8f855efb176d323c16b7b7e0acd85466a98f1ca9cdc22d2ff61c922',
 'embed_tokens_q8.onnx':'cac2c7b74f70ed71102b47c66ad1283f88a26752d2149da8c0502c8dea90fabd',
 'model_q4.onnx':'0a788a78cc011f777d8856cff69df6e3dc7cebc236b94168b4d1e7734416cc86'}

def windows(cues,duration):
    """Group adjacent lines so the aligner sees complete hooks and intervening words."""
    groups=[]
    current=[]
    for i,c in enumerate(cues):
        ws=c.get('words',[])
        valid=ws and len(ws)<=100 and c['end']-c['start']<26 and tokens(c['text'])==[w['text'].lower() for w in ws]
        if current and (not valid or c['start']-cues[current[-1]]['end']>1.8 or
                        c['end']-cues[current[0]]['start']>18 or
                        sum(len(cues[j]['words']) for j in current)+len(ws)>100):
            groups.append(current)
            current=[]
        if valid:current.append(i)
    if current:groups.append(current)
    for group in groups:
        i,j=group[0],group[-1]
        start,end=cues[i]['start'],cues[j]['end']
        a=cues[i-1]['end'] if i else 0
        b=cues[j+1]['start'] if j+1<len(cues) else duration
        yield group,round(max(0,start-min(.65,max(.08,(start-a)/2))),3),round(min(duration,end+min(.65,max(.08,(b-end)/2))),3)

def assets(progress):
    paths=[]
    for name,sha in FILES.items():
        key='qwen-'+name
        WEIGHTS[key]=(BASE+('onnx/' if name.endswith('.onnx') else '')+name,sha)
        for attempt in range(3):
            try:
                paths.append(str(weight(key,progress)))
                break
            except (OSError,ValueError) as e:
                if attempt==2:raise ValueError(f'Could not verify {name}. Retry Compare phrases. {e}') from e
                progress('Retrying '+name)
                time.sleep(2)
    return paths

class Aligner:
    def __init__(self,progress):
        import onnxruntime as ort
        from tokenizers import Tokenizer
        tokenizer,*graphs=assets(progress)
        self.tokenizer=Tokenizer.from_file(tokenizer)
        options=ort.SessionOptions()
        options.intra_op_num_threads=min(6,len(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else (os.cpu_count() or 2))
        options.enable_cpu_mem_arena=False
        options.add_session_config_entry("session.intra_op.allow_spinning","0")
        progress('Loading Qwen3 ForcedAligner · local CPU')
        self.encoder,self.embed,self.decoder=[ort.InferenceSession(g,options,providers=['CPUExecutionProvider']) for g in graphs]

    def fit(self,y,words):
        import torch
        from whisper.audio import log_mel_spectrogram
        if len(y)<8000 or not words or np.std(y)<.0005 or sum(map(len,words))>1000:return [None]*len(words)
        x=log_mel_spectrogram(torch.from_numpy(y),128).numpy()
        n=x.shape[1];pad=(-n)%100
        feat=np.pad(x[None],((0,0),(0,0),(0,pad)))
        mask=np.pad(np.ones((1,n),dtype=np.int64),((0,0),(0,pad)))
        audio=self.encoder.run(None,dict(input_features=feat,input_features_mask=mask))[0]
        text=''.join(w.lower()+'<timestamp><timestamp>' for w in words)
        ids=self.tokenizer.encode(text,add_special_tokens=False).ids
        if ids.count(151705)!=2*len(words):raise ValueError('Unexpected Qwen timestamp sequence.')
        ids=np.array([[151669]+[151676]*len(audio)+[151670]+ids],dtype=np.int64)
        emb=self.embed.run(None,dict(input_ids=ids))[0]
        emb[0,1:1+len(audio)]=audio
        logits=self.decoder.run(None,dict(inputs_embeds=emb,attention_mask=np.ones_like(ids),
                                         position_ids=np.arange(ids.size,dtype=np.int64)[None]))[0]
        times=logits[ids==151705].argmax(-1).reshape(-1,2)*.08
        return valid_pairs(times,len(y)/16000)

def valid_pairs(times,duration):
    # Reject collapsed or out-of-order predictions instead of fabricating timestamps.
    out=[]
    for i,(a,b) in enumerate(times):
        good=(0<=a<b<=duration+.04 and (not i or a>=times[i-1][1]-.001)
              and (i==len(times)-1 or b<=times[i+1][0]+.001))
        out.append([float(a),float(min(b,duration))] if good and a<duration else None)
    return out

def compare(folder,p,progress):
    import hashlib,json,torch
    from pipeline import sf,sig
    from neural import phonetics
    from precision import proposals
    from consensus_timing import summarize,variants,sustain
    from validation import validate_export
    start=time.monotonic()
    r=p.get('sync') or {}
    cache=folder/'sync-fits.json'
    raw=cache.read_bytes() if cache.is_file() else b''
    if (not r.get('neural') or not raw or hashlib.sha256(raw).hexdigest()!=r.get('fitHash')
            or r.get('source')!='vocals'):
        raise ValueError('Run Compare neural timing on the full project first.')
    validate_export(p)
    fits=json.loads(raw)
    y=sig.resample_poly(sf.read(folder/'vocals.wav',dtype='float32')[0].mean(1),1,3)
    aligner=Aligner(progress)
    groups=list(windows(p['cues'],p['duration']))
    by_key={(w['cue']-1,w['index']):w for w in r['words']}
    r.pop('optimisation',None)
    r.pop('listeningQueue',None)
    for w in r['words']:
        w.pop('secondOpinion',None)
        w['neural'].pop('recovered',None)
        w['neural']['qwen']=None
    for num,(group,a,b) in enumerate(groups,1):
        progress(f'Qwen3 · phrase {num} of {len(groups)}')
        keys=[(i,j) for i in group for j in range(len(p['cues'][i]['words']))]
        pairs=aligner.fit(y[round(a*16000):round(b*16000)],[by_key[k]['text'] for k in keys])
        for key,pair in zip(keys,pairs):
            if pair:
                result=[round(a+t,3) for t in pair]
                if 0<=result[0]<result[1]<=p['duration']:by_key[key]['neural']['qwen']=result
    del aligner
    if not any(w['neural']['qwen'] for w in r['words']):
        raise ValueError('No usable phrase timings. Check the English text and vocal track.')
    device='cuda' if p.get('device')=='cuda' and torch.cuda.is_available() else 'cpu'
    with torch.inference_mode():pred=phonetics(y,device,progress)
    for (i,j),w in by_key.items():
        ws=p['cues'][i]['words']
        n=w['neural']
        n['variant']=variants(pred,ws[j],[f[j] for f in fits[i] if len(f)==len(ws)])
        n['sustain']=sustain(pred,w)
    summarize(r)
    r['proposals']=proposals(p,r,fits,y)
    r['neural']['phrase'].update(seconds=round(time.monotonic()-start,2),groups=len(groups))
