"""Independent timing evidence. Only numeric model weights are downloaded.
Singing encoder adapted from Kilian Schulze-Forster's Lyrics Aligner (MIT).
See docs/Lyrics-Aligner-LICENSE.txt. Charsiu uses the English CMU vocabulary.
"""
import numpy as np
import torch
from torch import nn
from pipeline import weight, sf, sig
from timing import anchors, tokens

SING="# $ % > - AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH".split()
PHONE="_ NG F M AE R UW N IY AW V UH OW AA ER HH Z K CH W EY ZH T EH Y AH B P TH DH AO G L JH OY SH D AY S IH".split()

def load(name,progress):
    return torch.load(weight(name,progress),map_location='cpu',weights_only=True)

def path(scores):
    """Every token gets at least one frame. Transitions can stay or advance."""
    n,m=scores.shape
    if n<m or not m or not np.isfinite(scores).all():return []
    last=np.full(m,-np.inf)
    last[0]=0
    jumps=np.zeros((n,m),bool)
    for i,row in enumerate(scores):
        if i:
            jumps[i,1:]=last[:-1]>last[1:]
            last[1:]=np.maximum(last[:-1],last[1:])
        last+=row
    k=m-1
    starts=[0]*m
    for i in range(n-1,0,-1):
        if jumps[i,k]:
            starts[k]=i
            k-=1
    return starts

class Singer(nn.Module):
    def __init__(self,progress):
        super().__init__()
        self.lstm_txt=nn.LSTM(44,256,batch_first=True,bidirectional=True)
        self.fc1=nn.Linear(257,512,bias=False)
        self.bn1=nn.BatchNorm1d(512)
        self.audio_encoder_lstm=nn.LSTM(512,256,2,bidirectional=True)
        state=load('singing.pt',progress)
        for name in ('input_mean','input_scale','w_s'):
            self.register_buffer(name,state[name])
        self.load_state_dict({k:state[k] for k in self.state_dict()})
        self.register_buffer('window',torch.hann_window(512))

    def line(self,y,c):
        a=max(0,c['start']-.14)
        audio=y[round(a*16000):round((c['end']+.14)*16000)]
        if not 512<=len(audio)<=400000 or np.std(audio)<.0005:return []
        ids=[3];ranges=[]
        for w in c['words']:
            phones=[q['phone'].rstrip('012') for q in w.get('phones',[])]
            if not phones or any(t not in SING for t in phones):return []
            start=len(ids)
            ids.extend(SING.index(t) for t in phones)
            ranges.append((start,len(ids)))
            ids.append(3)
        if len(ids)>len(audio)//256-1:return []
        device=self.window.device
        x=torch.stft(torch.as_tensor(audio,device=device),512,256,window=self.window,
                     center=False,return_complex=True).abs().T
        x=torch.tanh(self.bn1(self.fc1((x+self.input_mean)*self.input_scale)))
        x=self.audio_encoder_lstm(x[:,None])[0][:,0]
        h=self.lstm_txt(nn.functional.one_hot(torch.tensor(ids,device=device),44).float()[None])[0][0]
        edges=path((x@(self.w_s.reshape(512,512)@h.T)).cpu().numpy())
        if not edges:return []
        return [[round(a+edges[i]*.016,3),round(a+edges[j]*.016,3)] for i,j in ranges]

def phonetics(y,device,progress):
    import torchaudio as ta
    model=ta.models.wav2vec2_model('group_norm',[(512,k,s) for k,s in
        zip([10,3,3,3,3,2,2],[5,2,2,2,2,2,1])],False,384,.1,128,16,6,6,.1,3072,.1,.1,False,.1,42)
    state=load('phones.pt',progress)
    for module,prefix in [(model.feature_extractor,'wav2vec2.feature_extractor.'),
            (model.encoder.feature_projection,'wav2vec2.feature_projection.'),
            (model.encoder.transformer,'wav2vec2.encoder.'),(model.aux,'lm_head.')]:
        module.load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)})
    model.eval().to(device)
    out=[]
    for n in range(0,len(y),160000):
        progress(f'Charsiu · phonemes at {n//16000}s of {len(y)//16000}s')
        a=max(0,n-16000)
        x=torch.as_tensor(y[a:n+176000],device=device)
        t=(n-a)//160
        logits=model(((x-x.mean())/(x.std()+1e-7))[None])[0][0]
        out.append(logits[t:t+1000].softmax(-1).cpu().numpy())
    return np.concatenate(out)

def support(pred,w):
    values=[]
    for q in w.get('phones',[]):
        label=q['phone'].rstrip('012')
        i=max(0,round((q['start']-.0125)*100))
        j=max(i+1,round((q['end']-.0125)*100))
        if label not in PHONE or i>=len(pred):return None
        values.append(float(pred[i:j,PHONE.index(label)].mean()))
    return round(100*np.mean(values).item(),1) if values else None

@torch.inference_mode()
def scan(folder,p,y,fits,progress):
    from repair import evidence
    device='cuda' if p.get('device')=='cuda' and torch.cuda.is_available() else 'cpu'
    mix=sig.resample_poly(sf.read(folder/'mix.wav',dtype='float32')[0].mean(1),1,3)
    d=evidence(y,device,progress)
    pred=phonetics(y,device,progress)
    singer=Singer(progress).eval().to(device)
    rows=[]
    for i,c in enumerate(p['cues']):
        ws=c.get('words',[])
        if not ws:continue
        progress(f'Singing alignment · {device.upper()} · line {i+1} of {len(p["cues"])}')
        words=[w['text'].lower() for w in ws]
        valid=words==tokens(c['text']) and 0<c['end']-c['start']<=24
        ctc=anchors(d.scores,d.labels,max(0,c['start']-.14),min(p['duration'],c['end']+.14),words) if valid else []
        vocal=singer.line(y,c) if valid else []
        full=singer.line(mix,c) if valid else []
        for j,w in enumerate(ws):
            def phones(x):return ' '.join(q['phone'] for q in x.get('phones',[]))
            alts={phones(f[j]):support(pred,f[j]) for f in fits[i] if len(f)==len(ws) and f[j]
                  and f[j]['text']==w['text'] and phones(f[j])!=phones(w)}
            rows.append(dict(ctc=[ctc[j]['start'],ctc[j]['end']] if ctc else None,
                vocal=vocal[j] if vocal else None,mix=full[j] if full else None,
                support=support(pred,w),alternatives=alts,original=[w['start'],w['end']]))
    return dict(device=device,rows=rows)
