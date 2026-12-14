"""Run automatic English alignment in its own process. Keep successful words when a phrase fails."""
from pipeline import *
from timing import tokens
import sys
from pocketsphinx import Decoder
folder=Path(sys.argv[1])
cues=json.loads((folder/'pending.json').read_text('utf8'))
file=folder/'vocals.wav'
y=sig.resample_poly(sf.read(file if file.exists() else folder/'mix.wav',dtype='float32')[0].mean(1),1,3)
decoder=Decoder(loglevel='FATAL')
for word,pron in {'bbc':'B IY B IY S IY','mps':'EH M P IY Z','netflix':'N EH T F L IH K S','licence':'L AY S AH N S','telly':'T EH L IY','tv':'T IY V IY','cancelled':'K AE N S AH L D','aerial':'EH R IY AH L',"why's":'W AY Z','woo':'W UW'}.items():
    if not decoder.lookup_word(word):decoder.add_word(word,pron,True)
def attempt(words,a,b,padded=False):
    if not .09<b-a<26 or any(not decoder.lookup_word(w) for w in words):return []
    x=y[round(a*16000):round(b*16000)]
    if not len(x) or np.max(np.abs(x))<.001:return []
    if padded and np.mean(x*x)<1e-6:return []
    for rate in ([100,145,190,230] if padded else [100,124,145,90,160]):
        raw=np.clip(sig.resample_poly(x,rate,100)*30000/max(.01,abs(x).max()),-32767,32767).astype('<i2').tobytes()
        pad=1600 if padded else 0
        if pad:raw=bytes(2*pad)+raw+bytes(2*pad)
        def stamp(frame):return max(a,min(b,round(a+(frame-pad/160)/rate,3)))
        try:
            decoder.set_align_text(' '.join(words))
            for n in range(2):
                if n:decoder.set_alignment()
                decoder.start_utt();decoder.process_raw(raw,full_utt=True);decoder.end_utt()
            found=[]
            for w in decoder.get_alignment():
                if w.name.startswith(('[','<')):continue
                phones=[]
                for p in w:
                    phones.append(dict(phone=p.name,start=stamp(p.start),end=stamp(p.start+p.duration)))
                found.append(dict(text=w.name.split('(')[0],start=stamp(w.start),end=stamp(w.start+w.duration),phones=phones))
            if [w['text'] for w in found]==words and all(w['end']>w['start'] and w['phones'] and all(q['end']>q['start'] for q in w['phones']) for w in found):
                return found
        except (RuntimeError,ValueError):continue
    return []

def partial(ws):
    if not ws or all(w.get('phones') for w in ws):return ws
    names=[w['text'] for w in ws]
    found=attempt(names,ws[0]['start'],ws[-1]['end'])
    if found:return found
    if len(ws)==1:return ws
    mid=len(ws)//2
    return partial(ws[:mid])+partial(ws[mid:])

out=[]
for i,c in enumerate(cues):
    if c.get('reviewed') or c['text']=='[Review audio]':continue
    words=tokens(c['text'])
    if not words or len(words)>150:continue
    a,b=c['start'],c['end']
    ws=c.get('words',[])
    if ws and all(w.get('phones') for w in ws):continue
    keep=any(w.get('phones') for w in ws)
    found=list(ws) if keep else attempt(words,a,b)
    if not found and len(ws)==len(words) and all(tokens(w['text'])==[name] for w,name in zip(ws,words)):
        anchors=[{**w,'text':name} for w,name in zip(ws,words)]
        if all(a<=w['start']<w['end']<=b for w in anchors) and all(l['end']<=r['start'] for l,r in zip(anchors,anchors[1:])):
            mid=len(ws)//2
            found=partial(anchors[:mid])+partial(anchors[mid:])
    if not found and ws:found=list(ws)
    for j,w in enumerate(found):
        if w.get('phones'):continue
        name=tokens(w['text'])
        if len(name)!=1:continue
        extra=attempt(name,w['start'],w['end'],padded=True)
        if extra:
            recovered=extra[0]
            recovered['method']='PocketSphinx isolated retry'
            found[j]=recovered
    if any(w.get('phones') for w in found):out.append(dict(index=i,words=found))
write_json(folder/'alignment.json',out)
