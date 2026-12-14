"""Run automatic English alignment in its own process. Keep only complete words."""
from pipeline import *
import sys
from pocketsphinx import Decoder
folder=Path(sys.argv[1])
cues=json.loads((folder/'pending.json').read_text('utf8'))
file=folder/'vocals.wav'
y=sig.resample_poly(sf.read(file if file.exists() else folder/'mix.wav',dtype='float32')[0].mean(1),1,3)
decoder=Decoder(loglevel='FATAL')
for word,pron in {'bbc':'B IY B IY S IY','mps':'EH M P IY Z','netflix':'N EH T F L IH K S','licence':'L AY S AH N S','telly':'T EH L IY','tv':'T IY V IY','cancelled':'K AE N S AH L D','aerial':'EH R IY AH L',"why's":'W AY Z','woo':'W UW'}.items():
    if not decoder.lookup_word(word):decoder.add_word(word,pron,True)
out=[]
for i,c in enumerate(cues):
    words=re.findall(r"[a-z]+(?:'[a-z]+)?",c['text'].lower().replace("’","'"))
    if c.get("reviewed") or c["text"]=="[Review audio]" or not words or any(not decoder.lookup_word(w) for w in words):continue
    a=c['start'];b=c['end']
    if not .28<b-a<26:continue
    x=y[round(a*16000):round(b*16000)]
    for rate in [100,124,145,90,110,160]:
        raw=np.clip(sig.resample_poly(x,rate,100)*30000/max(.01,abs(x).max()),-32767,32767).astype('<i2').tobytes()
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
                    phones.append(dict(phone=p.name,start=round(a+p.start/rate,3),end=min(b,round(a+(p.start+p.duration)/rate,3))))
                found.append(dict(text=w.name.split('(')[0],start=round(a+w.start/rate,3),end=min(b,round(a+(w.start+w.duration)/rate,3)),phones=phones))
            if [w['text'] for w in found]==words and all(w['end']>w['start'] and w['phones'] and all(q['end']>q['start'] for q in w['phones']) for w in found):
                out.append(dict(index=i,words=found))
                break
        except (RuntimeError,ValueError):continue
write_json(folder/'alignment.json',out)
