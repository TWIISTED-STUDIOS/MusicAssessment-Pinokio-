"""Run automatic English alignment in its own process. Keep successful words when a phrase fails."""
from pipeline import *
from timing import tokens
import sys
from pocketsphinx import Decoder
folder=Path(sys.argv[1])
cues=json.loads((folder/'pending.json').read_text('utf8'))
file=folder/'vocals.wav'
y=sig.resample_poly(sf.read(file if file.exists() else folder/'mix.wav',dtype='float32')[0].mean(1),1,3)
from pronunciation import predict
decoder=Decoder(loglevel='FATAL')
wide=Decoder(loglevel='FATAL',beam=1e-140,wbeam=1e-120,pbeam=1e-120)
guessed={}

for word,pron in {'bbc':'B IY B IY S IY','mps':'EH M P IY Z','netflix':'N EH T F L IH K S','licence':'L AY S AH N S','telly':'T EH L IY','tv':'T IY V IY','cancelled':'K AE N S AH L D','aerial':'EH R IY AH L',"why's":'W AY Z','woo':'W UW'}.items():
    for model in (decoder,wide):
        if not model.lookup_word(word):model.add_word(word,pron,True)
for name in sorted({name for c in cues if not c.get('reviewed') for name in tokens(c['text'])}):
    if decoder.lookup_word(name):continue
    try:
        stem,_,ending=name.partition("'")
        suffix={"ll":"AH L","ve":"AH V","re":"ER","d":"D"}.get(ending)
        root=decoder.lookup_word(stem) if suffix else None
        pron=root+' '+suffix if root else predict(name)
        if pron:
            for model in (decoder,wide):model.add_word(name,pron,True)
            guessed[name]=pron
    except (ValueError,RuntimeError,OSError) as error:
        print('Pronunciation unavailable:',error,flush=True)
        break

def attempt(words,a,b,padded=False,decoder=decoder,rates=None):
    if not .045<b-a<26 or any(not decoder.lookup_word(w) for w in words):return []
    x=y[round(a*16000):round(b*16000)]
    if not len(x) or np.max(np.abs(x))<.001:return []
    if np.mean(x*x)<1e-6:return []
    for rate in rates or ([100,145,190,230] if padded else [100,124,145,90,160]):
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
                for item in found:
                    if item['text'] in guessed:item['predictedPronunciation']=guessed[item['text']]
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


def split_attempt(c,words,ws):
    """Try phrase boundaries near punctuation without changing displayed cues."""
    a,b=c['start'],c['end']
    matches=list(re.finditer(r"[a-z]+(?:'[a-z]+)?",c['text'].lower().replace("’","'")))
    if len(matches)!=len(words):return []
    points=[i for i in range(2,len(words)-1) if re.search(r'[,;.!?\n—]',c['text'][matches[i-1].end():matches[i].start()])]
    if not points and len(words)>=6:points=[len(words)//2]
    for i in sorted(points,key=lambda i:abs(i-len(words)/2))[:3]:
        if len(ws)==len(words):
            boundary=(ws[i-1]['end']+ws[i]['start'])/2
        else:
            boundary=a+(b-a)*i/len(words)
        for shift in (0,.08,-.08,.18,-.18):
            cut=round(boundary+shift,3)
            if not a+.2<cut<b-.2:continue
            left=attempt(words[:i],a,cut,decoder=wide)
            if not left:continue
            right=attempt(words[i:],cut,b,decoder=wide)
            if right:
                for w in left+right:w['method']='PocketSphinx phrase split'
                return left+right
    return []

if '--verify' in sys.argv:
    # Refit each line with some context outside the saved cue and a second
    # time scale. Subgroups use saved word ranges only to crop a wider window.
    extra='--ensemble' in sys.argv
    settings=((100,.11),(106,.07),(122,.065),(130,.12),(94,.09),
              (110,.105),(119,.10),(127,.075)) if extra else ((115,.14),(142,.09))
    result=[]
    for i,c in enumerate(cues):
        if i%(2 if extra else 8)==0:print(f'Checking phoneme boundaries · line {i+1} of {len(cues)}',flush=True)
        words=tokens(c['text'])
        a,b=c['start'],c['end']
        passes=[]
        if words and len(words)<=150 and b-a<25 and c.get('words'):
            for rate,pad in settings:
                def fit(lo,hi):
                    ws=c['words']
                    x=max(0,(a if not lo else ws[lo]['start'])-pad)
                    yend=min(len(y)/16000,(b if hi==len(words) else ws[hi-1]['end'])+pad)
                    result=attempt(words[lo:hi],x,yend,decoder=decoder,rates=[rate])
                    if not result and hi-lo<=1 and not extra:
                        result=attempt(words[lo:hi],x,yend,True,wide,rates=[180 if rate==115 else 220])
                    if result:
                        if abs(result[0]['start']-x)<.002:result[0]['clipStart']=True
                        if abs(result[-1]['end']-yend)<.002:result[-1]['clipEnd']=True
                        return result
                    if hi-lo<=1:return [None]
                    mid=(lo+hi)//2
                    return fit(lo,mid)+fit(mid,hi)
                if len(c['words'])==len(words):passes.append(fit(0,len(words)))
        result.append(passes)
    write_json(folder/'verification.json',result)
    sys.exit(0)

out=[]
for i,c in enumerate(cues):
    if c.get('reviewed') or c['text']=='[Review audio]':continue
    words=tokens(c['text'])
    if not words or len(words)>150:continue
    a,b=c['start'],c['end']
    ws=c.get('words',[])
    if len(ws)!=len(words) or any(tokens(w['text'])!=[name] for w,name in zip(ws,words)):ws=[]
    if ws and all(w.get('phones') for w in ws):continue
    keep=any(w.get('phones') for w in ws)
    found=list(ws) if keep else attempt(words,a,b)
    if not found:found=split_attempt(c,words,ws)
    if not found:found=attempt(words,a,b,decoder=wide)
    if not found and ws:
        aligned=[{**w,'text':name} for w,name in zip(ws,words)]
        if all(a<=w['start']<w['end']<=b for w in aligned) and all(l['end']<=r['start'] for l,r in zip(aligned,aligned[1:])):
            mid=len(ws)//2
            found=partial(aligned[:mid])+partial(aligned[mid:])
    if not found:found=list(ws)
    for j,w in enumerate(found):
        if w.get('phones'):continue
        name=tokens(w['text'])
        if len(name)!=1:continue
        lo=max(found[j-1]['end'] if j else a,round(w['start']-.18,3))
        hi=min(found[j+1]['start'] if j+1<len(found) else b,round(w['end']+.36,3))
        for start,end in dict.fromkeys([(w['start'],w['end']),(lo,hi)]):
            extra=attempt(name,start,end,True,wide) or attempt(name,start,end,False,wide) or attempt(name,start,end,True)
            if extra:
                recovered=extra[0]
                recovered['method']='PocketSphinx isolated retry'
                found[j]=recovered
                break
    if found:out.append(dict(index=i,words=found))
write_json(folder/'alignment.json',out)
