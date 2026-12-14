"""Local evidence for direct lyric review. Never invent lyrics for unmatched audio."""
import re
from difflib import SequenceMatcher
import numpy as np
from timing import tokens
from validation import inspect_cue
from consensus import score,lyric_lines

def prepare(lines,title,strip=True):
    lines=list(lines)
    removed=[]
    if strip:
        while len(lines)>1:
            first=lines[0]
            key=' '.join(tokens(first))
            name=' '.join(tokens(title))
            same=key==name or (len(name)>=18 and key.startswith(name))
            meta=re.match(r'^(?:song|title|artist|album|written by|lyrics by|composer|bpm|key)\s*[:=]',first,re.I)
            if not meta and not (same and len(key)>=5 and all(tokens(l)!=tokens(first) for l in lines[1:])):break
            try:lyric_lines('\n'.join(lines[1:]))
            except ValueError:break
            removed.append(lines.pop(0))
    return lines,removed

def confidence(c):
    if 'agreement' not in c:return None
    data=inspect_cue(c)
    # A conservative diagnostic. Agreement is the independent character match.
    return round(100*c['agreement']*(.75 if c.get('shiftWarning') else 1)*data['timed']/max(1,data['expected']),1)

def spans(mask,join=1):
    intervals=[]
    for i in np.flatnonzero(mask):
        if intervals and i-intervals[-1][1]<=join:intervals[-1][1]=int(i)+1
        else:intervals.append([int(i),int(i)+1])
    return intervals

def similarity(a,b):
    return SequenceMatcher(None,''.join(tokens(a)),''.join(tokens(b)),autojunk=False).ratio()

def repeat(c,end,mask,decode):
    seq=tokens(c['text'])
    if not 1<=len(seq)<=5 or seq[:len(seq)//2]*2==seq:return None
    a=c['start'];b=min(end,c['end']+.65)
    if not 1.45<=b-a<=6:return None
    i=round(a*10)
    runs=[(max(a,(i+x)/10),min(b,(i+y)/10)) for x,y in spans(mask[i:round(b*10)]) if y-x>=3]
    if len(runs)!=2:return None
    (l,m),(n,r)=runs
    if n-m<.28 or min(m-l,r-n)<.34:return None
    left,right=decode(l,m),decode(n,r)
    both=min(similarity(c['text'],s) for s in (left,right))
    if both<.34 or (similarity(left,right)<.48 and both<.45):return None
    return dict(start=c['start'],end=c['end'],text=c['text'],firstEnd=round(m,3),
                secondStart=round(n,3),secondEnd=round(max(r,c['end']),3),firstReading=left,secondReading=right)

def backing(y,rate=16000):
    """Look for two sustained non-harmonically related pitch series in the stem."""
    if len(y)<5600:return False
    frames=np.lib.stride_tricks.sliding_window_view(y,1024)[::640]
    spectrum=np.abs(np.fft.rfft(frames*np.hanning(1024),2048))
    peaks=(spectrum[:,1:-1]>spectrum[:,:-2])&(spectrum[:,1:-1]>spectrum[:,2:])
    s=spectrum[:,1:-1]*peaks
    scale=s.max(axis=1,keepdims=True)
    s=s/(scale+1e-9)
    f=np.arange(13,62)
    strengths=[]
    for k in (1,2,3):
        idx=k*f[:,None]+np.arange(-k,k+1)-1
        strengths.append(s[:,idx].max(axis=2))
    support=np.minimum.reduce(strengths)
    main=f[support.argmax(axis=1)]
    ratio=f[None,:]/main[:,None]
    good=(support>.13)&(strengths[0]>.23)&(scale>scale.max()*.1)
    secondary=good&(ratio>1.16)&(ratio<1.85)&(np.abs(ratio-1.5)>.045)
    present=secondary.any(axis=1)&good[np.arange(len(main)),main-f[0]]
    return any(b-a>=7 and present[a:b].sum()>=6 for a,b in spans(present))

def review_audio(p,y,decode,progress):
    levels=np.asarray(p['tracks'].get('vocals',{}).get('levels',[]))
    events=[]
    checks=[]
    if len(levels):
        active=levels>max(-50,np.percentile(levels,90)-16)
        free=active.copy()
        pitch=np.array([a for a,h in p.get('pitch',[]) if h>0])
        for i,c in enumerate(p['cues']):
            a,b=c['start'],c['end']
            free[round(a*10):round(b*10)]=False
            end=p['cues'][i+1]['start'] if i+1<len(p['cues']) else p['duration']
            candidate=repeat(c,end,active,decode)
            if candidate:events.append(dict(kind='Possible missing repeat',**candidate))
            # Bound working memory even on unusually long lines.
            if backing(y[round(a*16000):round(min(b,a+10)*16000)]):
                events.append(dict(kind='Possible backing vocal',start=a,end=b,text=c['text']))
        for i,j in spans(free):
            a,b=i/10,min(j/10,p['duration'])
            if b-a<.3 or np.sum((pitch>=a)&(pitch<b))<6:continue
            raw=decode(a,b)
            if b-a<.58 and len(tokens(raw))<2:continue
            kind='Possible humming' if b-a>=.65 and not raw.strip() else 'Possible ad-lib'
            events.append(dict(kind=kind,start=a,end=b,text=raw))
    # Rescore only the weakest lines against small time shifts on the existing acoustic grid.
    for c in sorted(p['cues'],key=lambda c:c.get('agreement',1)):
        if len(checks)>=16 or c.get('agreement',1)>=.55:break
        a,b=c['start'],c['end']
        if b-a>12:continue
        seq=tokens(c['text'])
        def measure(d):
            i,j=round((a+d)*50),round((b+d)*50)
            if i<0 or j>len(decode.scores):return None
            return score(decode.scores[i:j],decode.labels,seq)
        base=measure(0)
        if base is None:continue
        scores=[(v,d) for d in (0,-.24,.24,-.48,.48) if (v:=measure(d)) is not None]
        value,delta=max(scores,key=lambda pair:pair[0])
        if value-base>6:c['shiftWarning']=True
        checks.append(dict(start=a,end=b,text=c['text'],reading=c['acousticText'],offset=delta,gain=round(value-base,2)))
    p['vocalEvents']=sorted(events,key=lambda e:e['start'])
    p['spotChecks']=checks

def accept_repeats(p,selected):
    events=p.get('vocalEvents',[])
    if not selected:raise ValueError('Select at least one repeat.')
    for index in sorted(selected):
        if type(index)!=int or not 0<=index<len(events):raise ValueError('Reload the project.')
        event=events[index]
        if event['kind']!='Possible missing repeat':raise ValueError('Select a repeat.')
        i=next((i for i,c in enumerate(p['cues']) if all(c[k]==event[k] for k in ('start','end','text'))),None)
        if i is None:raise ValueError('Cue changed. Run the checks again.')
        c=p['cues'][i]
        a,b,d,e=c['start'],event['firstEnd'],event['secondStart'],event['secondEnd']
        if not a<b<=d<e<=p['duration'] or (i+1<len(p['cues']) and p['cues'][i+1]['start']<e):
            raise ValueError('Check neighbouring times before splitting.')
        def row(x,y,reading):
            return dict(start=x,end=y,text=c['text'],role=c['role'],edited=True,
                        acousticText=reading,agreement=round(similarity(c['text'],reading),3))
        p['cues'][i:i+1]=[row(a,b,event['firstReading']),row(d,e,event['secondReading'])]
    p['vocalEvents']=[e for i,e in enumerate(events) if i not in selected]
    p['spotChecks']=[r for r in p.get('spotChecks',[]) if r['start'] not in {events[i]['start'] for i in selected}]
    p['directLyrics']=[c['text'] for c in p['cues']]
    p['manualEdits']=True
