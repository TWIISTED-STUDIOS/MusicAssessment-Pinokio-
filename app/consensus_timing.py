"""Phrase evidence stays separate from the original two-model comparison."""
import numpy as np

def variants(pred,word,fits):
    """Rank pronunciations on identical audio. Keep the saved dictionary entry on ties."""
    from neural import PHONE,path
    a,b=word['start'],word['end']
    i=max(0,round((a-.0125)*100))
    frames=pred[i:round((b-.0125)*100)]
    if len(frames)<6:return None
    ranked={}
    current=None
    for x in [word,*fits]:
        if not x or x['text']!=word['text']:continue
        labels=[q['phone'].rstrip('012') for q in x.get('phones',[])]
        if not labels or any(t not in PHONE for t in labels):continue
        name=' '.join(labels)
        if x is word:current=name
        if name in ranked:continue
        probs=frames[:,[PHONE.index(t) for t in labels]]
        starts=path(np.log(probs+1e-6))
        if not starts:continue
        ends=starts[1:]+[len(frames)]
        score=sum(probs[l:h,j].sum().item() for j,(l,h) in enumerate(zip(starts,ends)))/len(frames)
        ranked[name]=round(100*score,1)
    if len(ranked)<2 or current not in ranked:return None
    best=max(ranked,key=ranked.get)
    margin=round(ranked[best]-ranked[current],1)
    return dict(saved=current,selected=best if margin>=8 and ranked[best]>=30 else current,
                gain=margin,scores=ranked)

def summarize(r):
    compared=agree=mixed=disputed=0
    for w in r['words']:
        n=w['neural']
        q=n.get('qwen')
        n['phraseStatus']='Unavailable'
        if q is None:continue
        compared+=1
        def near(x):
            return bool(x and max(abs(x[k]-w[t]) for k,t in enumerate(('start','end')))<=.100001)
        if near(q) and (near(n['ctc']) or near(n['vocal'])):
            n['phraseStatus']='Corroborated'
            agree+=1
            mixed+=int(n['status']=='Mixed')
        elif not near(q) and n['status']=='Supported':
            n['phraseStatus']='Qwen disagrees'
            disputed+=1
        else:n['phraseStatus']='Review'
    r['neural']['phrase']=dict(compared=compared,corroborated=agree,mixedSupported=mixed,disputed=disputed)

def weighted(row,neighbours):
    """Require Qwen and both original models for automatic candidates."""
    for edge,edges in neighbours:
        votes=[];strong=True
        for w,key in edges:
            n=w['neural'];k=int(key=='end')
            if not n.get('qwen') or not n['ctc'] or not n['vocal']:break
            if w.get('delivery')=='Held vowel' or any(v['held'] for v in n.get('vowels',[])) or key in w.get('window',[]):strong=False
            if n.get('sustain'):strong=False
            # Two sources from one singer model share a single vote.
            singer=n['vocal'][k]
            if n['mix'] and abs(n['mix'][k]-singer)<=.08:
                singer=.75*singer+.25*n['mix'][k]
            else:strong=False
            votes.append([n['ctc'][k],singer,n['qwen'][k]])
        else:
            a=np.array(votes)
            spread=round(float(np.ptp(a))*1000)
            new=round(float(np.average(a,axis=0)@[.45,.25,.30]),3)
            old=row[edge];delta=round((new-old)*1000)
            if not 55<=abs(delta)<=240 or spread>100:continue
            if np.any(np.abs(a-new)+.015>=np.abs(a-old)):continue
            yield dict(id=f"phrase-{row['cue']}-{row['index']}-{edge}",cue=row['cue'],index=row['index'],
                text=row['text'],edge=edge,old=old,new=new,delta=delta,spread=spread,
                edges=[[w['index'],k] for w,k in edges],auto=bool(strong and spread<=45 and abs(delta)<=140),
                confirmed=True,source='phrase')

def sustain(pred,w):
    """Check for continuous vowel-family support across a held, voiced note."""
    from neural import PHONE
    vowels='AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split()
    cols=[PHONE.index(v) for v in vowels]
    for ph in w['phones']:
        if ph['phone'].rstrip('012') not in vowels or ph['voicedPct']<55:continue
        a=round(ph['start']*100);b=round(ph['end']*100)
        if b-a<20:continue
        x=pred[max(0,a-5):b+8,cols].sum(1)
        if len(x)<30:continue
        if np.max(np.convolve((x>.35).astype(float),np.ones(30),'valid'))>=24:return True
    return False

def improves(edges,item):
    """Require a net new two-model match without sacrificing a supported neighbour."""
    gain=False
    for w,key in edges:
        n=w['neural']
        t=[w['start'],w['end']]
        t[int(key=='end')]=item['new']
        def agrees(pair):
            return pair and max(abs(a-b) for a,b in zip(pair,t))<=.100001
        pair_ok=agrees(n['ctc']) and agrees(n['vocal'])
        if n['status']=='Supported' and not pair_ok:return False
        if n.get('phraseStatus')=='Corroborated' and not (agrees(n['qwen']) and
                (agrees(n['ctc']) or agrees(n['vocal']))):return False
        if pair_ok and n['status']!='Supported':gain=True
    return gain
