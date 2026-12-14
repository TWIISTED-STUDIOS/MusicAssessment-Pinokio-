"""Secondary checks only. Keep the two original fits and their flags intact."""
import hashlib
import json
from pipeline import write_json
from sync_check import refit,signals,word_check

GROUPS=((0,2,5,6,8),(1,3,4,7,9))

def representative(samples):
    """Use an observed word near the centre, never a synthetic average."""
    valid=[w for w in samples if w]
    if len(valid)<3:return None
    def phones(w):return [q['phone'] for q in w['phones']]
    def cost(w):
        return sum(abs(w['start']-v['start'])+abs(w['end']-v['end'])+
                   .08*(phones(w)!=phones(v)) for v in valid)
    return min(valid,key=cost)

def stable(word,samples,analysis,rapid):
    # Drop a different pair each time. No single speed may decide a pass.
    for omit in (None,0,1,2,3,4):
        pair=[representative([samples[k] for j,k in enumerate(g) if j!=omit]) for g in GROUPS]
        if any(not v or v.get('clipStart') or v.get('clipEnd') for v in pair):return False
        if word_check(word,pair,*analysis,rapid)['flags']:return False
    return True

def eligible(row):
    n=row['neural']
    return bool(row['flags'] and not row['review'] and not row.get('window') and
        n['status']=='Supported' and n.get('phraseStatus')=='Corroborated' and
        n.get('mixSupports') and not n.get('sustain') and not n.get('recovered') and
        row['delivery']!='Held vowel' and
        all(f in ('Start uncertain','End uncertain','Pronunciation varies','Weak phone support',
                  'One refit only','No matching refit') for f in row['flags']))

def extra_fits(folder,p,indices,progress):
    stat=(folder/'vocals.wav').stat()
    cues=[p['cues'][i] for i in indices]
    key=hashlib.sha256(json.dumps([1,stat.st_size,stat.st_mtime_ns,indices,cues],
                                   sort_keys=True).encode()).hexdigest()
    cache=folder/'ensemble-fits.json'
    if cache.is_file():
        try:
            data=json.loads(cache.read_bytes())
            if data['key']==key and len(data['fits'])==len(indices):return data['fits']
        except (ValueError,KeyError,TypeError,OSError):pass
    progress('Checking uncertain lines at eight additional speeds')
    fits=refit(folder,dict(cues=cues),progress,ensemble=True)
    write_json(cache,dict(key=key,fits=fits))
    return fits

def review(p,original,extra,y):
    analysis=signals(p,y)
    rows=p['sync']['words']
    for row in rows:
        row.pop('secondOpinion',None)
        i,j=row['cue']-1,row['index']
        if i not in extra or not eligible(row):continue
        c=p['cues'][i];ws=c['words']
        if c.get('shiftWarning'):continue
        passes=original[i]+extra[i]
        if len(passes)!=10 or any(len(f)!=len(ws) for f in passes):continue
        rapid=len(ws)>=3 and len(ws)/max(.01,c['end']-c['start'])>=4
        if stable(ws[j],[f[j] for f in passes],analysis,rapid):
            row['secondOpinion']=True
    return sum(bool(w.get('secondOpinion')) for w in rows)

def audit(folder,p,fits,y,progress):
    rows=p['sync']['words']
    indices=sorted({w['cue']-1 for w in rows if eligible(w)})
    extra=extra_fits(folder,p,indices,progress) if indices else []
    return review(p,fits,dict(zip(indices,extra)),y)

def listening_queue(p):
    """Keep priority conflicts visible even when the strict checks passed."""
    lines={}
    for w in p['sync']['words']:
        n=w.get('neural',{})
        priority=w['review'] or n.get('status')=='Check timing' or n.get('phraseStatus')=='Qwen disagrees'
        if not priority and (not w['flags'] or w.get('secondOpinion')):continue
        i=w['cue']
        c=p['cues'][i-1]
        line=lines.setdefault(i,dict(cue=i,start=c['start'],end=c['end'],text=c['text'],
                                     priority=False,words=[]))
        line['priority'] |= priority
        line['words'].append(dict(index=w['index'],text=w['text'],priority=priority))
    return sorted(lines.values(),key=lambda line:(not line['priority'],line['start']))
