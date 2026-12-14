"""Conservative, cue-local repairs against two vocal fits and the isolated stem."""
import hashlib,json
from copy import deepcopy
from statistics import median
import numpy as np
from validation import inspect_cue,validate_export
from timing import tokens

def stretch(w,a,b,alts):
    lo,hi=w['start'],w['end']
    if b-a<.055 or not .53<=(b-a)/(hi-lo)<=1.8:return False
    for n,ph in enumerate(w['phones']):
        for edge in ('start','end'):
            t=ph[edge]
            inferred=a+(t-lo)*(b-a)/(hi-lo)
            if lo<t<hi:
                times=[v['phones'][n][edge] for v in alts]
                if times and max(times)-min(times)<=.05 and abs(median(times)-t)<=.12:
                    inferred=median(times)
            ph[edge]=round(inferred,3)
        if ph['end']-ph['start']<.0099:return False
    w.update(start=a,end=b)
    return True

def move(c,item,local):
    ws=c['words']
    for j,edge in item['edges']:
        w=ws[j]
        if w[edge]!=item['old']:return False
        bounds={k:item['new'] if k==edge else w[k] for k in ('start','end')}
        if not stretch(w,bounds['start'],bounds['end'],[] if item.get("source") in ("neural","phrase","pause") else [f[j] for f in local]):return False
    return not inspect_cue(c)['problems']

def proposals(p,r,fits,y):
    if r['source']!='vocals' or p.get('transcript')=='Reviewed':return []
    # Compare the change in the short-time spectrum across each boundary.
    def contrast(t):
        n=round(t*16000)
        if n<480 or n+480>len(y):return 0.
        clip=y[n-480:n+480].reshape(2,480)
        if np.max(np.std(clip,axis=1))<.003:return 0.
        a,b=np.abs(np.fft.rfft(clip*np.hanning(480),axis=1))
        return float(np.linalg.norm(a-b)/(np.linalg.norm(a)+np.linalg.norm(b)+1e-9))
    from crosscheck import corroborates
    by_word={(w['cue'],w['index']):w for w in r['words']}
    out=[];seen=set()
    for row in r['words']:
        if not row['review'] and not r.get('neural'):continue
        i,j=row['cue']-1,row['index']
        c=p['cues'][i];ws=c['words']
        if any(c.get(k) for k in ('reviewed','edited','timingEdited','precisionEdited','shiftWarning')):continue
        if inspect_cue(c)['missing'] or inspect_cue(c)['extra']:continue
        if r.get('neural'):
            from crosscheck import suggestions
            neighbours=[]
            for edge,step,other in [('start',-1,'end'),('end',1,'start')]:
                pair=[(row,edge)]
                if 0<=j+step<len(ws) and ws[j+step][other]==ws[j][edge]:
                    pair.append((by_word[i+1,j+step],other))
                neighbours.append((edge,pair))
            from consensus_timing import weighted,improves,pauses
            for item in [*pauses(row,neighbours,y),*weighted(row,neighbours),*suggestions(row,neighbours)]:
                if item['source']=='phrase' and not improves(dict(neighbours)[item['edge']],item):continue
                if item['auto'] and item['source']!='pause':
                    # A clearer acoustic transition must support a hands-free move.
                    item['auto']=contrast(item['new'])>contrast(item['old'])+.05
                lo,hi=sorted([item['old'],item['new']])
                if any(a!=i and x['start']<hi and x['end']>lo for a,x in enumerate(p['cues'])):continue
                if move(deepcopy(c),item,[]):out.append(item)
        if not row['review']:continue
        if len(fits[i])!=2 or any(len(f)!=len(ws) for f in fits[i]):continue
        for edge,step,other in [('start',-1,'end'),('end',1,'start')]:
            if not any(edge.title()+' '+s in row['flags'] for s in ('early','late')):continue
            old=ws[j][edge]
            edges=[[j,edge]]
            if 0<=j+step<len(ws) and ws[j+step][other]==old:edges.append([j+step,other])
            if (i,old) in seen:continue
            seen.add((i,old))
            def matches(v,w):
                return v and tokens(v['text'])==tokens(w['text']) and [q['phone'] for q in v.get('phones',[])]==[q['phone'] for q in w['phones']]
            if not all(matches(f[k],ws[k]) for k,key in edges for f in fits[i]):continue
            if any(f[k].get('clip'+key.title()) for k,key in edges for f in fits[i]):continue
            estimates=[f[k][key] for k,key in edges for f in fits[i]]
            new=round(median(estimates),3)
            spread=round(1000*(max(estimates)-min(estimates)))
            delta=round(1000*(new-old))
            if spread>65 or not 45<=abs(delta)<=250:continue
            item=dict(id=f'{i+1}-{j}-{edge}',cue=i+1,index=j,text=ws[j]['text'],edge=edge,
                      edges=edges,old=old,new=new,delta=delta,spread=spread)
            candidate=deepcopy(c)
            if not move(candidate,item,fits[i]):continue
            if any(a!=i and x['start']<max(old,new) and x['end']>min(old,new)
                   for a,x in enumerate(p['cues'])):continue
            before,after=contrast(old),contrast(new)
            item.update(before=round(before,3),after=round(after,3),
                        auto=spread<=30 and abs(delta)<=150 and after>=.35 and after-before>=.10)
            if r.get('neural'):
                item['confirmed']=all(corroborates(by_word[i+1,k]['neural'],key,old,new) for k,key in edges)
                item['auto']=item['auto'] and item['confirmed'] and not r['neural'].get('phrase')
            out.append(item)
    # Do not stretch a word twice in the same pass.
    if not out:return []
    from optimise import preflight
    out=preflight(p,r,fits,y,out)
    used=set();plan=[]
    for item in sorted(out,key=lambda x:(not x['auto'],not x.get('confirmed'),x.get('source')!='phrase',x['spread'])):
        keys={(item['cue'],k) for k,_ in item['edges']}
        if used.isdisjoint(keys) and not any(min(item['old'],item['new'])<max(q['old'],q['new']) and min(q['old'],q['new'])<max(item['old'],item['new']) for q in plan):
            plan.append(item);used.update(keys)
    return plan

def repair_precision(folder,p,choices):
    from sync_check import compute,sf,sig
    r=p.get('sync') or {}
    cache=folder/'sync-fits.json'
    raw=cache.read_bytes() if cache.is_file() else b''
    if not raw or hashlib.sha256(raw).hexdigest()!=r.get('fitHash') or r.get('source')!='vocals':
        raise ValueError('Run Check lip sync again on a project with a vocal stem.')
    fits=json.loads(raw)
    y=sig.resample_poly(sf.read(folder/'vocals.wav',dtype='float32')[0].mean(1),1,3)
    plan=proposals(p,r,fits,y)
    if plan!=r.get('proposals'):raise ValueError('Timing evidence changed. Run Check lip sync again.')
    picks=[x for x in plan if x['auto']] if choices=='auto' else [x for x in plan if x['id'] in choices]
    if not picks or (choices!='auto' and (not isinstance(choices,list) or len(picks)!=len(choices))):
        raise ValueError('Choose available timing suggestions.')
    trial={**p,'cues':deepcopy(p['cues'])}
    for x in picks:
        c=trial['cues'][x['cue']-1]
        if not move(c,x,fits[x['cue']-1]):raise ValueError('Timing conflict. Try a single boundary.')
        c['precisionEdited']=True
    validate_export(trial)
    fresh=compute(trial,fits,y,previous=r)
    if choices=='auto' and r.get('neural',{}).get('phrase'):
        for a,b in zip(r['words'],fresh['words']):
            if a['neural']['phraseStatus']=='Corroborated' and b['neural']['phraseStatus']!='Corroborated':
                raise ValueError('A word lost phrase support. No changes saved.')
            if a['neural']['status']=='Supported' and b['neural']['status']!='Supported':
                raise ValueError('A word lost neural support. No changes saved.')
    if choices=='auto' and r.get('neural') and fresh['neural']['agreed']<r['neural']['agreed']:
        raise ValueError('Neural agreement fell. No changes saved.')
    if choices=='auto' and (fresh['ready']<r['ready'] or fresh['stable']<r['stable']):
        raise ValueError('The automatic pass reduced timing support. No changes saved. Review individually.')
    def stats(s):
        data={k:s[k] for k in ('stable','ready','timing','readiness')}
        if s.get('neural'):data['supported']=s['neural']['agreed']
        return data
    fresh.update(seconds=r['seconds'],warning=r['warning'],fitHash=r['fitHash'],reused=True,
                 repair=dict(before=stats(r),after=stats(fresh),changes=picks,automatic=choices=='auto'))
    p.update(cues=trial['cues'],sync=fresh,manualEdits=True)
