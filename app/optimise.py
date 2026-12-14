"""Evaluate edits on copies and commit only a validated, non-regressing batch."""
from copy import deepcopy
import hashlib,json,time
from pipeline import sf,sig
from validation import validate_export

def protected(c):
    return any(c.get(k) for k in ('reviewed','edited','precisionEdited','timingEdited'))

def markers(w):
    flags=w['flags']
    n=w.get('neural',{})
    return (not flags, w['refits']==2 and not any(f.startswith(('Start','End')) for f in flags),
            n.get('status')=='Supported',n.get('phraseStatus')=='Corroborated',not w['review'],
            n.get('status')!='Check timing')

def safe(before,after):
    return all(not a or b for a,b in zip(markers(before),markers(after)))

def preflight(p,r,fits,y,plan):
    if not plan:return []
    from precision import move
    from sync_check import compute,signals
    signals_for_song=signals(p,y)
    by_line={}
    for row in r['words']:by_line.setdefault(row['cue'],[]).append(row)
    accepted=[]
    for item in plan:
        i=item['cue']-1
        c=deepcopy(p['cues'][i])
        if protected(c) or not move(c,item,fits[i]):continue
        rows=by_line[item['cue']]
        result=compute({**p,'cues':[c]},[fits[i]],y,previous={**r,'words':rows},
                       analysis=signals_for_song,preview=True)
        pairs=[(rows[j],result['words'][j]) for j,_ in item['edges']]
        if not all(safe(a,b) for a,b in pairs):continue
        gains=[sum(int(markers(b)[k])-int(markers(a)[k]) for a,b in pairs) for k in range(5)]
        if not any(gains):continue
        item['gains']=gains
        # Allow a shared edge with two newly supported words only if all three
        # models agree, the mix backs the move and no vowel or crop is at risk.
        strong=(item.get('source')=='phrase' and gains[2]>=2 and item['spread']<=65 and
                abs(item['delta'])<=120 and all(
                  not a.get('window') and a['delivery']!='Held vowel' and not a['neural'].get('sustain')
                  and a['neural']['mix'] and b['neural']['mixSupports']
                  and b['neural']['phraseStatus']=='Corroborated' for a,b in pairs))
        item['auto']=bool((item['auto'] or strong) and not any(
            a.get('neural',{}).get('recovered') for a,b in pairs))
        accepted.append(item)
    return accepted

def run(folder,p,progress):
    from sync_check import verify
    from phrase import compare,Aligner
    from recovery import recover
    from consensus_timing import summarize
    from precision import proposals,repair_precision
    if p.get('transcript')=='Reviewed' or 'vocals' not in p['tracks']:
        raise ValueError('Optimisation needs editable English lyrics with isolated vocals.')
    validate_export(p)
    start=time.monotonic()
    cache=folder/'sync-fits.json'
    r=p.get('sync') or {}
    if not r.get('neural') or not cache.is_file() or hashlib.sha256(cache.read_bytes()).hexdigest()!=r.get('fitHash'):
        verify(folder,p,progress,deep=True)
    if not p['sync']['neural'].get('phrase'):compare(folder,p,progress)
    r=p['sync']
    fits=json.loads(cache.read_bytes())
    y=sig.resample_poly(sf.read(folder/'vocals.wav',dtype='float32')[0].mean(1),1,3)
    old=r['neural']['phrase']
    added=0
    if not old.get('retried') and any(not w['neural'].get('qwen') for w in r['words']):
        added=recover(p,y,Aligner(progress),progress)
        summarize(r)
        r['neural']['phrase'].update(retried=True,**{k:old[k] for k in ('groups','seconds') if k in old})
    progress('Testing individual moves against the saved audio')
    r['proposals']=proposals(p,r,fits,y)
    report=dict(recovered=added,locked=sum(protected(c) for c in p['cues']),applied=0,
                before=r['neural']['agreed'],rollback=False)
    if any(x['auto'] for x in r['proposals']):
        progress('Validating combined edits and protected lines')
        trial=deepcopy(p)
        try:
            repair_precision(folder,trial,'auto')
            validate_export(trial)
            if any(protected(c) and c!=d for c,d in zip(p['cues'],trial['cues'])) or not all(
                safe(a,b) for a,b in zip(r['words'],trial['sync']['words'])):
                raise ValueError('Combined edits failed the timing checks.')
        except ValueError as error:
            report.update(rollback=True,reason=str(error))
        else:
            p.update(trial)
            report['applied']=len(p['sync']['repair']['changes'])
    from ensemble import audit,listening_queue
    report['strictBefore']=r['ready']
    report['strictAfter']=p['sync']['ready']
    report['secondOpinion']=audit(folder,p,fits,y,progress)
    p['sync']['listeningQueue']=listening_queue(p)
    report.update(after=p['sync']['neural']['agreed'],seconds=round(time.monotonic()-start,2))
    p['sync']['optimisation']=report
    return bool(report['applied'])
