"""Non-destructive delivery checks. All scores are diagnostics, not probabilities."""
from pathlib import Path
import hashlib,os,json,subprocess,sys,time
from statistics import median
import numpy as np
from pipeline import ROOT,sf,sig,speaker_encoder,write_json
from timing import tokens
from validation import inspect_cue,validate_export
from vocal_checks import backing

VOWELS=set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())

def refit(folder,p,progress,ensemble=False):
    write_json(folder/'pending.json',p['cues'])
    try:
        cmd=[sys.executable,str(ROOT/'align.py'),str(folder),'--verify']
        if ensemble:cmd.append("--ensemble")
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True,encoding='utf8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf8'}) as proc:
            try:
                for entry in proc.stdout:
                    if entry.startswith('Checking phoneme'):progress(entry.strip())
                if proc.wait():raise ValueError('Phoneme verification failed. See the Pinokio terminal.')
            except BaseException:
                proc.kill()
                raise
        return json.loads((folder/'verification.json').read_text('utf8'))
    finally:
        for name in ('pending.json','verification.json'):(folder/name).unlink(missing_ok=True)

def word_check(w,alts,levels,voiced,floor,rapid):
    a,b=w['start'],w['end']
    phones=w.get('phones',[])
    alts=[v for v in alts if v and tokens(v['text'])==tokens(w['text'])]
    def interval(x,y):
        i=max(0,round(x*100))
        return slice(i,max(i+1,round(y*100)))
    def fraction(data):
        return float(data.mean()) if data.size else 0.
    sustained=any(q['end']-q['start']>=.32 and q['phone'].rstrip('012') in VOWELS and
                  fraction(voiced[interval(q['start'],q['end'])])>.55 for q in phones)
    tol=50 if rapid or b-a<.15 else 85
    endtol=145 if sustained else tol
    da=[round((v['start']-a)*1000) for v in alts]
    db=[round((v['end']-b)*1000) for v in alts]
    def offset(values):return round(median(values)) if values else None
    reasons=[]
    if not phones:reasons.append('No phonemes')
    if not alts:reasons.append('No matching refit')
    if fraction(levels[interval(a,b)]>floor)<.2:reasons.append('Little vocal energy')
    for label,values,limit in [('Start',da,tol),('End',db,endtol)]:
        if not values:continue
        if len(values)<2:continue
        if max(values)-min(values)>limit*1.5:reasons.append(label+' uncertain')
        elif min(values)>limit:reasons.append(label+' early')
        elif max(values)<-limit:reasons.append(label+' late')
        elif abs(offset(values))>limit:reasons.append(label+' uncertain')
    def seq(item):return [q['phone'].rstrip('012') for q in item.get('phones',[])]
    same=[v for v in alts if seq(v)==seq(w)]
    detail=[]
    for k,q in enumerate(phones):
        sl=interval(q['start'],q['end'])
        energy=fraction(levels[sl]>floor)
        voice=fraction(voiced[sl])
        vowel=q['phone'].rstrip('012') in VOWELS
        # Short closures can be quiet. Score vowels against pitch and energy,
        # consonants against the stability of their temporal boundaries.
        shifts=[max(abs(v['phones'][k][key]-q[key]) for key in ('start','end')) for v in same]
        diff=round(median(shifts)*1000) if shifts else None
        stable=max(0,1-diff/(2*(endtol if vowel else tol))) if shifts else None
        support=None if not shifts else round(100*stable*(.5+.3*energy+.2*voice if vowel else 1))
        detail.append(dict(phone=q['phone'],start=q['start'],end=q['end'],refits=len(same),
            deltaMs=diff,activePct=round(100*energy),voicedPct=round(100*voice),support=support))
    if phones and alts and not same:reasons.append('Pronunciation varies')
    if any(q['support'] is not None and q['support']<30 for q in detail):reasons.append('Weak phone support')
    if len(alts)==1:reasons.append('One refit only')
    if phones and len(same)==1 and len(alts)==2:reasons.append('Pronunciation varies')
    review=any(t in reasons for t in ('Start early','Start late','End early','End late','Little vocal energy'))
    return dict(review=review,text=w['text'],start=a,end=b,startDeltaMs=offset(da),endDeltaMs=offset(db),
        refits=len(alts),delivery='Held vowel' if sustained else 'Rapid' if rapid else 'Regular',
        flags=reasons,phones=detail)

def voice_review(cues,y,encode):
    # Exclude the current phrase when constructing the two or more singer references.
    clips={}
    layers=[]
    for i,c in enumerate(cues):
        a,b=c['start'],c['end']
        clip=y[round(a*16000):round(b*16000)]
        if len(clip)<12800:continue
        if backing(clip[:160000]):
            layers.append(i)
            continue
        if encode and c.get('role','').startswith('Voice ') and np.std(clip)>.001:
            clips[i]=encode(clip)
    trusted=[i for i in clips if cues[i]['end']-cues[i]['start']>=1.25 and cues[i].get('voiceMargin',0)>=.1]
    groups={cues[i]['role'] for i in trusted}
    suggestions=[]
    if len(groups)>=2:
        for i,v in clips.items():
            def similarity(role):
                refs=[float(np.dot(v,clips[j])) for j in trusted if i!=j and cues[j]['role']==role]
                return float(np.median(sorted(refs)[-5:])) if len(refs)>=3 else None
            scores={g:similarity(g) for g in groups}
            current=cues[i]['role']
            if current not in groups or None in scores.values():continue
            best=max(scores,key=scores.get)
            if scores[best]>.35 and scores[best]-scores[current]>.1:
                suggestions.append(dict(cue=i+1,start=cues[i]['start'],role=current,suggested=best))
    return suggestions,[dict(cue=i+1,start=cues[i]['start'],text=cues[i]['text']) for i in layers]

def signals(p,y):
    levels=20*np.log10(np.sqrt((y[:len(y)//160*160].reshape(-1,160)**2).mean(1))+1e-8)
    floor=max(-57.,float(np.percentile(levels,90))-30)
    voiced=np.zeros(len(levels),bool)
    for stamp,hz in p.get('pitch',[]):
        i=int(stamp*100)
        if hz>0:voiced[max(0,i-1):i+2]=True
    return levels,voiced,floor

def compute(p,fits,y,encode=None,previous=None,evidence=None,analysis=None,preview=False):
    levels,voiced,floor=analysis or signals(p,y)
    rows=[];total=0;agrees=[];warnings=[]
    for i,c in enumerate(p['cues']):
        info=inspect_cue(c)
        total+=info['expected']
        if 'agreement' in c:agrees.append(c['agreement'])
        ws=c.get('words',[])
        if c.get('shiftWarning'):warnings.append(i+1)
        for j,w in enumerate(ws):
            alt=[fit[j] for fit in fits[i] if len(fit)==len(ws)]
            rapid=len(ws)>=3 and len(ws)/max(.01,c['end']-c['start'])>=4
            item=word_check(w,alt,levels,voiced,floor,rapid)
            if info['extra'] or info['untimed']:item['flags'].append('Incomplete lyric match')
            if c.get('shiftWarning') and j==0:
                item['flags'].append('Check nearby audio')
                item['review']=True
            window=[key for key in ('start','end') if any(v and v.get('clip'+key.title()) for v in alt)]
            if window:
                item['window']=window
                # Preserve the historic diagnostics while de-prioritising clipped edges.
                if all(any(f.startswith(k.title()+' ') for k in window) or f=='Weak phone support'
                       for f in item['flags']):item['review']=False
            rows.append(dict(cue=i+1,index=j,**item))
    comparable=[r for r in rows if r['refits']==2]
    stable=sum(not any(t.startswith(('Start','End')) for t in r['flags']) for r in comparable)
    ready=sum(not r['flags'] for r in rows)
    if previous is None:
        voices,layers=voice_review(p['cues'],y,encode) if 'vocals' in p['tracks'] else ([],[])
    else:
        voices,layers=previous['voiceSuggestions'],previous['backing']
    result=dict(envelope=np.clip(np.rint(levels),-90,6).astype(int).tolist(),words=rows,total=total,compared=len(comparable),stable=stable,ready=ready,
        lyricAgreement=round(100*sum(agrees)/len(agrees),1) if agrees else None,lyricLines=len(agrees),
        timing=round(100*stable/len(comparable),1) if comparable else None,
        readiness=round(100*ready/total,1) if total else None,voiceSuggestions=voices,backing=layers,
        source='vocals' if 'vocals' in p['tracks'] else 'mix',shiftCues=warnings)
    if previous and previous.get('neural'):
        evidence=dict(device=previous['neural']['device'],rows=[w['neural'] for w in previous['words']])
    if evidence:
        from crosscheck import attach
        attach(result,evidence)
    if previous and previous.get('neural',{}).get('phrase') and 'phrase' in result.get('neural',{}):
        for key in ('seconds','groups','retried'):
            if key in previous['neural']['phrase']:
                result['neural']['phrase'][key]=previous['neural']['phrase'][key]
    if preview:return result
    from precision import proposals
    result["proposals"]=proposals(p,result,fits,y)
    return result

def verify(folder,p,progress,deep=False):
    start=time.monotonic()
    if not any(c.get('words') for c in p['cues']):raise ValueError('Align the lyrics before checking lip sync.')
    validate_export(p)
    progress('Preparing two alternate vocal alignments')
    fits=refit(folder,p,progress)
    stem='vocals' in p['tracks']
    y=sf.read(folder/('vocals.wav' if stem else 'mix.wav'),dtype='float32')[0].mean(1)
    y=sig.resample_poly(y,1,3)
    progress('Checking pitch, phonemes and voice assignments')
    encode=None;warning=''
    if stem and len({c['role'] for c in p['cues'] if c['role'].startswith('Voice ')})>1:
        try:encode=speaker_encoder(progress)
        except Exception:warning='Speaker model unavailable. Voice comparison skipped.'
    evidence=None
    if deep:
        if not stem:raise ValueError('Neural comparison needs the Full four-stem analysis.')
        from neural import scan
        evidence=scan(folder,p,y,fits,progress)
    p['sync']=compute(p,fits,y,encode,evidence=evidence)
    cache=folder/'sync-fits.json'
    write_json(cache,fits)
    p['sync'].update(seconds=round(time.monotonic()-start,2),warning=warning,
                     fitHash=hashlib.sha256(cache.read_bytes()).hexdigest())

def fine_edit(folder,p,changes):
    previous=p.get('sync')
    adjust(p,changes)
    # Reuse the original independent fits only for this exact scan. The edit
    # cannot change cue boundaries, pronunciation, roles or the word sequence.
    cache=folder/'sync-fits.json'
    if not cache.is_file():return
    raw=cache.read_bytes()
    if previous.get('fitHash')!=hashlib.sha256(raw).hexdigest():return
    y=sf.read(folder/(previous['source']+'.wav'),dtype='float32')[0].mean(1)
    y=sig.resample_poly(y,1,3)
    refreshed=compute(p,json.loads(raw),y,previous=previous)
    refreshed.update(seconds=previous['seconds'],warning=previous['warning'],
                     fitHash=previous['fitHash'],reused=True)
    p['sync']=refreshed

def adjust(p,changes):
    """Apply explicit millisecond edits to a copy. Linked edges stay joined."""
    from copy import deepcopy
    if p.get('transcript')=='Reviewed' or not p.get('sync'):
        raise ValueError('Check an editable project first.')
    if not isinstance(changes,list) or not changes:raise ValueError('Choose a boundary to edit.')
    cues=deepcopy(p['cues'])
    for change in changes:
        i,j,k=change['cue']-1,change['index'],change['phone']
        if min(i,j,k)<0:raise ValueError('Invalid timing selection.')
        c=cues[i];ws=c['words'];w=ws[j];phones=w['phones'];ph=phones[k]
        edge=change['edge']
        if c.get('reviewed') or edge not in ('start','end'):raise ValueError('Protected or invalid boundary.')
        old=ph[edge]
        new=round(float(change['time']),3)
        if not np.isfinite(new) or abs(new-old)>.5:raise ValueError('Adjust a boundary by up to 500 ms per pass.')
        step=-1 if edge=='start' else 1
        other='end' if step==-1 else 'start'
        ph[edge]=new
        if 0<=k+step<len(phones):
            adjacent=phones[k+step]
            if adjacent[other]==old:adjacent[other]=new
        elif w[edge]==old:
            w[edge]=new
            if 0<=j+step<len(ws) and ws[j+step][other]==old:
                neighbour=ws[j+step]
                neighbour[other]=new
                ns=neighbour.get('phones',[])
                if ns and ns[0 if step==1 else -1][other]==old:ns[0 if step==1 else -1][other]=new
        c['timingEdited']=True
    validate_export({**p,'cues':cues})
    p.update(cues=cues,manualEdits=True)
    p.pop('sync',None)
