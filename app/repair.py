"""Local English second pass. All times are relative to decoded sample zero."""
import itertools, sys, gc, subprocess, json, re
from difflib import SequenceMatcher
from validation import inspect_cue
from timing import clean, locate, tokens, direct_cues
from consensus import reconcile
from vocal_checks import review_audio,confidence
from arrangement import suggestions, arrange
import numpy as np
from pipeline import whisper_pass,ROOT, MODELS, weight, write_json, sig, sf, voices, speaker_encoder

def activity(p):
    levels=np.array(p['tracks'].get('vocals',{}).get('levels',[]))
    if not levels.size:return levels.astype(bool)
    return levels>max(-50,np.percentile(levels,90)-16)

def ranges(mask):
    edges=np.flatnonzero(np.diff(np.r_[0,mask,0]))
    return [(int(i),int(j)) for i,j in edges.reshape(-1,2)]

def gaps(p):
    active=activity(p)
    for c in p['cues']:
        if c['text'] and c['text']!='[Review audio]':
            active[round(c['start']*10):round(c['end']*10)]=False
    holes=[]
    for i,j in ranges(active):
        if holes and i-holes[-1][1]<=4:holes[-1][1]=j
        else:holes.append([i,j])
    return [(i/10,min(j/10,p['duration'])) for i,j in holes if j-i>=14 and active[i:j].sum()>=9]

def audit(p):
    flags=[]
    def flag(a,b,why):flags.append(dict(start=a,end=b,reason=why))
    for a,b in gaps(p):flag(a,b,'Vocal energy without lyrics')
    words=phones=aligned=covered=timed=predicted=0
    incomplete=[]
    for c in p['cues']:
        ws=c.get('words',[])
        info=inspect_cue(c)
        words+=info['expected']
        timed+=info['timed']
        covered+=info['covered']
        if info['missing'] or info['problems'] or info['extra']:
            incomplete.append(dict(start=c['start'],end=c['end'],**info))
        for issue in info['problems']:flag(c['start'],c['end'],issue)
        if info['extra']:flag(c['start'],c['end'],'Check unmatched word records')
        phones+=sum(len(w.get('phones',[])) for w in ws)
        if info['untimed']:flag(c['start'],c['end'],'Missing word times · '+', '.join(info['untimed'])[:160])
        elif info['missing']:flag(c['start'],c['end'],'Incomplete phonemes · '+', '.join(info['missing'])[:160])
        elif not info['extra'] and not info['problems']:aligned+=1
        if c.get('text_review') or c.get('agreement',1)<.46 or c['text']=='[Review audio]':
            flag(c['start'],c['end'],'Check lyric against audio')
        if c.get('voiceMargin',1)<.1:flag(c['start'],c['end'],'Similar voice matches — check performer')
        if c.get('recovered'):flag(c['start'],c['end'],'Check recovered lyric')
        for w in ws:
            if w.get('predictedPronunciation'):
                predicted+=1
                flag(w['start'],w['end'],'Check predicted pronunciation · '+w['text'])
            if w['end']-w['start']>2:flag(w['start'],w['end'],'Check long word')
    p['aligned']=aligned
    scores=[v for c in p['cues'] if (v:=confidence(c)) is not None]
    for c in p['cues']:
        if c.get('shiftWarning'):flag(c['start'],c['end'],'Check timing against nearby audio')
    if 'lyricReview' in p:
        p['lyricReview']=[r for r in p['lyricReview'] if r['index']<len(p['cues'])
                        and p['cues'][r['index']]['start']==r['start']
                        and p['cues'][r['index']]['text']==(r['text'] if r.get('applied') else r['original'])]
    p['comparisons']=suggestions(p['cues']) if p.get('transcript')!='Reviewed' else []
    p['quality']=dict(confidence=round(sum(scores)/len(scores),1) if scores else None,scored=len(scores),words=words,timed=timed,predicted=predicted,incomplete=incomplete,covered=covered,phones=phones,aligned=aligned,flags=sorted(flags,key=lambda x:x['start']),
                      vocalCheck='vocals' in p['tracks'])

def evidence(y,device,progress):
    import torch,torchaudio as ta
    progress('Checking English lyrics with Wav2Vec2')
    bundle=ta.pipelines.WAV2VEC2_ASR_BASE_960H
    model=ta.models.wav2vec2_model(**bundle._params)
    state=torch.load(weight('english-ctc.pt',progress),map_location='cpu',weights_only=True)
    for k in ['aux.weight','aux.bias']:state[k]=state[k][[0]+list(range(4,32))]
    model.load_state_dict(state)
    del state
    model.eval().to(device)
    result=[]
    with torch.inference_mode():
        for s in range(0,len(y),14*16000):
            progress(f'Listening with Wav2Vec2 · {device.upper()} · block {s//224000+1} of {(len(y)+223999)//224000}')
            start=max(0,s-32000)
            x=torch.from_numpy(y[start:s+256000])[None].to(device)
            logits=model(x)[0][0]
            offset=(s-start)//320
            result.append(logits[offset:offset+700].log_softmax(-1).cpu().numpy())
    scores=np.concatenate(result)
    result=scores.argmax(-1).tolist()
    labels=bundle.get_labels()
    def decode(a,b):
        ids=result[round(a*50):round(b*50)]
        return ''.join(labels[i] for i,_ in itertools.groupby(ids) if i).replace('|',' ').strip().lower()
    decode.scores=scores
    decode.labels=labels
    return decode

def agreement(s,t):
    def norm(x):return re.sub('[^a-z]','',x.lower())
    return round(SequenceMatcher(None,norm(s),norm(t),autojunk=False).ratio(),3)

def trim(p):
    active=activity(p)
    if not len(active):return
    rows=[]
    for c in p['cues']:
        ws=c.get('words',[])
        if c.get('edited') or not any(w['end']-w['start']>2 for w in ws):
            rows.append(c);continue
        a,b=round(c['start']*10),round(c['end']*10)
        runs=[(a+i,a+j) for i,j in ranges(active[a:b]) if j-i>=2]
        if not runs:rows.append(c);continue
        islands=[]
        for i,j in runs:
            if islands and i-islands[-1][1]<10:islands[-1][1]=j
            else:islands.append([i,j])
        groups=[[] for _ in islands]
        for w in ws:
            idx=min(range(len(islands)),key=lambda n:abs(np.clip(w['end']*10-1,*islands[n])-(w['end']*10-1)))
            groups[idx].append(w)
        if len(groups)>1 and len(groups[0])==1 and len(groups[-1])>=4 and islands[-1][0]-islands[0][1]>30:
            groups[-1][:0]=groups[0];groups[0]=[]
        for (i,j),group in zip(islands,groups):
            if not group:continue
            start=max(c['start'],i/10)
            end=min(c['end'],j/10)
            if len(group)>1 and group[1]['end']-start>1.1:
                start=round(group[1]['end']-.68,3)
            if start>=end:continue
            rows.append(dict(start=start,end=end,text=' '.join(w['text'] for w in group),role=c['role'],text_review=True))
    p['cues']=rows

def recover(folder,p,y,device,decode,progress):
    import whisper
    missing=[(a,b) for a,b in gaps(p) if b-a>=2]
    if not missing:return
    p['alternatives']=[]
    progress('Loading English recovery model')
    models={key:whisper.load_model(key,device=device,download_root=str(MODELS)) for key in ['small.en','base.en']}
    mix=sig.resample_poly(sf.read(folder/'mix.wav',dtype='float32')[0].mean(1),1,3)
    for a,b in missing:
        # A short orphan after a long skip can belong to the previous phrase.
        orphan=next((c for c in p['cues'] if abs(c['start']-b)<.06 and len(c['text'].split())==1
                     and not c.get('edited') and b-a>8 and c['end']-b<=2 and decode
                     and agreement(c['text'],decode(b,c['end']))<.35),None)
        left=max([a]+[c['end'] for c in p['cues'] if c['end']<=a+.06])
        right=min([orphan['end'] if orphan else b]+[c['start'] for c in p['cues'] if c['start']>=b-.06 and c is not orphan])
        start=left
        while start<right-.2:
            offset=max(0,round(start-(.3 if start==left else .6),3))
            end=min(right,round(start+14.5,3))
            if right-end<2:end=right
            progress(f'Checking mix and vocal stem at {start:.1f}–{end:.1f}s')
            target=decode(start,end) if decode else ''
            candidates=[]
            for key,source,audio in [('small.en','mix',mix),('small.en','vocals',y),('base.en','mix',mix),('base.en','vocals',y)]:
                model=models[key]
                piece=audio[round(offset*16000):round(end*16000)]
                result=whisper_pass(model,piece,progress,f'Checking {start:.1f}s · {key} / {source}',language='en',word_timestamps=True,fp16=device=='cuda',
                                        temperature=0.,condition_on_previous_text=False,no_speech_threshold=None)
                rows=[]
                for seg in result['segments']:
                    if seg.get('compression_ratio',0)>2.8 or seg.get('avg_logprob',0)<-1.35:continue
                    words=[]
                    for w in seg.get('words',[]):
                        lo=max(start,round(offset+w['start'],3),rows[-1]['end'] if rows else start)
                        hi=min(end,round(offset+w['end'],3))
                        if hi>lo and w['word'].strip():words.append(dict(start=lo,end=hi,text=w['word'].strip()))
                    if not words:continue
                    rows.append(dict(start=words[0]['start'],end=words[-1]['end'],words=words,
                                     text=' '.join(w['text'] for w in words),role='Unassigned',recovered=key+' '+source))
                if not rows:continue
                text=' '.join(c['text'] for c in rows)
                score=agreement(text,target) if target else .4
                p['alternatives'].append(dict(start=start,end=end,source=key+' / '+source,
                                              text=text,agreement=score if target else None))
                if score<.18:continue
                candidates.append((score+.16*min(1,len(text)/(8*(end-start))),rows))
            if candidates:
                rows=max(candidates,key=lambda r:r[0])[1]
                if orphan and rows[-1]['end']>orphan['start']:
                    p['cues'].remove(orphan);orphan=None
                p['cues']=[c for c in p['cues'] if c['text']!='[Review audio]' or c['end']<=start or c['start']>=end]
                p['cues'].extend(rows)
            start=end
    p['cues'].sort(key=lambda c:c['start'])

def seed_missing(folder,p,progress):
    """Recover missing word anchors inside saved cue boundaries, including manual edits."""
    missing=[c for c in p['cues'] if not c.get('reviewed') and c['text']!='[Review audio]'
             and not c.get('words') and tokens(c['text']) and c['end']-c['start']<=26]
    if not missing:return
    import torch
    path=folder/('vocals.wav' if 'vocals' in p['tracks'] else 'mix.wav')
    # Keep the same 14-second Wav2Vec2 frame grid as full-track verification.
    start=max(0,14*(int(min(c['start'] for c in missing)//14)-1))
    stop=14*(int(max(c['end'] for c in missing)//14)+1)+2
    y=sf.read(path,start=start*48000,stop=stop*48000,dtype='float32')[0].mean(1)
    small=sig.resample_poly(y,1,3)
    device='cuda' if p.get('device')=='cuda' and torch.cuda.is_available() else 'cpu'
    try:
        decode=evidence(small,device,progress)
    except RuntimeError:
        if device!='cuda':raise
        progress('Retrying word alignment on CPU')
        decode=evidence(small,'cpu',progress)
    from timing import anchors
    for c in missing:
        a,b=c['start']-start,c['end']-start
        audio=small[round(a*16000):round(b*16000)]
        if not len(audio) or np.mean(audio*audio)<1e-6:continue
        ws=anchors(decode.scores,decode.labels,a,b,tokens(c['text']))
        if not ws:continue
        for w in ws:
            w['start']=round(w['start']+start,3)
            w['end']=round(w['end']+start,3)
        c.update(words=ws,alignment='Wav2Vec2 CTC')

def align(folder,p,progress):
    from optimise import protected
    from copy import deepcopy
    keep={i:deepcopy(c) for i,c in enumerate(p['cues']) if protected(c) and c.get('words')}
    try:seed_missing(folder,p,progress)
    except Exception as exc:p['errors'].append('Word anchor retry failed · '+str(exc)[:180])

    for i,c in keep.items():p['cues'][i]=c
    progress('Aligning English words and phonemes')
    write_json(folder/'pending.json',p['cues'])
    try:
        subprocess.run([sys.executable,str(ROOT/'align.py'),str(folder)],check=True,timeout=1500)
        for row in json.loads((folder/'alignment.json').read_text('utf8')):
            if row['index'] in keep:continue
            c=p['cues'][row['index']]
            before=inspect_cue(c)
            after=inspect_cue({**c,'words':row['words']})
            if after['problems'] or after['covered']<before['covered'] or after['timed']<before['timed']:continue
            c['words']=row['words']
            c['alignment']='PocketSphinx' if all(w.get('phones') for w in row['words']) else 'Partial PocketSphinx'
    finally:(folder/'pending.json').unlink(missing_ok=True)
    p['version']=6
    audit(p)

def enhance(folder,p,device,progress,direct=None):
    import torch
    progress('Checking vocal coverage')
    stem='vocals' in p['tracks']
    y=sf.read(folder/('vocals.wav' if stem else 'mix.wav'),dtype='float32')[0].mean(1)
    small=sig.resample_poly(y,1,3)
    auto=p['transcript'] not in ('Imported','Reviewed','off')
    stable=not p.get('fresh') and p.get('version',0)>=3 and bool(p.get('quality')) and any('acousticText' in c for c in p['cues'])
    if auto and not stable and not p.get('manualEdits'):trim(p)
    def run(fn):
        for where in ([device,'cpu'] if device=='cuda' else ['cpu']):
            try:return fn(where)
            except Exception as exc:
                p['errors'].append(f'{where} · {str(exc)[:240]}')
                if where=='cuda':progress('Retrying on CPU')
            gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
    decode=run(lambda where:evidence(small,where,progress))
    if direct:
        if not decode:raise RuntimeError('English audio alignment failed. '+str(p['errors'][-1:]))
        progress('Matching reference words directly to the audio')
        p['cues']=direct_cues(direct,decode.scores,decode.labels,p['duration'])
        p['directLyrics']=direct
    if auto and stem and not stable and not p.get('manualEdits'):
        run(lambda where:recover(folder,p,small,where,decode,progress))
        trim(p)
        clean(p,decode)
    cues=p['cues']
    if decode and not stable:
        progress('Locating words using independent English alignment')
        try:
            if not direct:locate(p,decode.scores,decode.labels,auto and stem and not p.get('manualEdits'))
        except Exception as exc:p['errors'].append('CTC alignment · '+str(exc)[:180])
        for c in cues:
            alt=decode(c['start'],c['end'])
            c.update(acousticText=alt,agreement=agreement(c['text'],alt))
    if direct:
        if not any(c['agreement']>=.32 for c in cues):
            p['errors'].append('Weak audio match throughout. Verify the lyric sheet and check timing before using this export.')
    if (stem or direct) and cues and not p.get('manualEdits') and (p.get('fresh') or any(c['role']=='Unassigned' for c in cues)):
        progress('Comparing voices on repaired cues')
        count=p.get('voiceCount',len({c['role'] for c in cues if c['role'].startswith('Voice ')}))
        enc=run(lambda _:speaker_encoder(progress)) if count>1 and stem else None
        old=[c['role'] for c in cues]
        pitch=run(lambda _:voices(y,cues,count,enc))
        if pitch is not None:
            p['pitch']=pitch
            p['grouping']='CAMPPlus' if enc else 'Pitch and spectrum'
            # Keep cluster names consistent with existing assignments.
            labels=sorted(set(c['role'] for c in cues)-{'Unassigned'})
            if p.get('fresh'):
                ordered=list(dict.fromkeys(c['role'] for c in cues if c['role'] in labels and c['end']-c['start']>=.8))
                ordered.extend(label for label in labels if label not in ordered)
                mapping=dict(zip(ordered,labels))
                for c in cues:c['role']=mapping.get(c['role'],c['role'])
            elif 1<len(labels)<=6:
                from collections import Counter
                votes=Counter((c['role'],r) for c,r in zip(cues,old))
                best=max(itertools.permutations(labels),key=lambda perm:sum(votes[pair] for pair in zip(labels,perm)))
                mapping=dict(zip(labels,best))
                for c in cues:c['role']=mapping.get(c['role'],c['role'])
    if direct:
        progress('Checking weak lines, repeated phrases and vocal layers')
        review_audio(p,small,decode,progress)
    if p.get('fresh') or p.get('refreshStructure'):arrange(p)
    p.pop('fresh',None)
    p.pop('refreshStructure',None)
    if auto and stem and decode and p.get('deep',True):
        run(lambda where:reconcile(folder,p,where,decode,progress))
        for c in cues:
            if 'acousticText' not in c:
                alt=decode(c['start'],c['end'])
                c.update(acousticText=alt,agreement=agreement(c['text'],alt))
    p['version']=6
    if cues:
        try:align(folder,p,progress)
        except Exception as exc:p['errors'].append('Alignment failed · '+str(exc)[:240])
    audit(p)
