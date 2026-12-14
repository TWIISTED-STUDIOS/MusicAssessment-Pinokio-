"""Independent lyric passes on the vocal stem and full mix."""
import json,re
from collections import defaultdict,Counter
from difflib import SequenceMatcher
from timing import tokens
from pipeline import sf,sig,MODELS,write_json,whisper_pass

def passes(folder,device,progress):
    import whisper,torch,gc
    paths=[('base.en','mix'),('small.en','vocals')]
    results={}
    for name,source in paths:
        cache=folder/('v4-'+name+'-'+source+'.json')
        key=name+' / '+source
        if cache.exists():
            try:
                results[key]=json.loads(cache.read_text('utf8'))
                continue
            except (ValueError,OSError):pass
        progress('Checking lyrics · '+key)
        audio=sig.resample_poly(sf.read(folder/(source+'.wav'),dtype='float32')[0].mean(1),1,3)
        model=whisper.load_model(name,device=device,download_root=str(MODELS))
        try:
            data=whisper_pass(model,audio,progress,'Cross-check · '+key,language='en',fp16=device=='cuda',temperature=0.,
                                  condition_on_previous_text=False,word_timestamps=True)
            rows=[]
            for s in data['segments']:
                if s.get('compression_ratio',0)>2.8 or s.get('avg_logprob',0)<-1.2:continue
                rows.extend(dict(text=w['word'].strip(),start=float(w['start']),end=float(w['end']),
                                 probability=round(float(w['probability']),4)) for w in s.get('words',[]))
            write_json(cache,rows)
            results[key]=rows
        finally:
            del model
            gc.collect()
            if device=='cuda':torch.cuda.empty_cache()
    return results


def stream(cues):
    rows=[]
    for i,c in enumerate(cues):
        names=tokens(c['text'])
        words=c.get('words',[])
        for j,name in enumerate(names):
            stamp=words[j] if len(words)==len(names) else c
            rows.append((name,(stamp['start']+stamp['end'])/2,i,j))
    return rows

def compare(left,right,source,proposals,limit):
    """Bound substitutions with matching words. Limit displacement on audio passes."""
    a=[r[0] for r in left]
    b=[r[0] for r in right]
    for op,i,j,k,l in SequenceMatcher(None,a,b,autojunk=False).get_opcodes():
        if op!='replace' or j-i>4 or l-k>4:continue
        if left[i][2]!=left[j-1][2]:continue
        if limit is not None and max(abs(left[x][1]-right[y][1]) for x,y in ((i,k),(j-1,l-1)))>limit:continue
        if limit is None and abs(left[i][1]-right[k][1])<10:continue
        if i==0 and j==len(a):continue
        if i>0 and k>0 and a[i-1]!=b[k-1]:continue
        if j<len(a) and l<len(b) and a[j]!=b[l]:continue
        key=(left[i][2],left[i][3],left[j-1][3]+1,tuple(b[k:l]))
        proposals[key].add(source)

def collect(p,alternates):
    rows=stream(p['cues'])
    proposals=defaultdict(set)
    for source,words in alternates.items():
        compare(rows,stream(words),source,proposals,2.0)
    runs=p.get('repeatedPassages',[])
    segments=[[w for w in rows if a<=w[1]<b] for a,b in runs]
    for i,left in enumerate(segments):
        for j,right in enumerate(segments):
            if i!=j and abs(len(left)-len(right))<=.5*max(len(left),len(right)):
                compare(left,right,'Repeat '+str(j+1),proposals,None)
    return proposals

def substitute(text,start,end,words):
    spans=list(re.finditer(r"[A-Za-z]+(?:['’][A-Za-z]+)?",text))
    a,b=spans[start].start(),spans[end-1].end()
    phrase=' '.join(words)
    if text[a:b].isupper():phrase=phrase.upper()
    elif text[a].isupper():phrase=phrase.capitalize()
    return text[:a]+phrase+text[b:]

def score(block,labels,names):
    import torch
    ids=[labels.index(ch) for ch in '|'.join(names).upper()]
    if not ids or len(ids)>len(block):return None
    with torch.inference_mode():
        value=torch.nn.functional.ctc_loss(torch.as_tensor(block)[:,None,:],torch.tensor(ids),
                                           [len(block)],[len(ids)],reduction='sum')
    return round(-float(value),2) if torch.isfinite(value) else None

def evaluate(p,alternates,scores,labels):
    proposals=collect(p,alternates)
    changes=[]
    for (i,j,k,replacement),sources in proposals.items():
        c=p['cues'][i]
        if c.get('edited') or c.get('reviewed') or c['end']-c['start']>25:continue
        names=tokens(c['text'])
        if len(names)>100:continue
        candidate=names[:j]+list(replacement)+names[k:]
        frames=scores[round(c['start']*50):round(c['end']*50)]
        old,new=[score(frames,labels,x) for x in (names,candidate)]
        if old is None or new is None:continue
        delta=round(new-old,2)
        repeat=any(s.startswith('Repeat') for s in sources)
        if delta<1 and not repeat and len(sources)<2:continue
        changes.append(dict(index=i,start=c['start'],end=c['end'],original=c['text'],
                            text=substitute(c['text'],j,k,replacement),sources=sorted(sources),
                            gain=delta,span=[j,k],replacement=list(replacement)))
    return sorted(changes,key=lambda row:-row['gain'])

def hook_options(p,scores,labels):
    """Compare short doubled phrases across performances. Never auto-apply dictionary guesses."""
    from pocketsphinx import Decoder
    groups=defaultdict(list)
    for i,c in enumerate(p['cues']):
        seq=tokens(c['text'])
        n=len(seq)//2
        if 2<=n<=4 and seq[:n]==seq[n:] and not c.get('edited'):
            groups[tuple(seq[1:n])].append((i,seq[0]))
    rows=[]
    dictionary=None
    for tail,items in groups.items():
        originals={w for _,w in items}
        if len(items)<2 or len(originals)<2 or len(originals)>6:continue
        if dictionary is None:dictionary=Decoder(loglevel='FATAL')
        options=set(originals)
        for word in originals:
            if not 4<=len(word)<=10:continue
            for k in range(1,len(word)-1):
                alt=word[:k]+word[k+1:]
                if word[k] not in "aeiouy'" and dictionary.lookup_word(alt):options.add(alt)
        gains=defaultdict(list)
        for i,word in items:
            c=p['cues'][i]
            block=scores[round(c['start']*50):round(c['end']*50)]
            if not 5<len(block)<500:continue
            baseline=score(block,labels,(word,*tail)*2)
            if baseline is None:continue
            for alt in sorted(options):
                value=score(block,labels,(alt,*tail)*2)
                if value is not None:gains[alt].append((i,word,round(value-baseline,2)))
        choices=[(sum(x[2] for x in data),alt) for alt,data in gains.items()
                 if len(data)==len(items) and min(x[2] for x in data)>=0 and sum(x[2]>2 for x in data)>=2]
        if not choices:continue
        _,best=max(choices)
        for i,word,gain in gains[best]:
            if word==best:continue
            c=p['cues'][i]
            text=substitute(c['text'],len(tail)+1,len(tail)+2,[best])
            rows.append(dict(index=i,start=c['start'],end=c['end'],original=c['text'],
                text=substitute(text,0,1,[best]),gain=gain,hook=True,
                sources=[f'Repeated hook · {len(items)} takes','Pronunciation dictionary']))
    return rows

def decisions(p,alternates,scores,labels):
    if p.get('manualEdits') or p.get('transcript') in ('Imported','Reviewed','off'):return []
    ranked=evaluate(p,alternates,scores,labels)
    def consensus(row):
        return (sum(key.startswith('Repeat ') for key in row['sources'])>=2
                and any(key in alternates for key in row['sources']))
    ranked.sort(key=consensus,reverse=True)
    options=hook_options(p,scores,labels)+ranked
    used=set()
    output=[]
    for row in options:
        i=row['index']
        if i in used:continue
        if not row.get('hook'):
            repeat=any(s.startswith('Repeat ') for s in row['sources'])
            if row['gain']<3 and not consensus(row):continue
            # Keep low-support or multi-word rewrites for a human listener.
            simple=row['span'][1]-row['span'][0]==len(row['replacement'])==1
            if not simple and len(row['sources'])<2:continue
            if not repeat and len(row['sources'])<2 and row['gain']<7:continue
            # Require a confident alternate decode near this line as well as the acoustic score.
            supported=any(w.get('probability',0)>=.35 and tokens(w['text'])==row['replacement']
                          and row['start']-.6<=(w['start']+w['end'])/2<=row['end']+.6
                          for key in row['sources'] for w in alternates.get(key,[]))
            row['automatic']=simple and supported and row['gain']>=8 and len(row['sources'])>=2
        else:row['automatic']=False
        used.add(i)
        output.append(row)
    return sorted(output,key=lambda r:r['start'])

def replace_line(c,text):
    names=tokens(text)
    old=c.get('words',[])
    if len(names)==len(old) and all(len(tokens(w['text']))==1 for w in old):
        c['words']=[w if tokens(w['text'])==[word] else dict(text=word,start=w['start'],end=w['end'],method='Previous word interval')
                    for w,word in zip(old,names)]
    else:c['words']=[]
    c['text']=text
    for key in ('alignment','agreement','acousticText'):c.pop(key,None)

def apply_choices(p,chosen,automatic=False):
    for row in p.get('lyricReview',[]):
        i=row['index']
        if i not in chosen:continue
        c=p['cues'][i]
        current=row['text'] if row.get('applied') else row['original']
        if c['text']!=current or c['start']!=row['start']:raise ValueError('Lyrics changed. Reload this project.')
        row['applied']=not row.get('applied',False)
        replace_line(c,row['text'] if row['applied'] else row['original'])
        if not automatic:c['edited']=True
    if not automatic:p['manualEdits']=True

def reconcile(folder,p,device,decode,progress):
    if p.get('manualEdits') or p.get('lyricsChecked') or not p['cues']:return
    alt=passes(folder,device,progress)
    progress('Comparing repeated lines and scoring alternate readings')
    p['lyricReview']=decisions(p,alt,decode.scores,decode.labels)
    apply_choices(p,{row['index'] for row in p['lyricReview'] if row['automatic']},automatic=True)
    p['lyricsChecked']=True

def lyric_lines(text):
    if len(text)>100000 or '\x00' in text or '-->' in text:
        raise ValueError('Use plain UTF-8 lyrics without timestamps, up to 100,000 characters.')
    lines=[s.strip() for s in text.splitlines() if tokens(s) and not re.fullmatch(r'\s*\[.*\]\s*',s)]
    if not 3<=sum(len(tokens(s)) for s in lines)<=5000 or len(lines)>1200:
        raise ValueError('Use 3 to 5,000 English words in performance order, including repeats.')
    return lines

def guide(p,text):
    """Map each lyric line to matching words, refusing unsupported or ambiguous gaps."""
    lines=lyric_lines(text)
    src=stream(p['cues'])
    target=[word for line in lines for word in tokens(line)]
    if not src or not 3<=len(target)<=5000 or len(src)>6000 or len(lines)>1200:
        raise ValueError('Start with an English transcript and provide the full song, one lyric per line.')
    matcher=SequenceMatcher(None,[r[0] for r in src],target,autojunk=False)
    if matcher.ratio()<.65:raise ValueError('Lyrics differ too much from this track. Include repeated lines in performance order.')
    positions={}
    for a,b,n in matcher.get_matching_blocks():
        for i in range(n):positions[b+i]=a+i
    blocks=[]
    start=0
    for line in lines:
        end=start+len(tokens(line))
        matches=[(k,positions[k]) for k in range(start,end) if k in positions]
        blocks.append((line,start,end,matches))
        start=end
    # Bracket unmatched text between known neighbours using relative word counts.
    import numpy as np
    keys=list(positions)
    if len(keys)<2:raise ValueError('Too few matching words.')
    edges=np.interp([r[1]-.5 for r in blocks]+[len(target)-.5],
                    [-.5,*keys,len(target)-.5],[-.5,*positions.values(),len(src)-.5])
    cuts=[int(round(t+.5)) for t in edges]
    def bounds(index):
        _,_,i,j=src[index]
        c=p['cues'][i]
        words=c.get('words',[])
        if len(words)==len(tokens(c['text'])):return words[j]['start'],words[j]['end']
        count=len(tokens(c['text']))
        step=(c['end']-c['start'])/count
        return c['start']+j*step,c['start']+(j+1)*step
    cues=[]
    for n,(line,first,last,matches) in enumerate(blocks):
        i,j=cuts[n:n+2]
        if j<=i:raise ValueError(f'Cannot locate line {n+1}. Combine it with an adjacent line or use timed captions.')
        a,b=round(bounds(i)[0],3),round(bounds(j-1)[1],3)
        if a>=b or b-a>26 or (cues and a<cues[-1]['end']):
            raise ValueError(f'Uncertain timing at lyric line {n+1}. Check line breaks or import timed captions.')
        roles=[p['cues'][r[2]]['role'] for r in src[i:j]]
        role=Counter(roles).most_common(1)[0][0]
        new=dict(start=a,end=b,text=line,role=role,text_review=len(matches)<(last-first)*.5 or len(set(roles))>1)
        # Carry uncertain voice assignments through line splits and merges.
        originals=[p['cues'][idx] for idx in sorted({r[2] for r in src[i:j]})]
        margins=[r['voiceMargin'] for r in originals if 'voiceMargin' in r]
        if margins:new['voiceMargin']=min(margins)
        if len(set(roles))>1:new['voiceMargin']=0
        # Reuse exact, contiguous matches so a guide cannot erase a verified span.
        if [item[0] for item in src[i:j]]==target[first:last]:
            previous=[]
            for name,_,idx,pos in src[i:j]:
                source=p['cues'][idx].get('words',[])
                if pos>=len(source) or tokens(source[pos]['text'])!=[name] or not source[pos].get('phones'):break
                previous.append(source[pos])
            if len(previous)==j-i and all(x['end']<=y['start'] for x,y in zip(previous,previous[1:])):
                new.update(words=previous,alignment='Retained')
        cues.append(new)
    # Compare before replacing the transcript. Keep deleted words visible even when
    # their entire line disappeared from the reference sheet.
    changes=[]
    for kind,a,b,x,y in matcher.get_opcodes():
        if kind=='equal':continue
        idx=src[min(a,len(src)-1)][2]
        original=p['cues'][idx]
        start=round(bounds(a)[0] if a<b else bounds(max(0,a-1))[1] if a else 0,3)
        changes.append(dict(start=start,kind={'insert':'Reference only','delete':'Transcript only',
            'replace':'Different'}[kind],heard=' '.join(s[0] for s in src[a:b]),
            reference=' '.join(target[x:y]),context=original['text']))
    p['lyricMatch']=dict(matched=len(positions),detected=len(src),total=len(target),
        percent=round(100*matcher.ratio(),2),changes=changes,lines=lines,
        retained=sum(len(c.get('words',[])) for c in cues),source=p.get('transcript','Automatic'))
    p.update(cues=cues,transcript='Imported',manualEdits=True,lyricReview=[],alternatives=[],suppressed=[])
