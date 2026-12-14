"""Independent English CTC anchors and conservative automatic cue cleanup."""
import re
import numpy as np

def tokens(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?",text.lower().replace("’","'"))

def clean(p,decode):
    if 'vocals' not in p['tracks'] or not decode:return
    levels=np.asarray(p['tracks']['vocals']['levels'])
    if not len(levels) or levels.max()<-48:return
    floor=min(-58,float(np.percentile(levels,90))-35)
    kept=[]
    for c in p['cues']:
        a,b=c['start'],c['end']
        region=levels[int(a*10):int(np.ceil(b*10))]
        if (len(region) and region.max()<floor and not decode(a,b).strip()
                and not c.get('edited') and not c.get('reviewed')):
            p.setdefault('suppressed',[]).append(dict(start=a,end=b,text=c['text'],reason='Silent vocal stem and empty independent decode'))
        else:kept.append(c)
    p['cues']=kept

def anchors(scores,labels,start,end,words):
    import torch
    from torchaudio.functional import forced_align
    first=max(0,round(start*50))
    block=scores[first:round(end*50)]
    target=[labels.index(ch) for ch in '|'.join(words).upper()]
    if not target or len(target)+sum(a==b for a,b in zip(target,target[1:]))>len(block):return []
    path,_=forced_align(torch.as_tensor(block)[None],torch.tensor([target],dtype=torch.int32))
    path=path[0].tolist()
    groups=[[]]
    for i,t in enumerate(path):
        if not t:continue
        if labels[t]=='|':
            if groups[-1]:groups.append([])
        else:groups[-1].append((i+first)/50)
    if len(groups)!=len(words) or not all(groups):return []
    result=[]
    for i,(text,g) in enumerate(zip(words,groups)):
        a=max(start,g[0]-.08,(groups[i-1][-1]+g[0]+.02)/2 if i else start)
        b=min(end,g[-1]+.12,(groups[i+1][0]+g[-1]+.02)/2 if i+1<len(words) else end)
        if round(b,3)<=round(a,3):return []
        result.append(dict(text=text,start=round(a,3),end=round(b,3),method='Wav2Vec2 CTC'))
    return result

def direct_cues(lines,scores,labels,duration):
    """Follow the entire lyric sequence, so repeated choruses stay in order."""
    parts=[tokens(line) for line in lines]
    target=[word for part in parts for word in part]
    if not target or not all(parts):raise ValueError('Include English lyrics on each line.')
    if len(scores)*(sum(map(len,target))+len(target))>180_000_000:
        raise ValueError('Track too long for direct alignment. Use Compare with Whisper or timed lyrics.')
    words=anchors(scores,labels,0,duration,target)
    if len(words)!=len(target):raise ValueError('Cannot place this many lyrics in the recording. Check repeats and length.')
    cues=[]
    pos=0
    for line,part in zip(lines,parts):
        ws=words[pos:pos+len(part)]
        pos+=len(part)
        a,b=ws[0]['start'],ws[-1]['end']
        cues.append(dict(start=a,end=b,words=ws,text=line,role='Unassigned',
                         alignment='Wav2Vec2 CTC',text_review=b-a>20 or any(w['end']-w['start']>2 for w in ws)))
    return cues

def locate(p,scores,labels,adjust):
    cues=p['cues']
    blocks=[]
    for i,c in enumerate(cues):
        if c.get('reviewed') or c['text']=='[Review audio]' or not tokens(c['text']):continue
        if (not adjust or not blocks or blocks[-1][-1]!=i-1 or c['start']-cues[i-1]['end']>.85
                or c['end']-cues[blocks[-1][0]]['start']>22 or c['start']<cues[i-1]['end']):
            blocks.append([])
        blocks[-1].append(i)
    for ids in blocks:
        i,j=ids[0],ids[-1]
        a,b=cues[i]['start'],cues[j]['end']
        if adjust:
            a=max(cues[i-1]['end'] if i else 0,a-.18)
            b=min(cues[j+1]['start'] if j+1<len(cues) else p['duration'],b+.78)
        if b<=a or b-a>28:continue
        parts=[tokens(cues[k]['text']) for k in ids]
        ws=anchors(scores,labels,a,b,sum(parts,[]))
        if not ws:continue
        offset=0
        for idx,part in zip(ids,parts):
            c=cues[idx]
            segment=ws[offset:offset+len(part)]
            offset+=len(part)
            c['_anchors']=segment
            if not adjust:continue
            lo,hi=segment[0]['start'],segment[-1]['end']
            if abs(lo-c['start'])>1.9 or abs(hi-c['end'])>1.3 or hi-lo<.22:continue
            if c.get('agreement',1)<.2:continue
            c['_bounds']=(lo,hi)
    # Reject conflicting proposals as a group, never clip words across cues.
    changed=True
    while changed:
        changed=False
        for left,right in zip(cues,cues[1:]):
            if left.get('_bounds',(None,left['end']))[1]>right.get('_bounds',(right['start'],))[0]:
                for row in (left,right):
                    if row.pop('_bounds',None):changed=True
    for c in cues:
        ws=c.pop('_anchors',[])
        if '_bounds' in c:
            c.setdefault('originalRange',[c['start'],c['end']])
            c['start'],c['end']=c.pop('_bounds')
        if ws and ws[0]['start']>=c['start'] and ws[-1]['end']<=c['end']:
            if not adjust and any(w.get('phones') for w in c.get('words',[])):continue
            c.update(words=ws,alignment='Wav2Vec2 CTC')
