"""Compare repeated lyrics and combine them with acoustic boundaries."""
from collections import defaultdict,Counter

from timing import tokens

def repeats(cues):
    # Time-indexed phrases allow different line breaks between performances.
    stream=[]
    for i,c in enumerate(cues):
        names=tokens(c['text'])
        ws=c.get('words',[])
        for j,name in enumerate(names):
            t=ws[j]['start'] if len(ws)==len(names) else c['start']+j*(c['end']-c['start'])/len(names)
            stream.append((name,t,i))
    seen=defaultdict(list)
    pairs=defaultdict(list)
    for k in range(len(stream)-2):
        phrase=tuple(x[0] for x in stream[k:k+3])
        t=stream[k][1]
        if len(set(phrase))==1 or stream[k+2][1]-t>4:continue
        for h in seen[phrase][-12:]:
            delta=t-stream[h][1]
            if delta>12:pairs[round(delta)].append((h,k))
        seen[phrase].append(k)
    matches=[]
    for offset in sorted(pairs,key=lambda n:-len(pairs[n])):
        if any(abs(offset-m[0])<=1 for m in matches):continue
        hits=sorted(set(sum((pairs.get(n,[]) for n in (offset-1,offset,offset+1)),[])))
        clusters=[]
        for h,k in hits:
            if not clusters or stream[h][1]-stream[clusters[-1][-1][0]][1]>10:clusters.append([])
            clusters[-1].append((h,k))
        for group in clusters:
            if len(group)<3:continue
            runs=[]
            for side in (0,1):
                first=stream[group[0][side]][2]
                last=stream[group[-1][side]+2][2]
                a,b=cues[first]['start'],cues[last]['end']
                if first and a-cues[first-1]['start']<2.3 and stream[group[0][side]][1]-a<.6:
                    a=cues[first-1]['start']
                runs.append((a,b))
            if min(b-a for a,b in runs)>=4 and runs[0][1]<=runs[1][0]:
                matches.append((offset,*runs))
    merged=[]
    for a,b in sorted(r for m in matches for r in m[1:]):
        if merged and a<merged[-1][1]-1:merged[-1][1]=max(b,merged[-1][1])
        else:merged.append([a,b])
    return merged

def suggestions(cues):
    # Vote only when both the surrounding words and two distant repetitions agree.
    stream=[(w,i,j) for i,c in enumerate(cues) for j,w in enumerate(tokens(c['text']))]
    groups=defaultdict(list)
    for k in range(2,len(stream)-2):
        if cues[stream[k+2][1]]['end']-cues[stream[k-2][1]]['start']>15:continue
        groups[tuple(stream[k+d][0] for d in (-2,-1,1,2))].append(stream[k])
    result=[]
    for group in groups.values():
        for word,i,pos in group:
            copies=[(w,j) for w,j,_ in group if abs(cues[i]['start']-cues[j]['start'])>10]
            votes=Counter(w for w,j in copies)
            if not votes:continue
            best,count=votes.most_common(1)[0]
            refs=[cues[j]['start'] for w,j in copies if w==best]
            if best==word or count<=len(copies)/2 or max(refs)-min(refs)<10:continue
            import re
            text=cues[i]['text']
            match=list(re.finditer(r"[a-z]+(?:['’][a-z]+)?",text,re.I))[pos]
            result.append(dict(index=i,start=cues[i]['start'],text=text[:match.start()]+best+text[match.end():],
                               support=count,example=refs[0]))
    return result

def arrange(p):
    if p.get('sectionsEdited') or p.get('manualEdits') or p['transcript']=='Reviewed':return
    rows=p['sections']
    cues=p['cues']
    if not rows or len(cues)<5:return
    runs=repeats(cues)
    p['repeatedPassages']=runs
    if len(runs)<2:return
    cuts={r['start'] for r in rows}|{p['duration']}
    for a,b in runs:
        for edge in (a,b):
            if min(abs(edge-t) for t in cuts)>2.5:cuts.add(edge)
    cuts=sorted(cuts)
    result=[]
    for a,b in zip(cuts,cuts[1:]):
        mid=(a+b)/2
        raw=next((r['label'] for r in rows if r['start']<=mid<r['end']),'Passage')
        repeat=next(((x,y) for x,y in runs if x<=mid<y),None)
        if repeat:label='Chorus' if repeat[1]-repeat[0]>=12 else 'Refrain'
        elif raw=='Instrumental':label=raw
        elif a==0 and b<=14:label='Intro'
        elif a>=runs[-1][1]-2 and b>p['duration']-16:label='Outro'
        elif runs[0][1]<mid<runs[-1][0]:
            excerpt=[w for c in cues if a<=c['start']<b for w in tokens(c['text'])]
            motifs=list(zip(excerpt,excerpt[1:],excerpt[2:]))
            label='Bridge' if raw=='Break' or (len(motifs)>=6 and len(set(motifs))<.72*len(motifs)) else 'Verse'
        else:label='Verse'
        result.append(dict(start=a,end=b,label=label,acousticLabel=raw))
    p['sections']=result
