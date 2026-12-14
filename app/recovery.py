"""Retry missing estimates only. A short fit never changes saved audio timings."""
from timing import tokens

def recover(p,y,aligner,progress):
    words=p['sync']['words']
    cues=p['cues']
    pending=sorted({r['cue']-1 for r in words if not r['neural'].get('qwen')})
    lookup={(r['cue']-1,r['index']):k for k,r in enumerate(words)}
    added=0
    for pos,i in enumerate(pending):
        c=cues[i]
        ws=c.get('words',[])
        if not ws or tokens(c['text'])!=[w['text'].lower() for w in ws]:continue
        progress(f'Retrying short vocal clips · line {pos+1} of {len(pending)}')
        # Split long lines at word boundaries and include a small lead in/out.
        for lo in range(0,len(ws),12):
            block=ws[lo:lo+12]
            if all(words[lookup[i,lo+j]]['neural'].get('qwen') for j in range(len(block))):continue
            first,last=block[0]['start'],block[-1]['end']
            left=ws[lo-1]['end'] if lo else cues[i-1]['end'] if i else 0
            hi=lo+len(block)
            right=ws[hi]['start'] if hi<len(ws) else cues[i+1]['start'] if i+1<len(cues) else p['duration']
            a=round(max(0,first-min(.55,max(.16,(first-left)/2))),3)
            b=round(min(p['duration'],last+min(.55,max(.16,(right-last)/2))),3)
            if not .5<=b-a<=18:continue
            pairs=aligner.fit(y[round(a*16000):round(b*16000)],[w['text'] for w in block])
            for j,pair in enumerate(pairs):
                idx=lookup[i,lo+j]
                row=words[idx];n=row['neural']
                if n.get('qwen') or not pair:continue
                t=[round(a+v,3) for v in pair]
                if not a<t[0]<t[1]<b:continue
                if not any(n.get(m) and max(abs(t[k]-n[m][k]) for k in (0,1))<=.100001
                           for m in ('ctc','vocal')):continue
                if any(abs(t[k]-row[edge])>.35 for k,edge in enumerate(('start','end'))):continue
                prev=next((x['neural']['qwen'] for x in reversed(words[:idx]) if x['neural'].get('qwen')),None)
                nxt=next((x['neural']['qwen'] for x in words[idx+1:] if x['neural'].get('qwen')),None)
                if (prev and prev[1]>t[0]) or (nxt and nxt[0]<t[1]):continue
                n.update(qwen=t,recovered=True)
                added+=1
    return added
