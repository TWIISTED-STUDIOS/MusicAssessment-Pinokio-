"""Read only expected report records. Never unpack a report or execute its scripts."""
import zipfile,json,re
from collections import defaultdict
import numpy as np
from repair import audit

def apply_report(p,file):
    with zipfile.ZipFile(file) as z:
        def read(name,raw=False):
            items=[i for i in z.infolist() if i.filename.split('/')[-1]==name]
            if len(items)!=1 or items[0].file_size>8_000_000:
                raise ValueError('Expected one reviewed report containing '+name)
            data=z.read(items[0]).decode('utf-8-sig')
            if raw:return data
            records=json.loads(data)
            if not isinstance(records,list) or not 0<len(records)<=40000:raise ValueError('Invalid '+name)
            for row in records:
                if not 0<=row['start']<row['end']<=p['duration']+.1:raise ValueError('Check report times in '+name)
            return records
        if p.get('sourceHash'):
            hashes=read('hashes.log',True)
            if not re.search('^'+p['sourceHash']+r'\s+\*?input\.',hashes,re.M):
                raise ValueError('This report belongs to a different audio file.')
        else:
            grid=np.array(p['beats'])
            ref=np.array([r['start'] for r in read('BEAT_MAP.json')])
            if len(grid)<8 or np.mean([np.min(abs(grid-t))<.08 for t in ref])<.75:
                raise ValueError('The beat grid does not match this track.')
        sections=read('MUSICAL_STRUCTURE.json')
        if abs(sections[-1]['end']-p['duration'])>.1:raise ValueError('Track duration differs.')
        phones=defaultdict(list)
        for q in read('PHONEME_TIMESTAMPS.json'):
            phones[q['phrase'],q['word']].append(q)
        words=defaultdict(list)
        for w in read('WORD_TIMESTAMPS.json'):
            a,b=w['start'],w['end']
            items=[dict(phone=str(q['phone']),start=q['start'],end=q['end']) for q in phones[w['phrase'],w['word']]
                   if a-.001<=q['start'] and q['end']<=b+.001]
            words[w['phrase']].append(dict(start=a,end=b,text=str(w['word']),phones=items))
        cues=[dict(start=c['start'],end=c['end'],role=str(c['vocalist']),text=str(c['text']),reviewed=True,
                   words=words[c['id']],text_review=bool(c.get('text_review')),delivery=str(c.get('delivery','')),
                   emotion=str(c.get('emotion','')),confidence=c.get('confidence')) for c in read('VOCALIST_TIMELINE.json')]
        def labels(rows,key):
            return [dict(start=s['start'],end=min(s['end'],p['duration']),label=str(s[key]),direction=str(s.get('direction',''))) for s in rows]
        p.update(cues=cues,alternatives=[],sections=labels(sections,'section'),chords=labels(read('CHORD_MAP.json'),'chord'),
                 transcript='Reviewed',manualEdits=True,grouping='Report labels')
        audit(p)
