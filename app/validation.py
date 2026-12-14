"""Compare displayed lyrics with actual timed words and validate nested timestamps."""
from difflib import SequenceMatcher
import math,re

def names(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*",text.casefold().replace('’',"'"))

def valid_interval(row,start,end):
    a,b=row.get('start'),row.get('end')
    return (all(isinstance(t,(int,float)) and math.isfinite(t) for t in (a,b))
            and start<=a<b<=end)

def inspect_cue(c):
    expected=names(c['text']) if c['text']!='[Review audio]' else []
    if not expected:expected=['[unresolved]']
    actual=[]
    previous=c['start']
    problems=[]
    for w in c.get('words',[]):
        ok=valid_interval(w,previous,c['end'])
        if not ok:problems.append('Word outside cue or overlapping previous word')
        else:previous=w['end']
        phones=w.get('phones',[])
        complete=bool(phones) and ok
        if ok:
            t=w['start']
            for q in phones:
                if not q.get('phone') or not valid_interval(q,t,w['end']):
                    complete=False
                    problems.append('Invalid or overlapping phoneme')
                    break
                t=q['end']
        parts=names(w.get('text',''))
        # One timing span cannot establish separate times for multiple words.
        actual.append((parts[0] if len(parts)==1 else None,ok,complete))
    have=[w[0] for w in actual]
    matches=SequenceMatcher(None,expected,have,autojunk=False).get_matching_blocks()
    mapped={i+n:actual[j+n] for i,j,count in matches for n in range(count)}
    untimed=[name for i,name in enumerate(expected) if i not in mapped or not mapped[i][1]]
    missing=[name for i,name in enumerate(expected) if i not in mapped or not mapped[i][2]]
    return dict(expected=len(expected),timed=len(expected)-len(untimed),covered=len(expected)-len(missing),
                untimed=untimed,missing=missing,problems=sorted(set(problems)),extra=len(have)-len(mapped))

def validate_export(p):
    for i,c in enumerate(p['cues'],1):
        if not valid_interval(c,0,p['duration']):raise ValueError(f'Invalid time range on cue {i}')
        result=inspect_cue(c)
        if result['problems']:
            raise ValueError(f"Check cue {i} at {c['start']}s · "+', '.join(result['problems']))
