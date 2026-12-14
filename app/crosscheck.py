"""Compare saved boundaries with model estimates without changing the strict score."""
def attach(result,evidence):
    rows=result['words']
    if len(rows)!=len(evidence['rows']):raise ValueError('Recheck this timeline before editing.')
    agreed=compared=conflict=0
    for row,raw in zip(rows,evidence['rows']):
        t=[row['start'],row['end']]
        def close(pair):
            return all(abs(a-b)<=.100001 for a,b in zip(pair,t))
        ctc=raw['ctc']
        vocal=raw['vocal']
        mix=raw['mix']
        status='Incomplete'
        if ctc and vocal:
            compared+=1
            if close(ctc) and close(vocal):
                status='Supported'
                agreed+=1
            elif any(abs(ctc[k]-vocal[k])<=.08 and
                     (min(ctc[k],vocal[k])>t[k]+.1 or max(ctc[k],vocal[k])<t[k]-.1)
                     for k in (0,1)):
                status='Check timing'
                conflict+=1
            else:status='Mixed'
        nuclei=[]
        for k,ph in enumerate(row.get('phones',[])):
            if ph['phone'].rstrip('012') in 'AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split():
                duration=round(1000*(ph['end']-ph['start']))
                nuclei.append(dict(index=k,phone=ph['phone'],start=ph['start'],end=ph['end'],
                    durationMs=duration,held=duration>=320 and ph['voicedPct']>=55))
        row['neural']=dict(raw,status=status,mixSupports=close(mix) if mix else None,vowels=nuclei)
    result['neural']=dict(device=evidence['device'],agreed=agreed,compared=compared,
                          conflict=conflict,window=sum(bool(w.get('window')) for w in rows))

    if any('qwen' in w['neural'] for w in rows):
        from consensus_timing import summarize
        summarize(result)

def corroborates(pair,edge,old,new):
    k=int(edge=='end')
    def better(t):
        return t and abs(t[k]-new)<=.080001 and abs(t[k]-new)+.02<abs(t[k]-old)
    return bool(better(pair['ctc']) and better(pair['vocal']) and
                (not pair['mix'] or abs(pair['mix'][k]-new)<=.12))

def suggestions(row,neighbours):
    """Offer a manual preview when both models and both sources agree."""
    from statistics import median
    if row['neural']['status']!='Check timing':return
    for edge,edges in neighbours:
        times=[]
        for w,k in edges:
            n=w['neural']
            if not all(n[x] for x in ('vocal','mix','ctc')):break
            times.extend(n[x][int(k=='end')] for x in ('vocal','mix','ctc'))
        else:
            spread=round(1000*(max(times)-min(times)))
            new=round(median(times),3)
            delta=round((new-row[edge])*1000)
            if spread<=80 and 100<=abs(delta)<=250 and all(
                    corroborates(w['neural'],k,w[k],new) for w,k in edges):
                yield dict(id=f"compare-{row['cue']}-{row['index']}-{edge}",cue=row['cue'],
                    index=row['index'],text=row['text'],edge=edge,old=row[edge],new=new,
                    edges=[[w['index'],k] for w,k in edges],delta=delta,spread=spread,
                    auto=False,confirmed=True,source='neural')
