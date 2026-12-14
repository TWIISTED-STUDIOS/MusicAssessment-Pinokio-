import csv,json,zipfile,io,mido
from pipeline import *
def clock(t):
    n=round(t*1000)
    return f'{n//3600000:02}:{n//60000%60:02}:{n//1000%60:02}.{n%1000:03}'

def midi(notes,program=53):
    m=mido.MidiFile(ticks_per_beat=500)
    tr=mido.MidiTrack();m.tracks.append(tr)
    tr.append(mido.MetaMessage('set_tempo',tempo=500000))
    tr.append(mido.Message('program_change',program=program))
    pos=0
    for a,b,n in notes:
        start=max(pos,round(a*1000));end=max(start+1,round(b*1000))
        tr.append(mido.Message('note_on',note=int(n),velocity=88,time=start-pos))
        tr.append(mido.Message('note_off',note=int(n),time=end-start));pos=end
    buf=io.BytesIO();m.save(file=buf);return buf.getvalue()

def melody(pitch):
    notes=[]
    for t,f in pitch:
        n=round(69+12*np.log2(f/440))
        if notes and notes[-1][2]==n and t-notes[-1][1]<.025:notes[-1][1]=t+.02
        else:notes.append([t,t+.02,n])
    return [r for r in notes if r[1]-r[0]>=.09]

def markers(p):
    m=[]
    for s in p['sections']:m.append((s['start'],'Section',s['label']))
    for c in p['cues']:m.append((c['start'],'Performance',c['role']+' / '+c['text']))
    for t in p['downbeats']:m.append((t,'Downbeat','Movement or cut'))
    energy=p['tracks']['mix']['levels']
    for i in range(10,len(energy)-10,10):
        diff=np.mean(energy[i:i+10])-np.mean(energy[i-10:i])
        if abs(diff)>4:m.append((i/10,'Dynamics','Light up' if diff>0 else 'Hold / pull back'))
    return [dict(time=t,kind=k,note=n) for t,k,n in sorted(m)]

def bundle(folder,p,stems):
    from repair import audit
    from validation import validate_export
    audit(p)
    validate_export(p)
    dst=folder/('Studio.zip' if stems else 'Analysis.zip')
    tmp=dst.with_suffix('.part')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        def table(name,keys,rows):
            buf=io.StringIO();w=csv.writer(buf);w.writerow(keys)
            for r in rows:
                vals=[r[k] for k in keys]
                w.writerow(["'"+s if isinstance(s,str) and s.lstrip().startswith(('=','+','-','@')) else s for s in vals])
            z.writestr(name+'.csv',buf.getvalue())
        def dump(name,x):z.writestr(name+'.json',json.dumps(x,ensure_ascii=False,allow_nan=False))
        marks=markers(p)
        dump('MASTER_TIMELINE',{**p,'markers':marks,'timeUnit':'seconds from decoded start','estimates':True})
        table('Markers',['time','kind','note'],marks)
        table('Vocalists',['start','end','role','text'],p['cues'])
        table('Chords',['start','end','label'],p['chords'])
        table('Beats',['time','downbeat'],[{'time':t,'downbeat':t in p['downbeats']} for t in p['beats']])
        energy=[dict(time=i/10,**{k:v['levels'][i] for k,v in p['tracks'].items()}) for i in range(len(p['tracks']['mix']['levels']))]
        table('Energy',['time',*p['tracks']],energy)
        vtt='WEBVTT\n\n';srt='';words=[];phones=[]
        for i,c in enumerate(p['cues'],1):
            t=clock(c['start'])+' --> '+clock(c['end'])
            vtt+=t+'\n'+c['text']+'\n\n'
            srt+=str(i)+'\n'+t.replace('.',',')+'\n'+c['text']+'\n\n'
            for w in c.get('words',[]):
                words.append(dict(**w,role=c['role'],cue=i))
                phones.extend(dict(**q,role=c['role'],cue=i,word=w['text']) for q in w.get('phones',[]))
        z.writestr('Lyrics.vtt',vtt);z.writestr('Lyrics.srt',srt)
        dump('Words',words);dump('Phones',phones)
        dump('Quality',p['quality'])
        if p.get('sync'):
            sync=p['sync']
            dump('LipSync',sync)
            if sync.get('optimisation'):dump('Optimisation',sync['optimisation'])
            if 'listeningQueue' in sync:dump('ListeningQueue',sync['listeningQueue'])
            if sync.get('neural'):
                dump('NeuralTiming',dict(**sync['neural'],words=[
                    dict(cue=w['cue'],index=w['index'],text=w['text'],start=w['start'],end=w['end'],
                         window=w.get('window',[]),**w['neural']) for w in sync['words']]))
            if sync.get('repair'):dump('PrecisionRepair',sync['repair'])
            table('WordChecks',['cue','text','start','end','review','refits','startDeltaMs','endDeltaMs','delivery','flags','secondOpinion'],
                  [{'secondOpinion':False,**r,'flags':' / '.join(r['flags'])} for r in sync['words']])
            table('PhoneChecks',['cue','word','phone','start','end','refits','deltaMs','activePct','voicedPct','support'],
                  [dict(**ph,cue=r['cue'],word=r['text']) for r in sync['words'] for ph in r['phones']])
            table('VoiceChecks',['cue','start','role','suggested'],sync['voiceSuggestions'])
            table('VocalLayers',['cue','start','text'],sync['backing'])
        from vocal_checks import confidence
        if 'performance' in p:dump('Performance',p['performance'])
        table('AlignmentConfidence',['start','end','text','score'],[
            dict(start=c['start'],end=c['end'],text=c['text'],score=confidence(c)) for c in p['cues']])
        if 'vocalEvents' in p:
            dump('VocalEvents',p['vocalEvents'])
            table('VocalEvents',['start','end','kind','text'],p['vocalEvents'])
            table('AudioChecks',['start','end','text','reading','offset','gain'],p['spotChecks'])
        if p.get('directLyrics'):
            z.writestr('ReferenceLyrics.txt','\n'.join(p['directLyrics'])+'\n')
        elif p.get('lyricMatch'):
            info=p['lyricMatch']
            dump('ReferenceComparison',info)
            table('LyricDifferences',['start','kind','heard','reference','context'],info['changes'])
            z.writestr('ReferenceLyrics.txt','\n'.join(info['lines'])+'\n')
        table('MissingTiming',['start','end','untimed','missing','problems'],[
            {**r,'untimed':' '.join(r['untimed']),'missing':' '.join(r['missing']),
             'problems':' / '.join(r['problems'])} for r in p['quality']['incomplete']])
        table('Pronunciations',['start','end','text','predictedPronunciation'],[
            w for w in words if w.get('predictedPronunciation')])
        dump('LyricReview',p.get('lyricReview',[]))
        table('LyricReview',['start','end','original','text','status','evidence'],[
            {**r,'status':'Applied' if r.get('applied') else 'Alternative',
             'evidence':' + '.join(r['sources'])} for r in p.get('lyricReview',[])])
        dump('RepeatedLines',p.get('comparisons',[]))
        dump('ExcludedCues',p.get('suppressed',[]))
        dump('Alternatives',p.get('alternatives',[]))
        table('Review',['start','end','reason'],p['quality']['flags'])
        shapes={'closed':'P B M','lip-teeth':'F V','tongue':'TH DH L','rounded':'W UW OW OY UH',
                'open':'AA AE AH AO AW AY','spread':'IY IH EH EY','narrow':'SH ZH CH JH R'}
        lookup={phone:shape for shape,group in shapes.items() for phone in group.split()}
        dump('Visemes',[{**q,'shape':lookup.get(q['phone'].rstrip('012'),'neutral')} for q in phones])
        dump('Sections',p['sections'])
        z.writestr('Pulse.mid',midi([(t,t+.04,84 if t in p['downbeats'] else 72) for t in p['beats']],115))
        z.writestr('Pitch.mid',midi(melody(p['pitch'])))
        report=['# '+p['title'],'',f"Duration {p['duration']} seconds · {p['bpm']} BPM · {p['key']} · {p['lufs']} LUFS",
          '', '## Arrangement and performance cues','']
        q=p['quality']
        report[3:3]=['## Timing review','',f"{q['timed']} of {q['words']} lyric words timed, {q['covered']} with phonemes, {q['predicted']} predicted pronunciations, {q['phones']} phonemes, {q['aligned']} cues with complete phone lists. Check {len(q['flags'])} flags in Review.csv before lip-sync.",'']
        if p.get('sync'):
            r=p['sync']
            report+=['','## Lip sync review','',f"{r['ready']} of {r['total']} words passed the automatic checks. {r['stable']} of {r['compared']} words with both refits had stable edges.",
                    'See WordChecks.csv and PhoneChecks.csv. Positive offsets indicate later estimates. These are comparisons between alignments, not verified errors.']
        report += [f"- {clock(s['start'])}  {s['label']} — {s['direction']}" for s in p['sections'] if s.get('direction')]
        report += [f"- {clock(m['time'])}  {m['kind']} — {m['note']}" for m in marks if m['kind']!='Downbeat']
        report+=['','Beat, chord, pitch, phoneme, voice and energy boundaries are estimates. Voice clusters can reflect register or processing. Confirm performers and sync by ear. Bright hits include cymbals and claps. Pitch MIDI follows the dominant pitch. MIDI uses absolute time at 120 BPM. Energy uses 100 ms mono RMS in dBFS.','',*p['errors']]
        z.writestr('Director.md','\n'.join(report))
        if stems:
            for k in p['tracks']:z.write(folder/(k+'.wav'),k+'.wav',compress_type=zipfile.ZIP_STORED)
    with zipfile.ZipFile(tmp) as check:
        for name in ('MASTER_TIMELINE.json','Quality.json','Words.json','Phones.json','Visemes.json'):
            check.read(name)
    tmp.replace(dst)
    return dst
