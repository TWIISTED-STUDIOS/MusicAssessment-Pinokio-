import time
import sys,threading,traceback,uuid,socket
from fastapi import FastAPI,File,UploadFile,Form,HTTPException,Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pipeline import *
from export import bundle,markers
import torch,uvicorn
from repair import audit, enhance, align as align_words
from reference import apply_report
from consensus import apply_choices,guide,lyric_lines
from validation import validate_export
from vocal_checks import prepare,accept_repeats
from performance import Run
from sync_check import verify,fine_edit

def clear_reviews(p):
    for key in ('omittedMetadata','vocalEvents','spotChecks'):
        p.pop(key,None)


def match_sheet(d,p,text,device,progress):
    progress('Matching reference lyrics to the transcript')
    p.pop('directLyrics',None)
    guide(p,text)
    enhance(d,p,device,progress)
    validate_export(p)


torch.set_num_threads(min(10,torch.get_num_threads(),os.cpu_count() or 2))
projects=DATA/'projects'
projects.mkdir(exist_ok=True,parents=True)
api=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
api.add_middleware(TrustedHostMiddleware,allowed_hosts=['127.0.0.1','localhost','[::1]'])
lock=threading.Lock()
state={'busy':False}
gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

@api.middleware('http')
async def guard(request:Request,call_next):
    from starlette.responses import PlainTextResponse
    if request.method=='POST' and request.headers.get('x-soundmark')!='1':
        return PlainTextResponse('Local requests only',403)
    return await call_next(request)

def folder(pid):
    if not re.fullmatch('[a-f0-9]{12}',pid) or not (projects/pid).is_dir():raise HTTPException(404,'Unknown project')
    return projects/pid

def read(d):
    return json.loads((d/'project.json').read_text('utf8'))

def begin(d,task,measure=None):
    if not lock.acquire(False):raise HTTPException(409,'Another job is running')
    state.clear();state.update(busy=True,id=d.name,stage='Starting',started=time.monotonic())
    def report(message):
        state.update(stage=message,updated=time.monotonic())
        print(message,flush=True)
    def work():
        try:
            run=Run(*measure) if measure else None
            try:
                task(report)
                if run:
                    result=read(d)
                    result['performance']=run.finish()
                    write_json(d/'project.json',result)
            finally:
                if run:run.stop.set()
            state.update(stage='Ready')
        except Exception as e:
            (d/'error.log').write_text(traceback.format_exc(),encoding='utf8')
            state.update(error=str(e)[:600],stage='Failed')
        finally:
            state.update(busy=False);lock.release()
    threading.Thread(target=work,daemon=True).start()
    return dict(id=d.name)

@api.get('/api')
def status():
    items=[]
    for f in projects.glob('*/project.json'):
        items.append(dict(id=f.parent.name,title=(f.parent/'title.txt').read_text('utf8'),modified=f.stat().st_mtime))
    job=state.copy()
    if job.get('busy'):
        now=time.monotonic()
        job.update(elapsed=int(now-job['started']),quiet=int(now-job.get('updated',job['started'])))
    return dict(gpu=gpu,projects=sorted(items,key=lambda p:-p['modified']),job=job)

@api.post('/api/import')
def create(file:UploadFile=File(...),subtitle:UploadFile|None=File(None),mode:str=Form('full'),model:str=Form('base.en'),voices:int=Form(2),meter:int=Form(4),cpu:bool=Form(False),english:bool=Form(False),deep:bool=Form(False),direct:bool=Form(False),keepTitle:bool=Form(False)):
    if model not in ['base.en','small.en','turbo','large-v3','off'] or meter not in [0,3,4] or not 0<=voices<=6:raise HTTPException(400,'Invalid analysis choices')
    if file.size and file.size>1024**3:raise HTTPException(413,'Audio exceeds 1 GB')
    if lock.locked():raise HTTPException(409,'Wait for your current task')
    sheet=None
    if subtitle and subtitle.filename and subtitle.filename.lower().endswith('.txt'):
        if model=='off' and not direct:raise HTTPException(400,'Choose a transcription model to match untimed lyrics.')
        try:
            sheet=subtitle.file.read(400001).decode('utf-8-sig')
            lyric_lines(sheet)
        except UnicodeError:raise HTTPException(400,'Save the lyrics as UTF-8 text.')
        except ValueError as e:raise HTTPException(400,str(e))
        english=True
    if direct and not sheet:raise HTTPException(400,'Direct alignment needs a plain English TXT file.')
    if direct:model,deep='off',False
    d=projects/uuid.uuid4().hex[:12];d.mkdir()
    title=Path(file.filename or 'Track').stem[:160]
    (d/'title.txt').write_text(title,encoding='utf8')
    if subtitle and subtitle.filename and sheet is None:
        text=subtitle.file.read(2000000).decode('utf-8-sig',errors='replace')
        try:captions(text)
        except ValueError as e:raise HTTPException(400,str(e))
        (d/'captions.txt').write_text(text,encoding='utf8')
    with (d/'source').open('wb') as f:shutil.copyfileobj(file.file,f)
    def task(progress):
        result=analyse(d,title,mode=='full',model,'cuda' if gpu and not cpu else 'cpu',voices,meter,progress,fast=english and not sheet and not deep)
        result.update(version=6,deep=deep,revision=0,voiceCount=voices,sourceHash=digest(d/'source'))
        if sheet:
            result['keepTitle']=keepTitle
            lines,result['omittedMetadata']=prepare(lyric_lines(sheet),title,not keepTitle)
            filtered='\n'.join(lines)
        if direct:
            result.update(fresh=True,transcript='Imported')
            enhance(d,result,result['device'],progress,direct=lines)
            validate_export(result)
        elif english and (model!='off' or result['cues']):
            result['fresh']=True
            enhance(d,result,result['device'],progress)
        else:audit(result)
        write_json(d/'project.json',result)
        if sheet and not direct:
            try:
                candidate=read(d)
                match_sheet(d,candidate,filtered,result['device'],progress)
                revise(d,candidate)
            except Exception as exc:
                # Keep the completed first pass usable if the reference is wrong.
                result['errors'].append('Reference not applied. Automatic transcript kept. '+str(exc)[:300])
                write_json(d/'project.json',result)
                (d/'reference-error.log').write_text(traceback.format_exc(),encoding='utf8')
        (d/'source').unlink(missing_ok=True)
    return begin(d,task,('cuda' if gpu and not cpu else 'cpu','New analysis'))

@api.get('/api/{pid}')
def project(pid:str):
    d=folder(pid);p=read(d);audit(p);return {**p,'markers':markers(p),'canUndo':(d/'before.json').exists()}

@api.get('/api/{pid}/audio/{track}')
def audio(pid:str,track:str):
    if track not in ['mix',*SOURCES]:raise HTTPException(404)
    return FileResponse(folder(pid)/(track+'.wav'),media_type='audio/wav')

@api.post('/api/{pid}/save')
def save(pid:str,changes:dict):
    d=folder(pid)
    if not lock.acquire(False):raise HTTPException(409,'Wait for processing')
    try:
        p=read(d)
        if changes.get('revision')!=p['revision']:raise HTTPException(409,'Newer edits exist. Reload the project.')
        originalCues=json.dumps(p['cues'])
        old={(c['start'],c['end'],c['text']):c for c in p['cues']}
        for name in ['cues','sections']:
            out=[]
            for row in changes[name]:
                a,b=round(float(row['start']),3),round(float(row['end']),3)
                if not 0<=a<b<=p['duration']:raise HTTPException(400,'Check start and end times')
                if name=='cues':
                    text=str(row['text']).strip()[:3000]
                    c=old.get((a,b,text),dict(start=a,end=b,text=text,edited=True))
                    if c.get('edited') or row['role']!=c.get('role'):p['manualEdits']=True
                    c['role']=str(row['role'])[:64];out.append(c)
                else:
                    original=next((r for r in p[name] if r['start']==a and r['end']==b),{})
                    out.append({**original,'start':a,'end':b,'label':str(row['label'])[:80]})
            if name=='sections' and out!=p[name]:p['sectionsEdited']=True
            p[name]=sorted(out,key=lambda r:r['start'])
        if len(old)!=len(p['cues']):p['manualEdits']=True
        if p.get('directLyrics') and set(old)!={(c['start'],c['end'],c['text']) for c in p['cues']}:
            p['vocalEvents']=[];p['spotChecks']=[]
            p['directLyrics']=[c['text'] for c in p['cues']]
        if json.dumps(p['cues'])!=originalCues:p.pop('sync',None)
        audit(p);p['revision']+=1;write_json(d/'project.json',p)
        return dict(sync=p.get("sync"),vocalEvents=p.get('vocalEvents',[]),spotChecks=p.get('spotChecks',[]),revision=p['revision'],markers=markers(p),quality=p['quality'],comparisons=p['comparisons'],lyricReview=p.get('lyricReview',[]),manualEdits=p.get('manualEdits',False))
    finally:lock.release()

def revise(d,p,restore=False):
    if not restore:p.pop('sync',None)
    p['revision']=read(d)['revision']+1
    audit(p)
    write_json(d/'before.json',read(d))
    write_json(d/'project.json',p)

@api.post('/api/{pid}/align')
def align(pid:str):
    d=folder(pid)
    def task(progress):
        p=read(d)
        align_words(d,p,progress)
        revise(d,p)
    return begin(d,task)

@api.post('/api/{pid}/repair')
def repair(pid:str,revision:int=Form(...),report:UploadFile|None=File(None),action:str=Form('repair'),choices:str=Form('[]'),lyrics:str=Form('')):
    import io
    d=folder(pid)
    data=None
    filename=report.filename if report else ''
    if report and report.filename:
        if report.size and report.size>256*1024**2:raise HTTPException(413,'Report exceeds 256 MB')
        data=report.file.read(256*1024**2+1)
    def task(progress):
        p=read(d)
        if revision!=p['revision']:raise ValueError('Reload the latest project before repairing.')
        if action=='optimise':
            from optimise import run
            if run(d,p,progress):revise(d,p,restore=True)
            else:
                p['revision']+=1
                write_json(d/'project.json',p)
            return
        if action=='phrase':
            from phrase import compare
            compare(d,p,progress)
            p['revision']+=1
            write_json(d/'project.json',p)
            return
        if action in ('sync','neural'):
            verify(d,p,progress,deep=action=='neural')
            p['revision']+=1
            write_json(d/'project.json',p)
            return
        if action=='precision':
            from precision import repair_precision
            progress('Checking vocal boundaries and rebuilding phonemes')
            repair_precision(d,p,json.loads(choices))
        elif action=='fine':
            progress('Checking the new boundary against saved fits')
            fine_edit(d,p,json.loads(choices))
        elif action=='undo':
            p=json.loads((d/'before.json').read_text('utf8'))
        elif action=='recheck':
            if not p.get('directLyrics') or p.get('manualEdits'):
                raise ValueError('Recheck requires an unedited direct TXT project.')
            device='cuda' if gpu and p['device']=='cuda' else 'cpu'
            lines,removed=prepare(p['directLyrics'],p['title'],not p.get('keepTitle'))
            if removed:p['omittedMetadata']=removed
            p.update(fresh=True,deep=False,device=device)
            enhance(d,p,device,progress,direct=lines)
            validate_export(p)
        elif action=='split':
            if not p.get('directLyrics'):raise ValueError('Direct TXT required.')
            accept_repeats(p,set(json.loads(choices)))
            align_words(d,p,progress)
            validate_export(p)
        elif action=='choices':
            chosen=set(json.loads(choices))
            available={r['index'] for r in p.get('lyricReview',[])}
            if not chosen or not chosen<=available or p['transcript']=='Reviewed':
                raise ValueError('Reload the project and select available changes.')
            apply_choices(p,chosen)
            align_words(d,p,progress)
        elif action=='guide' or (action=='reference' and data and filename.lower().endswith('.txt')):
            if data:lyrics_text=data.decode('utf-8-sig')
            else:lyrics_text=lyrics
            if len(lyrics_text)>100000:raise ValueError('Choose a shorter lyric sheet.')
            clear_reviews(p)
            match_sheet(d,p,lyrics_text,'cuda' if gpu and p['device']=='cuda' else 'cpu',progress)
        elif action=='reference' and data and filename.lower().endswith(('.vtt','.srt')):
            if len(data)>2000000:raise ValueError('Timed lyrics must be under 2 MB')
            clear_reviews(p)
            p.pop('directLyrics',None)
            p.pop('lyricMatch',None)
            cues=captions(data.decode('utf-8-sig'))
            if max(c['end'] for c in cues)>p['duration']:raise ValueError('Captions extend beyond the end of this audio')
            for c in cues:c['role']='Unassigned'
            count=p.get('voiceCount',len({c['role'] for c in p['cues'] if c['role'].startswith('Voice ')}))
            p.update(cues=cues,lyricReview=[],suppressed=[],alternatives=[],transcript='Imported',manualEdits=False,voiceCount=count)
            enhance(d,p,'cuda' if gpu and p['device']=='cuda' else 'cpu',progress)
        elif action=='reference' and data:
            progress('Checking reviewed report against track')
            clear_reviews(p)
            p.pop('directLyrics',None)
            p.pop('lyricMatch',None)
            apply_report(p,io.BytesIO(data))
            p.update(lyricReview=[],suppressed=[])
        elif action=='repair':
            p['deep']=True
            if p['transcript']=='Reviewed':raise ValueError('Reviewed timing is protected. Undo the import to repair auto lyrics.')
            if p['transcript']=='off' and not p['cues']:
                rows=transcribe(d,'small.en','cuda' if gpu and p['device']=='cuda' else 'cpu',progress)
                for row in rows:row['role']='Unassigned'
                p.update(cues=rows,transcript='small.en')
            if not p.get('manualEdits') and p.get('version',0)<3:
                progress('Updating harmony and sections from saved audio')
                parts=['bass','other'] if 'bass' in p['tracks'] else ['mix']
                harm=sum(sf.read(d/(k+'.wav'),dtype='float32')[0].mean(1) for k in parts)
                p['key'],p['chords'],chroma=harmony(harm,p['beats'])
                if not p.get('sectionsEdited') and (p.get('revision',0)==0 or p.get('version') in (2,3)):
                    p['refreshStructure']=True
                    p['sections']=sections(p['tracks'],chroma,p['downbeats'],p['duration'])
                del harm
            if p.get('version',0)>=4 and (p.get('manualEdits') or p.get('lyricsChecked')):
                align_words(d,p,progress)
            else:enhance(d,p,'cuda' if gpu and p['device']=='cuda' else 'cpu',progress)
        else:raise ValueError('Select the reviewed report ZIP first.')
        revise(d,p,restore=action in ('undo','fine','precision'))
    measure=('cuda' if gpu and read(d)['device']=='cuda' else 'cpu','Direct TXT recheck') if action=='recheck' else None
    return begin(d,task,measure)

@api.post('/api/{pid}/export')
def export(pid:str,stems:bool=False):
    d=folder(pid)
    def task(progress):
        p=read(d)
        audit(p)
        if p['transcript']!='Reviewed' and any(c.get('edited') and not c.get('words') for c in p['cues']):
            progress('Checking edited lines before export')
            previous=(p['quality']['timed'],p['quality']['covered'])
            align_words(d,p,progress)
            if (p['quality']['timed'],p['quality']['covered'])>previous:revise(d,p)
        progress('Validating lyric and phoneme timings before export')
        f=bundle(d,p,stems)
        state.update(archive=f.name)
    return begin(d,task)

@api.get('/api/{pid}/zip/{name}')
def download(pid:str,name:str):
    if name not in ['Studio.zip','Analysis.zip']:raise HTTPException(404)
    return FileResponse(folder(pid)/name,filename='Soundmark-'+pid+'-'+name,media_type='application/zip')

api.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='ui')
if __name__=='__main__':
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    uvicorn.run(api,host='127.0.0.1',port=port,access_log=False)
