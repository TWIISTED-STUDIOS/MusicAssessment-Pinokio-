import sys,threading,traceback,uuid,socket
from fastapi import FastAPI,File,UploadFile,Form,HTTPException,Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
from pipeline import *
from export import bundle,markers
import torch,uvicorn

torch.set_num_threads(min(10,os.cpu_count() or 2))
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

def begin(d,task):
    if not lock.acquire(False):raise HTTPException(409,'Another job is running')
    state.clear();state.update(busy=True,id=d.name,stage='Starting')
    def work():
        try:
            task(lambda s:state.update(stage=s))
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
    return dict(gpu=gpu,projects=sorted(items,key=lambda p:-p['modified']),job=state.copy())

@api.post('/api/import')
def create(file:UploadFile=File(...),subtitle:UploadFile|None=File(None),mode:str=Form('full'),model:str=Form('base.en'),voices:int=Form(2),meter:int=Form(4),cpu:bool=Form(False)):
    if model not in ['base.en','small.en','turbo','off'] or meter not in [0,3,4] or not 0<=voices<=6:raise HTTPException(400,'Invalid analysis choices')
    if file.size and file.size>1024**3:raise HTTPException(413,'Audio exceeds 1 GB')
    if lock.locked():raise HTTPException(409,'Wait for your current task')
    d=projects/uuid.uuid4().hex[:12];d.mkdir()
    title=Path(file.filename or 'Track').stem[:160]
    (d/'title.txt').write_text(title,encoding='utf8')
    if subtitle and subtitle.filename:
        text=subtitle.file.read(2000000).decode('utf-8-sig',errors='replace')
        try:captions(text)
        except ValueError as e:raise HTTPException(400,str(e))
        (d/'captions.txt').write_text(text,encoding='utf8')
    with (d/'source').open('wb') as f:shutil.copyfileobj(file.file,f)
    def task(progress):
        result=analyse(d,title,mode=='full',model,'cuda' if gpu and not cpu else 'cpu',voices,meter,progress)
        result['revision']=0
        write_json(d/'project.json',result)
        (d/'source').unlink(missing_ok=True)
    return begin(d,task)

@api.get('/api/{pid}')
def project(pid:str):
    d=folder(pid);p=read(d);return dict(**p,markers=markers(p))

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
        old={(c['start'],c['end'],c['text']):c for c in p['cues']}
        for name in ['cues','sections']:
            out=[]
            for row in changes[name]:
                a,b=round(float(row['start']),3),round(float(row['end']),3)
                if not 0<=a<b<=p['duration']:raise HTTPException(400,'Check start and end times')
                if name=='cues':
                    text=str(row['text']).strip()[:3000]
                    c=old.get((a,b,text),dict(start=a,end=b,text=text))
                    c['role']=str(row['role'])[:64];out.append(c)
                else:out.append(dict(start=a,end=b,label=str(row['label'])[:80]))
            p[name]=sorted(out,key=lambda r:r['start'])
        p['revision']+=1;write_json(d/'project.json',p)
        return dict(revision=p['revision'],markers=markers(p))
    finally:lock.release()

@api.post('/api/{pid}/align')
def align(pid:str):
    d=folder(pid)
    def task(progress):
        progress('Aligning English words and phonemes')
        subprocess.run([sys.executable,str(ROOT/'align.py'),str(d)],check=True,timeout=1200)
        p=read(d)
        results=json.loads((d/'alignment.json').read_text('utf8'))
        for r in results:p['cues'][r['index']]['words']=r['words']
        p['revision']+=1;p['aligned']=len(results)
        write_json(d/'project.json',p)
    return begin(d,task)

@api.post('/api/{pid}/export')
def export(pid:str,stems:bool=False):
    d=folder(pid)
    def task(progress):
        progress('Writing ZIP to data/projects/'+pid)
        f=bundle(d,read(d),stems)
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
