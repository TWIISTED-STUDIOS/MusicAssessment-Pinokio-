'use strict'
const $=s=>document.getElementById(s), player=$('audio'),canvas=$('lanes'),scrollbox=$('scroller')
const colors=['#147968','#e96541','#5663b1','#c58a1e']
let project,id,tab=0,selected=-1,dirty=false,loop=false,busy=false,origin=105,span=0,laneY=0,drag=null,lastRow=-1
const fmt=t=>String(Math.floor(t/60)).padStart(2,'0')+':'+(t%60).toFixed(2).padStart(5,'0')
function fail(e){$('alert').hidden=false;$('alert').textContent=e.message||String(e);window.scrollTo(0,0)}
window.addEventListener('unhandledrejection',e=>fail(e.reason))
function note(text){$('notice').hidden=!text;$('notice').textContent=text}
function show(view){if(view!=='studio')stopPreview();for(const k of ['home','progress','studio'])$(k).hidden=k!==view}
function changed(){dirty=true;$('save').textContent='Save edits •'}
function clean(){dirty=false;$('save').textContent='Save edits'}
window.onbeforeunload=e=>{if(dirty){e.preventDefault();e.returnValue=true}}
function canLeave(){return !dirty||confirm('Discard unsaved changes?')}
async function api(path='',data){
  let opt={}
  if(data!==undefined){
    opt.method='POST';opt.headers={'x-soundmark':'1'}
    if(data instanceof FormData)opt.body=data
    else{opt.headers['Content-Type']='application/json';opt.body=JSON.stringify(data)}
  }
  const res=await fetch('/api'+path,opt),obj=await res.json()
  if(!res.ok)throw Error(obj.detail||'Request failed')
  return obj
}
function art(){
 const c=$('art').getContext('2d')
 for(let j=0;j<4;j++){
   c.fillStyle=colors[j]
   for(let i=0;i<208;i++){
     let x=i/208,y=(j*2+1)*49,amp=[Math.abs(Math.sin(i*.046)*Math.cos(i*.079)),Math.exp(-(i%13)*.32),.65+.32*Math.cos(i*.26),Math.abs(Math.sin(i*.055))][j]
     let h=3+86*amp*(.45+.55*Math.abs(Math.sin(i*127.13+j)))*Math.pow(Math.sin(Math.PI*x),.5)
     c.fillRect(5*i,y-h/2,3.6,h)
   }
 }
}
art()
function library(s){
 $('device').textContent=s.gpu||'CPU mode'
 $('library').replaceChildren(new Option('Projects ('+s.projects.length+')',''),...s.projects.map(p=>new Option(p.title,p.id)))
 $('library').value=id||''
}
async function monitor(){
 busy=true;player.pause();show('progress')
 try{
  while(true){
   let s=await api(),j=s.job
   $('stage').textContent=j.stage||'Preparing…'
   $('elapsed').textContent=j.busy?fmt(j.elapsed||0)+' elapsed · '+(j.quiet||0)+'s since last processing update'+(j.quiet>=120?' · Check the Pinokio terminal for details.':''):''
   if(!j.busy){
     library(s)
     if(j.error)throw Error(j.error+' · Details in data/projects/'+j.id+'/error.log')
     if(j.archive){
       await openProject(j.id)
       show('studio')
       note((project.quality.incomplete.length?'Some timings are missing. See MissingTiming.csv. ':'')+'Saved locally in data/projects/'+j.id+'/'+j.archive+'  ·  ')
       const a=document.createElement('a');a.href='/api/'+j.id+'/zip/'+j.archive;a.textContent='Save another copy';$('notice').append(a)
     }else await openProject(j.id)
     return
   }
   await new Promise(r=>setTimeout(r,1250))
  }
 }catch(e){show(project?'studio':'home');fail(e)}finally{busy=false}
}
async function openProject(pid){
 let p=await api('/'+pid)
 if(pid!==id)$('sheet').value=''
 project=p;id=pid;player.pause();selected=-1;lastRow=-1;loop=false;clean()
 $('loop').classList.remove('active');$('library').value=pid;$('back').hidden=false
 $('source').replaceChildren(...Object.keys(p.tracks).map(k=>new Option(k==='mix'?'Full mix':'Solo · '+k,k)))
 player.src='/api/'+id+'/audio/mix';$('title').textContent=p.title
 $('tag').textContent='PROJECT  /  '+id+'   ·   '+p.device.toUpperCase()+'   ·   '+p.transcript.toUpperCase()
 $('total').textContent='/ '+fmt(p.duration)
 $('stats').replaceChildren()
 for(let [label,val] of Object.entries({'BPM':p.bpm,'Key':p.key,'LUFS':p.lufs,'True peak · dBTP':p.truePeak,'Beats':p.beats.length,'Vocal cues':p.cues.length,'Sections':p.sections.length})){
   let d=document.createElement('div'),b=document.createElement('b');b.textContent=val??'—';d.append(b,label);$('stats').append(d)
 }
 $('zoom').value=1;show('studio');scrollbox.scrollLeft=0;choose(0);draw()
 review(p.quality);$('undo').hidden=!p.canUndo;$('report').value='';$('alert').hidden=true
 $('repair').disabled=p.transcript==='Reviewed'
 note(p.errors.join(' · ')||(p.aligned!==undefined?'English alignment completed for '+p.aligned+' of '+p.cues.length+' cues. Review timing before lip-sync.':''))
}
$('library').onchange=()=>{if(!busy&&$('library').value&&canLeave())openProject($('library').value);else $('library').value=id||''}
$('new').onclick=()=>{if(busy||!canLeave())return;player.pause();$('alert').hidden=true;show('home')}
$('back').onclick=()=>{show('studio');draw()}
$('file').onchange=()=>$('chosen').textContent=$('file').files[0]?.name||'Drop audio or browse'
function syncChecks(){
 const supplied=$('subtitle').files[0]
 const plain=!!supplied&&supplied.name.toLowerCase().endsWith('.txt')
 $('keepChoice').hidden=!plain
 $('directChoice').hidden=!plain
 $('direct').disabled=!plain
 const direct=plain&&$('direct').value==='true'
 $('model').disabled=!!supplied&&(!plain||direct)
 $('model').parentElement.hidden=direct
 $('deep').parentElement.hidden=direct
 $('model').querySelector('[value="off"]').disabled=plain
 if(plain){
   if($('model').value==='off')$('model').value='turbo'
   $('english').checked=true
 }
 $('english').disabled=plain
 $('hint').textContent=direct?'Align your TXT directly to the recording. No Whisper passes or automatic transcript backup.':plain?'Soundmark will transcribe first, then match your lyrics to the audio. Undo restores the transcript.':
   supplied?'Timed lyrics replace automatic transcription.':'Your audio stays local. Large v3 downloads on first use.'
 $('deep').disabled=!$('english').checked||$('mode').value!=='full'||$('model').value==='off'||$('model').disabled
 $('deepHint').hidden=$('deep').disabled||!$('deep').checked
}
for(const key of ['english','mode','model','subtitle','deep','direct'])$(key).addEventListener('change',syncChecks)
$('upload').onsubmit=async e=>{
 e.preventDefault();if(busy)return
 $('alert').hidden=true;$('stage').textContent='Importing…';show('progress')
 try{await api('/import',new FormData(e.target));await monitor()}catch(e){show('home');fail(e)}
}
async function save(){
 if(!dirty)return
 const r=await api('/'+id+'/save',{revision:project.revision,cues:project.cues,sections:project.sections})
 project.sync=r.sync;project.vocalEvents=r.vocalEvents;project.spotChecks=r.spotChecks;project.lyricReview=r.lyricReview;project.manualEdits=r.manualEdits;project.comparisons=r.comparisons;review(r.quality);project.revision=r.revision;project.markers=r.markers;clean();note('Saved to this project.')
 if(tab===2)choose(tab)
}
function review(q){
 $('summary').textContent=q.timed+' / '+q.words+' words timed · '+q.covered+' with phonemes · '+q.phones+' phonemes · '+q.aligned+' / '+project.cues.length+' complete cues'
 $('reviewCount').textContent=q.flags.length+' checks to review'
 $('limits').textContent=(!q.vocalCheck?'Gap detection requires the vocal stem. ':'')+
   (project.manualEdits||project.transcript==='Imported'?'Manual lyrics protected. Automatic gap filling is disabled. ':'')+
   'Coverage measures available timing data. Verify lyrics, voice groups and '+q.predicted+' predicted pronunciations by ear.'
 function listen(time){
   const button=document.createElement('button')
   button.textContent='▶ '+fmt(time)
   button.onclick=()=>{loop=false;$('loop').classList.remove('active');seek(time);player.play()}
   return button
 }
 renderSync()
 const perf=project.performance
 const info=[]
 if(q.words)info.push((100*q.timed/q.words).toFixed(1)+'% timed')
 if(!project.sync&&q.confidence!=null)info.push('Legacy alignment score '+q.confidence+'/100 across '+q.scored+' lines')
 if(perf){
   info.push(perf.task+' '+fmt(perf.seconds)+' · '+(perf.gpu||perf.device.toUpperCase()))
   if(perf.peakTorchMiB!=null)info.push(perf.peakTorchMiB+' MiB peak PyTorch')
   if(perf.meanGpuPercent!=null)info.push(perf.meanGpuPercent+'% mean GPU load across '+perf.samples+' samples')
 }
 const metrics=$('metrics')
 metrics.replaceChildren()
 for(const item of info){
   const chip=document.createElement('span')
   chip.textContent=item
   metrics.append(chip)
 }
 if(!project.sync&&q.confidence!=null){
   const help=document.createElement('small')
   help.textContent='Confidence estimates how closely timed lines match the speech model. It cannot verify exact lip sync.'
   metrics.append(help)
 }
 $('directReview').hidden=!project.directLyrics
 $('recheck').hidden=!!project.manualEdits
 const removed=project.omittedMetadata||[]
 $('removed').hidden=!removed.length
 $('removed').textContent='Skipped header · '+removed.join(' · ')
 $('metrics').after($('removed'))
 const events=project.vocalEvents||[],checks=project.spotChecks||[]
 const repeats=events.filter(e=>e.kind==='Possible missing repeat')
 $('findings').hidden=!events.length
 $('findings').open=!!repeats.length
 $('eventCount').textContent=events.length+' vocal checks · '+repeats.length+' possible missing repeats'
 $('split').hidden=!repeats.length
 $('eventList').replaceChildren()
 $('spot').hidden=!checks.length
 $('spotCount').textContent=checks.length+' lines checked against nearby audio'
 $('spotList').replaceChildren()
 for(const [i,e] of events.entries()){
   const row=document.createElement('div')
   row.className='vocalRow'
   row.append(listen(e.start))
   const text=document.createElement('span')
   text.textContent=e.kind+(e.text?' · '+e.text:'')
   row.append(text)
   if(e.secondStart!=null){
     const label=document.createElement('label'),box=document.createElement('input')
     box.type='checkbox';box.value=i;label.className='check'
     label.append(box,'Split into two')
     row.append(listen(e.secondStart),label)
     $('eventList').prepend(row)
   }else $('eventList').append(row)
 }
 for(const e of checks){
   const row=document.createElement('div')
   row.className='vocalRow'
   row.append(listen(e.start),e.text,e.gain>6?' · Check '+(e.offset>0?'+':'')+e.offset+'s':' · No strong shift detected')
   $('spotList').append(row)
 }
 const match=project.lyricMatch
 if(project.directLyrics)$('summary').textContent='Direct TXT · '+$('summary').textContent
 $('matchPanel').hidden=!match
 $('matchRows').replaceChildren()
 if(match){
   const pct=n=>q.words?(100*n/q.words).toFixed(1)+'%':'—'
   $('matchScore').textContent=match.percent+'% text similarity · '+pct(q.timed)+' words timed · '+pct(q.covered)+' with phonemes'
   $('matchInfo').textContent=match.matched+' shared words in order · '+match.detected+' in transcript · '+match.total+' in reference · '+match.retained+' timings retained'
   $('matchCount').textContent=match.changes.length?match.changes.length+' differences to listen to':'No wording differences'
   $('matchDetails').open=!!match.changes.length
   for(const diff of match.changes){
     const row=document.createElement('div')
     row.className='matchRow'
     row.append(listen(diff.start))
     for(const [label,value] of [['Transcript',diff.heard],['Reference',diff.reference]]){
       const cell=document.createElement('div'),title=document.createElement('small'),word=document.createElement('mark')
       title.textContent=label
       word.textContent=value||'—'
       cell.append(title,word)
       row.append(cell)
     }
     const context=document.createElement('small')
     context.textContent=diff.kind+' · '+diff.context
     row.append(context)
     $('matchRows').append(row)
   }
 }
 const options=project.lyricReview||[]
 const applied=options.filter(r=>r.applied).length
 $('decisions').hidden=!options.length
 $('decisionCount').textContent='Lyric review · '+applied+' changes applied · '+(options.length-applied)+' alternatives'
 $('proposals').replaceChildren()
 $('hooks').hidden=!options.some(r=>r.hook&&!r.applied)
 for(const item of options){
   const row=document.createElement('div'),label=document.createElement('label')
   const input=document.createElement('input'),detail=document.createElement('small')
   input.type='checkbox';input.value=item.index;input.dataset.hook=String(!!item.hook&&!item.applied)
   label.append(input,item.applied?' Restore original':' Use alternative')
   const text=document.createElement('div'),current=document.createElement('strong')
   current.textContent=item.applied?item.text:item.original
   detail.textContent=item.sources.join(' + ')+' · '+(item.applied?'Applied':'Suggested')+(item.gain<=0?' · Audio check disagrees':'')
   text.append(current,document.createElement('br'),item.applied?item.original:item.text,document.createElement('br'),detail)
   row.append(listen(item.start),text,label)
   $('proposals').append(row)
 }
 $('repeatChecks').hidden=!project.comparisons?.length
 $('repeats').replaceChildren()
 for(const item of project.comparisons||[]){
   const line=document.createElement('p')
   const original=project.cues.find(c=>c.start===item.start)
   line.append(listen(item.start),' '+(original?.text||''),document.createElement('br'),
     listen(item.example),' Other reading in context · '+item.text)
   $('repeats').append(line)
 }
 $('silentChecks').hidden=!project.suppressed?.length
 $('excluded').replaceChildren()
 for(const item of project.suppressed||[]){
   const line=document.createElement('p')
   line.append(listen(item.start),' '+item.text+' · '+item.reason)
   $('excluded').append(line)
 }
 $('compare').hidden=!project.alternatives?.length
 $('variants').replaceChildren()
 for(const alt of project.alternatives||[]){
   const row=document.createElement('p'),go=document.createElement('button')
   go.textContent='▶ '+fmt(alt.start)+' · '+alt.source
   go.onclick=()=>{loop=false;$('loop').classList.remove('active');seek(alt.start);player.play()}
   row.append(go,' '+alt.text);$('variants').append(row)
 }
 $('flags').replaceChildren()
 for(const issue of q.flags){
   const btn=document.createElement('button')
   btn.textContent='▶ '+fmt(issue.start)+' – '+fmt(issue.end)+'   '+issue.reason
   btn.onclick=()=>{
     const i=project.cues.findIndex(c=>c.start<=issue.start&&c.end>issue.start)
     if(i>=0)selectCue(i)
     loop=false;$('loop').classList.remove('active');seek(issue.start);player.play()
   }
   $('flags').append(btn)
 }
}
$('hooks').onclick=()=>document.querySelectorAll('#proposals input[data-hook="true"]').forEach(el=>el.checked=true)
for(const action of ['repair','reference','undo','choices','guide','recheck','split','sync','neural','phrase','optimise','fine','precision','selectedTiming'])$(action).onclick=async()=>{
 if(busy)return
 const form=new FormData()
 if(action==='precision'||action==='selectedTiming'){
   if(dirty)return note('Save timeline edits first.')
   const picks=action==='precision'?'auto':Array.from(document.querySelectorAll('#precisionRows input:checked'),el=>el.value)
   if(!picks.length)return note('Select a suggested change first.')
   stopPreview();form.append('choices',JSON.stringify(picks))
 }
 if(action==='sync'||action==='neural'||action==='phrase'||action==='optimise'||action==='fine'){
   if(action==='phrase'&&!project.sync.neural.phrase)$('stage').textContent='Preparing Qwen3…'
   if(dirty)return note('Save your timeline edits first.')
   stopPreview()
   if(action==='fine'){
     if(!focusWord||!focusWord.phones.length||!$('fineTime').value)return note('Select a phoneme and its boundary.')
     const edge=$('edge').value,time=Number($('fineTime').value)
     if(time===focusWord.phones[phoneIndex][edge])return note('Change the time first.')
     returnToWord={id,cue:focusWord.cue,index:focusWord.index,phoneIndex}
     form.append('choices',JSON.stringify([{cue:focusWord.cue,index:focusWord.index,phone:phoneIndex,edge,time}]))
   }
 }
 if(action==='recheck'||action==='split'){
   if(dirty)return note('Save edits first, then review available checks.')
   if(action==='recheck'&&!confirm('Realign the saved TXT and regroup voices using existing audio? This replaces the last Undo snapshot.'))return
   if(action==='split'){
     const picks=Array.from(document.querySelectorAll('#eventList input:checked'),el=>Number(el.value))
     if(!picks.length)return note('Select a repeat to split.')
     form.append('choices',JSON.stringify(picks))
   }
 }
 if(action==='choices'){
   if(dirty)return note('Save edits before selecting alternatives.')
   const checked=Array.from(document.querySelectorAll('#proposals input:checked'),e=>Number(e.value))
   if(!checked.length)return note('Select at least one line to change.')
   form.append('choices',JSON.stringify(checked))
 }
 if(action==='guide'){
   if(!$('sheet').value.trim())return note('Paste the lyrics first.')
   form.append('lyrics',$('sheet').value)
 }
 if(action==='reference'){
    if(!$('report').files.length)return note('Choose a reviewed ZIP, TXT, VTT or SRT first.')
    form.append('report',$('report').files[0])
 }
 if(action==='undo'&&!confirm('Restore the previous pass, including its edits?'))return
 await save()
 form.append('revision',project.revision);form.append('action',action==='selectedTiming'?'precision':action)
 $('stage').textContent='Checking project…'
 await api('/'+id+'/repair',form);await monitor()
}
$('save').onclick=save
for(const action of ['align','export'])$(action).onclick=async()=>{
 if(busy)return
 if(action==='align'&&!project.cues.length)return note('Add lyrics or import timed captions first.')
 await save();$('stage').textContent='Starting…'
 await api('/'+id+'/'+action+(action==='export'?'?stems='+$('package').value:''),{});await monitor()
}
function seek(t){player.currentTime=Math.max(0,Math.min(project.duration,t));tick();draw()}
function solo(){
 let t=player.currentTime,playing=!player.paused
 player.pause();player.src='/api/'+id+'/audio/'+$('source').value
 player.onloadedmetadata=()=>{player.onloadedmetadata=null;seek(t);if(playing)player.play()}
 draw()
}
$('source').onchange=solo
$('play').onclick=()=>{if(player.paused)player.play();else player.pause()}
player.onplay=()=>{$('play').textContent='Ⅱ';frame()}
player.onpause=()=>{$('play').textContent='▶︎'}
$('loop').onclick=()=>{if(selected<0||!project.cues[selected])return note('Select a vocal cue first.');loop=!loop;$('loop').classList.toggle('active',loop);if(loop)seek(project.cues[selected].start)}
document.onkeydown=e=>{if(!project||$('studio').hidden||/INPUT|SELECT|BUTTON|TEXTAREA/.test(e.target.tagName))return
 if(e.code==='Space'){e.preventDefault();$('play').click()}
 if(['ArrowLeft','ArrowRight'].includes(e.code))seek(player.currentTime+(e.code==='ArrowLeft'?-1:1)*(e.shiftKey?1:.1))
}
function tick(){
 if(!project)return
 let t=player.currentTime,sel=project.cues[selected]
 if(loop&&sel&&(t>=sel.end||t<sel.start-.04)){player.currentTime=sel.start;t=sel.start}
 $('clock').textContent=fmt(t)
 let i=project.cues.findIndex(c=>t>=c.start&&t<c.end)
 if(i!==lastRow){document.querySelector('.playing')?.classList.remove('playing');if(tab===0&&i>=0)$('r'+i)?.classList.add('playing');lastRow=i}
 let c=project.cues[i],s=project.sections.find(r=>r.start<=t&&r.end>t),h=project.chords.find(r=>r.start<=t&&r.end>t)
 $('readout').textContent=[s?.label,h?.label,c?c.role+'  /  '+c.text:''].filter(Boolean).join('   ·   ')
}
function frame(){
 tick()
 const x=origin+span*player.currentTime/project.duration
 if(x>scrollbox.scrollLeft+scrollbox.clientWidth||x<scrollbox.scrollLeft+origin)scrollbox.scrollLeft=Math.max(0,x-origin-70)
 draw();if(!player.paused)requestAnimationFrame(frame)
}
$('zoom').oninput=()=>{draw();scrollbox.scrollLeft=span*player.currentTime/project.duration-scrollbox.clientWidth/3}
window.onresize=()=>{draw();if(tab===3)choose(3)}
// Draw only the visible viewport even on long, heavily zoomed timelines.
const space=document.createElement('div');space.style.position='relative';scrollbox.append(space);space.append(canvas)
canvas.style.position='sticky';canvas.style.left='0';scrollbox.onscroll=()=>draw()
function draw(){
 if(!project||$('studio').hidden)return
 let p=project,W=scrollbox.clientWidth,T=p.duration,tracks=Object.entries(p.tracks)
 laneY=82+tracks.length*45
 const H=laneY+49,d=Math.min(2,devicePixelRatio),c=canvas.getContext('2d')
 span=(W-origin)*Number($('zoom').value);space.style.width=(span+origin)+'px'
 if(canvas.width!==Math.round(W*d)||canvas.height!==Math.round(H*d)){
   canvas.width=Math.round(W*d);canvas.height=Math.round(H*d);canvas.style.width=W+'px';canvas.style.height=H+'px'
 }
 c.setTransform(d,0,0,d,0,0);c.fillStyle='#fff';c.fillRect(0,0,W,H)
 const left=scrollbox.scrollLeft,x=t=>origin+t/T*span-left
 c.font='12px system-ui';c.textBaseline='middle'
 c.save();c.beginPath();c.rect(origin,0,W-origin,H);c.clip()
 function block(a,b,y,h,bg,txt,color='#234343'){
    let start=x(a),w=x(b)-start
    if(start>W||start+w<origin)return
    c.fillStyle=bg;c.fillRect(start,y,Math.max(1,w-1),h)
    if(w>29){c.save();c.beginPath();c.rect(start+3,y,w-6,h);c.clip();c.fillStyle=color;c.fillText(txt,start+6,y+h/2);c.restore()}
 }
 let step=[.1,.2,.5,1,2,5,10,15,30,60,120,300].find(n=>n*span/T>65)||600
 for(let t=0;t<T;t+=step){c.fillStyle='#596765';c.fillText(fmt(t).slice(0,step>=1?5:7),x(t)+3,13)}
 p.sections.forEach((s,i)=>block(s.start,s.end,26,28,i%2?'#dfebe8':'#c9dfd8',s.label))
 p.chords.forEach((s,i)=>block(s.start,s.end,55,23,i%2?'#eceff7':'#f3f4fa',s.label))
 for(let [list,col] of [[p.beats,'#eef0ed'],[p.downbeats,'#cdd6d3']]){
   c.fillStyle=col;for(let t of list)if(x(t)>=origin&&x(t)<=W)c.fillRect(x(t),80,1,laneY-80)
 }
 tracks.forEach(([name,r],i)=>{
   let y=82+i*45,a=r.peaks;c.fillStyle=i?colors[i-1]:'#283e40'
   for(let col=0;col<W-origin;col++){
     let k=(left+col)*a.length/span,m=0
     for(let j=Math.floor(k);j<Math.ceil(k+a.length/span)&&j<a.length;j++)m=Math.max(m,a[j])
     let h=Math.max(1,m/255*42);c.fillRect(origin+col,y+21-h/2,1,h)
   }
 })
 p.cues.forEach((r,i)=>block(r.start,r.end,laneY,37,i===selected?'#132f30':r.role==='Voice A'?'#137665':r.role==='Voice B'?'#5663b1':'#877061',r.text,'#fff'))
 let sel=p.cues[selected]
 if(sel){c.fillStyle='#ec613d';for(let t of [sel.start,sel.end])c.fillRect(x(t)-3,laneY,6,38)}
 c.fillStyle='#ef5328';c.fillRect(x(player.currentTime),0,2,H);c.restore()
 c.fillStyle='#fafbf8';c.fillRect(0,0,origin,H)
 const labels=['Time','Sections','Chords',...tracks.map(([n])=>n==='mix'?'Full mix':n[0].toUpperCase()+n.slice(1)),'Vocals · cues']
 labels.forEach((n,i)=>{c.fillStyle=i>=3&&tracks[i-3]?.[0]===$('source').value?'#e25428':'#425150';c.fillText(n,12,[13,40,66][i]??(i===labels.length-1?laneY+18:103+(i-3)*45))})
}
function point(e){
 const box=canvas.getBoundingClientRect(),x=e.clientX-box.left,y=e.clientY-box.top
 return {x,y,t:Math.round((x-origin+scrollbox.scrollLeft)*project.duration/span*1000)/1000}
}
canvas.onpointerdown=e=>{
 let {x,y,t}=point(e)
 if(x<origin){let n=Object.keys(project.tracks)[Math.floor((y-82)/45)];if(n){$('source').value=n;solo()}return}
 const c=project.cues[selected]
 if(y>=laneY&&c&&tab===0){
  for(let k of ['start','end'])if(Math.abs(t-c[k])*span/project.duration<7){drag=k;canvas.setPointerCapture(e.pointerId);player.pause();return}
 }
 if(y>=laneY){let i=project.cues.findIndex(c=>c.start<=t&&c.end>=t);if(i>=0){selectCue(i);return}}
 loop=false;$('loop').classList.remove('active');seek(t)
}
canvas.onpointermove=e=>{
 if(!drag)return
 let c=project.cues[selected],t=point(e).t
 if(drag==='start')c.start=Math.max(0,Math.min(t,c.end-.02))
 else c.end=Math.min(project.duration,Math.max(t,c.start+.02))
 $('r'+selected).querySelector('[data-key='+drag+']').value=c[drag].toFixed(3);changed();draw()
}
canvas.onpointerup=canvas.onpointercancel=()=>drag=null
function selectCue(i){
 selected=i;choose(0);seek(project.cues[i].start)
 $('table').scrollTop=Math.max(0,$('r'+i).offsetTop-$('table').firstChild.offsetTop-85)
 scrollbox.scrollLeft=project.cues[i].start/project.duration*span-70
}
const tabs=[...document.querySelectorAll('.tabs button:not(#add)')]
tabs.forEach((b,i)=>b.onclick=()=>choose(i))
function choose(n){
 tab=n;lastRow=-1;tabs.forEach((b,i)=>b.classList.toggle('active',i===n))
 const table=$('table');table.replaceChildren();$('add').hidden=n!==0
 $('help').textContent=[
 'Select ▶︎ to audition. Drag the orange handles on a selected cue or edit its times in seconds. Voice groups are estimates. Editing lyrics or timing clears that cue’s word alignment.',
 'Section boundaries are estimated from arrangement changes. Edit the labels and times before export.',
 'Suggestions based on downbeats, vocal entries and loudness changes. Save edits to refresh.',
 'Dominant pitch in Hz above the 100 ms RMS traces. Click the plot to seek.'
 ][n]
 if(n===3){chart();return}
 const list=[project.cues,project.sections,project.markers][n]
 const keys=[['start','end','role','text'],['start','end','label'],['time','kind','note']][n]
 const cls='row '+['cue','section','marker'][n]
 const head=document.createElement('div');head.className=cls+' head'
 for(const label of ['Go',...keys]){let el=document.createElement('span');el.textContent=label.toUpperCase();head.append(el)}
 table.append(head)
 list.forEach((c,i)=>{
   let row=document.createElement('div');row.id='r'+i;row.className=cls+(n===0&&selected===i?' selected':'')
   let go=document.createElement('button');go.textContent='▶︎';go.title='Play from here'
   go.onclick=()=>{if(n===0)selectCue(i);else{loop=false;$('loop').classList.remove('active');seek(c.start??c.time)}player.play()}
   row.append(go)
   for(const key of keys){
      if(n===2){let el=document.createElement('span');el.textContent=c[key];row.append(el);continue}
      let el=document.createElement('input');el.dataset.key=key;el.setAttribute('aria-label',key+' '+(i+1))
      let num=typeof c[key]==='number'
      if(num){el.type='number';el.min=0;el.max=project.duration;el.step=.001}
      el.value=num?c[key].toFixed(3):c[key]
      el.onchange=()=>{
         const val=num?Number(el.value):el.value.trim()
         if(el.value.trim()===''||(num&&(!Number.isFinite(val)||val<0||val>project.duration||(key==='start'?val>=c.end:val<=c.start)))){
           el.value=c[key];note('Enter a valid value inside the track. End must follow start.');return
         }
         c[key]=val;changed();draw();tick()
      }
      row.append(el)
   }
   if(n===0){
      let del=document.createElement('button');del.textContent='×';del.title='Remove cue'
      del.onclick=()=>{list.splice(i,1);selected=-1;loop=false;$('loop').classList.remove('active');changed();choose(0);draw()}
      row.append(del)
   }
   table.append(row)
 })
 tick()
}
$('add').onclick=()=>{
 const start=Math.min(project.duration-.1,Math.round(player.currentTime*1000)/1000)
 const newCue={start,end:Math.min(project.duration,start+2),role:'Unassigned',text:'New cue'}
 project.cues.push(newCue);project.cues.sort((a,b)=>a.start-b.start);changed()
 selectCue(project.cues.indexOf(newCue));$('r'+selected).querySelector('[data-key=text]').select()
}
function chart(){
 let el=document.createElement('canvas');el.width=1500;el.height=390;$('table').append(el)
 let c=el.getContext('2d'),T=project.duration,px=t=>70+t/T*1400
 c.font='16px system-ui';c.fillStyle='#44504d'
 for(let hz of [100,300,500,700])c.fillText(hz,14,196-hz*.24)
 for(let db of [0,-20,-40,-60])c.fillText(db,18,225-db*2)
 c.fillStyle='#147968'
 for(let [t,h] of project.pitch)c.fillRect(px(t),190-h*.24,2,3)
 Object.entries(project.tracks).forEach(([k,v],i)=>{
   c.fillStyle=c.strokeStyle=i?colors[i-1]:'#192a30'
   c.fillText(k,80+i*100,380);c.beginPath()
   v.levels.forEach((db,j)=>c.lineTo(px(j*.1),220-2*Math.max(-65,db)));c.stroke()
 })
 el.onclick=e=>seek((1500*e.offsetX/el.clientWidth-70)*T/1400)
}
const audition=new Audio()
let focusWord=null,phoneIndex=0,stopAt=0,playRun=0,returnToWord=null
function stopPreview(){playRun++;audition.pause()}
player.addEventListener('play',stopPreview)
async function preview(a,b){
 if(!Number.isFinite(a)||!Number.isFinite(b)||a>=b)return note('Check the preview boundaries.')
 player.pause();stopPreview()
 const n=playRun
 audition.currentTime=Math.max(0,a)
 audition.playbackRate=Number($('speed').value)
 stopAt=b
 try{await audition.play()}catch(e){if(n===playRun)note('Playback unavailable. '+e.message);return}
 function watch(){
   if(n!==playRun)return
   if(audition.currentTime>=stopAt||audition.ended)return stopPreview()
   requestAnimationFrame(watch)
 }
 watch()
}
$('hearStop').onclick=stopPreview
$('hearLine').onclick=()=>{const c=project.cues[focusWord.cue-1];preview(c.start-.35,c.end+.35)}
$('hearWord').onclick=()=>preview(focusWord.start-.08,focusWord.end+.08)
$('finePreview').onclick=()=>{
 const ph=focusWord.phones[phoneIndex],t=Number($('fineTime').value)
 preview($('edge').value==='start'?t:ph.start,$('edge').value==='end'?t:ph.end)
}
function renderSync(){
 stopPreview()
 const r=project.sync
 const back=returnToWord;returnToWord=null
 $('sync').disabled=!project.cues.some(c=>c.words?.length)
 $('neural').disabled=$('sync').disabled||!project.tracks.vocals
 $('neural').title=project.tracks.vocals?'Run all checks using the mix and isolated vocals':'Requires full analysis with vocals'
 $('syncPanel').hidden=!r
 $('syncHint').hidden=!!r
 renderOverview(r)
 if(!r)return
 renderPrecision(r)
 const n=r.neural
 $('modelSummary').hidden=!n
 $('phrasePanel').hidden=!n
 $('phrase').textContent=n?.phrase?'Recheck phrases':'Compare phrases'
 const phrase=n?.phrase
 for(const key of ['phrase','variant','mixed'])$('syncFilter').querySelector('[value='+key+']').disabled=key==='mixed'?!n:!phrase
 $('phraseSummary').textContent=phrase?
   'Qwen and at least one earlier model support '+phrase.corroborated+' of '+phrase.compared+' words within 100 ms. '+phrase.mixedSupported+' had mixed evidence. Qwen disagrees on '+phrase.disputed+' previously supported '+(phrase.disputed===1?'word':'words')+'. '+(r.words.length-phrase.compared)+' unavailable. '+(phrase.groups||0)+' phrases · '+(phrase.seconds||0)+'s including setup.':
   'Optional · Qwen3 listens across nearby lines on the CPU. First use downloads about 723 MB. Saved timings stay intact.'
 if(n){
   const summary=document.createElement('b'),details=document.createElement('small')
   summary.textContent='Neural timing · '+n.agreed+' of '+n.compared+' comparable words supported'+(n.compared?' ('+(100*n.agreed/n.compared).toFixed(1)+'%)':'')+' · '+n.device.toUpperCase()
   details.textContent='Wav2Vec2 and Lyrics Aligner both place the start and end within 100 ms of the saved word. '+n.conflict+' disagreements to hear · '+n.window+' words touch a clip boundary in a phonetic fit. Model agreement is an estimate. Human-verified accuracy is unknown.'
   $('modelSummary').replaceChildren(summary,details)
 }
 $('syncFilter').querySelector('[value=neural]').disabled=!n
 audition.preload='none'
 audition.src='/api/'+id+'/audio/'+r.source
 const pct=v=>v==null?'—':v+'%'
 $('syncStats').replaceChildren()
 for(const [label,value,detail] of [
  ['Lyric agreement',pct(r.lyricAgreement),r.lyricLines+' lines with speech readings'],
  ['Timing stability',pct(r.timing),r.stable+' stable of '+r.compared+' words with two fits'],
  ['Strict checks passed',pct(r.readiness),r.ready+' of '+r.total+' words passed all checks']]){
    const el=document.createElement('div'),big=document.createElement('b'),sub=document.createElement('small')
    big.textContent=value;sub.textContent=detail
    el.append(label,big,sub);$('syncStats').append(el)
 }
 $('syncCaption').textContent='Review estimates only. Two fits can agree and still miss the singing. '+(r.total-r.compared)+' words lack a second fit. Checked '+r.source+' in '+r.seconds+'s. '+(r.reused?'Updated using saved fits. ':'')+r.warning
 $('voicesCheck').replaceChildren()
 for(const e of [...r.voiceSuggestions,...r.backing]){
   const btn=document.createElement('button')
   btn.textContent='▶ '+fmt(e.start)+' · '+(e.suggested?e.role+' sounds closer to '+e.suggested:'Possible overlapping voices')+' · '+project.cues[e.cue-1].text
   btn.onclick=()=>preview(e.start,project.cues[e.cue-1].end)
   $('voicesCheck').append(btn)
 }
 const count=r.words.filter(w=>w.review).length
 $('syncFilter').options[0].textContent='Priority checks ('+count+')'
 $('syncFilter').value=back?.id===id?'all':n?.conflict?'neural':count?'priority':'all'
 renderWords()
 if(back?.id===id){
   const idx=r.words.findIndex(w=>w.cue===back.cue&&w.index===back.index)
   const btn=$('syncList').children[idx]
   if(btn){btn.click();selectPhone(back.phoneIndex);btn.scrollIntoView({block:'nearest'})}
 }
}
function renderWords(){
 const mode=$('syncFilter').value
 const rank=w=>w.flags.includes('Check nearby audio')?0:w.refits===0?1:w.refits===2?2:3
 const size=w=>Math.max(Math.abs(w.startDeltaMs||0),Math.abs(w.endDeltaMs||0))
 const list=project.sync.words.filter(w=>mode==='all'||(mode==='queue'?w.cue===listeningLine()?.cue:mode==='extra'?w.secondOpinion:mode==='unavailable'?w.neural?.phraseStatus==='Unavailable':mode==='recovered'?w.neural?.recovered:mode==='phrase'?w.neural?.phraseStatus==='Qwen disagrees':mode==='variant'?w.neural?.variant:mode==='mixed'?w.neural?.status==='Mixed':mode==='neural'?w.neural?.status==='Check timing':mode==='window'?w.window?.length:mode==='priority'?w.review:mode==='uncertain'?w.flags.length&&!w.review:mode==='edges'?w.flags.some(t=>/ early| late/.test(t)):mode==='partial'?w.refits<2:w.delivery!=='Regular'))
 if(mode==='priority')list.sort((a,b)=>rank(a)-rank(b)||size(b)-size(a))
 $('syncList').replaceChildren()
 $('syncDetail').hidden=!list.length
 focusWord=null
 if(!list.length)$('syncList').textContent='No words in this group.'
 for(const w of list){
   const b=document.createElement('button')
   b.textContent=fmt(w.start)+' · '+w.text
   b.onclick=()=>{
     stopPreview()
     $('syncList').querySelector('.active')?.classList.remove('active')
     b.classList.add('active')
     showWord(w)
   }
   $('syncList').append(b)
 }
 $('syncList').firstElementChild?.click()
 $('syncList').scrollTop=0
}
$('syncFilter').onchange=renderWords
function showWord(w){
 focusWord=w
 const c=project.cues[w.cue-1]
 $('syncPhrase').textContent=c.text
 const shift=v=>v==null?'—':(v>0?'+':'')+v+' ms'
 $('syncReason').textContent=[w.delivery,(w.flags.join(', ')||'Passed checks')+(w.secondOpinion?' · Supported on recheck':''),w.refits+' fits','Start '+shift(w.startDeltaMs),'End '+shift(w.endDeltaMs)].join(' · ')
 const detail=$('modelDetail'),n=w.neural
 detail.replaceChildren();detail.hidden=!n&&!w.window
 if(w.window){
   const warning=document.createElement('small')
   warning.textContent='Clip boundary at '+w.window.join(' and ')+'. Treat this offset as inconclusive.'
   detail.append(warning)
 }
 if(n){
   const title=document.createElement('b')
   title.textContent=n.status+(n.phraseStatus?' · Phrase check · '+n.phraseStatus:'')+(n.sustain?' · Sustained vowel':'')
   detail.append(title)
   const line=document.createElement('div');line.className='actions'
   for(const [key,t] of [['Saved',[w.start,w.end]],['Qwen3',n.qwen],['Wav2Vec2',n.ctc],['Singing · vocal',n.vocal],['Singing · mix',n.mix]]){
     if(!t)continue
     const b=document.createElement('button')
     b.textContent='▶ '+key+'  '+t[0].toFixed(3)+'–'+t[1].toFixed(3)
     b.onclick=()=>preview(t[0],t[1]);line.append(b)
   }
   const sub=document.createElement('small')
   sub.textContent='These previews play the isolated vocal at each estimated interval. Charsiu mean phone support at scan time '+(n.support==null?'unavailable':n.support+'/100')+Object.entries(n.alternatives).map(([k,v])=>' · '+k+' '+(v??'—')).join('')
   if(n.variant)sub.textContent+=' · Same audio at scan time · '+Object.entries(n.variant.scores).map(([k,v])=>k+' '+v+'/100').join(' vs ')+' · Preferred for review · '+n.variant.selected
   detail.append(line,sub)
 }
 $('phoneStrip').replaceChildren()
 const locked=!w.phones.length||c.reviewed||project.transcript==='Reviewed'
 $('fineTools').hidden=$('fineHelp').hidden=!!locked
 $('phoneInfo').textContent='No phoneme data';$('syncWave').hidden=!w.phones.length
 w.phones.forEach((ph,k)=>{
   const b=document.createElement('button')
   b.textContent=ph.phone
   b.style.flexGrow=String(ph.end-ph.start)
   b.onclick=()=>{selectPhone(k);preview(ph.start-.04,ph.end+.04)}
   $('phoneStrip').append(b)
 })
 if(w.phones.length)selectPhone(0)
}
function selectPhone(k){
 phoneIndex=k
 const ph=focusWord.phones[k]
 Array.from($('phoneStrip').children).forEach((b,i)=>b.classList.toggle('active',i===k))
 $('phoneInfo').textContent=ph.phone+' · '+ph.start.toFixed(3)+'–'+ph.end.toFixed(3)+' s · support '+(ph.support==null?'unverified':ph.support+'/100')+' · '+ph.voicedPct+'% voiced · '+ph.refits+' fits'
 const vowels=focusWord.neural?.vowels||[]
 const v=vowels.findIndex(item=>item.index===k)
 if(v>=0)$('phoneInfo').textContent+=' · Vowel '+(v+1)+' of '+vowels.length+' · '+vowels[v].durationMs+' ms'+(vowels[v].held?' · held':'')
 $('fineTime').value=ph[$('edge').value].toFixed(3)
 drawSyncWave()
}
function waveRange(){
 return [Math.max(0,focusWord.start-.18),Math.min(project.duration,focusWord.end+.18)]
}
function drawSyncWave(){
 const wave=$('syncWave'),g=wave.getContext('2d'),[a,b]=waveRange()
 const x=t=>(t-a)/(b-a)*wave.width
 const levels=project.sync.envelope||[]
 g.clearRect(0,0,wave.width,wave.height)
 const current=focusWord.phones[phoneIndex]
 g.fillStyle='#245759'
 g.fillRect(x(current.start),0,x(current.end)-x(current.start),170)
 for(let i=Math.floor(a*100);i<Math.ceil(b*100);i++){
   const height=Math.max(1,Math.min(72,((levels[i]??-90)+65)*1.3))
   g.fillStyle=i/100>=focusWord.start&&i/100<focusWord.end?'#84d7bb':'#69898a'
   g.fillRect(x(i/100),85-height,Math.max(1,x(a+.01)-1.5),height*2)
 }
 g.fillStyle='#d4ebe6'
 for(const ph of focusWord.phones){
   g.fillRect(x(ph.start),0,1.8,170)
   g.fillRect(x(ph.end),0,1.8,170)
 }
 g.fillStyle='#ff9557'
 g.fillRect(x(Number($('fineTime').value))-3,0,6,170)
}
$('syncWave').onclick=e=>{
 if($('fineTools').hidden)return
 const [a,b]=waveRange()
 $('fineTime').value=(a+(b-a)*e.offsetX/e.currentTarget.clientWidth).toFixed(3)
 drawSyncWave()
}
$('fineTime').oninput=drawSyncWave

$('edge').onchange=()=>selectPhone(phoneIndex)

async function boot(){
 let s=await api();library(s);if(!s.gpu)$('model').value='base.en';else $('model').value='turbo';syncChecks()
 if(s.job.busy)await monitor()
 else if(s.projects.length)await openProject(s.projects[0].id)
}
boot()

$('stopTiming').onclick=stopPreview
function renderPrecision(r){
 const plan=(r.proposals||[]).filter(x=>x.gains),strong=plan.filter(x=>x.auto).length
 $('precision').hidden=!strong
 $('precision').textContent='Apply strong matches ('+strong+')'
 $('precisionReview').hidden=!plan.length
 $('precisionInfo').textContent=r.source!=='vocals'?'Requires an isolated vocal track.':
   project.transcript==='Reviewed'?'Reviewed timings are protected.':
   !r.proposals||r.proposals.some(x=>!x.gains)?'Run Optimise timing to evaluate suggestions from older scans.':
   !plan.length?'No further moves passed the timing safeguards.':
   strong+' strong · '+(plan.length-strong)+' for listening. Automatic changes require supporting audio or model evidence. Applying a pass replaces the previous Undo snapshot.'
 const last=r.repair
 $('precisionResult').textContent=last?last.changes.length+(last.changes.length===1?' boundary':' boundaries')+' updated · Stability '+last.before.timing+'% → '+last.after.timing+'% · Readiness '+last.before.readiness+'% → '+last.after.readiness+'%'+(last.after.supported==null?'':' · Neural support '+last.before.supported+' → '+last.after.supported+' words')+' · Same fits used for comparison.':''
 const rows=$('precisionRows');rows.replaceChildren()
 for(const x of plan){
   const w=project.cues[x.cue-1].words[x.index]
   const row=document.createElement('div'),label=document.createElement('label'),box=document.createElement('input')
   row.className='actions';box.type='checkbox';box.value=x.id
   label.append(box,' '+x.old.toFixed(3)+'s · '+x.text+' '+x.edge+' '+(x.delta>0?'+':'')+x.delta+' ms'+(x.edges.length>1?' · linked':'')+(x.auto?' · strong':' · review')+(x.source==='pause'?' · Quiet gap':x.source==='phrase'?' · Qwen consensus':x.source==='neural'?' · neural suggestion':x.confirmed===true?' · neural support':x.confirmed===false?' · no neural consensus':''))
   if(x.gains){
     const gain=document.createElement('small')
     gain.textContent=x.gains.map((v,i)=>v?'+'+v+' '+['strict','stable','neural','phrase','priority resolved'][i]:'').filter(Boolean).join(' · ')
     label.append(gain)
   }
   row.append(label)
   for(const t of ['Saved','Proposed']){
     const b=document.createElement('button')
     b.textContent='▶ '+t
     const bounds=t==='Saved'?w:{...w,[x.edge]:x.new}
     b.onclick=()=>preview(bounds.start,bounds.end)
     row.append(b)
   }
   rows.append(row)
 }
}

function renderOverview(r){
 const n=r?.neural,q=n?.phrase,last=r?.optimisation
 $('optimPanel').hidden=$('neural').disabled||project.transcript==='Reviewed'
 $('optimInfo').textContent='Checks uncertain lyrics at eight extra speeds and protects edited lines. '+(q?'Reuses saved checks.':'Includes Qwen3 · 723 MB on first use.')+' A timing change replaces the Undo snapshot.'
 const links=$('optimLinks'),bars=$('optimBars')
 links.replaceChildren();bars.replaceChildren()
 $('optimResult').textContent=last?(last.rollback?'Rolled back · '+last.reason:
   last.applied+(last.applied===1?' move':' moves')+' applied · '+last.before+' → '+last.after+' words supported')+' · '+last.recovered+' phrase times recovered · '+last.locked+' protected lines · '+last.seconds+'s':''
 const queue=r?.listeningQueue||[]
 $('listenPanel').hidden=!queue.length
 $('syncFilter').querySelector('[value=queue]').disabled=!queue.length
 $('syncFilter').querySelector('[value=extra]').disabled=!last?.secondOpinion
 if(queue.length){
   $('listenCount').textContent='Listening queue · '+queue.filter(x=>x.priority).length+' priority lines · '+queue.length+' lines in total'
   selectLine(0)
 }
 if(last?.secondOpinion!=null)$('optimResult').textContent+=' · Strict '+last.strictBefore+' → '+last.strictAfter+' · '+last.secondOpinion+' additional words supported across repeated fits and neural checks. These stay separate from strict passes.'
 if(!n)return
 for(const [name,value,total] of [['Neural agreement',n.agreed,n.compared],['Strict checks',r.ready,r.total],['Phrase coverage',q?.compared,r.words.length]]){
   if(value==null||!total)continue
   const card=document.createElement('div'),meter=document.createElement('progress')
   meter.max=total;meter.value=value;meter.setAttribute('aria-label',name)
   card.append(name+' · '+value+'/'+total,meter);bars.append(card)
 }
 for(const [mode,name,count] of [['extra','Supported on recheck',last?.secondOpinion],['neural','Timing conflicts',n.conflict],['mixed','Mixed evidence',r.words.filter(w=>w.neural?.status==='Mixed').length],['unavailable','Missing phrase times',q?r.words.length-q.compared:0],['recovered','Recovered',r.words.filter(w=>w.neural?.recovered).length]]){
   if(!count)continue
   const button=document.createElement('button')
   button.textContent=name+' · '+count
   button.onclick=()=>{$('syncReview').open=true;$('syncFilter').value=mode;renderWords();$('syncReview').scrollIntoView({block:'start'})}
   links.append(button)
 }
}

let listenIndex=0
function listeningLine(){
 return project?.sync?.listeningQueue?.[listenIndex]
}
function selectLine(index,play=false){
 const queue=project?.sync?.listeningQueue
 if(!queue?.length)return
 listenIndex=Math.max(0,Math.min(index,queue.length-1))
 const line=listeningLine()
 $('listenPrev').disabled=!listenIndex
 $('listenNext').disabled=listenIndex===queue.length-1
 $('listenPos').textContent=(listenIndex+1)+' of '+queue.length+' · '+fmt(line.start)+' · '+(line.priority?'Priority':'Other checks')+' · '+line.words.map(w=>w.text).join(' / ')
 $('listenText').textContent=line.text
 if($('syncFilter').value==='queue')renderWords()
 if(play)preview(line.start-.25,line.end+.25)
}
$('listenPrev').onclick=()=>selectLine(listenIndex-1,true)
$('listenNext').onclick=()=>selectLine(listenIndex+1,true)
$('listenPlay').onclick=()=>selectLine(listenIndex,true)
$('listenStop').onclick=stopPreview
$('listenInspect').onclick=()=>{
 $('syncReview').open=true
 $('syncFilter').value='queue'
 renderWords()
 $('syncReview').scrollIntoView({block:'start'})
}
