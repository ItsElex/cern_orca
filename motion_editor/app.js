const $=id=>document.getElementById(id)
const icons={
  undo:'M9 5 3 11l6 6M3 11h11q7 0 7 8',redo:'m15 5 6 6-6 6m6-6H10q-7 0-7 8',
  save:'M4 3h13l4 4v14H3V3zM8 3v6h8V3M7 21v-8h10v8',more:'M4 12h1m6.5 0h1m6.5 0h1',
  plus:'M12 5v14M5 12h14',up:'M12 20V4m-6 6 6-6 6 6',down:'M12 4v16m-6-6 6 6 6-6',
  copy:'M9 9h12v12H9zM5 15H3V3h12v2',delete:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7',
  reset:'M3 4v6h6M3 10a9 9 0 1 1 2 8',expand:'M3 9V3h6m6 0h6v6m0 6v6h-6m-6 0H3v-6',
  path:'M6 17a2 2 0 1 1-4 0 2 2 0 1 1 4 0M18 7a2 2 0 1 1 4 0 2 2 0 1 1-4 0M6 17h9a2.5 2.5 0 0 0 0-5H9a2.5 2.5 0 0 1 0-5h9',
  cube:'M12 2 3 7v10l9 5 9-5V7zM3 7l9 5 9-5m-9 5v10',loop:'M3 11V8q0-3 3-3h14m-4-3 4 3-4 3m5 5v3q0 3-3 3H4m4-3-4 3 4 3',
  start:'M5 5v14M19 5 9 12l10 7z',end:'M19 5v14M5 5l10 7-10 7z',prev:'m15 5-7 7 7 7',next:'m9 5 7 7-7 7',
  play:'M7 4v16l13-8z',pause:'M7 5h3v14H7zM14 5h3v14h-3z',download:'M12 2v13m-5-5 5 5 5-5M4 16v5h16v-5'
}
function icon(name){
  return '<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="'+(['play','pause'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-width="'+(name==='more'?3:1.75)+'" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[name]+'"/></svg>'
}
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)))
const clone=structuredClone
const format=n=>String(n).padStart(2,'0')
const pretty=s=>s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase())
const clock=t=>Math.floor(t/60)+':'+(t%60).toFixed(2).padStart(5,'0')
const status=message=>$('status').textContent=message
const arm=['Base','Shoulder','Elbow','Wrist 1','Wrist 2','Wrist 3']
let model,tasks,key,task,view,rows,sliders,times,total,idx,t,playing=false,frame,last
let hand=false,loop=false,path=false,scale=180/Math.PI
const angles=p=>[...p.q_arm,...model.hand.map(k=>p.hand[k])]
const outside=(x,i)=>x<model.joints[i].limits[0]-1e-6||x>model.joints[i].limits[1]+1e-6
const outsideHw=(x,i)=>!!model.hw_limits&&model.hw_limits[i]&&(x<model.hw_limits[i][0]-1e-4||x>model.hw_limits[i][1]+1e-4)
const MAX_ARM_VEL=2.0
function segSpeed(points,i){
  if(i<=0)return 0
  const prev=points[i-1].q_arm, curr=points[i].q_arm, dur=Math.max(1e-6,points[i].duration)
  return Math.max(...curr.map((v,j)=>Math.abs(v-prev[j])))/dur
}
const dirty=item=>JSON.stringify(item.points)!==JSON.stringify(item.base)
function fileState(){
  for(const item of Object.values(tasks)) item.tab.classList.toggle('dirty',dirty(item))
  $('state').textContent=dirty(task)?'Unsaved changes':task.saved?'Draft saved':'Original'
  $('source').textContent=(task.saved?'motion_drafts/':'trajectories/'+task.source+'/')+'waypoints_'+key+'.json'
  $('undo').disabled=!task.undo.length
  $('redo').disabled=!task.redo.length
}
function snapshot(){return {points:clone(task.points),index:idx}}
function checkpoint(){
  task.undo.push(snapshot())
  if(task.undo.length>60)task.undo.shift()
  task.redo=[]
}
function historyMove(from,to){
  if(!task[from].length)return
  pause()
  task[to].push(snapshot())
  const state=task[from].pop()
  task.points=state.points
  rebuild(state.index)
}
function change(action){
  pause()
  checkpoint()
  const index=action(task.points)
  rebuild(index??idx)
}
function switchTask(k){
  pause()
  lastSimFrames=[]
  if(task)task.index=idx
  const isRj=k==='rj45'||k==='rj45_frontal'
  const wasRj=key==='rj45'||key==='rj45_frontal'
  if(isRj)$('view').value='Station'
  else if(wasRj&&$('view').value==='Station')$('view').value='Workbench'
  key=k
  task=tasks[k]
  motorPanel()
  Object.values(tasks).forEach(item=>item.tab.classList.toggle('chosen',item===task))
  $('capField').hidden=k!=='bottle'
  $('extra').value=(k==='thumbs_up'||k==='rj45_frontal')?k:''
  rebuild(task.index)
  view?.focus($('view').value,key)
}
let request, frames=[], lastSimFrames=[], specs, motorRows=[], showingMotors=false, showingTcp=false, tcpReq=0, tcpBusy=false, tcpQueued=null
const tcpAxes=[
  ['X (mm)',-800,800,0.5],['Y (mm)',-800,800,0.5],['Z (mm)',600,1800,0.5],
  ['Roll (°)',-180,180,0.5],['Pitch (°)',-180,180,0.5],['Yaw (°)',-180,180,0.5]
]
function motorPanel(){
  motorRows=specs[key].map(({joint,id,limit})=>{
    const row=document.createElement('div')
    row.className='motorRow'
    const label=pretty(joint).replace(/ .+$/,s=>s.toUpperCase())
    row.innerHTML='<span></span><span></span><span></span><span></span><span></span>'
    const [number,name,current,peak,cap]=row.children
    number.textContent=format(id)
    name.textContent=label
    cap.textContent=limit+(joint==='wrist'?'*':'')
    row.title=joint==='wrist'?'XC430 · PWM control · stall reference in mA':'XC330 · current-based position · limit in mA'
    return {row,current,peak,id,limit}
  })
  $('motorRows').replaceChildren(...motorRows.map(m=>m.row))
}
function showCurrents(sample){
  const values=sample?.currents
  $('csv').disabled=!values||!!request
  $('motorStatus').textContent=values
    ? 'Σ |I|  '+(values.reduce((sum,v)=>sum+Math.abs(v),0)/1000).toFixed(2)+' A  ·  '+sample.saturated.length+' near torque limit'
    : request?'Computing motor currents…':'Select Simulate to see motor currents.'
  motorRows.forEach(({row,current,peak,id,limit},i)=>{
    current.textContent=values?values[i].toFixed(1):'—'
    peak.textContent=values?Math.round(sample.peaks[i]):'—'
    row.style.setProperty('--load',values?100*Math.abs(values[i])/limit+'%':'0%')
    row.classList.toggle('limited',!!sample?.saturated.includes(id))
  })
}
function exportCurrents(){
  const columns=specs[key].flatMap(m=>['mA','peak_mA','saturated'].map(field=>m.joint+'_'+field))
  const lines=frames.map(f=>[f.t.toFixed(5),...specs[key].flatMap((m,i)=>
    [f.currents[i],f.peaks[i],Number(f.saturated.includes(m.id))])].join(','))
  const a=document.createElement('a')
  a.href=URL.createObjectURL(new Blob([['time_s,'+columns.join(','),...lines].join('\n')],{type:'text/csv'}))
  a.download='simulated_currents_'+key+'.csv'
  a.click()
  setTimeout(()=>URL.revokeObjectURL(a.href),1000)
}
function inspectorTab(id){
  showingMotors=id==='motors'
  showingTcp=id==='tcp'
  hand=id==='hand'
  $('inspector').classList.toggle('motorMode',showingMotors)
  $('telemetry').hidden=!showingMotors
  $('motors').classList.toggle('active',showingMotors)
  $('tcp').classList.toggle('active',showingTcp)
  $('unit').hidden=showingTcp
  $('jointhead').firstChild.textContent=showingTcp?'TCP pose (world mm / deg)':'Joint position'
  if(showingMotors){
    $('arm').classList.remove('active')
    $('hand').classList.remove('active')
    sliders=[]
  }else if(showingTcp){
    $('arm').classList.remove('active')
    $('hand').classList.remove('active')
    buildTcp()
  }else buildJoints()
  draw(true)
}
function clearPhysics(){
  request?.abort()
  request=null
  frames=[]
  $('play').disabled=false
  $('seek').disabled=false
  $('run').textContent='Simulate'
  $('run').classList.remove('active')
  $('physics').hidden=true
}
async function run(){
  pause()
  if(request||frames.length){clearPhysics();select(idx);return}
  const job=new AbortController()
  request=job
  $('play').disabled=true
  $('seek').disabled=true
  $('run').textContent='Cancel'
  $('run').classList.add('active')
  $('physics').hidden=false
  $('physics').textContent='Starting MuJoCo…'
  inspectorTab('motors')
  status('Dynamixel simulation')
  try{
    const response=await fetch('/simulate/'+key,{method:'POST',signal:job.signal,
      headers:{'Content-Type':'application/json'},body:JSON.stringify({points:task.points})})
    if(!response.ok)throw Error((await response.json()).error)
    const reader=response.body.pipeThrough(new TextDecoderStream()).getReader()
    let buffer='', stamp=0
    while(true){
      const {done,value}=await reader.read()
      if(request!==job)return
      if(done)break
      const lines=(buffer+value).split('\n')
      buffer=lines.pop()
      for(const line of lines){
        const result=JSON.parse(line)
        if(result.error)throw Error(result.error)
        frames.push(result)
      }
      if(frames.length&&performance.now()-stamp>65){
        stamp=performance.now()
        t=frames.at(-1).t
        draw()
      }
    }
    if(!frames.length||frames.at(-1).t<total-1e-6)throw Error('Incomplete simulation')
    lastSimFrames=frames.map(f=>({t:f.t,bodies:f.bodies}))
    request=null
    $('play').disabled=false
    $('seek').disabled=false
    $('run').textContent='Exit sim'
    t=total
    draw(true)
    status('Simulation complete · Play to review')
  }catch(e){
    if(job.signal.aborted)return
    clearPhysics()
    select(idx)
    status('Simulation failed · '+e.message)
  }
}
function rebuild(index){
  clearPhysics()
  total=0
  times=task.points.map(p=>total+=p.duration)
  $('seek').max=total
  $('count').textContent=times.length
  $('marks').replaceChildren()
  rows=task.points.map((p,i)=>{
    const row=document.createElement('button')
    row.className='row'
    const q=angles(p)
    const badModel=q.some(outside)
    const badHw=q.some(outsideHw)
    const vel=segSpeed(task.points,i)
    const fast=vel>MAX_ARM_VEL
    const warn=badModel||badHw||fast
    row.classList.toggle('warn',warn)
    const notes=[]
    if(badModel)notes.push('Outside model range')
    if(badHw)notes.push('Outside ORCA HW ROM')
    if(fast)notes.push('Fast UR5 move ('+vel.toFixed(2)+' rad/s)')
    row.title=p.name+(notes.length?' · '+notes.join(' · '):'')
    for(const text of [format(i+1),pretty(p.name),p.duration.toFixed(3).replace(/0$/,'')]){
      const cell=document.createElement('span')
      cell.textContent=text
      row.append(cell)
    }
    row.onclick=()=>select(i)
    const mark=document.createElement('b')
    mark.style.left=(times[i]/total*100)+'%'
    $('marks').append(mark)
    return row
  })
  $('list').replaceChildren(...rows)
  view?.path(task.points.map(angles),path)
  fileState()
  select(index)
}
function select(index){
  pause()
  idx=Math.max(0,Math.min(index,times.length-1))
  t=times[idx]
  draw(true)
}
function paint(range){
  range.style.setProperty('--pct',(range.value-range.min)/(range.max-range.min)*100+'%')
}
function draw(force=false){
  const next=times.findIndex(end=>end>=t)
  const i=next<0?times.length-1:next
  const target=task.points[i]
  const before=times[i-1]||0
  const u=(t-before)/target.duration
  const fraction=u*u*(3-2*u)
  const q=angles(target), from=angles(task.points[i-1]||target)
  const sample=frames.length?(frames.find(f=>f.t>=t)||frames.at(-1)):null
  const ghost=!sample&&lastSimFrames.length?(lastSimFrames.find(f=>f.t>=t)||lastSimFrames.at(-1)):null
  const pose=sample?.q || q.map((v,j)=>from[j]+(v-from[j])*fraction)
  view?.show(pose,sample?.bodies||ghost?.bodies)
  if(showingMotors)showCurrents(sample)
  if(sample)$('physics').textContent=(request?'MuJoCo '+Math.round(100*sample.t/total)+'%':'MuJoCo')+' · '+sample.info
  $('seek').value=t
  paint($('seek'))
  $('time').textContent=clock(t)+' / '+clock(total)
  if(i!==idx||force){
    idx=i
    rows.forEach((row,n)=>row.classList.toggle('active',n===i))
    rows[i].scrollIntoView({block:'nearest'})
    $('heading').textContent='Waypoint '+format(i+1)
    $('step').textContent=format(i+1)+'   /   '+pretty(target.name)
    $('capEvent').value=target.cap_event||''
    $('name').value=target.name
    $('duration').value=target.duration
    $('up').disabled=$('prev').disabled=i===0
    $('down').disabled=$('next').disabled=i===times.length-1
    $('remove').disabled=times.length===1
    $('revert').disabled=!task.base[i]
    const badModel=q.flatMap((x,n)=>outside(x,n)?[arm[n]||model.hand[n-6]]:[])
    const badHw=q.flatMap((x,n)=>outsideHw(x,n)?[arm[n]||model.hand[n-6]]:[])
    const vel=segSpeed(task.points,i)
    const msgs=[]
    if(badModel.length)msgs.push('Outside model range · '+badModel.join(', '))
    if(badHw.length)msgs.push('Outside HW ROM · '+badHw.join(', '))
    if(vel>MAX_ARM_VEL)msgs.push('Fast UR5 move · '+vel.toFixed(2)+' rad/s (> '+MAX_ARM_VEL.toFixed(1)+')')
    $('warning').hidden=!msgs.length
    $('warning').replaceChildren()
    if(msgs.length){
      const span=document.createElement('span')
      span.textContent=msgs.join('  |  ')
      $('warning').append(span)
      if(badHw.some(name=>!arm.includes(name))){
        const btn=document.createElement('button')
        btn.className='clampBtn'
        btn.textContent='Clamp HW ROM'
        btn.onclick=()=>change(points=>{
          const h=points[idx].hand
          model.hand.forEach((joint,k)=>{
            const [lo,hi]=model.hw_limits[k+6]
            h[joint]=Math.max(lo,Math.min(hi,h[joint]))
          })
          status('Clamped waypoint '+format(idx+1)+' to ORCA hardware ROM')
        })
        $('warning').append(btn)
      }
    }
  }
  if(showingTcp){
    if(!tcpBusy)refreshTcp(pose.slice(0,6))
  }else for(const {n,num,range} of sliders){
    const value=pose[n]*scale
    num.value=+value.toFixed(scale===1?5:3)
    range.value=value
    paint(range)
    range.parentNode.classList.toggle('warn',outside(pose[n],n)||outsideHw(pose[n],n))
  }
}
function setTcpInputs(tcp){
  const vals=[...tcp.xyz_mm,...tcp.rpy_deg]
  sliders.forEach(({num,range},i)=>{
    num.value=+vals[i].toFixed(2)
    range.value=vals[i]
    paint(range)
  })
}
async function refreshTcp(qArm){
  const id=++tcpReq
  try{
    const r=await fetch('/tcp/fk',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({q_arm:qArm})})
    if(!r.ok||id!==tcpReq||!showingTcp)return
    setTcpInputs(await r.json())
  }catch{}
}
async function solveTcp(commit){
  if(tcpBusy){tcpQueued=commit;return}
  tcpBusy=true
  const vals=sliders.map(({range})=>+range.value)
  try{
    const r=await fetch('/tcp/ik',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({q_arm:task.points[idx].q_arm,xyz_mm:vals.slice(0,3),rpy_deg:vals.slice(3)})})
    const res=await r.json()
    if(!r.ok){
      status(res.error||'TCP target unreachable')
      if(commit)refreshTcp(task.points[idx].q_arm)
      return
    }
    task.points[idx].q_arm=res.q_arm
    status('TCP solved · '+res.tcp.xyz_mm.map(v=>v.toFixed(1)).join(', ')+' mm')
    draw(true)
    fileState()
    if(commit)rebuild(idx)
  }finally{
    tcpBusy=false
    if(tcpQueued!==null){const next=tcpQueued;tcpQueued=null;solveTcp(next)}
  }
}
function buildTcp(){
  $('joints').replaceChildren()
  sliders=tcpAxes.map(([title,lo,hi,step])=>{
    const el=document.createElement('div')
    el.className='joint'
    el.innerHTML='<span></span><input type="number" step="any"><input type="range" step="'+step+'">'
    el.firstChild.textContent=title
    const [num,range]=el.querySelectorAll('input')
    range.min=lo
    range.max=hi
    el.title=title+' · '+lo+' to '+hi
    for(const input of [num,range]){
      input.setAttribute('aria-label',title+(input===range?' slider':''))
      input.onfocus=()=>{pause();if(request||frames.length){clearPhysics();select(idx)}else if(t!==times[idx])select(idx)}
    }
    num.onchange=()=>{
      if(!Number.isFinite(num.valueAsNumber)){refreshTcp(task.points[idx].q_arm);return}
      range.value=num.valueAsNumber
      paint(range)
      checkpoint()
      solveTcp(true)
    }
    let sliding=false
    range.oninput=()=>{
      if(!sliding)checkpoint()
      sliding=true
      num.value=+range.value
      paint(range)
      solveTcp(false)
    }
    range.onchange=()=>{sliding=false;solveTcp(true)}
    $('joints').append(el)
    return {num,range}
  })
  $('joints').scrollTop=0
  refreshTcp(task.points[idx].q_arm)
}
function buildJoints(){
  $('arm').classList.toggle('active',!hand)
  $('hand').classList.toggle('active',hand)
  $('joints').replaceChildren()
  sliders=(hand?model.hand:arm).map((label,i)=>{
    const n=hand?i+6:i
    const el=document.createElement('div')
    el.className='joint'
    const title=hand?pretty(label).replace(/ .+$/,s=>s.toUpperCase()):label
    el.innerHTML='<span></span><input type="number" step="any"><input type="range" step="any">'
    el.firstChild.textContent=title
    const [num,range]=el.querySelectorAll('input')
    const [lo,hi]=model.joints[n].limits.map(x=>x*scale)
    range.min=lo
    range.max=hi
    el.title=title+' · '+lo.toFixed(2)+' to '+hi.toFixed(2)
    for(const input of [num,range]){
      input.setAttribute('aria-label',title+(input===range?' slider':''))
      input.onfocus=()=>{pause();if(request||frames.length){clearPhysics();select(idx)}else if(t!==times[idx])select(idx)}
    }
    function edit(value){
      const p=task.points[idx]
      if(n<6)p.q_arm[i]=value/scale
      else p.hand[label]=value/scale
    }
    num.onchange=()=>{
      if(!Number.isFinite(num.valueAsNumber)){draw(true);return}
      change(()=>edit(num.valueAsNumber))
    }
    let sliding=false
    range.oninput=()=>{
      if(!sliding)checkpoint()
      sliding=true
      edit(+range.value)
      draw(true)
      fileState()
    }
    range.onchange=()=>{sliding=false;rebuild(idx)}
    $('joints').append(el)
    return {n,num,range}
  })
  $('joints').scrollTop=0
}
function pause(){
  cancelAnimationFrame(frame)
  playing=false
  $('play').innerHTML=icon('play')
  $('play').title='Play (Space)'
  status(frames.length?'MuJoCo · Simulated joints':'Kinematic preview · Static tools')
}
function tick(now){
  t+=Math.max(0,now-last)/1000*Number($('speed').value)
  last=now
  if(t>=total){
    if(loop)t%=total
    else{t=total;draw();pause();status('Playback complete');return}
  }
  draw()
  frame=requestAnimationFrame(tick)
}
function play(){
  if(request)return
  if(playing)return pause()
  if(t>=total||(idx===0&&t===times[0]))t=0
  playing=true
  $('play').innerHTML=icon('pause')
  $('play').title='Pause (Space)'
  status(frames.length?'MuJoCo replay':'Playing · Static tools')
  last=performance.now()
  frame=requestAnimationFrame(tick)
}
async function save(){
  const item=task, points=clone(item.points)
  $('save').disabled=true
  try{
    const response=await fetch('/save/'+key,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({points,version:item.version})})
    const result=await response.json()
    if(!response.ok)throw Error(result.error)
    Object.assign(item,{version:result.version,saved:true,base:points})
    fileState()
    status(item.label+' saved to motion_drafts')
  }catch(e){alert('Save failed. '+e.message)}
  finally{$('save').disabled=false}
}
function bind(){
  $('run').onclick=run
  document.addEventListener('pointerdown',e=>{
    if(request&&e.target.closest('#sequence,#inspector input,#revert,#capEvent,.controls button:not(#run,#loop,#play)')){
      clearPhysics()
      select(idx)
    }
  },true)
  $('capEvent').onchange=e=>change(points=>{points[idx].cap_event=e.target.value})
  $('play').onclick=play
  $('start').onclick=()=>{select(0);t=0;draw()}
  $('end').onclick=()=>select(times.length-1)
  $('prev').onclick=()=>select(idx-1)
  $('next').onclick=()=>select(idx+1)
  $('loop').onclick=()=>$('loop').classList.toggle('active',loop=!loop)
  $('seek').oninput=()=>{pause();t=+$('seek').value;draw()}
  $('arm').onclick=$('tcp').onclick=$('hand').onclick=$('motors').onclick=e=>inspectorTab(e.currentTarget.id)
  $('csv').onclick=exportCurrents
  $('unit').onchange=()=>{scale=$('unit').selectedIndex?1:180/Math.PI;buildJoints();draw(true)}
  $('view').onchange=()=>view?.focus($('view').value,key)
  $('home').onclick=()=>view?.focus($('view').value,key)
  $('expand').onclick=()=>document.querySelector('main').classList.toggle('wide')
  $('path').onclick=()=>{
    $('path').classList.toggle('active',path=!path)
    view?.path(task.points.map(angles),path)
    draw()
  }
  $('save').onclick=save
  $('undo').onclick=()=>historyMove('undo','redo')
  $('redo').onclick=()=>historyMove('redo','undo')
  $('add').onclick=$('copy').onclick=()=>change(points=>{
    const point=clone(points[idx])
    point.name+=' copy'
    delete point.cap_event
    points.splice(idx+1,0,point)
    return idx+1
  })
  $('remove').onclick=()=>change(points=>{points.splice(idx,1)})
  function move(delta){
    change(points=>{
      points.splice(idx+delta,0,points.splice(idx,1)[0])
      return idx+delta
    })
  }
  $('up').onclick=()=>move(-1)
  $('down').onclick=()=>move(1)
  $('revert').onclick=()=>change(points=>{points[idx]=clone(task.base[idx])})
  for(const field of ['name','duration']){
    $(field).onfocus=pause
    $(field).onchange=e=>{
      const value=field==='name'?e.target.value.trim():e.target.valueAsNumber
      if(!value||field==='duration'&&(value<.001||value>3600)){
        draw(true)
        status(field==='name'?'Enter a waypoint name':'Enter 0.001 to 3600 seconds')
      }else change(points=>{points[idx][field]=value})
    }
  }
  document.addEventListener('click',e=>{
    $('menu').hidden=!e.target.closest('#more')||!$('menu').hidden
  })
  $('restore').onclick=()=>change(()=>{task.points=clone(task.original);return 0})
  $('export').onclick=()=>{
    const a=document.createElement('a')
    a.href=URL.createObjectURL(new Blob([JSON.stringify(task.points,null,2)],{type:'application/json'}))
    a.download='waypoints_'+key+'.json'
    a.click()
    setTimeout(()=>URL.revokeObjectURL(a.href),1000)
  }
  window.onbeforeunload=e=>{
    if(Object.values(tasks).some(dirty)){e.preventDefault();e.returnValue=''}
  }
  document.onkeydown=e=>{
    if(e.ctrlKey||e.metaKey){
      if(e.key.toLowerCase()==='s'){e.preventDefault();e.target.blur();$('save').click()}
      else if(e.key.toLowerCase()==='z'&&!e.target.matches('input:not([type=range])')){
        e.preventDefault();$(e.shiftKey?'redo':'undo').click()
      }
      return
    }
    if(e.key==='Escape'){$('menu').hidden=true;document.querySelector('main').classList.remove('wide')}
    if(e.target.matches('input,select')){
      if(e.key==='Enter')e.target.blur()
      return
    }
    if(e.code==='Space'){e.preventDefault();play()}
    if(request)return
    if(e.key==='ArrowRight')$('next').click()
    if(e.key==='ArrowLeft')$('prev').click()
  }
}
async function init(){
  const data=await (await fetch('/data')).json()
  tasks=data.tasks
  model=data.scene
  specs=data.motors
  const extra=document.createElement('select')
  extra.id='extra'
  extra.setAttribute('aria-label','Extra tasks')
  extra.add(new Option('More','',true,true))
  extra.options[0].disabled=true
  extra.onchange=()=>switchTask(extra.value)
  for(const [k,item] of Object.entries(tasks)){
    // Original JSON lacks the controller's two weld events. Keep them attached to
    // the corresponding waypoints through edits, including moves and renames.
    if(k==='bottle'){
      for(const points of [item.original,item.points]){
        if(points.length===147&&points[82].name==='Phase 3'&&points[87].name==='Phase 4'
           && !points.some(p=>'cap_event' in p)){
          points[82].cap_event='release'
          points[87].cap_event='seat'
        }
      }
    }
    let tab
    if(k==='thumbs_up'||k==='rj45_frontal'){
      tab=new Option(item.label,k)
      extra.add(tab)
    }else{
      tab=document.createElement('button')
      tab.textContent=item.label
      tab.onclick=()=>switchTask(k)
      $('tasks').append(tab)
    }
    Object.assign(item,{tab,index:0,base:clone(item.points),undo:[],redo:[]})
  }
  $('tasks').append(extra)
  buildJoints()
  bind()
  switchTask('cut')
  const {makeView}=await import('./scene.js')
  view=await makeView(model,$('viewport'))
  $('loading').hidden=true
  view.path(task.points.map(angles),path)
  draw(true)
  view.focus($('view').value,key)
}
init().catch(e=>{console.error(e);$('loading').textContent='Preview unavailable · '+e.message})
