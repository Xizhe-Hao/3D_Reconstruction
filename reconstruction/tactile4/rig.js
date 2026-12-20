import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'

const $=id=>document.getElementById(id), txt=(id,s)=>$(id).textContent=s
const get=async(path,binary=false)=>{let r=await fetch(path);if(!r.ok)throw Error(path+' HTTP '+r.status);return binary?r.arrayBuffer():r.json()}
const scene=new T.Scene(), camera=new T.PerspectiveCamera(33,1,.5,1200)
const renderer=new T.WebGLRenderer({antialias:true,alpha:true})
renderer.setPixelRatio(Math.min(devicePixelRatio,2))
$('scene').append(renderer.domElement)
camera.up.set(0,0,1)
const orbit=new OrbitControls(camera,renderer.domElement)
orbit.minDistance=55; orbit.maxDistance=650
const render=()=>renderer.render(scene,camera)
orbit.addEventListener('change',render)
function home(top=false){
  const r=Math.max(1,1.14/camera.aspect)
  camera.position.set(...(top?[0,-.01,225*r]:[-94*r,-150*r,110*r]))
  orbit.target.set(0,0,-6); orbit.update();render()
}
$('home').onclick=()=>home();$('top').onclick=()=>home(true)
const add=o=>{scene.add(o);return o}
const xyz=(x,y,d)=>[x,-y,-d*Number($('z').value)]
const attr=(g,name,n)=>{let a=new T.BufferAttribute(new Float32Array(n*3),3);g.setAttribute(name,a);return a}
const line=(n,params)=>{let g=new T.BufferGeometry();attr(g,'position',n);if(params.vertexColors)attr(g,'color',n);let o=add(new T.LineSegments(g,new T.LineBasicMaterial(params)));o.frustumCulled=false;return o}
const plane=new T.GridHelper(88,8,0x6481a3,0x394b66);plane.rotation.x=Math.PI/2;plane.material.transparent=true;plane.material.opacity=.44;add(plane)
const wire=line(2025,{vertexColors:true,transparent:true,opacity:.95,depthWrite:false})
const edges=[],faces=[]
for(let i=0;i<2025;i++){
  if(i%45<44&&Math.floor(i/45)%2===0)edges.push(i,i+1)
  if(i<1980&&i%2===Math.floor(i/45)%2)edges.push(i,i+45)
  if(i%45<44&&i<1980)faces.push(i,i+1,i+45,i+45,i+1,i+46)
}
wire.geometry.setIndex(edges);wire.renderOrder=2
const surface=add(new T.Mesh(new T.BufferGeometry(),new T.MeshBasicMaterial({color:0xa8d1e8,side:T.DoubleSide,transparent:true,depthWrite:false})))
surface.frustumCulled=false;surface.renderOrder=1
attr(surface.geometry,'position',2025)
const nodes=add(new T.InstancedMesh(new T.SphereGeometry(.88,12,10),new T.MeshBasicMaterial({color:0xffb852,transparent:true,depthTest:false}),64))
nodes.frustumCulled=false; nodes.renderOrder=4
const sticks=line(128,{color:0xffb852,opacity:.64,transparent:true,depthTest:false});sticks.renderOrder=3
function ring(color,dashed){
  const pts=Array.from({length:81},(_,i)=>new T.Vector3(4*Math.cos(i*Math.PI/40),4*Math.sin(i*Math.PI/40),0))
  const o=add(new T.Line(new T.BufferGeometry().setFromPoints(pts),new T.LineDashedMaterial({color,dashSize:dashed?2:100,gapSize:1,transparent:true,depthTest:false})))
  o.computeLineDistances();o.renderOrder=5;return o
}
const center=ring(0x62ffcb,false),plan=ring(0xffffff,true)
let data,info,media,coeff,kernel,index=0,session=0,playing=false,sequence=[],keyframes=[],clip=[],tiles=[],cursor=0,last=0
const palette=['#4c9ef5','#41dfd0','#ffdb70','#fc725b'].map(s=>new T.Color(s))
function draw3D(){
  const off=index*64, truth=data.maps[data.ids[index]],z=+$('z').value
  const errors=$('color').value==='err'
  $('scale').style.background=errors?'linear-gradient(to right,#419cff,#efefef,#fc725b)':''
  txt('lo',errors?'−4':'0');txt('hi',errors?'+4 mm':'14 mm');txt('factor',z+'×')
  wire.visible=$('pred').checked;surface.visible=!!truth&&$('gt').checked
  surface.material.opacity=+$('alpha').value/100;nodes.visible=sticks.visible=$('shownodes').checked
  const ga=wire.geometry.attributes, dots=sticks.geometry.attributes.position,meas=surface.geometry.attributes.position
  const matrix=new T.Matrix4(),color=new T.Color()
  let peak=0,n=0,err=0
  for(let j=0;j<64;j++){
    let [x,y]=info.nodes[j],d=coeff[off+j]/100,p=xyz(x,y,d)
    nodes.setMatrixAt(j,matrix.makeTranslation(...p))
    dots.setXYZ(j*2,x,-y,0);dots.setXYZ(j*2+1,...p)
  }
  nodes.instanceMatrix.needsUpdate=dots.needsUpdate=true
  for(let i=0;i<2025;i++){
    let v=0
    for(let j=0;j<64;j++)v+=coeff[off+j]*kernel[i*64+j]/100
    peak=Math.max(peak,v)
    const ok=truth&&truth[i]!==-32768,x=i%45*2-44,y=Math.floor(i/45)*2-44
    ga.position.setXYZ(i,x,-y,-v*z)
    const delta=ok?v-truth[i]/100:0
    if(ok){meas.setXYZ(i,x,-y,-truth[i]*z/100);n++;err+=Math.abs(delta)}
    if(errors){
      if(ok)color.set(0xeeeeee).lerp(new T.Color(delta>0?0xfc725b:0x419cff),Math.min(1,Math.abs(delta)/4))
      else color.set(0x465467)
    }else{
      const u=Math.min(2.999,Math.max(0,v*3/14)),k=Math.floor(u)
      color.copy(palette[k]).lerp(palette[k+1],u-k)
    }
    ga.color.setXYZ(i,color.r,color.g,color.b)
  }
  if(surface.visible){
    let idx=[]
    for(let j=0;j<faces.length;j+=3){let a=faces[j],b=faces[j+1],c=faces[j+2];if(truth[a]!==-32768&&truth[b]!==-32768&&truth[c]!==-32768)idx.push(a,b,c)}
    surface.geometry.setIndex(idx)
  }
  meas.needsUpdate=ga.position.needsUpdate=ga.color.needsUpdate=true
  center.position.set(...xyz(...data.p[index],data.s[index]));center.visible=data.f[index]>=1
  plan.position.set(...xyz(...data.xy,0))
  txt('peak','网格峰值 '+peak.toFixed(2)+' mm · 节点峰值 '+(Math.max(...coeff.subarray(off,off+64))/100).toFixed(2)+' mm')
  txt('match',n?'实测覆盖 '+(n/20.25).toFixed(1)+'% · 本帧 MAE '+(err/n).toFixed(2)+' mm':'本帧无合格实测面 · 仅显示触觉预测')
  render()
}
function makeTile(serial){
  const wrap=document.createElement('figure')
  wrap.innerHTML='<video muted playsinline preload="auto" hidden></video><img hidden alt="同帧相机影像"><span>无同帧影像</span><figcaption></figcaption>'
  $('cams').append(wrap)
  const [video,image,blank,label]=wrap.children
  const rec=media.sessions[data.name][serial]
  wrap.onclick=()=>wrap.classList.toggle('large')
  if(rec.clip){
    video.onloadedmetadata=()=>{if(video.isConnected)sync()}
    video.onerror=()=>{label.textContent='视频载入失败'}
    video.src=rec.clip.file
  }
  return {serial,video,image,blank,label,rec}
}
function sync(){
  let rgb=0,depth=0,stills=0
  for(let {serial,video,image,blank,label,rec} of tiles){
    const id=data.ids[index],mode=$('mode').value
    const j=mode==='depth'?-1:rec.clip?.ids.indexOf(id)??-1
    const color=mode!=='depth'&&rec.color?.[id],dep=mode!=='color'&&(rec.depth?.[id]||rec.clipDepth?.[id])
    const file=color||dep
    video.hidden=j<0;image.hidden=j>=0||!file;blank.hidden=j>=0||!!file
    let title='D405 · '+serial.slice(-4)
    if(j>=0){
      if(video.readyState>=1){const t=(j+.35)/rec.clip.fps;if(Math.abs(video.currentTime-t)>.01)video.currentTime=t}
      title+='  RGB 视频';rgb++
    }else if(file){
      if(image.getAttribute('src')!==file)image.src=file
      title+=color?'  RGB 单帧':'  深度';if(!color)depth++;else stills++
    }
    label.textContent=title
  }
  txt('available',rgb+' 路视频 · '+depth+' 路深度'+(stills?' · '+stills+' 路单帧':''))
}
function chart(){
  const c=$('plot'),w=c.clientWidth,h=c.clientHeight
  c.width=w*2;c.height=h*2
  const ctx=c.getContext('2d');ctx.scale(2,2)
  let a=sequence[0],b=sequence.at(-1)
  const x=i=>(i-a)*w/Math.max(1,b-a),peak=Math.max(5,...data.f,...data.force)*1.1
  const rule=(v,col)=>{ctx.fillStyle=col;ctx.fillRect(x(v),0,1,h)}
  ctx.fillStyle='#10161f';ctx.fillRect(0,0,w,h)
  for(const i of keyframes)rule(i,'#43837d')
  for(let [arr,col] of [[data.force,'#ffbd64'],[data.f,'#78bcff']]){
    ctx.beginPath();ctx.strokeStyle=col;ctx.lineWidth=1.45
    let start=true
    for(let i=a;i<=b;i++){
      if(arr[i]==null){start=true;continue}
      ctx[start?'moveTo':'lineTo'](x(i),h-3-arr[i]*(h-5)/peak);start=false
    }
    ctx.stroke()
  }
  rule(index,'#ffffff')
}
function draw(){
  let i=index,id=data.ids[i],f=data.f[i],s=data.s[i],p=data.p[i]
  $('slider').value=cursor
  txt('frame','帧 '+id+'  ·  '+data.t[i].toFixed(2)+' s')
  txt('timer',(cursor+1)+' / '+sequence.length+' 帧')
  txt('contact',f>=1?'预测载荷 ≥ 1 N':'低载荷 · 隐藏中心')
  const v=x=>x==null?'—':x.toFixed(2)
  $('values').innerHTML='<span></span><span class="blue">预测</span><span class="gold">参考</span>'+
    [['力 / N',f,data.force[i]],['下沉 / mm',s,data.sink[i]],['X / mm',f>=1?p[0]:null,data.xy[0]],['Y / mm',f>=1?p[1]:null,data.xy[1]]].map(([k,a,b])=>'<span>'+k+'</span><strong>'+v(a)+'</strong><span>'+v(b)+'</span>').join('')
  data.adc[i].forEach((v,j)=>{
    const c=$('pads').children[j];c.textContent=v;c.style.background='rgba(37,144,213,'+Math.min(.98,.09+Math.max(0,v)/1000)+')'
  })
  for(let el of $('keys').children)el.classList.toggle('active',el.textContent==id)
  draw3D();sync();chart()
}
function seek(k){
  cursor=Math.max(0,Math.min(sequence.length-1,k))
  index=sequence[cursor];draw()
}
function stop(){playing=false;txt('play','▶ 播放');cancelAnimationFrame(last)}
function choose(i){
  stop()
  sequence=$('range').value==='clip'?clip:$('range').value==='keys'?keyframes:data.ids.map((_,k)=>k)
  $('slider').max=sequence.length-1
  seek(sequence.includes(i)?sequence.indexOf(i):0)
}
function tick(now){
  if(!playing)return
  if(now-lastTime>=delay()){
    lastTime=now;seek((cursor+1)%sequence.length)
  }
  last=requestAnimationFrame(tick)
}
let lastTime=0
function delay(){
  let diff=cursor<sequence.length-1?data.t[sequence[cursor+1]]-data.t[index]:1/6
  return ($('range').value==='keys'?1100:diff*1000)/Number($('speed').value)
}
function toggle(){
  if(playing)return stop()
  playing=true;txt('play','Ⅱ 暂停');lastTime=performance.now();last=requestAnimationFrame(tick)
}
async function loadRun(name){
  stop()
  let id=++session
  const observed=media.observed?.[name]
  const [row,bin,obs]=await Promise.all([get(name+'.json'),get(name+'.bin',true),observed?get(observed.file,true):null])
  if(observed){
    if(obs.byteLength!==observed.ids.length*2025*2)throw Error('实测片段长度不符')
    observed.ids.forEach((frame,k)=>{row.maps[frame]=new Int16Array(obs,k*4050,2025)})
  }
  if(id!==session)return
  if(bin.byteLength!==row.ids.length*128)throw Error('控制点数据长度不符')
  data=row;coeff=new Int16Array(bin)
  $('cams').replaceChildren()
  tiles=media.cameras.map(makeTile)
  clip=[];keyframes=[]
  const meta=Object.values(media.sessions[name])
  data.ids.forEach((k,i)=>{
    if(meta.some(m=>m.clip?.ids.includes(k)))clip.push(i)
    if(meta.every(m=>m.depth?.[k]))keyframes.push(i)
  })
  $('range').options[1].disabled=!clip.length
  $('range').options[2].disabled=!keyframes.length
  $('keys').replaceChildren()
  if(!keyframes.length)txt('keys','该组四路深度尚未到盘')
  for(const i of keyframes){
    let b=document.createElement('button');b.textContent=data.ids[i]
    b.onclick=()=>{$('range').value=clip.includes(i)?'clip':'keys';choose(i)}
    $('keys').append(b)
  }
  txt('status',data.ids.length+' 帧 · '+clip.length+' 帧视频 · '+Object.keys(row.maps).length+' 帧实测面')
  $('range').value=clip.length?'clip':'all'
  let candidates=clip.length?clip:keyframes.length?keyframes:data.ids.map((_,i)=>i)
  let measured=candidates.filter(i=>data.maps[data.ids[i]]&&keyframes.includes(i))
  if(!measured.length)measured=candidates.filter(i=>data.maps[data.ids[i]])
  if(measured.length)candidates=measured
  choose(candidates.reduce((a,b)=>data.force[b]>data.force[a]?b:a))
}
async function start(){
  const [meta,m,k]=await Promise.all([get('index.json'),get('media.json'),get('kernel.bin',true)])
  info=meta;media=m;kernel=new Float32Array(k)
  if(kernel.length!==2025*64)throw Error('扩散核尺寸不符')
  for(let j=0;j<16;j++)$('pads').append(document.createElement('span'))
  for(let name of info.sessions)$('run').add(new Option(name,name))
  const [small,big]=info.models,t=big.test
  txt('summary','仅用触觉历史预测 8 × 8 个节点的法向位移，再以 '+big.sigma+' mm 高斯核重建表面。'+
    '形变训练 '+big.train.groups+' 组，验证 '+(big.val?.groups||0)+' 组。'+
    (t?'留出 '+t.groups+' 组共 '+t.frames+' 帧，可见区域 MAE 为 '+t.mae+' mm，16 节点对照为 '+small.test.mae+' mm。下沉超过 1 mm 的区域 MAE 为 '+t.dent+' mm。':'暂缺测试表面。'))
  $('run').value='B_A1_r2-right'
  $('run').onchange=()=>loadRun($('run').value).catch(fail)
  await loadRun($('run').value)
  $('mode').onchange=sync
  for(let id of ['color','gt','alpha','pred','shownodes','z'])$(id).oninput=draw3D
  $('slider').oninput=e=>{stop();seek(+e.target.value)}
  $('range').onchange=()=>choose(index)
  $('prev').onclick=()=>{stop();seek(cursor-1)}
  $('next').onclick=()=>{stop();seek(cursor+1)}
  $('play').onclick=toggle
  $('plot').onclick=e=>{
    const r=(e.clientX-e.target.getBoundingClientRect().left)/e.target.clientWidth
    const i=sequence[0]+r*(sequence.at(-1)-sequence[0])
    stop();seek(sequence.indexOf(sequence.reduce((a,b)=>Math.abs(i-a)<Math.abs(i-b)?a:b)))
  }
  window.addEventListener('keydown',e=>{
    if(e.key==='Escape')document.querySelectorAll('.large').forEach(c=>c.classList.remove('large'))
    if(e.target.tagName==='SELECT')return
    const action={' ':toggle,ArrowLeft:$('prev').onclick,ArrowRight:$('next').onclick}[e.key]
    if(action){e.preventDefault();action()}
  })
}
function fail(e){txt('error','载入失败 · '+e.message);console.error(e)}
new ResizeObserver(()=>{
  const w=$('scene').clientWidth,h=$('scene').clientHeight
  camera.aspect=w/h;camera.updateProjectionMatrix();renderer.setSize(w,h,false);home()
  if(data)chart()
}).observe($('scene'))
start().catch(fail)

async function progress(){
  try{
    const r=await get('progress.json'),fraction=(100*r.bytes/r.estimate).toFixed(2)+'%'
    const stamp=new Date(r.time*1000).toLocaleTimeString('zh-CN',{hour12:false})
    const stale=Date.now()/1000-r.time>155
    txt('stamp',stamp+(stale?' · 旧快照':' · 快照'))
    txt('total','全量约 '+fraction)
    txt('amount','AFS '+(r.bytes/2**30).toFixed(2)+' / 约 '+(r.estimate/2**30).toFixed(1)+' GiB')
    txt('verified','vePFS 已校验 · 原始 '+r.complete+'/'+r.groups+' 组 · 信号 '+r.signals+' 组 · 四路关键帧 '+r.samples+' 组。总量按帧数估算，子集单列。')
    if(r.depth){
      const d=r.depth,percent=(100*d.frames/d.expected).toFixed(2)
      txt('total','全帧深度 '+percent+'%')
      txt('amount','AFS 已核验 '+d.frames.toLocaleString()+' / '+d.expected.toLocaleString()+' 张深度图')
      txt('verified','四台相机按实录帧数合计，含复用原包。完整深度 AFS '+d.packed+' 组，vePFS '+d.received+' / '+r.groups+' 组。信号 '+r.signals+' 组，关键帧 '+r.samples+' 组，单独统计。')
      $('download').querySelector('h2').textContent='训练数据'
    }
    $('download').hidden=false
  }catch{if(!$('download').hidden)txt('stamp','旧快照')}
}
progress()
setInterval(progress,60000)
