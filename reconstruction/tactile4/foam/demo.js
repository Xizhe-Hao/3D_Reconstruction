import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
const $=id=>document.getElementById(id), put=(id,s)=>$(id).textContent=s
let row,raw,n=0,mode='net',playing=false,tick,version=0
const scene=new T.Scene(),cam=new T.PerspectiveCamera(34,1,.1,900)
const stage=$('stage'),gl=new T.WebGLRenderer({antialias:true,alpha:true})
stage.append(gl.domElement);gl.setPixelRatio(Math.min(devicePixelRatio,2))
const orbit=new OrbitControls(cam,gl.domElement)
orbit.enablePan=false;orbit.minDistance=85;orbit.maxDistance=380;orbit.maxPolarAngle=1.56
const render=()=>gl.render(scene,cam)
orbit.addEventListener('change',render)
function view(loc){
 cam.position.set(...loc.map(x=>x*Math.max(1,1.32/cam.aspect)))
 orbit.target.set(0,-16,0);orbit.update();render()
}
$('top').onclick=()=>view([0,191,.001])
$('reset').onclick=()=>view([95,117,163])
$('sideview').onclick=()=>view([0,-5,193])
new ResizeObserver(()=>{gl.setSize(stage.clientWidth,stage.clientHeight);cam.aspect=stage.clientWidth/stage.clientHeight;cam.updateProjectionMatrix();$('reset').click()}).observe(stage)
scene.add(new T.HemisphereLight(0xfffbf4,0xacc6ce,1.65))
const sun=new T.DirectionalLight(0xfffff5,2.0);sun.position.set(-80,155,65);scene.add(sun)
const grid=new T.GridHelper(320,32,0x43696e,0x365055);grid.position.y=-40.2;scene.add(grid)
const geo=new T.BoxGeometry(88,40,88,44,8,44);geo.translate(0,-20,0)
const pos=geo.attributes.position,rest=pos.array.slice(),colors=new T.BufferAttribute(new Float32Array(pos.count*3),3)
geo.setAttribute('color',colors)
const mesh=new T.Mesh(geo,new T.MeshStandardMaterial({vertexColors:true,roughness:1,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1}))
const wire=new T.Mesh(geo,new T.MeshBasicMaterial({color:0x122a2c,wireframe:true,transparent:true,opacity:.18}))
scene.add(mesh,wire)
const plane=new T.Mesh(new T.BoxGeometry(92,1.6,92),new T.MeshStandardMaterial({color:0x52696a,roughness:.75}));plane.position.y=-40.9;scene.add(plane)
const palette=['#95d8d0','#27a99d','#e6d37e','#fc874f','#cc4d38'].map(c=>new T.Color(c))
const lut=Array.from({length:401},(_,i)=>{let k=Math.min(3,Math.floor(i/100));return palette[k].clone().lerp(palette[k+1],i/100-k)})
const color=(d,max=20)=>lut[Math.max(0,Math.min(400,Math.round(d*400/max)))]
const anchors=new T.InstancedMesh(new T.SphereGeometry(.83,12,9),new T.MeshBasicMaterial({color:0x11363d}),144)
anchors.frustumCulled=false;scene.add(anchors)
const points=new T.BufferGeometry(),xyz=new T.BufferAttribute(new Float32Array(2025*3),3);points.setAttribute('position',xyz)
const dots=new T.Points(points,new T.PointsMaterial({color:0xffffff,size:.85,transparent:true,opacity:.92}));dots.frustumCulled=false;scene.add(dots)
const maskColor=new T.Color('#788786'),foam=new T.Color('#e3c794'),mat=new T.Matrix4()
function surface(pred,obs,ctrl){
 const displacement=i=>mode==='phys'?row.mode[i]*row.sim[n]:pred[i]/100
 for(let j=0;j<pos.count;j++){
   let y=rest[j*3+1],i=Math.round((rest[j*3+2]+44)/2)*45+Math.round((rest[j*3]+44)/2)
   let d=displacement(i),missing=obs[i]===-32768
   pos.setY(j,y-d*(1+y/40))
   let c=y<0?foam:mode==='diff'?(missing?maskColor:color(Math.abs(obs[i]-pred[i])/100,6)):color(d)
   let tint=y<0?.80+.15*(y+40)/40+.045*Math.cos(j*43):1
   colors.setXYZ(j,c.r*tint,c.g*tint,c.b*tint)
 }
 colors.needsUpdate=pos.needsUpdate=true;geo.computeVertexNormals()
 anchors.visible=$('nodes').checked&&mode!=='phys';anchors.count=ctrl.length
 for(let j=0;j<ctrl.length;j++){
   const x=(j%row.n+.5)*90/row.n-45,z=(Math.floor(j/row.n)+.5)*90/row.n-45
   anchors.setMatrixAt(j,mat.makeTranslation(x,.55-ctrl[j]/100,z))
 }
 anchors.instanceMatrix.needsUpdate=true
 let count=0,ctx=$('observed').getContext('2d')
 for(let j=0;j<2025;j++){
   let d=obs[j]/100,valid=obs[j]!==-32768
   if(valid)xyz.setXYZ(count++,j%45*2-44,.35-d,Math.floor(j/45)*2-44)
   ctx.fillStyle=valid?'#'+color(d).getHexString():'#d7dddb'
   ctx.fillRect(j%45,Math.floor(j/45),1,1)
 }
 xyz.needsUpdate=true;points.setDrawRange(0,count);dots.visible=$('dots').checked;wire.visible=$('wire').checked
 render()
}
const video=$('video'),slider=$('seek'),plot=$('chart')
function chart(){
 const W=plot.width=plot.clientWidth*2,H=plot.height=plot.clientHeight*2,c=plot.getContext('2d'),max=Math.max(22,...row.force,...row.reaction)+1
 const X=i=>i*(W-6)/(row.ids.length-1)+3,Y=v=>H-16-(v+2)*(H-28)/(max+2)
 for(let k=0;k<max;k+=10){c.strokeStyle='#dce6e2';c.beginPath();c.moveTo(0,Y(k));c.lineTo(W,Y(k));c.stroke()}
 for(const [a,col] of [[row.reaction,'#d2763a'],[row.force,'#08776c']]){
   c.strokeStyle=col;c.lineWidth=3;c.beginPath();a.forEach((v,i)=>c.lineTo(X(i),Y(v)));c.stroke()
 }
 c.strokeStyle='#193033';c.lineWidth=2;c.beginPath();c.moveTo(X(n),0);c.lineTo(X(n),H);c.stroke()
 c.fillStyle='#08776c';c.beginPath();c.arc(X(n),Y(row.force[n]),7,0,Math.PI*2);c.fill()
}
function draw(){
 if(!raw)return
 const width=4050+row.n*row.n,i=n*width,a=raw.subarray(i,i+2025),b=raw.subarray(i+2025,i+4050)
 surface(a,b,raw.subarray(i+4050,i+width))
 const set=(k,v,u)=>$(k).innerHTML=v+' <i>'+u+'</i>'
 set('force',row.force[n].toFixed(2),'N');set('peak',(Math.max(...a)/100).toFixed(2),'mm')
 set('mae',row.mae[n].toFixed(2),'mm');set('cover',(100*row.visible[n]).toFixed(1),'%')
 put('source',({net:'SENSOR  /  '+row.n+' × '+row.n+'　触觉重建',phys:'FOAM  /  A1　等效模型',diff:'ERROR  /  可见单元'})[mode])
 put('sceneNote',mode==='phys'?'接触区下陷 '+row.sim[n].toFixed(2)+' mm · 已知压头位置':mode==='diff'?'灰色区域未参与评估':'拖动旋转 · 滚轮缩放')
 put('scaleName',mode==='diff'?'绝对误差 · mm':'下陷量 · mm');put('mid',mode==='diff'?3:10);put('max',mode==='diff'?'6+':'20+')
 put('clock',(row.time[n]-row.time[0]).toFixed(1)+' / '+(row.time.at(-1)-row.time[0]).toFixed(1)+' s')
 put('frame','帧 '+row.ids[n]+' · 反力 '+row.reaction[n].toFixed(2)+' N')
 row.adc[n].forEach((v,i)=>{const el=$('adc').children[i],q=Math.min(1,Math.max(0,v/340));el.textContent=Math.round(v);el.style.background='hsl(170 47% '+(94-65*q)+'%)';el.style.color=q>.6?'white':'#183931'})
 slider.value=n;chart()
 if(row.files.length&&video.readyState>=1){const t=(n+.34)/row.files[+$('cam').value].fps;if(Math.abs(video.currentTime-t)>.01)video.currentTime=t}
}
function setCam(){
 const clip=row.files[+$('cam').value]
 video.hidden=!clip;$('aOnly').hidden=!!clip;$('cam').hidden=!clip
 if(clip){video.onloadedmetadata=draw;video.src=clip.file}else{video.removeAttribute('src');video.load()}
 put('shotTitle',clip?'D405 同步实拍':'D405 深度序列')
}
function stop(){playing=false;clearTimeout(tick);put('play','▶ 播放')}
function advance(){
 if(!playing)return
 const next=(n+1)%row.ids.length
 tick=setTimeout(()=>{n=next;draw();advance()},1000*(next?row.time[next]-row.time[n]:.24)/+$('speed').value)
}
$('play').onclick=()=>{if(!raw)return;if(playing)return stop();playing=true;put('play','Ⅱ 暂停');advance()}
slider.oninput=()=>{stop();n=+slider.value;draw()}
plot.onclick=e=>{slider.value=Math.round(e.offsetX/plot.clientWidth*(row.ids.length-1));slider.oninput()}
$('cam').onchange=setCam
for(const key of ['net','phys','diff'])$(key).onclick=()=>{$(mode).classList.remove('on');mode=key;$(key).classList.add('on');$('nodes').disabled=mode==='phys';draw()}
for(const k of ['dots','wire','nodes'])$(k).onchange=draw
async function get(path,bin=false){
 let r=await fetch(path);if(!r.ok)throw Error(path);return bin?r.arrayBuffer():r.json()
}
function fail(e){put('error','回放载入失败 · '+e.message)}
async function start(){
 const {clips,metrics}=await get('data.json')
 $('adc').innerHTML='<span></span>'.repeat(16)
 $('scores').innerHTML=Object.entries(metrics.runs).map(([k,m])=>'<tr class="'+(+k===metrics.chosen?'active':'')+'"><td>'+k*k+(+k===metrics.chosen?' ✓':'')+'</td><td>'+m.val.dent.toFixed(2)+'</td><td>'+m.test.mae.toFixed(2)+'</td><td>'+m.test.dent.toFixed(2)+'</td></tr>').join('')
 async function change(){
    stop();const token=++version;raw=null
    const c=clips[+$('sample').value],buf=await get(c.binary,true)
    if(token!==version)return
    row=c;raw=new Int16Array(buf);n=row.force.indexOf(Math.max(...row.force));slider.max=row.ids.length-1
    if(raw.length!==row.ids.length*(4050+row.n*row.n))throw Error('数据长度异常')
    $('cam').innerHTML=row.files.map((o,i)=>'<option value="'+i+'">视角 '+(i+1)+' · '+o.camera.slice(-4)+'</option>').join('')
    const m=row.material
    put('matname','海绵 '+row.name[0]+' · A1 压头')
    $('fit').innerHTML='<table>'+[['空间扩散长度 ℓ',m.length.toFixed(1)+' mm'],['平衡刚度密度 k₀',(1000*m.k[0]).toFixed(3)+' mN/mm³'],['松弛刚度密度 kᵥ',(1000*m.k[2]).toFixed(3)+' mN/mm³'],['时间常数 τ',m.tau.toFixed(2)+' s']].map(a=>'<tr><td>'+a[0]+'</td><td>'+a[1]+'</td></tr>').join('')+'</table>'
    put('detail',row.name+' · 当前片段凹陷 MAE '+row.dent.toFixed(2)+' mm。材料空间项来自 '+m.shape_sessions.length+' 组训练记录，时间项来自 '+m.training.length+' 组连续数据。控制点和侧壁内部位移没有独立真值。')
    setCam();draw();$('reset').click()
 }
 $('sample').onchange=()=>change().catch(fail)
 await change()
}
start().catch(fail)
