import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
const $=id=>document.getElementById(id)
const put=(id,v)=>$(id).textContent=v
const get=async(file,bin=false)=>{let r=await fetch('../campaign/'+file);if(!r.ok)throw Error('缺少回放数据 '+file);return bin?r.arrayBuffer():r.json()}
const q=$('view'),renderer=new T.WebGLRenderer({antialias:true,alpha:true})
q.prepend(renderer.domElement);renderer.setPixelRatio(Math.min(2,devicePixelRatio))
const scene=new T.Scene(),cam=new T.PerspectiveCamera(34,1,.1,3000)
const orbit=new OrbitControls(cam,renderer.domElement)
orbit.enablePan=false;orbit.maxPolarAngle=Math.PI*.49;orbit.minDistance=120;orbit.maxDistance=920
const render=()=>renderer.render(scene,cam);orbit.addEventListener('change',render)
function reset(top=false){
  let k=Math.max(1,1.32/cam.aspect)
  cam.position.set(...(top?[0,307*k,.01]:[130*k,205*k,228*k]))
  orbit.target.set(0,-12,0);orbit.update();render()
}
$('top').onclick=()=>reset(true);$('reset').onclick=()=>reset()
scene.add(new T.HemisphereLight(0xf5fbff,0x88c4dc,1.8))
let light=new T.DirectionalLight(0xfff5ed,2.1);light.position.set(-70,125,95);scene.add(light)
const floor=new T.GridHelper(440,22,0x395060,0x253a48);floor.position.y=-43;scene.add(floor)
let geo=new T.BoxGeometry(192,42,152,120,16,96);geo.translate(0,-21,0)
let pos=geo.attributes.position,colors=new T.BufferAttribute(new Float32Array(pos.count*3),3)
geo.setAttribute('color',colors)
const flat=[],half=[88,13,68]
for(let i=0;i<pos.count;i++){
  const p=new T.Vector3().fromBufferAttribute(pos,i);p.y+=21
  const core=p.clone().clamp(new T.Vector3(-88,-13,-68),new T.Vector3(...half))
  const d=p.clone().sub(core).normalize().multiplyScalar(8).add(core)
  flat.push([d.x,d.y-21,d.z])
}
const object=new T.Mesh(geo,new T.MeshStandardMaterial({vertexColors:true,roughness:.86,metalness:.04}));scene.add(object)
let patch=new T.Group();scene.add(patch)
const lines=[],createLine=(pts,isBorder)=>{
 const g=new T.BufferGeometry().setFromPoints(pts.map(([x,z])=>new T.Vector3(x,0,z)))
 const line=new T.Line(g,new T.LineBasicMaterial({color:isBorder?0x69ffe1:0xc4f6f7,transparent:true,opacity:isBorder?1:.4,depthTest:false}))
 line.renderOrder=2;patch.add(line);lines.push([line,pts])
}
for(let n=-44;n<=44;n+=11){
 const a=Array.from({length:45},(_,i)=>[n,2*i-44]);createLine(a,Math.abs(n)===44);createLine(a.map(([x,y])=>[y,x]),Math.abs(n)===44)
}
const dots=new T.InstancedMesh(new T.SphereGeometry(1.05,12,10),new T.MeshBasicMaterial({color:0xffbf6c}),64)
dots.frustumCulled=false;patch.add(dots)
const ring=new T.Mesh(new T.TorusGeometry(5,.57,8,40),new T.MeshBasicMaterial({color:0xffffff,transparent:true,depthTest:false}))
ring.rotation.x=Math.PI/2;ring.renderOrder=3;patch.add(ring)
const arrow=new T.ArrowHelper(new T.Vector3(0,-1,0),new T.Vector3(),25,0xffbb69,5,3);patch.add(arrow)
const descriptions=[
 ['手机采集与公制定标','设计预览','上传无按压的环绕视频，用标尺确认毫米尺度。检查扫描覆盖、底面支撑和网格孔洞。这里先用圆角泡棉几何占位。'],
 ['把传感器放到表面','平面交互','点选表面或拖动下方滑块。薄膜局部 X 沿列、Y 沿行递增。正式版将用四角标记校正真实位置，并检查拉伸、悬空和法向。'],
 ['按压与释放','实测回放','播放已录按压，对照右侧原始视频、触觉输入和预测。白环表示合中心，箭头按预测力缩放。表面颜色表示预测下沉，橙点为模型直接输出。'],
 ['将接触载荷传给物体','设计预览','正式版可切换高斯、物理粒子和剖面。以法向载荷驱动 MPM，局部位移作为观测约束。当前展示局部预测在示意几何上的映射，边缘平滑过渡仅用于显示。'],
 ['材料标定与未知材质','设计预览','先采集多次可控位移的加载、保压和卸载曲线。将有效刚度、松弛时间和置信区间与独立测试对照。信息不足时显示“未标定”，不填入猜测参数。'],
 ['位置泛化与误差','实测回放','打开右上角四视角实测页，可对比实测面与预测网格。遮挡处和视角不一致的区域不计入误差。当前页面的误差仅来自原记录，不评价重新摆放后的几何。']
]
let stage=2,meta,media,kernel,row,coeff,obs,ids=[],clip,step=0,handle=0,epoch=0
const height=new Float32Array(2025)
const base=new T.Color(0x447b9d),mid=new T.Color(0x39cdc0),hot=new T.Color(0xf59054),tint=new T.Color()
function value(x,z){
 const ix=Math.max(0,Math.min(44,(x+44)/2)),iz=Math.max(0,Math.min(44,(z+44)/2))
 const a=Math.min(43,Math.floor(ix)),b=Math.min(43,Math.floor(iz)),u=ix-a,v=iz-b,j=b*45+a
 const fade=Math.max(0,1-Math.hypot(Math.max(0,Math.abs(x)-44),Math.max(0,Math.abs(z)-44))/9)
 return fade*((1-v)*((1-u)*height[j]+u*height[j+1])+v*((1-u)*height[j+45]+u*height[j+46]))
}
function geometry(i){
 let a=+$('angle').value*Math.PI/180,c=Math.cos(a),s=Math.sin(a)
 const bound=44*(Math.abs(c)+Math.abs(s)),xlim=Math.floor(86-bound),zlim=Math.floor(66-bound)
 for(let [id,max] of [['x',xlim],['y',zlim]]){
   const e=$(id),v=Number(e.value);e.min=-max;e.max=max;e.value=Math.max(-max,Math.min(max,v))
 }
 let x0=+$('x').value,z0=+$('y').value,gain=+$('gain').value
 patch.position.set(x0,0,z0);patch.rotation.y=-a
 put('position',x0+' / '+z0+' mm · '+$('angle').value+'°');put('gainV',gain+'×')
 const deform=stage>1
 put('tips',stage===1?'点选表面 · 拖动旋转':'拖动旋转 · 滚轮缩放')
 for(let k=0;k<flat.length;k++){
  let [x,y,z]=flat[k],u=x-x0,v=z-z0
  const d=deform&&y>-1?value(c*u+s*v,-s*u+c*v):0
  pos.setXYZ(k,x,y-d*gain,z)
  const f=$('heat').checked?Math.min(2,d/6):0
  if(f<=1)tint.copy(base).lerp(mid,f);else tint.copy(mid).lerp(hot,f-1)
  colors.setXYZ(k,tint.r,tint.g,tint.b)
 }
 pos.needsUpdate=colors.needsUpdate=true;geo.computeVertexNormals()
 patch.visible=stage!==0
 for(let [line,pts] of lines){
  line.visible=$('film').checked||stage===1
  const p=line.geometry.attributes.position
  pts.forEach(([x,z],j)=>p.setY(j,.4-(deform?gain*value(x,z):0)));p.needsUpdate=true
 }
 const mat=new T.Matrix4()
 meta.nodes.forEach(([x,z],k)=>dots.setMatrixAt(k,mat.makeTranslation(x,.95-gain*coeff[i*64+k]/100,z)))
 dots.visible=deform&&$('dots').checked;dots.instanceMatrix.needsUpdate=true
 let [px,pz]=row.p[i],py=-gain*value(px,pz)
 ring.visible=arrow.visible=deform&&row.f[i]>1
 ring.position.set(px,py+1,pz)
 const length=10+Math.min(36,row.f[i]*1.4)
 arrow.position.set(px,py+length+2,pz);arrow.setLength(length,5,3)
 $('placement').style.display=stage===1?'flex':'none'
 put('place',stage===1?'确认位置':'移动贴片')
 render()
}
function chart(){
 if(!row)return
 const el=$('plot'),w=el.clientWidth,h=el.clientHeight
 el.width=2*w;el.height=h*2;let ctx=el.getContext('2d');ctx.scale(2,2)
 let scale=Math.max(5,...ids.map(i=>row.f[i]),...ids.map(i=>row.force[i]))*1.1
 const x=j=>j*w/(ids.length-1),y=v=>h-5-v*(h-9)/scale
 ctx.fillStyle='#243748';[0,.5,1].forEach(v=>ctx.fillRect(0,y(v*scale),w,1))
 for(let [series,color] of [[row.force,'#ffb96c'],[row.f,'#6fe2ca']]){
  ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();let gap=true
  ids.forEach((i,j)=>{if(series[i]==null){gap=true;return}ctx[gap?'moveTo':'lineTo'](x(j),y(series[i]));gap=false});ctx.stroke()
 }
 ctx.fillStyle='#fff';ctx.fillRect(x(step),0,1,h)
}
function draw(){
 if(!row)return
 let i=ids[step],id=row.ids[i],n=0,err=0
 for(let j=0;j<2025;j++){
  let v=0
  for(let k=0;k<64;k++)v+=coeff[i*64+k]*kernel[j*64+k]/100
  height[j]=v
  if(obs[id]&&obs[id][j]!==-32768){n++;err+=Math.abs(obs[id][j]/100-v)}
 }
 geometry(i)
 put('force',row.f[i].toFixed(2));put('active',row.f[i]>1?'预测加载':'低载荷')
 put('load',row.force[i]!=null?'实测 '+row.force[i].toFixed(2)+' N':'无力标签')
 put('stamp','第 '+id+' 帧 · '+row.t[i].toFixed(2)+' s')
 put('mae',n?(err/n).toFixed(2)+' mm':'无可靠观测')
 put('mask',n?'多视角有效覆盖 '+(n/20.25).toFixed(1)+'% · 排除遮挡':'当前帧无合格实测面')
 const fmt=x=>x==null?'—':x.toFixed(2)
 $('stats').innerHTML='<span></span><span class="cyan">预测</span><span class="gold">参考</span>'+[['X',row.f[i]>1?row.p[i][0]:null,row.xy[0]],['Y',row.f[i]>1?row.p[i][1]:null,row.xy[1]],['周边下沉 / mm',row.s[i],row.sink[i]]].map(([k,a,b])=>'<span>'+k+'</span><span>'+fmt(a)+'</span><span>'+fmt(b)+'</span>').join('')
 row.adc[i].forEach((v,j)=>{let e=$('pads').children[j];e.textContent=v;e.style.background='rgba(19,153,161,'+Math.min(.95,.09+Math.max(0,v)/1180)+')'})
 $('seek').value=step;chart()
 const video=$('video'),j=clip.ids.indexOf(id);video.hidden=j<0
 if(video.readyState>=1&&j>=0&&Math.abs(video.currentTime-(j+.35)/clip.fps)>.015)video.currentTime=(j+.35)/clip.fps
}
function pause(){clearTimeout(handle);handle=0;put('play','▶ 播放')}
function play(){put('play','Ⅱ 暂停');const dt=step+1<ids.length?row.t[ids[step+1]]-row.t[ids[step]]:1/6
 handle=setTimeout(()=>{step=(step+1)%ids.length;draw();play()},1000*dt/Number($('speed').value))}
function page(j){
 stage=j;pause()
 ;[...$('tabs').querySelectorAll('button')].forEach((e,k)=>e.classList.toggle('on',k===j))
 const [title,type,desc]=descriptions[j];put('title',title);put('type',type);put('steps',desc)
 put('mode',['几何预览','传感器布局','局部形变 · 预测回放','物理响应 · 接口预览','材质 · 未标定','留出位置验证'][j]);draw()
}
async function load(name){
 pause();const stamp=++epoch
 let v=media.sessions[name][media.cameras[0]].clip,m=media.observed[name]
 const [data,bin,truth]=await Promise.all([get(name+'.json'),get(name+'.bin',true),m?get(m.file,true):null])
 if(stamp!==epoch)return
 clip=v;row=data;coeff=new Int16Array(bin);obs={...row.maps}
 if(m)m.ids.forEach((k,j)=>{obs[k]=new Int16Array(truth,j*4050,2025)})
 ids=clip.ids.map(k=>row.ids.indexOf(k)).filter(i=>i>=0)
 $('seek').max=ids.length-1
 const candidates=ids.filter(i=>row.maps[row.ids[i]])
 step=ids.indexOf((candidates.length?candidates:ids).reduce((a,b)=>row.force[a]>row.force[b]?a:b))
 $('video').onloadedmetadata=draw;$('video').src='../campaign/'+v.file;page(stage)
}
async function start(){
 const [a,b,c]=await Promise.all([get('index.json'),get('media.json'),get('kernel.bin',true)])
 meta=a;media=b;kernel=new Float32Array(c)
 for(let i=0;i<16;i++)$('pads').append(document.createElement('i'))
 for(const name of meta.sessions)if(media.sessions[name][media.cameras[0]].clip)$('run').add(new Option(name,name))
 $('run').value='B_A1_r2-right'
 await load($('run').value)
 $('run').onchange=()=>load($('run').value).catch(fail)
 ;[...$('tabs').querySelectorAll('button')].forEach((btn,j)=>btn.onclick=()=>page(j))
 $('place').onclick=()=>page(stage===1?2:1)
 $('play').onclick=()=>{if(stage<2)page(2);if(handle)pause();else play()}
 for(let k of ['film','heat','dots','gain','angle','x','y'])$(k).oninput=()=>geometry(ids[step])
 $('seek').oninput=()=>{pause();step=+$('seek').value;draw()}
 $('plot').onclick=e=>{pause();step=Math.min(ids.length-1,Math.max(0,Math.round((ids.length-1)*e.offsetX/$('plot').clientWidth)));draw()}
 const mouse=new T.Vector2(),ray=new T.Raycaster()
 let down
 renderer.domElement.onpointerdown=e=>down=[e.clientX,e.clientY]
 renderer.domElement.onclick=e=>{
  if(stage!==1||!down||Math.hypot(down[0]-e.clientX,down[1]-e.clientY)>5)return
  let b=renderer.domElement.getBoundingClientRect();mouse.set(2*(e.clientX-b.left)/b.width-1,1-2*(e.clientY-b.top)/b.height)
  ray.setFromCamera(mouse,cam)
  let hit=ray.intersectObject(object)[0]
  if(hit&&hit.point.y>-.1){$('x').value=hit.point.x;$('y').value=hit.point.z;draw()}
 }
}
function fail(e){put('problem',e.message)}
new ResizeObserver(()=>{cam.aspect=q.clientWidth/q.clientHeight;cam.updateProjectionMatrix();renderer.setSize(q.clientWidth,q.clientHeight,false);reset();chart()}).observe(q)
start().catch(fail)
