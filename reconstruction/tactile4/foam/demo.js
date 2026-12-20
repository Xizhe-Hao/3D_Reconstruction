import * as T from 'three'
import {rest,height,prepareScan,materialPoints} from './material.js'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
const $=id=>document.getElementById(id), put=(id,s)=>$(id).textContent=s
let row,raw,n=0,mode='net',playing=false,tick,version=0
const scene=new T.Scene(),cam=new T.PerspectiveCamera(34,1,.1,900)
const stage=$('stage'),gl=new T.WebGLRenderer({antialias:true,alpha:true})
stage.append(gl.domElement);gl.setPixelRatio(Math.min(devicePixelRatio,2))
const orbit=new OrbitControls(cam,gl.domElement)
orbit.enablePan=false;orbit.minDistance=85;orbit.maxDistance=900;orbit.maxPolarAngle=1.56
const render=()=>gl.render(scene,cam)
orbit.addEventListener('change',render)
function view(loc){
 cam.position.set(...loc.map(x=>x*Math.max(1,1.32/cam.aspect)))
 orbit.target.set(0,-26,0);orbit.update();render()
}
$('top').onclick=()=>view([0,366,.001])
$('closeup').onclick=()=>view([62,160,166])
$('reset').onclick=()=>view([133,239,285])
$('sideview').onclick=()=>view([0,-6,313])
new ResizeObserver(()=>{gl.setSize(stage.clientWidth,stage.clientHeight);cam.aspect=stage.clientWidth/stage.clientHeight;cam.updateProjectionMatrix();$('reset').click()}).observe(stage)
scene.add(new T.HemisphereLight(0xfffbf4,0xacc6ce,1.65))
const sun=new T.DirectionalLight(0xfffff5,2.0);sun.position.set(-80,155,65);scene.add(sun)
const grid=new T.GridHelper(740,74,0x43696e,0x365055);grid.position.y=-40.2;scene.add(grid)
let outlines=[]
let seam=[]
let appearance='photo',particles,base,surfaceMap,sideRGB,textureMaterial,topGroups
const section=new T.Plane(new T.Vector3(0,0,-1),0)
gl.localClippingEnabled=true
let geo,pos,colors,mesh,wire,plane,block,uv,part,coords,shellIndex,skinCount,ring
function segment(axis,x){
 let a=0
 while(a<axis.length-2 && axis[a+1]<x)a++
 return [a,Math.max(0,Math.min(1,(x-axis[a])/(axis[a+1]-axis[a])))]
}
function buildBlock(m){
 if(mesh){
   for(const obj of outlines){scene.remove(obj);obj.material.dispose();obj.geometry.dispose()}
   outlines=[]
   scene.remove(mesh,wire,plane,ring,particles.inst)
   particles.inst.geometry.dispose();particles.inst.material.dispose();particles.inst.dispose()
   textureMaterial.dispose();mesh.material=surfaceMap
   for (const o of [mesh,wire,plane,ring])o.material.dispose()
   for (const o of [mesh,plane,ring])o.geometry.dispose()
 }
 block=m
 const X=m.x,Y=m.y,Z=m.z,nx=X.length,ny=Y.length,nz=Z.length
 const w=X.at(-1)-X[0],d=Y.at(-1)-Y[0],h=-Z[0],ox=X[0]+w/2,oy=Y[0]+d/2
 const id=(x,y,z)=>(z*ny+y)*nx+x
 shellIndex=new Int32Array(nx*ny*nz).fill(-1)
 skinCount=0
 for(let k=0;k<nz;k++)for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
   if(k*j*i===0||k===nz-1||j===ny-1||i===nx-1)shellIndex[id(i,j,k)]=skinCount++
 }
 for (const method of ['net','phys'])if(m[method].samples.length!==row.ids.length*skinCount*3)throw Error('物质点数据与回放不匹配')
 geo=new T.BoxGeometry(w,h,d,w/2,18,d/2)
 geo.translate(ox,-h/2,oy)
 pos=geo.attributes.position;coords=pos.array.slice()
 colors=new T.BufferAttribute(new Float32Array(pos.count*3),3)
 geo.setAttribute('color',colors)
 const material=new T.MeshStandardMaterial({vertexColors:true,roughness:1,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})
 material.onBeforeCompile=shader=>{
   shader.fragmentShader=shader.fragmentShader.replace('#include <color_fragment>','#include <color_fragment>\n float grain=fract(sin(dot(floor(gl_FragCoord.xy),vec2(12.9898,78.233)))*43758.5453); if(diffuseColor.r>diffuseColor.b*1.6)diffuseColor.rgb*=0.88+0.21*grain;')
 }
 surfaceMap=material
 textureMaterial=new T.MeshStandardMaterial({map:m.scan.tex,roughness:1,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1})
 mesh=new T.Mesh(geo,[material,textureMaterial])
 topGroups=geo.groups[2];topGroups.materialIndex=1
 for(const group of geo.groups)if(group!==topGroups)group.materialIndex=0
 material.clippingPlanes=[section];textureMaterial.clippingPlanes=[section]
 base=new Float32Array(pos.count*3);sideRGB=new Float32Array(pos.count*3)
 const vertexColor=new T.Color()
 for(let j=0;j<pos.count;j++){
   const [a,b,c,k]=rest(m,coords[j*3],coords[j*3+2],coords[j*3+1])
   base.set([a,b,c],3*j)
   const f=m.scan.wall
   vertexColor.setRGB(f[k+1]/255,f[k+2]/255,f[k+3]/255,T.SRGBColorSpace)
   vertexColor.toArray(sideRGB,j*3)
   geo.attributes.uv.setXY(j,(a+128)/256,(c+128)/256)
 }
 for(const layer of [0,-h*.45]){
   const path=[]
   for(let i=0;i<=360;i++){
     const th=i*Math.PI/180,cs=Math.cos(th),sn=Math.sin(th)
     const r=1/Math.max(cs/(cs<0?X[0]:X.at(-1)),sn/(sn<0?Y[0]:Y.at(-1)))
     const [x,z,y]=rest(m,r*cs,r*sn,layer)
     path.push(new T.Vector3(x,z+.18,y))
   }
   const line=new T.Line(new T.BufferGeometry().setFromPoints(path),new T.LineDashedMaterial({color:0xd1fffb,transparent:true,opacity:layer===0?.9:.65,dashSize:2.1,gapSize:1.4,clippingPlanes:[section]}))
   line.computeLineDistances();line.renderOrder=4;scene.add(line);outlines.push(line)
 }
 particles=materialPoints(m);scene.add(particles.inst)
 put('scanNote','本段空载顶部深度覆盖 '+(100*m.scan.depth_fraction).toFixed(1)+'%，直接取色 '+(100*m.scan.color_fraction).toFixed(1)+'%，侧面取色约 '+(100*m.scan.wall_fraction).toFixed(1)+'%。')

 wire=new T.Mesh(geo,new T.MeshBasicMaterial({color:0x173737,wireframe:true,transparent:true,opacity:.13}))
 plane=new T.Mesh(new T.BoxGeometry(w+18,2,d+34),new T.MeshStandardMaterial({color:0x496065}));plane.position.set(ox,-h-1,oy)
 ring=new T.LineLoop(new T.BufferGeometry().setAttribute('position',new T.BufferAttribute(new Float32Array(176*3),3)),new T.LineBasicMaterial({color:0x073e45}))
 ring.frustumCulled=false;ring.material.clippingPlanes=[section];wire.material.clippingPlanes=[section]
 scene.add(mesh,wire,plane,ring);grid.position.y=-h-2.2
 part=[];uv=[];const shared=new Map()
 for(let i=0;i<pos.count;i++){
    const x=coords[i*3],y=coords[i*3+2],z=coords[i*3+1]
    if(Math.abs(z)<.001&&(Math.abs(x-X[0])<.001||Math.abs(x-X.at(-1))<.001||Math.abs(y-Y[0])<.001||Math.abs(y-Y.at(-1))<.001)){
       const tag=x+','+y
       if(!shared.has(tag))shared.set(tag,[])
       shared.get(tag).push(i)
    }
    const [ix,fx]=segment(X,x),[iy,fy]=segment(Y,y),[iz,fz]=segment(Z,z)
    const weights=[]
    for(let o=0;o<8;o++){
       const px=o&1,py=(o>>1)&1,pz=(o>>2)&1
       const a=shellIndex[id(ix+px,iy+py,iz+pz)]
       const b=(px?fx:1-fx)*(py?fy:1-fy)*(pz?fz:1-fz)
       if(a>=0&&b>0)weights.push([a*3,b])
    }
    uv.push(weights)
    const edge=Math.max(Math.abs(x),Math.abs(y))
    part.push(Math.abs(z)<.001&&edge<=44.001?(Math.round((y+44)/2)*45+Math.round((x+44)/2)):-1)
 }
 seam=[...shared.values()].filter(ids=>ids.length>1)
 put('geometry','参考网格 '+w+' × '+d+' × '+h.toFixed(0)+' mm · 贴片 88 × 88 mm')
 put('mpmLabel',m.particles.toLocaleString()+' 个物质点 · 侧面自由')
}
function tracked(x,y) {
 const field=block[mode==='phys'?'phys':'net'].gridData
 const nx=block.x.length,ny=block.y.length,nz=block.z.length
 const [i,p]=segment(block.x,x), [j,q]=segment(block.y,y)
 let dx=0,dy=0
 for(let k=0;k<4;k++){
   const a=k&1,b=(k>>1)&1
   const ix=3*((n*nz+nz-1)*ny*nx+(j+b)*nx+i+a)
   const w=(a?p:1-p)*(b?q:1-q)
   dx+=w*field[ix]*.01;dy+=w*field[ix+1]*.01
 }
 return [x+dx,y+dy]
}
function reaction(){return mode==='phys'?row.combined:row.reaction}
function deform(pred,obs){
 const method=mode==='phys'?'phys':'net',samples=block[method].samples,offset=n*skinCount*3
 const photo=['photo','slice','coverage'].includes(appearance)&&mode!=='diff'
 const slicing=appearance==='slice', pointsOnly=appearance==='cloud'
 const cut=slicing?Number($('cut').value):-200
 section.constant=slicing?cut:1000
 put('cutValue',cut+' mm')
 for(const o of outlines)o.visible=$('restOutline').checked&&!pointsOnly
 mesh.visible=!pointsOnly;plane.visible=!slicing
 topGroups.materialIndex=photo?1:0
 textureMaterial.map=appearance==='coverage'?block.scan.coverage:block.scan.tex
 particles.inst.visible=slicing||pointsOnly
 ring.visible=!pointsOnly&&!photo
 if(particles.inst.visible){
   const {peak,count}=particles.update(n,method,cut,slicing?cut+11:Infinity)
   put('mpmLabel',count.toLocaleString()+' / '+block.particles.toLocaleString()+' 点 · 最大压缩 '+(100*peak).toFixed(1)+'%')
 }else put('mpmLabel',block.particles.toLocaleString()+' 个物质点 · 侧面自由')
 let outerDrop=0,bulge=0,inward=0
 const displacement=i=>pred[i]/100+(mode==='phys'?row.shift[n]:0)
 for(let j=0;j<pos.count;j++){
   const x=coords[3*j],z=coords[3*j+1],y=coords[3*j+2],i=part[j]
   let dx=0,dy=0,dz=0
   for(const [k,w] of uv[j]){dx+=samples[offset+k]*w*.01;dy+=samples[offset+k+1]*w*.01;dz+=samples[offset+k+2]*w*.01}
   const inside=i>=0
   if(inside)dz=-displacement(i)
   if(!inside && Math.abs(z)<.001 && Math.max(Math.abs(x),Math.abs(y))>=48)outerDrop=Math.max(outerDrop,-dz)
   if(Math.abs(x-block.x[0])<.001){bulge=Math.max(bulge,-dx);inward=Math.max(inward,dx)}
   if(Math.abs(x-block.x.at(-1))<.001){bulge=Math.max(bulge,dx);inward=Math.max(inward,-dx)}
   if(Math.abs(y-block.y[0])<.001){bulge=Math.max(bulge,-dy);inward=Math.max(inward,dy)}
   if(Math.abs(y-block.y.at(-1))<.001){bulge=Math.max(bulge,dy);inward=Math.max(inward,-dy)}
   pos.setXYZ(j,base[3*j]+dx,base[3*j+1]+dz,base[3*j+2]+dy)
   if(photo){
      colors.setXYZ(j,sideRGB[3*j],sideRGB[3*j+1],sideRGB[3*j+2])
      continue
   }
   let c=foam
   if(inside)c=mode==='diff'?(obs[i]===-32768?maskColor:color(Math.abs(obs[i]-pred[i])/100,6)):color(-dz)
   let tint=inside?1:.94+.08*z/60
   if(!inside&&$('outer').checked)c=color(-dz,mode==='diff'?6:20)
   colors.setXYZ(j,c.r*tint,c.g*tint,c.b*tint)
 }
 put('motion','外围最大下陷 '+outerDrop.toFixed(2)+' mm　内收 '+inward.toFixed(2)+' mm　外扩 '+bulge.toFixed(2)+' mm')
 const line=ring.geometry.attributes.position
 for(let i=0;i<176;i++){
    let t=i%44,x=i<44?t:i<88?44:i<132?44-t:0,y=i<44?0:i<88?t:i<132?44:44-t
    const [a,b]=tracked(x*2-44,y*2-44);line.setXYZ(i,a,height(block,x*2-44,y*2-44)+.26-displacement(y*45+x),b)
 }
 line.needsUpdate=true
 colors.needsUpdate=pos.needsUpdate=true;geo.computeVertexNormals()
 const normals=geo.attributes.normal,avg=new T.Vector3(),v=new T.Vector3()
 for(const ids of seam){
   avg.set(0,0,0)
   for(const i of ids)avg.add(v.fromBufferAttribute(normals,i))
   avg.normalize()
   for(const i of ids)normals.setXYZ(i,avg.x,avg.y,avg.z)
 }
}
const palette=['#95d8d0','#27a99d','#e6d37e','#fc874f','#cc4d38'].map(c=>new T.Color(c))
const lut=Array.from({length:401},(_,i)=>{let k=Math.min(3,Math.floor(i/100));return palette[k].clone().lerp(palette[k+1],i/100-k)})
const color=(d,max=20)=>lut[Math.max(0,Math.min(400,Math.round(d*400/max)))]
const anchors=new T.InstancedMesh(new T.SphereGeometry(.83,12,9),new T.MeshBasicMaterial({color:0x11363d}),144)
anchors.frustumCulled=false;scene.add(anchors)
const points=new T.BufferGeometry(),xyz=new T.BufferAttribute(new Float32Array(2025*3),3);points.setAttribute('position',xyz)
const dots=new T.Points(points,new T.PointsMaterial({color:0xffffff,size:.85,transparent:true,opacity:.92}));dots.frustumCulled=false;scene.add(dots)
const maskColor=new T.Color('#788786'),foam=new T.Color('#e3c794'),mat=new T.Matrix4()
function surface(pred,obs,ctrl){
 deform(pred,obs)
 anchors.visible=$('nodes').checked&&mode!=='phys'&&appearance!=='cloud';anchors.count=ctrl.length
 for(let j=0;j<ctrl.length;j++){
   const x=(j%row.n+.5)*90/row.n-45,z=(Math.floor(j/row.n)+.5)*90/row.n-45
   const [a,b]=tracked(x,z);anchors.setMatrixAt(j,mat.makeTranslation(a,height(block,x,z)+.65-ctrl[j]/100,b))
 }
 anchors.instanceMatrix.needsUpdate=true
 let count=0,ctx=$('observed').getContext('2d')
 for(let j=0;j<2025;j++){
   let d=obs[j]/100,valid=obs[j]!==-32768
   if(valid)xyz.setXYZ(count++,j%45*2-44,.35+height(block,j%45*2-44,Math.floor(j/45)*2-44)-d,Math.floor(j/45)*2-44)
   ctx.fillStyle=valid?'#'+color(d).getHexString():'#d7dddb'
   ctx.fillRect(j%45,Math.floor(j/45),1,1)
 }
 xyz.needsUpdate=true;points.setDrawRange(0,count);dots.visible=$('dots').checked;wire.visible=$('wire').checked&&appearance!=='cloud'
 render()
}
anchors.material.clippingPlanes=[section];dots.material.clippingPlanes=[section]
function chooseAppearance(next){
 appearance=next
 for(const b of $('shellmode').children)b.classList.toggle('on',b.id===next)
 $('slicer').hidden=next!=='slice'
 $('outer').disabled=next!=='heat'
 if(mode==='diff'&&next!=='heat')$('net').click()
 draw()
}
for (const button of $('shellmode').children)button.onclick=()=>chooseAppearance(button.id)
$('cut').oninput=draw
const video=$('video'),slider=$('seek'),plot=$('chart')
function chart(){
 const W=plot.width=plot.clientWidth*2,H=plot.height=plot.clientHeight*2,c=plot.getContext('2d'),max=Math.max(22,...row.force,...reaction())+1
 const X=i=>i*(W-6)/(row.ids.length-1)+3,Y=v=>H-16-(v+2)*(H-28)/(max+2)
 for(let k=0;k<max;k+=10){c.strokeStyle='#dce6e2';c.beginPath();c.moveTo(0,Y(k));c.lineTo(W,Y(k));c.stroke()}
 for(const [a,col] of [[reaction(),'#d2763a'],[row.force,'#08776c']]){
   c.strokeStyle=col;c.lineWidth=3;c.beginPath();a.forEach((v,i)=>c.lineTo(X(i),Y(v)));c.stroke()
 }
 c.strokeStyle='#193033';c.lineWidth=2;c.beginPath();c.moveTo(X(n),0);c.lineTo(X(n),H);c.stroke()
 c.fillStyle='#08776c';c.beginPath();c.arc(X(n),Y(row.force[n]),7,0,Math.PI*2);c.fill()
}
function draw(){
 if(!raw||!block)return
 const width=4050+row.n*row.n,i=n*width,a=raw.subarray(i,i+2025),b=raw.subarray(i+2025,i+4050)
 surface(a,b,raw.subarray(i+4050,i+width))
 const set=(k,v,u)=>$(k).innerHTML=v+' <i>'+u+'</i>'
 set('force',row.force[n].toFixed(2),'N');set('peak',(Math.max(...a)/100).toFixed(2),'mm')
 set('mae',(mode==='phys'?row.combinedMae:row.mae)[n].toFixed(2),'mm');set('cover',(100*row.visible[n]).toFixed(1),'%')
 put('source',({net:'SENSOR  /  '+row.n+' × '+row.n+'　触觉重建',phys:'COUPLED  /  触觉 + 实测力',diff:'ERROR  /  可见单元'})[mode])
 put('sceneNote',mode==='phys'?'法向修正 '+row.shift[n].toFixed(2)+' mm':mode==='diff'?'灰色区域未参与评估':'贴片内为预测 · 外围为 MPM 外推')
 put('scaleName',mode==='diff'?'绝对误差 · mm':'下陷量 · mm');put('mid',mode==='diff'?3:10);put('max',mode==='diff'?'6+':'20+')
 const vol=['cloud','slice'].includes(appearance)
 $('legend').hidden=appearance!=='heat'&&!vol
 document.querySelector('.scale').style.background=vol?'linear-gradient(90deg,#2466af,#48c8bd,#f8d560,#ff7744,#d93228)':''
 if(vol){put('scaleName','体积压缩 · %');put('mid',30);put('max','60+');put('sceneNote',appearance==='slice'?'11 mm 厚剖层 · 滑动剖面查看内部':'TL-MPM · 颜色表示体积变化，滑动时间轴观察压缩')}
 if(appearance==='photo'&&mode!=='phys')put('sceneNote','四视角 RGB-D · 空载纹理随网格形变')
 if(appearance==='coverage')put('sceneNote','白色为本段实拍 · 黑色为补全')
 put('clock',(row.time[n]-row.time[0]).toFixed(1)+' / '+(row.time.at(-1)-row.time[0]).toFixed(1)+' s')
 put('frame','帧 '+row.ids[n]+' · 反力 '+reaction()[n].toFixed(2)+' N')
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
for(const key of ['net','phys','diff'])$(key).onclick=()=>{$(mode).classList.remove('on');mode=key;if(key==='diff')chooseAppearance('heat');$(key).classList.add('on');$('nodes').disabled=mode==='phys';draw()}
for(const k of ['dots','wire','nodes','outer','restOutline'])$(k).onchange=draw
async function get(path,bin=false){
 let r=await fetch(path);if(!r.ok)throw Error(path);return bin?r.arrayBuffer():r.json()
}
function fail(e){put('error','回放载入失败 · '+e.message)}
async function start(){
 const [{clips,metrics,comparison},volumes,scans]=await Promise.all([get('data.json'),get('volume.json'),get('scans.json')])
 $('adc').innerHTML='<span></span>'.repeat(16)
 $('scores').innerHTML=Object.entries(comparison.average).map(([k,m])=>'<tr class="'+(k==='net'?'active':'')+'"><td>'+({old:'旧版',materials:'只改物理',net:'联合训练',combined:'加实测力'})[k]+'</td><td>'+m.outer.toFixed(2)+'</td><td>'+m.edge.toFixed(2)+'</td><td>'+m.dent.toFixed(2)+'</td></tr>').join('')
 async function change(){
    stop();const token=++version;raw=null
    const c=clips[+$('sample').value],buf=await get(c.binary,true)
    const vm=volumes[c.name]
    vm.frames=c.ids.length
    await Promise.all([prepareScan(vm,c.name,scans[c.name],get),...['net','phys'].map(async k=>{
      if(!vm[k].samples)vm[k].samples=new Int16Array(await get(vm[k].file,true))
      if(!vm[k].gridData)vm[k].gridData=new Int16Array(await get(vm[k].grid,true))
    })])
    if(token!==version)return
    row=c;raw=new Int16Array(buf);n=row.force.indexOf(Math.max(...row.force));slider.max=row.ids.length-1
    if(raw.length!==row.ids.length*(4050+row.n*row.n))throw Error('数据长度异常')
    $('cam').innerHTML=row.files.map((o,i)=>'<option value="'+i+'">视角 '+(i+1)+' · '+o.camera.slice(-4)+'</option>').join('')
    $('cut').value=Math.max(-70,Math.min(70,Math.round(row.xy[1]-5)))
    const m=row.material
    const summary=comparison.detail.find(r=>r.name===row.name)
    const signed=v=>(v>0?'+':'')+v.toFixed(2)
    put('signed','深度观测 '+signed(summary.measured_inward)+'　|　旧版 '+signed(summary.metrics.old.inward)+'　|　联合训练 '+signed(summary.metrics.net.inward)+'　|　加实测力 '+signed(summary.metrics.combined.inward))
    put('matname','海绵 '+row.name[0]+' · A1 压头')
    $('fit').innerHTML='<table>'+[['等效刚度 E*',(m.E*1000).toFixed(2)+' kPa'],['有效横向耦合 ν*',m.nu.toFixed(2)],['表面拉伸系数 E* × h',(m.skin*m.E).toFixed(3)+' N/mm'],['训练反力 MAE',m.force.toFixed(2)+' N']].map(a=>'<tr><td>'+a[0]+'</td><td>'+a[1]+'</td></tr>').join('')+'</table>'
    put('detail',row.name+' · 当前片段触觉预测凹陷 MAE '+row.dent.toFixed(2)+' mm。全测试集可见区 MAE '+metrics.test.mae.toFixed(2)+' mm。边缘用侧面轮廓估计，不代表同一物质点的精确轨迹。')
    buildBlock(vm);setCam();chooseAppearance(appearance);$('reset').click()
 }
 $('sample').onchange=()=>change().catch(fail)
 await change()
}
start().catch(fail)
