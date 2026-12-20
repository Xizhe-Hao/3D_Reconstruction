import * as T from 'three'
import {OrbitControls} from 'three/addons/controls/OrbitControls.js'
import {rest,height,materialPoints,prepareScan} from '../material.js'
import {target,footprint} from './transducer.js'
const $=id=>document.getElementById(id)
const V=(...args)=>new T.Vector3(...args)
const axis=V(0,1,0)
const get=async(path,binary=false)=>{
  const r=await fetch(path)
  if(!r.ok)throw Error('资源加载失败 '+path)
  return binary?r.arrayBuffer():r.json()
}
export async function loadBlock(name){
 const [volumes,scans,records]=await Promise.all(['volume','scans','data'].map(k=>get('../'+k+'.json')))
 const m=volumes[name]
 await prepareScan(m,name,scans[name],(f,b)=>get('../'+f,b),'../')
 m.frames=1;m.net.gridData=m.phys.gridData=new Int16Array(3*m.x.length*m.y.length*m.z.length)
 m.skin=records.clips.find(c=>c.name===name).material.skin
 m.E=records.clips.find(c=>c.name===name).material.E
 return m
}
const shades=['#3b81b0','#45c7b6','#f7ca66','#e65337'].map(s=>new T.Color(s))
function heat(d){
 const t=Math.min(2.9999,Math.max(0,d/20*3)),i=Math.floor(t)
 return shades[i].clone().lerp(shades[i+1],t-i)
}
function segment(a,s){
 let i=0
 while(i<a.length-2&&a[i+1]<s)i++
 return [i,Math.max(0,Math.min(1,(s-a[i])/(a[i+1]-a[i])))]
}
function stencil(x,y,z,m){
 const [i,s]=segment(m.x,x),[j,t]=segment(m.y,y),[k,r]=segment(m.z,z)
 const w=[]
 for(let q=0;q<8;q++){
   const a=q&1,b=(q>>1)&1,c=(q>>2)&1
   const weight=(a?s:1-s)*(b?t:1-t)*(c?r:1-r)
   if(weight>0)w.push([3*((k+c)*m.y.length*m.x.length+(j+b)*m.x.length+i+a),weight*.01])
 }
 return w
}
function offset(grid,weights){
 let dx=0,dy=0,dz=0
 for(const [i,a] of weights){dx+=grid[i]*a;dy+=grid[i+1]*a;dz+=grid[i+2]*a}
 return [dx,dz,dy]
}

function stylus(){
 const rod=new T.Group(),stem=new T.Group(),shoe=new T.Group()
 rod.add(stem,shoe)
 const metal=new T.MeshStandardMaterial({color:0xd1dee2,metalness:.55,roughness:.32})
 const black=new T.MeshStandardMaterial({color:0x233236,metalness:.28,roughness:.52})
 const orange=new T.MeshStandardMaterial({color:0xff873d,metalness:.06,roughness:.45,emissive:0x4c1800})
 const marking=new T.MeshStandardMaterial({color:0xffebce,roughness:.54})
 function piece(parent,geo,y,mat){
   const m=new T.Mesh(geo,mat);m.position.y=y;parent.add(m);return m
 }
 const cyl=(r,h)=>new T.CylinderGeometry(r,r,h,32)
 piece(stem,new T.SphereGeometry(4,24,16),0,black)
 piece(stem,cyl(2.75,55),28,metal)
 piece(stem,cyl(4.2,6),8,black)
 piece(stem,cyl(4.35,2),11,orange)
 piece(stem,cyl(6,30),66,orange)
 piece(stem,cyl(6.2,3),51,black)
 piece(stem,cyl(6.2,2),80,black)
 piece(stem,new T.SphereGeometry(6,24,16),81,orange)
 for(const y of [56,59,62,74,77])piece(stem,cyl(6.13,.75),y,marking)
 const aim=new T.Mesh(new T.TorusGeometry(1,.042,8,64),new T.MeshBasicMaterial({color:0xffca6b}))
 aim.rotation.x=Math.PI/2;rod.add(aim)
 let last=''
 function draw(d,contact,lift){
   if(d.tip!==last){
     for(const item of shoe.children)item.geometry.dispose()
     shoe.clear()
     if(d.kind===2){
       piece(shoe,new T.SphereGeometry(d.w/2,40,18,0,2*Math.PI,Math.PI/2,Math.PI/2),0,metal)
       piece(shoe,cyl(d.w/2,2),1,black)
     }else{
       piece(shoe,d.kind?cyl(d.w/2,4):new T.BoxGeometry(d.w,4,d.h),-2,metal)
       piece(shoe,d.kind?cyl(d.w/2+.1,1):new T.BoxGeometry(d.w+.2,1,d.h+.2),0,orange)
     }
     last=d.tip
   }
   const up=d.kind===2?d.w/2:4
   rod.position.copy(contact);rod.position.y+=up+lift
   const a=V(-Math.cos(d.a)*Math.sin(d.rad),Math.cos(d.rad),-Math.sin(d.a)*Math.sin(d.rad))
   stem.quaternion.setFromUnitVectors(axis,a)
   aim.position.y=-up-lift+.75
   aim.scale.set(d.w*.5+1.4,d.h*.5+1.4,7)
 }
 return {rod,stem,draw}
}

export function viewport(actions){
 const panel=$('stage'),scene=new T.Scene(),camera=new T.PerspectiveCamera(36,1,.1,1400)
 const gl=new T.WebGLRenderer({antialias:true,alpha:true})
 gl.setPixelRatio(Math.min(devicePixelRatio,2));gl.localClippingEnabled=true
 const canvas=gl.domElement;panel.prepend(canvas)
 const orbit=new OrbitControls(camera,canvas)
 orbit.enablePan=false;orbit.minDistance=120;orbit.maxDistance=810;orbit.maxPolarAngle=1.54
 const render=()=>gl.render(scene,camera)
 orbit.addEventListener('change',render)
 const poses={home:[120,177,326],top:[0,386,.01],side:[0,20,340]}
 function pose(key){
   camera.position.set(...poses[key].map(v=>v*Math.max(1,1.18/camera.aspect)))
   orbit.target.set(0,0,0);orbit.update();render()
 }
 for(const key of Object.keys(poses))$(key).onclick=()=>pose(key)
 new ResizeObserver(()=>{gl.setSize(panel.clientWidth,panel.clientHeight);camera.aspect=panel.clientWidth/panel.clientHeight;camera.updateProjectionMatrix();pose('home')}).observe(panel)
 const ground=new T.GridHelper(760,76,0x597278,0x314e54);ground.position.y=-64
 scene.add(ground,new T.HemisphereLight(0xfffdf4,0x93a8be,1.75))
 const light=new T.DirectionalLight(0xfffae3,2.25);light.position.set(-140,230,110);scene.add(light)
 const rim=new T.DirectionalLight(0xb8e4ff,1.4);rim.position.set(100,80,-130);scene.add(rim)
 const clip=new T.Plane(V(0,0,-1),1000)
 const tool=stylus();scene.add(tool.rod)
 const pads=new T.InstancedMesh(new T.SphereGeometry(1,14,8),new T.MeshBasicMaterial({transparent:true,opacity:.85,clippingPlanes:[clip]}),16)
 pads.frustumCulled=false;scene.add(pads)
 let m,foam,pos,verts,particles,plate,appearance='photo',drive,drawGrid,latest
 const M=new T.Matrix4()
 function block(model){
   if(foam){
      scene.remove(foam,particles.inst,plate)
      for(const obj of [foam,particles.inst,plate]){
        obj.geometry.dispose()
        for(const mat of [obj.material].flat())mat.dispose()
      }
      particles.inst.dispose()
   }
   m=model;latest=null
   const x=m.x,y=m.y,z=m.z,h=-z[0],w=x.at(-1)-x[0],depth=y.at(-1)-y[0]
   const geo=new T.BoxGeometry(w,h,depth,w/2,18,depth/2)
   geo.translate(x[0]+w/2,-h/2,y[0]+depth/2)
   pos=geo.attributes.position
   const colors=new T.BufferAttribute(new Float32Array(pos.count*3),3)
   geo.setAttribute('color',colors)
   const side=new T.MeshStandardMaterial({roughness:.95,vertexColors:true,clippingPlanes:[clip]})
   const photo=new T.MeshStandardMaterial({map:m.scan.tex,roughness:1,clippingPlanes:[clip]})
   geo.groups.forEach((g,i)=>g.materialIndex=i===2?1:0)
   foam=new T.Mesh(geo,[side,photo])
   plate=new T.Mesh(new T.BoxGeometry(w+18,2.6,depth+30),new T.MeshStandardMaterial({color:0x506368,roughness:.8,clippingPlanes:[clip]}))
   plate.position.set(x[0]+w/2,-h-1.35,y[0]+depth/2)
   ground.position.y=-h-3
   particles=materialPoints(m)
   scene.add(plate,foam,particles.inst)
   verts=[]
   for(let i=0;i<pos.count;i++){
     const a=pos.getX(i),b=pos.getZ(i),c=pos.getY(i),[X,Z,Y,k]=rest(m,a,b,c),wall=m.scan.wall
     const tint=new T.Color().setRGB(wall[k+1]/255,wall[k+2]/255,wall[k+3]/255,T.SRGBColorSpace)
     verts.push({x:a,y:b,z:c,X,Z,Y,tint,weights:stencil(a,b,c,m)})
     geo.attributes.uv.setXY(i,(X+128)/256,(Y+128)/256)
   }
 }
 function point(x,y,d,weights,ref){
    const [a,b,c]=ref??rest(m,x,y,0)
    let [dx,dz,dy]=offset(drawGrid,weights??stencil(x,y,0,m))
    const gap=footprint(d,x,y)
    const t=Math.max(0,1-gap/14)
    const k=t*t*(3-2*t)
    dz=dz*(1-k)-target(d,x,y)*k
    dx=dx*(1-k)+d.sx*k;dy=dy*(1-k)+d.sy*k
    return [a+dx,b+dz,c+dy,dz]
 }
 function draw(result,adc){
   drive=result.d;drawGrid=result.grid;latest=[result,adc]
   m.net.gridData.set(drawGrid)
   const slicing=appearance==='slice',cloud=appearance==='cloud'
   clip.constant=slicing?drive.y-4:1000
   foam.visible=!cloud;plate.visible=!slicing&&!cloud;pads.visible=$('showPads').checked&&!cloud
   particles.inst.visible=cloud||slicing
   if(cloud||slicing)particles.update(0,'net',slicing?clip.constant:-200,slicing?clip.constant+11:200)
   foam.geometry.groups[2].materialIndex=appearance==='heat'?0:1
   const col=foam.geometry.attributes.color
   for(let j=0;j<verts.length;j++){
     const {x,y,z,X,Y,Z,tint,weights}=verts[j]
     let down
     if(Math.abs(z)<.001){
        const [a,b,c,delta]=point(x,y,drive,weights,[X,Z,Y])
        pos.setXYZ(j,a,b,c);down=-delta
     }else{
        const [dx,dz,dy]=offset(drawGrid,weights)
        pos.setXYZ(j,X+dx,Z+dz,Y+dy);down=-dz
     }
     const color=appearance==='heat'?heat(down):tint
     col.setXYZ(j,color.r,color.g,color.b)
   }
   col.needsUpdate=pos.needsUpdate=true
   foam.geometry.computeVertexNormals()
   const [cx,cz,cy]=point(drive.x,drive.y,drive)
   tool.draw(drive,V(cx,cz,cy),result.lift)
   for(let i=0;i<16;i++){
      const [a,b,c]=point((i%4-1.5)*21.5,(Math.floor(i/4)-1.5)*21.5,drive)
      const w=Math.min(1,Math.sqrt(adc[i]/1500)),r=1.25+2.6*w
      M.makeScale(r,.6,r);M.setPosition(a,b+.8,c)
      pads.setMatrixAt(i,M);pads.setColorAt(i,heat(w*20))
   }
   pads.instanceMatrix.needsUpdate=pads.instanceColor.needsUpdate=true
   render()
 }
 for(const key of ['photo','heat','slice','cloud'])$(key).onclick=()=>{
    $(appearance).classList.remove('on');appearance=key;$(key).classList.add('on')
    $('scale').hidden=key==='photo'
    $('scaleText').textContent=key==='heat'?'0 — 20 mm 下陷':'0 — 60% 体积压缩'
    if(latest)draw(...latest)
 }
 $('showPads').onchange=()=>{if(latest)draw(...latest)}
 const ray=new T.Raycaster(),cursor=new T.Vector2(),flat=new T.Plane(axis,0)
 let drag=null
 function cast(e){
    const r=canvas.getBoundingClientRect()
    cursor.set((e.clientX-r.left)/r.width*2-1,1-(e.clientY-r.top)/r.height*2)
    ray.setFromCamera(cursor,camera)
 }
 function move(e){
   if(drag===null||e.pointerId!==drag.id)return
   if(drag.force){actions.thrust(drag.initial+(e.clientY-drag.start)*.14);return}
   cast(e);const p=ray.ray.intersectPlane(flat,V());if(!p)return
   if(drag.tip){
      const dx=drag.anchor.x-p.x,dz=drag.anchor.z-p.z
      actions.angle(Math.atan2(Math.hypot(dx,dz),drag.rise)*180/Math.PI,(360+Math.atan2(dz,dx)*180/Math.PI)%360)
   }else actions.place(p.x,p.z)
 }
 canvas.addEventListener('pointerdown',e=>{
   if(!latest||e.button!==0||drag!==null)return
   cast(e)
   const hit=ray.intersectObject(tool.stem,true)[0]
   const surface=ray.intersectObject(foam)[0]
   if(!hit&&!surface)return
   e.preventDefault();e.stopImmediatePropagation()
   const anchor=tool.rod.position.clone(),rise=hit?Math.max(25,hit.point.y-anchor.y):0
   const distance=hit?hit.point.distanceTo(anchor):0
   drag={id:e.pointerId,tip:!!hit,anchor,rise,force:!!hit&&distance<50,start:e.clientY,initial:+$('force').value}
   if(hit&&Math.abs(ray.ray.direction.y)<.065)flat.normal.copy(camera.getWorldDirection(V()))
   else flat.normal.copy(axis)
   flat.constant=hit?-flat.normal.dot(hit.point):0
   orbit.enabled=false;canvas.setPointerCapture(e.pointerId)
   if(!hit)move(e)
 },true)
 canvas.addEventListener('pointermove',move)
 for(const key of ['pointerup','lostpointercapture','pointercancel'])canvas.addEventListener(key,e=>{
   if(drag&&e.pointerId===drag.id){drag=null;orbit.enabled=true}
 })
 return {block,draw}
}
