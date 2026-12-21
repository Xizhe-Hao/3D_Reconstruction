import * as T from 'three'

// Absolute material coordinates x, y, z (up). Render axes x, z, y.
export function height(m,x,y){
 const s=m.scan.size,c=(s-1)/2,a=Math.min(s-1.001,Math.max(0,x+c)),b=Math.min(s-1.001,Math.max(0,y+c))
 const i=Math.floor(a),j=Math.floor(b),u=a-i,v=b-j,k=j*s+i,h=m.scan.z
 return (1-v)*((1-u)*h[k]+u*h[k+1])+v*((1-u)*h[k+s]+u*h[k+s+1])
}

// Correspondence from solver block to measured rest surface. The patch is fixed in XY.
export function rest(m,x,y,z){
 const s=m.scan,l=s.rad.length
 const i=((Math.round(Math.atan2(y,x)*l/(2*Math.PI))%l)+l)%l
 const ht=-m.z[0],v=Math.min(1,Math.max(0,-z/ht)),j=4*(i+l*Math.round(20*v))
 const r=Math.hypot(x,y),patch=Math.max(Math.abs(x),Math.abs(y))
 let a=x,b=y
 if(patch>44){
   const norm=Math.max(x/(x<0?m.x[0]:m.x.at(-1)),y/(y<0?m.y[0]:m.y.at(-1)))
   const t=Math.min(1,Math.max(0,(1-44/patch)/(1/norm-44/patch)))
   const f=44/patch*(1-t)+t*s.wall[j]/r
   a*=f;b*=f
 }
 return [a,z+height(m,a,b)*(1-v),b,j]
}

export async function prepareScan(m,name,scan,get,assetBase=""){
 if(m.scan)return
 const [heights,wall,tex,coverage]=await Promise.all([
    get(name+'-height.f32',true),get(name+'-wall.f32',true),
    new T.TextureLoader().loadAsync(assetBase+name+'-albedo.png'),new T.TextureLoader().loadAsync(assetBase+name+'-coverage.png')])
 for(const map of [tex,coverage]){map.colorSpace=T.SRGBColorSpace;map.anisotropy=4;map.flipY=false}
 m.scan={...scan,z:new Float32Array(heights),wall:new Float32Array(wall),tex,coverage}
 if(m.scan.z.length!==scan.size**2||m.scan.wall.length!==scan.rad.length*21*4)throw Error('外观数据尺寸不匹配')
}

export function materialPoints(m){
 const {x,y,z}=m, nx=x.length,ny=y.length,nz=z.length, list=[],g=1/Math.sqrt(3)
 const span=nx*ny*nz*3
 for(const k of ['net','phys'])if(m[k].gridData.length!==span*m.frames)throw Error('缺少内部网格数据')
 for(let k=0;k<nz-1;k++)for(let j=0;j<ny-1;j++)for(let i=0;i<nx-1;i++){
    const a=x[i+1]-x[i],b=y[j+1]-y[j],c=z[k+1]-z[k]
    for(let r=0;r<8;r++){
       const u=(1+(r&1?g:-g))/2,v=(1+(r&2?g:-g))/2,w=(1+(r&4?g:-g))/2
       const ref=rest(m,x[i]+u*a,y[j]+v*b,z[k]+w*c)
       const weights=new Float32Array(8*5)
       for(let h=0;h<8;h++){
         const ix=h&1,iy=(h>>1)&1,iz=(h>>2)&1
         const X=ix?u:1-u,Y=iy?v:1-v,Z=iz?w:1-w
         weights.set([((k+iz)*nx*ny+(j+iy)*nx+i+ix)*3,X*Y*Z,(2*ix-1)*Y*Z/a,(2*iy-1)*X*Z/b,(2*iz-1)*X*Y/c],5*h)
       }
       list.push({ref,weights,radius:Math.cbrt(a*b*c)*.24})
    }
 }
 if(list.length!==m.particles)throw Error('求解器物质点数不一致')
 const inst=new T.InstancedMesh(new T.SphereGeometry(1,8,6),new T.MeshStandardMaterial({roughness:.65,metalness:.03}),list.length)
 inst.frustumCulled=false
 const M=new T.Matrix4(),pal=['#2466af','#48c8bd','#f8d560','#ff7744','#d93228'].map(s=>new T.Color(s))
 const lut=Array.from({length:401},(_,i)=>{let k=Math.min(3,Math.floor(i/100));return pal[k].clone().lerp(pal[k+1],i/100-k)})
 // F = I + sum(displacement outer grad N), matching tlmpm.cpp.
 function update(frame,kind,cut,far){
    let count=0,peak=0
    const d=m[kind].gridData,offset=span*frame
    for(const p of list){
      const w=p.weights
      let a=1,b=0,c=0,e=0,f=1,h=0,k=0,l=0,q=1,x=p.ref[0],z=p.ref[1],y=p.ref[2]
      for(let o=0;o<40;o+=5){
         const t=offset+w[o],du=d[t]*.01,dv=d[t+1]*.01,dw=d[t+2]*.01
         const s=w[o+1],i=w[o+2],j=w[o+3],r=w[o+4]
         x+=du*s;y+=dv*s;z+=dw*s
         a+=du*i;b+=du*j;c+=du*r;e+=dv*i;f+=dv*j;h+=dv*r;k+=dw*i;l+=dw*j;q+=dw*r
      }
      if(y<cut||y>far)continue
      const J=a*(f*q-h*l)-b*(e*q-h*k)+c*(e*l-f*k)
      if(!(J>0&&J<5))throw Error('物质点体积异常')
      const R=p.radius
      M.set(a*R,c*R,b*R,x,k*R,q*R,l*R,z,e*R,h*R,f*R,y,0,0,0,1)
      inst.setMatrixAt(count,M)
      peak=Math.max(peak,1-J)
      inst.setColorAt(count++,lut[Math.round(Math.max(0,Math.min(400,400*(1-J)/.60)))])
    }
    inst.count=count
    inst.instanceMatrix.needsUpdate=true
    if(inst.instanceColor)inst.instanceColor.needsUpdate=true
    return {peak,count}
 }
 return {inst,update}
}
