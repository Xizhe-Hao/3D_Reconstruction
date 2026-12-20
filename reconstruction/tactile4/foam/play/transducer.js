// Film coordinates use millimetres. Axial thrust and normal load are in newtons.
export function sampleCurve(net,sponge,tip,force) {
  const x=net.knots, y=net.curves[sponge][tip]
  if(force<=0)return 0
  for(let i=1;i<x.length;i++)if(force<=x[i])return y[i-1]+(y[i]-y[i-1])*(force-x[i-1])/(x[i]-x[i-1])
  return y.at(-1)
}
export function infer(net,xy,tip,b,force,sink){
  const [w,h,area,kind]=net.tips[tip], f=Math.min(40,Math.max(0,force)),d=Math.min(25,Math.max(0,sink))
  return Array.from({length:16},(_,i)=>{
    const x=(i%4-1.5)*21.5,y=(Math.floor(i/4)-1.5)*21.5
    const dx=Math.abs(x-xy[0]),dy=Math.abs(y-xy[1]),r=Math.hypot(dx,dy)
    const gap=kind?Math.max(r-w/2,0):Math.hypot(Math.max(0,dx-w/2),Math.max(0,dy-h/2))
    const inside=Math.max(0,kind?w/2-r:Math.min(w/2-dx,h/2-dy))
    const overlap=Math.max(0,Math.min(1,.5+(inside-gap)/8))
    let t=[dx/32,dy/32,gap/24,overlap,Math.exp(-gap/9),r/40,w/35,h/35,area/700,+(kind===2),+b,f/16,d/16,f/(area*.05),d*Math.exp(-gap/16)/16,f*Math.exp(-gap/9)/16,Math.abs(x)/33,Math.abs(y)/33]
    for(const {w:weights,b:bias} of net.layers){
      t=weights.map((row,j)=>{
        let z=bias[j]
        for(let k=0;k<row.length;k++)z+=row[k]*t[k]
        return weights.length===1?z:z/(1+Math.exp(-z))
      })
    }
    return 2250/(1+Math.exp(3.3-t[0]))*Math.min(1,(5*f+3*d)/16)*Math.exp(-1.75*gap/24)*Math.max(0,1-gap/(24*1.8))
  })
}

export function drive(net,settings){
  const {tip,sponge,thrust,x,y,azimuth,tilt}=settings
  const [w,h,,kind]=net.tips[tip], rad=tilt*Math.PI/180, a=azimuth*Math.PI/180
  const normal=thrust*Math.cos(rad),shear=thrust*Math.sin(rad)
  const sink=sampleCurve(net,sponge,tip,normal)
  // The head pivots on the rod. Slip and shear transfer are geometric assumptions.
  const drag=Math.min(.28*sink,.20*sink*Math.tan(rad))
  const sx=drag*Math.cos(a),sy=drag*Math.sin(a)
  return {x,y,w,h,kind,sx,sy,normal,shear,sink,rad,a,tip,sponge}
}

export function footprint(d,x,y){
  const X=Math.abs(x-d.x),Y=Math.abs(y-d.y)
  return d.kind?Math.max(0,Math.hypot(X,Y)-d.w/2):Math.hypot(Math.max(0,X-d.w/2),Math.max(0,Y-d.h/2))
}
export function target(d,x,y){
  const gap=footprint(d,x,y),r=Math.hypot(x-d.x,y-d.y)
  // sink_mm samples a ring next to contact. Use a rounded transition to the free surface.
  const l=d.sponge==='A'?16:18
  const w=Math.exp(-Math.pow(gap/l,1.55))
  const ball=d.kind===2?Math.min(d.sink*.42, d.w/2-Math.sqrt(Math.max(0,(d.w/2)**2-r*r))):0
  return Math.max(0,(d.sink*(d.kind===2?1.33:1.10)-ball)*w)
}
