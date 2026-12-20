// Damped, total Lagrangian reference grid. The top near the tool is driven by
// the calibrated force-to-sink curve. Only the contact neighbourhood is constrained.
import {target,footprint} from './transducer.js'

export function makeSolver({x,y,z,nu,skin}){
 const nx=x.length,ny=y.length,nz=z.length,plane=nx*ny,N=nz*plane
 const off=[0,1,nx,nx+1,plane,plane+1,plane+nx,plane+nx+1].map(k=>k*3)
 const u=new Float64Array(N*3),v=new Float64Array(N*3),f=new Float64Array(N*3)
 const mass=new Float64Array(N),total=(nx-1)*(ny-1)*(nz-1)*8
 const grad=new Float64Array(total*24),idx=new Int32Array(total),vol=new Float64Array(total)
 let p=0,dx=Infinity
 for(let k=0;k<nz-1;k++)for(let j=0;j<ny-1;j++)for(let i=0;i<nx-1;i++){
   const a=x[i+1]-x[i],b=y[j+1]-y[j],c=z[k+1]-z[k]
   dx=Math.min(dx,a,b,c)
   for(let r=0;r<8;r++,p++){
     idx[p]=(k*plane+j*nx+i)*3;vol[p]=a*b*c/8
     for(let q=0;q<8;q++){
       const sx=q&1?1:-1,sy=q&2?1:-1,sz=q&4?1:-1
       const X=(1+sx*(r&1?1:-1)/Math.sqrt(3))/2,Y=(1+sy*(r&2?1:-1)/Math.sqrt(3))/2,Z=(1+sz*(r&4?1:-1)/Math.sqrt(3))/2
       const t=24*p+3*q
       grad[t]=sx*Y*Z/a;grad[t+1]=sy*X*Z/b;grad[t+2]=sz*X*Y/c
       mass[(idx[p]+off[q])/3]+=vol[p]*X*Y*Z
     }
   }
 }
 const mu=.5/(1+nu),lambda=2*mu*nu/(1-2*nu),dt=dx*Math.min(.22,.35/Math.sqrt(1+skin/dx))
 const base=(N-plane)*3
 const ties=[]
 for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
   const id=base+3*(j*nx+i)
   if(i+1<nx)ties.push([id,id+3,x[i+1]-x[i],0])
   if(j+1<ny)ties.push([id,id+3*nx,0,y[j+1]-y[j]])
 }
 // Keep fixed mass and gradients precomputed; only stress depends on the current iteration.
 function forces(){
   f.fill(0)
   let min=1
   for(let r=0;r<total;r++){
     let a=1,b=0,c=0,d=0,e=1,g=0,h=0,l=0,m=1
     const first=idx[r]
     for(let q=0;q<8;q++){
       const i=first+off[q],j=r*24+3*q
       const X=u[i],Y=u[i+1],Z=u[i+2],A=grad[j],B=grad[j+1],C=grad[j+2]
       a+=X*A;b+=X*B;c+=X*C;d+=Y*A;e+=Y*B;g+=Y*C;h+=Z*A;l+=Z*B;m+=Z*C
     }
     const A=e*m-g*l,B=g*h-d*m,C=d*l-e*h
     const J=a*A+b*B+c*C
     if(!(J>.09&&J<4))return -1
     min=Math.min(min,J)
     const t=(lambda*Math.log(J)-mu)/J,V=vol[r]
     const p11=(a*mu+A*t)*V,p12=(b*mu+B*t)*V,p13=(c*mu+C*t)*V
     const p21=(d*mu+(c*l-b*m)*t)*V,p22=(e*mu+(a*m-c*h)*t)*V,p23=(g*mu+(b*h-a*l)*t)*V
     const p31=(h*mu+(b*g-c*e)*t)*V,p32=(l*mu+(c*d-a*g)*t)*V,p33=(m*mu+(a*e-b*d)*t)*V
     for(let q=0;q<8;q++){
       const i=first+off[q],j=r*24+3*q,A=grad[j],B=grad[j+1],C=grad[j+2]
       f[i]-=p11*A+p12*B+p13*C;f[i+1]-=p21*A+p22*B+p23*C;f[i+2]-=p31*A+p32*B+p33*C
     }
   }
   for(const [i,j,rx,ry] of ties){
     const X=rx+u[j]-u[i],Y=ry+u[j+1]-u[i+1],Z=u[j+2]-u[i+2]
     const len=Math.sqrt(X*X+Y*Y+Z*Z)
     if(len<=rx+ry)continue
     const s=skin*(len-rx-ry)/len
     f[i]+=X*s;f[j]-=X*s;f[i+1]+=Y*s;f[j+1]-=Y*s;f[i+2]+=Z*s;f[j+2]-=Z*s
   }
   return min
 }
 function run(d,steps=52){
   // Warm-start from the last loaded state and follow a bounded displacement ramp.
   const start=u.slice(base)
   const controls=[]
   for(let j=0;j<ny;j++)for(let i=0;i<nx;i++){
     const gap=footprint(d,x[i],y[j]),drop=target(d,x[i],y[j])
     if(gap<18)controls.push([3*(j*nx+i),drop,Math.exp(-gap/7)])
   }
   let minJ=1
   for(let s=1;s<=steps;s++){
     const ramp=Math.min(1,s/(steps*.55))
     for(const [q,depth,k] of controls){
       const i=base+q
       u[i+2]=start[q+2]*(1-ramp)-depth*ramp
       if(k>.24){
         u[i]=start[q]*(1-ramp)+d.sx*k*ramp
         u[i+1]=start[q+1]*(1-ramp)+d.sy*k*ramp
       }
     }
     const j=forces()
     if(j<0){u.fill(0);v.fill(0);return null}
     minJ=Math.min(minJ,j)
     for(let i=plane*3;i<3*N;i++){
       const vel=.84*v[i]+dt*f[i]/mass[Math.floor(i/3)]
       v[i]=vel;u[i]+=dt*vel
     }
     for(const [q,depth,k] of controls){
       const i=base+q
       u[i+2]=start[q+2]*(1-ramp)-depth*ramp;v[i+2]=0
       if(k>.24){
         u[i]=start[q]*(1-ramp)+d.sx*k*ramp;u[i+1]=start[q+1]*(1-ramp)+d.sy*k*ramp
         v[i]=v[i+1]=0
       }
     }
   }
   const end=forces()
   if(end<0){u.fill(0);v.fill(0);return null}
   let sum=0
   for(const [q] of controls)sum+=f[base+q+2]
   return {grid:Int16Array.from(u,k=>Math.round(k*100)),minJ:Math.min(end,minJ),reaction:sum}
 }
 function solve(d){
   if(d.normal<=.001){u.fill(0);v.fill(0);return {grid:new Int16Array(3*N),minJ:1,reaction:0,d,limited:false}}
   let trial=d
   for(let a=0;a<5;a++){
      const r=run(trial,a?80:46)
      if(r)return {...r,d:trial,limited:a>0}
      trial={...trial,sx:trial.sx*.74,sy:trial.sy*.74,sink:trial.sink*.80}
   }
   throw Error('超出求解范围，请减小力度')
 }
 return {solve}
}
