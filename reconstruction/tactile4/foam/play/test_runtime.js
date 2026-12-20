import assert from 'node:assert/strict'
import fs from 'node:fs'
import {drive,infer} from './transducer.js'
import {makeSolver} from './solver.js'
const read=path=>JSON.parse(fs.readFileSync(path,'utf8'))
const root=process.argv[2],net=read(root+'/play/virtual.json'),refs=read(process.argv[3])
let maxError=0,count=0,limited=0,minJ=1
for(const r of refs){
 const pred=infer(net,...r.args)
 for(let i=0;i<16;i++)maxError=Math.max(maxError,Math.abs(pred[i]-r.out[i]))
}
assert.ok(maxError<.001)
const vol=read(root+'/volume.json')
for(const c of read(root+'/data.json').clips.filter((_,k)=>k!==1)){
 const m=vol[c.name]
 const sim=makeSolver({...m,skin:c.material.skin})
 const sponge=c.name[0]
 for(const tip in net.tips){
    assert.ok(net.curves[sponge][tip].at(-1)>net.curves[sponge][tip].at(-2))
    for(const [x,y] of [[0,0],[10.75,-10.75],[-40,43],[40,50]]){
       for(const thrust of [20,40])for(const tilt of [0,55]){
         const base={x,y,tip,sponge,tilt,azimuth:100,thrust}
         const input=drive(net,base),r=sim.solve(input)
         assert.ok(Math.abs(Math.hypot(input.normal,input.shear)-thrust)<1e-6)
         assert.ok(r.minJ>.09&&Number.isFinite(r.reaction))
         assert.ok(r.grid.slice(0,m.x.length*m.y.length*3).every(a=>a===0))
         assert.ok(r.grid.some(a=>a<0))
         count++;if(r.limited)limited++
         minJ=Math.min(minJ,r.minJ)
       }
    }
    const zero=drive(net,{x:0,y:0,sponge,tip,tilt:30,azimuth:12,thrust:0})
    assert.ok(sim.solve(zero).grid.every(v=>v===0))
    assert.ok(infer(net,[0,0],tip,sponge==='B',0,0).every(v=>v===0))
 }
}
console.log({count,limited,maxError,minJ})
