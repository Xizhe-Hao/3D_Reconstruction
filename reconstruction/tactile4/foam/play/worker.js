import {makeSolver} from './solver.js'
let solve
self.onmessage=({data})=>{
  try{
    if(data.model)solve=makeSolver(data.model).solve
    const out=solve(data.drive)
    self.postMessage({...out,id:data.id},[out.grid.buffer])
  }catch(e){self.postMessage({id:data.id,error:e.message})}
}
