import {viewport,loadBlock} from './viewport.js'
import {drive,infer,footprint,target} from './transducer.js'
const $=id=>document.getElementById(id),put=(id,s)=>$(id).textContent=s
const clamp=(v,a,b)=>Math.max(a,Math.min(v,b))
const params=['x','y','tilt','azimuth','force']
let net,model,scene,current,held=true,raw=false,adc=Array(16).fill(0),last=null
let level=1,animation=0
let task,serial=0,busy=false,pending=null,loadToken=0
const rows=[]
const stop=e=>{put('error',e.message||String(e));put('live','载入或计算失败');console.error(e)}
function settings(){
 const a=Object.fromEntries(params.map(k=>[k,+$(k).value]))
 return {...a,tip:$('tip').value,sponge:$('sponge').value,thrust:level*a.force}
}
function refresh(){
 if(!net||!model)return
 let a=settings()
 const [w,h]=net.tips[a.tip]
 const lim=(k,range,size)=>{
    const lo=Math.max(-66,Math.ceil(range[0]+size/2+3)),hi=Math.min(66,Math.floor(range.at(-1)-size/2-3))
    $(k).min=lo;$(k).max=hi;$(k).value=clamp(a[k],lo,hi)
 }
 lim('x',model.x,w);lim('y',model.y,h)
 a=settings()
 for(const k of params)put(k+'V',a[k].toFixed(['x','y'].includes(k)?2:k==='force'?1:0)+(['x','y'].includes(k)?' mm':k==='force'?' N':'°'))
 put('press',held?'抬起压杆':'按下压杆')
 pending={id:++serial,drive:drive(net,a),config:a}
 send()
}
function send(){
 if(busy||!pending||!task)return
 busy=true
 current=pending;pending=null
 task.postMessage(current)
}
function cancelRamp(){
 cancelAnimationFrame(animation);level=held?1:0
}
function toggle(){
 cancelAnimationFrame(animation)
 held=!held
 const t0=performance.now(),start=level,dest=held?1:0
 function step(now){
    const t=clamp((now-t0)/520,0,1)
    level=start+(dest-start)*(3-2*t)*t
    refresh()
    if(t<1)animation=requestAnimationFrame(step)
 }
 animation=requestAnimationFrame(step)
}
function thrust(v){
 held=true;cancelRamp();$('force').value=clamp(v,0,+$('force').max);refresh()
}
function place(x,y){
 $('x').value=x;$('y').value=y;held=true;cancelRamp();refresh()
}
function angle(tilt,azimuth){
 $('tilt').value=tilt;$('azimuth').value=azimuth%360;refresh()
}
function preset(x,y,f,t,a,tip){
 $('tip').value=tip;$('force').value=f;$('tilt').value=t;$('azimuth').value=a
 $('x').min=-66;$('x').max=66;$('y').min=-66;$('y').max=66;place(x,y)
}
function cells(){
 let peak=Math.max(...adc),i=adc.indexOf(peak)
 adc.forEach((v,k)=>{
    const el=$('p'+k),intensity=Math.sqrt(Math.min(1,v/1700))
    const a=['#eaf4f0','#7acbbb','#0c7c70','#ffb465','#d4542e']
    const t=Math.min(3.9999,intensity*4),j=Math.floor(t)
    el.style.background='color-mix(in srgb,'+a[j]+' '+(100*(1-t+j))+'%,'+a[j+1]+')'
    el.style.color=(t>1.55&&t<2.56)||t>3.75?'white':'#153a39'
    el.querySelector('span').textContent=raw?clamp(net.baseline[k]-v,0,4095):v
 })
 put('channel',peak?'最强通道 · R'+(1+Math.floor(i/4))+'C'+(1+i%4):'空载基线')
 put('peak','Δ '+peak+' ADC')
}
function update(r){
 if(r.error){stop(Error(r.error));return}
 const d=r.d,a=current.config
 // Use the solved vertical displacement in a ring adjacent to the contact.
 // Correct grid sampling bias against the calibrated ring shape.
 let sum=0,ref=0
 for(let j=0;j<model.y.length;j++)for(let i=0;i<model.x.length;i++){
    const x=model.x[i],y=model.y[j],gap=footprint(d,x,y)
    if(gap>1&&gap<23){
       const k=((model.z.length-1)*model.y.length+j)*model.x.length+i
       sum-=r.grid[3*k+2]/100;ref+=target(d,x,y)
    }
 }
 const measured=ref>.01?d.sink*clamp(sum/ref,.72,1.28):d.sink
 const xy=[d.x+d.sx*.5,d.y+d.sy*.5]
 adc=infer(net,xy,d.tip,d.sponge==='B',d.normal,measured).map(Math.round)
 last={...a,normal:d.normal,shear:d.shear,sink:measured,indent:target(d,d.x,d.y),react:r.reaction*model.E,limited:+r.limited,adc}
 r.lift=(1-a.thrust/Math.max(.01,a.force))*16
 if(a.force===0)r.lift=16
 scene.draw(r,adc);cells()
 const val=(k,v,u)=>$(k).innerHTML=v.toFixed(2)+' <i>'+u+'</i>'
 val('normal',d.normal,'N');val('shear',d.shear,'N');val('depth',last.indent,'mm');val('reaction',last.react,'N')
 put('live',d.normal>.001?'按压中 · '+d.tip:'已抬起 · 空载')
 put('loc','X '+d.x.toFixed(2)+'　Y '+d.y.toFixed(2)+' mm')
 const beyond=Math.abs(d.x)>44||Math.abs(d.y)>44
 const maximum=net.maxNormal[d.sponge][d.tip],high=d.normal>maximum
 put('rangeInfo','沿杆推力 0–40 N · 当前组合训练法向力最高 '+maximum.toFixed(2)+' N')
 put('status',r.limited?'压入量已限幅':high?'高力外推':beyond?'贴片外推':a.tilt?'斜向外推':'法向实验')
 put('warning',(high?'当前法向力超出训练范围，形变和 ADC 为外推估计。':'')+(r.limited?'当前力超出稳定求解范围，已降低压入量。':'')+(beyond?'落点在贴片以外，响应为外推。':'')+(a.tilt?'数据未记录斜向力和滑动。杆角改变法向载荷及模拟偏移，切向响应未经实测验证。':'竖直按压使用实测力与下陷曲线。实际接触位置与手动标注可能有毫米级偏差。'))
 $('press').disabled=false
}
async function choose(){
 const token=++loadToken
 if(task)task.terminate()
 task=null;busy=false;model=null;last=null;pending=null
 $('press').disabled=true;put('live','正在切换海绵')
 const m=await loadBlock($('sponge').value==='B'?'B_A1_r2-right':'A_A1_gap-center')
 if(token!==loadToken)return
 model=m
 scene.block(model)
 task=new Worker(new URL('./worker.js',import.meta.url),{type:'module'})
 task.onmessage=e=>{
    if(token!==loadToken)return
    busy=false
    try{update(e.data)}catch(err){stop(err)}
    send()
 }
 task.onerror=stop
 const {x,y,z,nu,skin}=model
 pending={id:++serial,drive:drive(net,settings()),config:settings(),model:{x,y,z,nu,skin}}
 send();refresh()
}
function plot(){
 const canvas=$('trace'),W=canvas.clientWidth*2,H=canvas.clientHeight*2
 if(canvas.width!==W||canvas.height!==H){canvas.width=W;canvas.height=H}
 const ctx=canvas.getContext('2d'),recent=rows.slice(-60)
 ctx.clearRect(0,0,W,H)
 for(const dy of [0,.5,1]){
    const y=6+(H-12)*dy
    ctx.strokeStyle='#dce8e4';ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(W,y);ctx.stroke()
 }
 const scale=Math.max(250,...recent.map(v=>Math.max(...v.adc)))
 for(let j=0;j<16;j++){
    ctx.beginPath()
    ctx.strokeStyle='hsl('+(160+j*37)%360+' 60% 38%)'
    ctx.lineWidth=recent.at(-1)?.adc[j]>100?3.5:1.6
    recent.forEach((r,i)=>ctx.lineTo((i+60-recent.length)*(W-3)/59, H-6-r.adc[j]*(H-16)/scale))
    ctx.stroke()
 }
 put('readout','模型估计 · 6 Hz · '+rows.length+' 帧')
 put('lineLabel','ΔADC · 10 秒 · 0–'+scale)
}
function save(){
 if(!rows.length&&last)rows.push({time:performance.now(),...last})
 if(!rows.length)return
 const channels=adc.map((_,i)=>'r'+(Math.floor(i/4)+1)+'c'+(i%4+1))
 const lines=[['elapsed_s','sponge','tip','x_mm','y_mm','tilt_deg','azimuth_deg','axial_N','normal_N','tangent_N','sink_mm','indent_mm','reaction_N','limited',...channels.map(c=>c+'_delta'),...channels.map(c=>c+'_adc12')].join(',')]
 for(const a of rows)lines.push([(a.time-rows[0].time)/1000,a.sponge,a.tip,a.x,a.y,a.tilt,a.azimuth,a.thrust,a.normal,a.shear,a.sink,a.indent,a.react,a.limited,...a.adc,...a.adc.map((v,i)=>clamp(net.baseline[i]-v,0,4095))].map(v=>typeof v==='number'?+v.toFixed(4):v).join(','))
 const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/csv'}));link.download='simulated-tactile-'+Date.now()+'.csv';link.click();setTimeout(()=>URL.revokeObjectURL(link.href),2000)
}
async function main(){
 net=await (await fetch('./virtual.json')).json()
 scene=viewport({place,angle,thrust})
 for(let i=0;i<16;i++){
    const btn=document.createElement('button');btn.id='p'+i
    btn.innerHTML='<small>R'+(1+Math.floor(i/4))+'C'+(1+i%4)+'</small><span>0</span>'
    btn.onclick=()=>place((i%4-1.5)*21.5,(Math.floor(i/4)-1.5)*21.5)
    $('matrix').append(btn)
 }
 for(const k of params)$(k).oninput=k==='force'?()=>thrust(+$(k).value):refresh
 $('tip').onchange=refresh;$('sponge').onchange=()=>choose().catch(stop)
 $('pad').onclick=()=>preset(10.75,-10.75,12,0,0,'C1')
 $('center').onclick=()=>preset(0,0,14,0,0,'A1')
 $('slant').onclick=()=>preset(-10.75,10.75,15,42,310,'B2')
 $('reset').onclick=()=>{preset(-10.75,-10.75,13,24,42,'C1');$('photo').click();$('home').click()}
 $('press').onclick=toggle
 document.addEventListener('keydown',e=>{if(e.code==='Space'&&!e.repeat&&!['BUTTON','SELECT'].includes(e.target.tagName)){e.preventDefault();toggle()}})
 for(const k of ['delta','raw'])$(k).onclick=()=>{raw=k==='raw';$('raw').classList.toggle('on',raw);$('delta').classList.toggle('on',!raw);cells()}
 $('clear').onclick=()=>{rows.length=0;plot()};$('export').onclick=save
 const m=net.metrics
 put('validation','用 '+m.train.toLocaleString()+' 个实测加载时刻训练。8 组留出位置上，使用估计下陷时全部通道 MAE 为 '+m.estimated.mae.toFixed(1)+' ADC，实测变化超过 100 的通道为 '+m.estimated.active_mae.toFixed(1)+' ADC。此评估仅含法向标注，未覆盖交互仿真的全部误差。')
 await choose()
 setInterval(()=>{if(last&&!document.hidden){rows.push({time:performance.now(),...last});if(rows.length>3600)rows.shift();plot()}},1000/6)
}
main().catch(stop)
