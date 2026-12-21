const $=id=>document.getElementById(id)
const write=(id,v)=>$(id).textContent=v
const fmt=(x,n=2)=>Number(x).toFixed(n)
const pct=x=>fmt(x*100,1)+'%'
const get=async(path,bin=false)=>{
 const r=await fetch(path)
 if(!r.ok)throw new Error(path)
 return bin?r.arrayBuffer():r.json()
}
const labels={flat:'无形变参考',pilot04:'Pilot 04 · 旧版',single8:'单帧 CNN · 64',time4:'时序 CNN · 16',time8:'时序 CNN · 64',time12:'时序 CNN · 144',shared8:'共享核 · 64',joint:'共享核 + 力学微调'}
const physical={pilot04:'旧网络 + 旧材料',refit:'旧网络 + 新材料',prior:'入选网络 + 旧材料',selected:'入选网络 + 新材料',temporal8:'时序 64 + 新材料',temporal12:'时序 144 + 新材料',assisted:'入选网络 + 新材料 + 实测力',depth:'深度驱动 + 新材料'}
let data,trace,selected,trial,model,frame=0,row=22,observed,estimate,timer,version=0
const isValid=v=>Number.isFinite(v)&&v>-3000
const dColor=['#eff6f2','#79d2bd','#14796c','#f0b966','#a33727'],eColor=['#fff7ec','#f5b661','#ed6b41','#96293d']
function palette(colors){
 const rgb=colors.map(c=>c.slice(1).match(/../g).map(n=>parseInt(n,16)))
 return Array.from({length:256},(_,i)=>{
    const k=i/255*(rgb.length-1),j=Math.min(Math.floor(k),rgb.length-2)
    return 'rgb('+rgb[j].map((v,n)=>Math.round(v+(rgb[j+1][n]-v)*(k-j))).join(',')+')'
 })
}
const drop=palette(dColor),err=palette(eColor)
function map(id,a,max,colors){
 const c=$(id).getContext('2d')
 for(let i=0;i<2025;i++){
   const x=(i%45)*10,y=Math.floor(i/45)*10
   c.fillStyle=isValid(a[i])?colors[Math.min(255,Math.max(0,Math.round(255*a[i]/max)))]:((x+y)%20?'#cbd5d1':'#c3ceca')
   c.fillRect(x,y,10,10)
 }
 c.strokeStyle='#153238';c.lineWidth=2;c.setLineDash([7,5])
 c.beginPath();c.moveTo(0,row*10+5);c.lineTo(450,row*10+5);c.stroke()
}
function chart(id,lines,max,marker=null){
 const elem=$(id),ctx=elem.getContext('2d'),W=elem.width=2*elem.clientWidth,H=elem.height=2*elem.clientHeight
 const x=(i,n)=>44+(W-55)*i/(n-1)
 const y=t=>id==='curve'?16+(H-38)*t/max:H-16-(H-38)*t/max
 for(const t of [0,max/2,max]){
   ctx.font='19px monospace';ctx.fillStyle='#56716b';ctx.fillText(t,2,y(t)+6)
   ctx.strokeStyle='#d1dfda';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(44,y(t));ctx.lineTo(W-6,y(t));ctx.stroke()
 }
 for(const [values,col] of lines){
   ctx.beginPath();ctx.strokeStyle=col;ctx.lineWidth=id==='curve'?4:3;let on=false
   values.forEach((t,i)=>{
      if(!isValid(t)||t===-999){on=false;return}
      if(on)ctx.lineTo(x(i,values.length),y(t))
      else ctx.moveTo(x(i,values.length),y(t))
      on=true
   })
   ctx.stroke()
 }
 if(marker!==null){const offset=x(marker,lines[0][0].length);ctx.strokeStyle='#d45c27';ctx.beginPath();ctx.moveTo(offset,0);ctx.lineTo(offset,H);ctx.stroke()}
}
function draw(){
 if(!estimate||!observed)return
 const a=observed.slice(frame*2025,(frame+1)*2025).map(v=>v===-32768?NaN:v/10)
 const b=estimate.slice(frame*2025,(frame+1)*2025).map(v=>v/10)
 const e=b.map((v,i)=>Math.abs(v-a[i])),ok=e.filter(isValid)
 map('gt',a,20,drop);map('pred',b,20,drop);map('diff',e,5,err)
 write('coverage',pct(ok.length/2025));write('peak','峰值 '+fmt(Math.max(...b),1)+' mm')
 write('mae','MAE '+fmt(ok.reduce((s,v)=>s+v,0)/ok.length)+' mm')
 const sub=v=>v.slice(row*45,(row+1)*45)
 chart('curve',[[sub(a),'#058575'],[sub(b),'#ca5821']],24)
 write('section','Y = '+(row*2-44)+' mm')
 const r=trace[trial],f=r.force[frame]
 write('frame',fmt(r.t[frame],1)+' s · '+(f===-999?'无力标签':fmt(f,1)+' N'))
 write('loc','中心 ('+data.sessions[trial].xy.join(', ')+') mm · 帧 '+r.ids[frame])
 chart('force',[[r.force,'#148273']],40,frame)
 $('seek').value=frame
}
function stop(){clearInterval(timer);timer=null;write('play','▶ 播放')}
function refresh(){
 const scope=$('scope').value,m=data.models[model],g=m[scope]
 const key=data.models[selected][scope]
 const card=(label,value,unit)=>'<div><span>'+label+'</span><b>'+value+'</b><em>'+unit+'</em></div>'
 $('kpis').innerHTML=card('已处理深度图','579,471','张')+card('入选模型 · 可见区 MAE',fmt(key.visible,3),'mm')+card('入选模型 · 加载 MAE',fmt(key.loaded,3),'mm')+card('入选模型 · 凹陷 MAE',fmt(key.dent,3),'mm')
 const tr=(name,c,k,which)=>'<tr class="pick '+(k===which?'active ':'')+(k===selected?'selected':'')+'" data-key="'+k+'"><td>'+name+(k===selected?' · 已选':'')+'</td><td>'+(which===model?fmt(c.visible,3):c.n)+'</td><td>'+fmt(c.loaded,3)+'</td><td>'+fmt(c.dent,3)+'</td><td>'+fmt(c.p90,3)+'</td><td>'+pct(c.below)+'</td></tr>'
 $('scores').innerHTML=Object.keys(labels).map(k=>tr(labels[k],data.models[k][scope],k,model)).join('')
 $('sessions').innerHTML=Object.entries(m.sessions).map(([n,c])=>tr(n,c,n,trial)).join('')
 write('summary','本组全时段 · '+labels[model]+'。可见区 '+fmt(m.sessions[trial].visible)+' mm，凹陷区 '+fmt(m.sessions[trial].dent)+' mm。')
 write('seeds',m.seeds.length>1?'各随机种子的位置等权凹陷 MAE 为 '+m.seeds.map(r=>fmt(r.dent,3)).join('、')+' mm。主表先平均三个种子的预测，再计分。':'此参考方案没有多种子结果。')
 write('choice','验证集选用「'+labels[selected]+'」。共享核把每个电极的历史响应映射到局部影响范围。物理微调未降低验证集综合误差。测试中，位置等权凹陷误差最低的是时序 64，合并格点最低的是时序 144。')
}
async function change(reset=true){
 stop()
 const token=++version
 trial=$('trial').value;model=$('model').value
 const r=trace[trial]
 estimate=null
 const [a,b]=await Promise.all([get(trial+'.depth',true),model==='flat'?null:get(trial+'-'+model+'.raw',true)])
 if(token!==version)return
 observed=Float32Array.from(new Int16Array(a))
 estimate=b?Float32Array.from(new Uint8Array(b)):new Float32Array(observed.length)
 if(estimate.length!==r.ids.length*2025||observed.length!==estimate.length)throw Error('帧数不一致')
 if(reset){frame=r.peak;row=Math.max(0,Math.min(44,Math.round(data.sessions[trial].xy[1]/2+22)))}
 $('seek').max=r.ids.length-1
 refresh();draw()
}
function details(){
 const scores=data.physics
 const measured=data.body.reduce((s,r)=>s+r.measured,0)/data.body.length
 $('mechanics').innerHTML=Object.entries(physical).map(([k,label])=>'<tr class="'+(k==='selected'?'active':'')+'"><td>'+label+'</td>'+['outer','edge','inward','reaction'].map(j=>'<td>'+fmt(scores[k][j],3)+'</td>').join('')+'</tr>').join('')
 write('edge','深度轮廓观测的平均内收为 '+fmt(measured,3)+' mm。新材料与入选网络组合为 '+fmt(scores.selected.inward,3)+' mm。当前模型仍低估向内弯曲，尤其需要检查支撑和贴膜约束。')
 $('materials').innerHTML=Object.entries(data.fit).map(([k,d])=>'<div><b>海绵 '+k+'</b>　'+d.train.length+' 组标定<br><span>E* '+fmt(1000*d.chosen.E,2)+' kPa　ν* '+fmt(d.chosen.nu)+'　h '+d.chosen.skin+' mm</span></div>').join('')
 write('bodyNote','对 '+data.body.length+' 组留出记录抽取 '+data.body.reduce((s,r)=>s+r.frames,0)+' 个加载时刻。下表为各组等权结果，h 为等效抗拉参数。')
 const v=Object.values(data.sessions)
 const count=key=>v.reduce((s,r)=>s+r[key],0).toLocaleString()
 const n=part=>v.filter(r=>r.part===part).reduce((s,r)=>s+r.learn,0).toLocaleString()
 write('qc',v.length+' 组共 '+count('images')+' 张深度图。'+count('synced')+' 张通过时间差 ≤ 40 ms 检查。至少两路一致才计入监督。排除 2 组试压与 4 组配准仅有一台相机支持的记录。训练 '+n('train')+' 帧，验证 '+n('val')+' 帧，测试 '+n('test')+' 帧。')
}
async function main(){
 [data,trace]=await Promise.all([get('report.json'),get('traces.json')])
 selected=data.selection.selected
 for(const n in trace)$('trial').add(new Option(n,n))
 for(const [k,label] of Object.entries(labels))$('model').add(new Option(label,k))
 $('trial').value='B_A1_r2-right';$('model').value=selected
 $('trial').onchange=()=>change();$('model').onchange=()=>change(false)
 $('scope').onchange=refresh
 for(const id of ['scores','sessions'])$(id).onclick=e=>{
   const k=e.target.closest('tr')?.dataset.key
   if(!k)return
   $(id==='scores'?'model':'trial').value=k;change(id!=='scores')
   $('explorer').scrollIntoView({behavior:'smooth'})
 }
 $('seek').oninput=()=>{stop();frame=+$('seek').value;draw()}
 $('play').onclick=()=>{
   if(timer)return stop()
   write('play','Ⅱ 暂停')
   timer=setInterval(()=>{frame=(frame+1)%trace[trial].ids.length;draw()},230)
 }
 $('max').onclick=()=>{stop();frame=trace[trial].peak;draw()}
 $('force').onclick=e=>{
   stop();frame=Math.max(0,Math.min(+$('seek').max,Math.round((e.offsetX-22)/($('force').clientWidth-27.5)*$('seek').max)));draw()
 }
 for(const id of ['gt','pred','diff'])$(id).onpointermove=e=>{row=Math.min(44,Math.max(0,Math.floor(e.offsetY*45/$(id).clientHeight)));draw()}
 window.addEventListener('resize',draw)
 details();await change()
}
window.addEventListener('unhandledrejection',e=>write('error',e.reason.message))
main().catch(e=>write('error',e.message))
