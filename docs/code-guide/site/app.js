'use strict';
const $ = s => document.querySelector(s);
const C = window.GUIDE_CONTENT, S = window.GUIDE_SNAPSHOT;
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
$('#version').textContent = `源码 ${S.commit.slice(0,7)}`;
if(S.commit !== S.narrativeCommit) $('#version').textContent += ' · 导读待复核';
$('#print').onclick=()=>window.print();
let selected='runner', layer='全部';
function selectModule(id, scroll=false){
 const m=C.modules.find(m=>m.id===id); if(!m)return;
 selected=id;
 $('#module-detail').innerHTML=`<div class="eyebrow">${esc(m.layer)}</div><h3>${esc(m.title)}</h3><code>${esc(m.path)}:${m.line}</code><p>${esc(m.summary)}</p><div class="flow-pair"><div><b>输入</b><p>${esc(m.input)}</p></div><div><b>输出</b><p>${esc(m.output)}</p></div></div>${m.detail.map(p=>`<p>${esc(p)}</p>`).join('')}<p class="note">阅读提醒：${esc(m.pitfall)}</p><button data-source="${m.path}" data-line="${m.line}">打开源码 · 第 ${m.line} 行</button><p>接着读：${m.readNext.map(id=>`<button data-module="${id}">${esc(id)}</button>`).join(' ')}</p>`;
 renderModules();if(scroll)$('#modules').scrollIntoView({behavior:'smooth'});
}
function renderModules(){
 const q=$('#search').value.trim().toLowerCase();
 const ms=C.modules.filter(m=>(layer==='全部'||m.layer===layer)&&JSON.stringify(m).toLowerCase().includes(q));
 $('#module-list').innerHTML=ms.map(m=>`<button data-module="${m.id}" aria-pressed="${m.id===selected}" class="${m.id===selected?'active':''}"><small>${esc(m.layer)}</small><b>${esc(m.title)}</b><small>${esc(m.path)}</small></button>`).join('')||'<p class="empty">没有匹配模块，试试其他关键词。</p>';
}
$('#filters').innerHTML=['全部',...new Set(C.modules.map(m=>m.layer))].map(l=>`<button data-layer="${l}" aria-pressed="${l===layer}" class="${l===layer?'active':''}">${l}</button>`).join('');
$('#search').oninput=renderModules;
let sourceReturn;
function openSource(path,line){
 const code=S.sources[path]; if(code===undefined)return;
 sourceReturn=document.activeElement;
 $('#source-title').textContent=path;$('#source-meta').textContent=`离线源码快照 ${S.commit.slice(0,7)} · 定位第 ${line} 行 · 按 Esc 关闭`;
 $('#source-code').innerHTML=code.split('\n').map((s,i)=>`<div class="code-line ${i+1>=line&&i+1<line+8?'target':''}" id="line-${i+1}"><span class="line-no">${i+1}</span><span>${esc(s)}</span></div>`).join('');
 $('#source-dialog').showModal();requestAnimationFrame(()=>$('#line-'+line)?.scrollIntoView({block:'center'}));
}
$('#source-close').onclick=()=>$('#source-dialog').close();
$('#source-dialog').addEventListener('close',()=>sourceReturn?.focus({preventScroll:true}));
document.addEventListener('click',e=>{
 const b=e.target.closest('button');if(!b)return;
 if(b.dataset.module)selectModule(b.dataset.module,!b.closest('#modules'));
 if(b.dataset.source)openSource(b.dataset.source,Number(b.dataset.line));
 if(b.dataset.layer){layer=b.dataset.layer;$('#filters').querySelectorAll('button').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b));});renderModules();}
});
selectModule(selected);
const steps=[
 ['取指令','stream.update(t)','取当前时刻已到达的指令帧。50 Hz 源数据在多个控制拍里可能返回同一帧；不能用下一帧插值预览未来。',228],
 ['手部参考','reference.step','由当前目标与上一拍滤波状态，递推位置、速度、加速度和姿态。即使没有新指令，也继续更新。',229],
 ['状态估计','plant.state()','获得估计的 RobotState。仿真先提取关节与 IMU 量，再使用和真机相同的固定双脚估计器。',230],
 ['姿态参考','posture.step','平滑骨盆高度与躯干前倾；用当前手部参考加速度生成 APA 质心偏置，并投影到支撑区域。',231],
 ['求解力矩','controller.step','更新 WBC 私有模型状态，构建任务与约束，求解身体关节力矩。control_every 可跳过部分求解拍并保持输出。',232],
 ['施加控制','plant.apply(tau)','仿真把力矩反解为位置伺服目标；真机经过安全监督后通过低层接口下发。两种执行路径存在物理差异。',124],
 ['记录日志','log + telemetry','记录这一拍的指令、参考、估计状态、求解状态和输出。仿真真值放到 *_true 字段，供评估使用。',131],
 ['推进时间','plant.step()','仿真调用物理步进；真机 Plant 按控制周期等待。随后进入下一拍。',193]
];
let step=0;
function renderStep(){
 $('#steps').innerHTML=steps.map((s,i)=>`<button data-step="${i}" class="${i===step?'active':''}" aria-pressed="${i===step}">${s[0]}<span>${i+1} / 8</span></button>`).join('');
 const s=steps[step];$('#step-detail').innerHTML=`<h3>${s[0]} <code>${s[1]}</code></h3><p>${s[2]}</p><button data-source="src/g1_wbc/runner.py" data-line="${s[3]}">查看此步源码</button>`;
 $('#step-prev').disabled=step===0;$('#step-next').textContent=step===7?'回到第一步':'下一步';
}
$('#steps').onclick=e=>{const b=e.target.closest('[data-step]');if(b){step=Number(b.dataset.step);renderStep();}};
$('#step-prev').onclick=()=>{step=Math.max(0,step-1);renderStep();};$('#step-next').onclick=()=>{step=(step+1)%8;renderStep();};renderStep();
let samples=[],timer=null;
function calculate(){
 const omega=Number($('#omega').value),branch=Number($('#branch').value);$('#omega-value').textContent=omega;
 let p=0,v=0; samples=[];
 for(let i=0;i<=500;i++){
  const frame=Math.floor(i/10),cmdTime=frame*.02;
  const target=frame<5?0:frame<25?.12:branch*.24;
  const a=Math.max(-30,Math.min(30,omega*omega*(target-p)-2*omega*v));v+=a*.002;p+=v*.002;
  samples.push({t:i*.002,p,v,a,target,cmdTime});
 }
 renderChart();
}
function renderChart(){
 const idx=Number($('#time').value),s=samples[idx],x=t=>65+t*805,y=p=>140-p*400;
 const path=key=>samples.slice(0,idx+1).map((s,i)=>`${i?'L':'M'}${x(s.t).toFixed(2)},${y(s[key]).toFixed(2)}`).join(' ');
 $('#chart').innerHTML=`${[-.3,0,.3].map(v=>`<path d="M65 ${y(v)} H870" stroke="#2b4350"/><text x="8" y="${y(v)+5}" fill="#a5b8c5" font-size="14">${v.toFixed(1)} m</text>`).join('')}${[0,.25,.5,.75,1].map(t=>`<text x="${x(t)-12}" y="270" fill="#a5b8c5" font-size="14">${t}s</text>`).join('')}<path d="M${x(.5)} 15 V245" stroke="#8194a2" stroke-dasharray="5 5"/><path d="${path('target')}" fill="none" stroke="#ffbd82" stroke-width="3"/><path d="${path('p')}" fill="none" stroke="#68dfb7" stroke-width="3"/><path d="M${x(s.t)} 15 V245" stroke="#deeaf0" opacity=".5"/><circle cx="${x(s.t)}" cy="${y(s.p)}" r="5" fill="#68dfb7"/>`;
 $('#time-value').textContent=s.t.toFixed(3)+' s';$('#lab-readout').textContent=`帧龄 ${Math.round((s.t-s.cmdTime)*1000)} ms · 参考 ${s.p.toFixed(3)} m · 加速度 ${s.a.toFixed(2)} m/s²`;
}
function stop(){clearInterval(timer);timer=null;$('#play').textContent='播放';}
$('#omega').oninput=calculate;$('#branch').onchange=calculate;$('#time').oninput=renderChart;
$('#play').onclick=()=>{if(timer){stop();return;}if(+$('#time').value===500)$('#time').value=0;$('#play').textContent='暂停';timer=setInterval(()=>{$('#time').value=Math.min(500,+$('#time').value+2);renderChart();if(+$('#time').value===500)stop();},20);};
$('#restart').onclick=()=>{stop();$('#time').value=0;renderChart();};calculate();
const vars=[['q̈','35','加速度','包含 6 个浮基自由度与 29 个身体关节。基座没有直接驱动器，需要通过关节力矩与地面接触共同实现运动。'],['f','24','接触力','每脚 4 个接触球，共 8 点，每点三维力。摩擦锥与法向力约束使它们满足接触模型。'],['τ','29','关节力矩','这是控制器最终取出的身体关节输出，单位 N·m。不是将 QP 的全部 112 维变量发送给电机。'],['s','24','接触松弛','每个三维接触约束对应三维松弛。高惩罚权重鼓励小松弛，但允许在冲突中维持可解性；单位 m/s²。']];
function qp(i){$('#qp-vars').innerHTML=vars.map((v,k)=>`<button data-qp="${k}" class="${k===i?'active':''}" aria-pressed="${k===i}"><b>${v[0]} (${v[1]})</b>${v[2]}</button>`).join('');$('#qp-detail').innerHTML=`<h3>${vars[i][2]}</h3><p>${vars[i][3]}</p>`;}
$('#qp-vars').onclick=e=>{const b=e.target.closest('[data-qp]');if(b)qp(+b.dataset.qp);};qp(0);
const m=S.metrics;
$('#metrics').innerHTML=[['世界系目标误差',m.hand_pos_err_world_mm.rmse,'实际手位与指令目标在世界坐标系内比较。'],['因果参考误差',m.hand_pos_err_ref_mm.rmse,'实际手位与经过滤波的因果参考比较，目标不同，数值不可混用。'],['body 口径误差',m.hand_pos_err_body_mm.rmse,'实际转到当前骨盆系，目标按初始骨盆位置对齐，包含骨盆姿态变化影响。']].map(([n,v,d])=>`<div class="metric-row"><span>${n}</span><div class="bar"><i style="width:${v/180*100}%"></i></div><b>${v.toFixed(1)} mm</b></div><p class="note">${d}</p>`).join('');
$('#balance').textContent=`该存档的 QP 失败次数 ${m.controller.qp_failures}，CoM 最小裕度 ${m.balance.margin_min_mm.toFixed(1)} mm；足端漂移指标 ${m.balance.foot_drift_max_mm.toFixed(1)} mm（双脚拼接向量范数）。最小关节限位余量 ${m.torque.joint_limit_min_margin_deg.toFixed(2)}°，已出现越限。求解 p95 为 ${m.controller.solve_time_p95_ms.toFixed(2)} ms，超过 2 ms 仿真步长。`;
let learned=[];try{const saved=JSON.parse(localStorage.getItem('g1-guide-read')||'[]');if(Array.isArray(saved))learned=saved;}catch{}
const route=['bench','pipeline','runner','streams','reference','observation','wbc','plant','metrics'];
function progress(){$('#progress').textContent=`已读 ${route.filter(id=>learned.includes(id)).length} / ${route.length} 个核心模块（进度保存在当前浏览器）`;}
$('#reading').innerHTML=route.map(id=>`<label><input type="checkbox" value="${id}" ${learned.includes(id)?'checked':''}> ${id}</label>`).join('');
$('#reading').onchange=e=>{learned=[...$('#reading').querySelectorAll(':checked')].map(x=>x.value);try{localStorage.setItem('g1-guide-read',JSON.stringify(learned));}catch{}progress();};progress();
function glossary(){const q=$('#glossary-search').value.toLowerCase();$('#glossary').innerHTML=C.glossary.filter(g=>(g.term+g.meaning).toLowerCase().includes(q)).map(g=>`<details><summary>${esc(g.term)}</summary><p>${esc(g.meaning)}</p></details>`).join('')||'<p>没有匹配术语。</p>';}
$('#glossary-search').oninput=glossary;glossary();
$('#quiz').innerHTML=C.quiz.map((q,i)=>`<article class="question"><h3>${i+1}. ${esc(q.question)}</h3>${q.options.map((o,j)=>`<button data-question="${i}" data-option="${j}">${esc(o)}</button>`).join('')}<p id="answer-${i}" class="answer" aria-live="polite"></p></article>`).join('');
$('#quiz').onclick=e=>{const b=e.target.closest('[data-question]');if(!b)return;const i=+b.dataset.question,q=C.quiz[i];$('#answer-'+i).textContent=(+b.dataset.option===q.answer?'回答正确。':'再想一想。')+q.explanation;};
