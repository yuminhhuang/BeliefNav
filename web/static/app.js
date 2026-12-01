const $=id=>document.getElementById(id);
let selected=null,state=null,follow=true,view=0,searchTimer=null,lastSignature="";
const fmt=v=>Number.isFinite(v)?v.toFixed(4):"—";
async function api(path,body){
 const options=body===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)};
 const response=await fetch("/api/"+path,options);const data=await response.json();
 if(!response.ok)throw Error(data.error||response.statusText);
 return data;
}
function error(e){$("message").textContent=e.message;$("status-light").className="error";}
async function episodes(){
 const data=await api("episodes?q="+encodeURIComponent($("search").value));
 $("count").textContent=data.episodes.length+" / "+data.total;
 $("episodes").replaceChildren(...data.episodes.map(ep=>{
  const button=document.createElement("button");button.className="episode"+(selected?.episode_id===ep.episode_id?" active":"");
  const b=document.createElement("b");b.textContent="Episode "+ep.episode_id;
  const small=document.createElement("small");small.textContent=ep.scene;
  const p=document.createElement("p");p.textContent=ep.instruction;button.append(b,small,p);
  button.onclick=()=>{selected=ep;$("episode-label").textContent="EPISODE "+ep.episode_id+" / "+ep.scene;$("instruction").textContent=ep.instruction;$("new").disabled=state?.status==="running";episodes().catch(error);};
  return button;
 }));
}
function current(){
 const steps=state?.run?.trace?.high_level_trace||[];
 if(follow&&state?.live?.step)return state.live.step;
 return steps[view]||state?.live?.step||null;
}
function audit(title,subtitle,value){
 const d=document.createElement("details"),s=document.createElement("summary"),name=document.createElement("b"),tag=document.createElement("span"),pre=document.createElement("pre");
 name.textContent=title;tag.textContent=subtitle||"";
 s.append(name,tag);pre.textContent=JSON.stringify(value,null,2);d.append(s);
 const answer=value?.choice_answer;
 if(answer){const bars=document.createElement("div");bars.className="probabilities";
  for(const [key,p] of Object.entries(answer.probabilities)){const row=document.createElement("div"),label=document.createElement("span"),bar=document.createElement("meter"),score=document.createElement("b");
   label.textContent=key;bar.min=0;bar.max=1;bar.value=p;score.textContent=fmt(p);row.append(label,bar,score);bars.append(row);}d.append(bars);}
 if(value?.contact_sheet_url){const img=document.createElement("img");img.src=value.contact_sheet_url;img.className="evidence-image";img.alt=title+" image submitted for review";img.loading="lazy";d.append(img);}
 for(const ray of value?.qj_context?.ray_descriptions||[]){
  if(ray.rendered_image_url){const img=document.createElement("img");img.src=ray.rendered_image_url;img.className="evidence-image";img.alt="Candidate ray observation";img.loading="lazy";d.append(img);}
 }
 d.append(pre);return d;
}
function drawMap(step){
 const canvas=$("map"),rect=canvas.getBoundingClientRect(),ratio=devicePixelRatio||1;
 canvas.width=Math.round(rect.width*ratio);canvas.height=Math.round(rect.height*ratio);
 const ctx=canvas.getContext("2d");ctx.scale(ratio,ratio);const w=rect.width,h=rect.height;ctx.clearRect(0,0,w,h);
 ctx.strokeStyle="#20313b";ctx.lineWidth=.5;
 for(let x=18;x<w;x+=26){ctx.beginPath();ctx.moveTo(x,0);ctx.lineTo(x,h);ctx.stroke();}
 for(let y=16;y<h;y+=26){ctx.beginPath();ctx.moveTo(0,y);ctx.lineTo(w,y);ctx.stroke();}
 if(!step?.topology_snapshot)return;
 const graph=step.topology_snapshot,nodes=graph.nodes.filter(n=>n.position),map=new Map(nodes.map(n=>[n.vp,n]));
 const trace=state.run.trace.high_level_trace.filter(s=>s.high_level_step<=step.high_level_step);
 let path=trace.flatMap(s=>s.low_level_segment_positions||[]);
 if(step.low_level_segment_positions&&!trace.some(s=>s.high_level_step===step.high_level_step))path=path.concat(step.low_level_segment_positions);
 const points=nodes.map(n=>n.position).concat(path);if(!points.length)return;
 let xs=points.map(p=>p[0]),zs=points.map(p=>p[2]),minX=Math.min(...xs),maxX=Math.max(...xs),minZ=Math.min(...zs),maxZ=Math.max(...zs);
 const scale=Math.min((w-70)/Math.max(maxX-minX,2),(h-65)/Math.max(maxZ-minZ,2));
 const pos=p=>[w/2+(p[0]-(minX+maxX)/2)*scale,h/2+(p[2]-(minZ+maxZ)/2)*scale];
 const line=(a,b,color,width=1)=>{ctx.strokeStyle=color;ctx.lineWidth=width;ctx.beginPath();ctx.moveTo(...pos(a));ctx.lineTo(...pos(b));ctx.stroke();};
 for(const e of graph.edges){if(map.has(e.source)&&map.has(e.target))line(map.get(e.source).position,map.get(e.target).position,e.kind==="frontier"?"#36556d":"#455b68");}
 for(let i=1;i<path.length;i++)line(path[i-1],path[i],"#6bd7b0",2);
 const chosen=graph.candidate_selection?.selected_vp;
 for(const n of nodes){const [x,y]=pos(n.position);ctx.fillStyle=n.vp===chosen?"#6bd7b0":n.kind==="frontier"?"#68aadd":"#7b8f9a";ctx.beginPath();ctx.arc(x,y,n.current?6:4,0,Math.PI*2);ctx.fill();ctx.fillStyle="#b0c4d0";ctx.font="10px system-ui";ctx.fillText(n.vp,x+7,y-5);}
 if(path.length){const [x,y]=pos(path.at(-1));ctx.strokeStyle="#6bd7b0";ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,9,0,Math.PI*2);ctx.stroke();}
}
function render(){
 const running=state?.status==="running",run=state?.run,steps=run?.trace?.high_level_trace||[];
 $("message").textContent=state?.message||"Ready";$("status-light").className=state?.status||"";
 $("new").disabled=!selected||running;
 for(const button of document.querySelectorAll(".episode"))button.disabled=running;
 for(const id of ["play","step","preview"])$(id).disabled=!run||running||state.status==="complete";
 $("pause").disabled=!running;$("rewind").disabled=!run||running||!steps.length||view>=steps.length;
 const step=current();$("timeline").max=Math.max(0,steps.length-1);
 if(follow&&step)view=step.high_level_step;$("timeline").value=Math.min(view,Math.max(0,steps.length-1));
 $("step-label").textContent=step?"H "+step.high_level_step:"H —";$("frame-label").textContent=follow?"LIVE":"HISTORY";
 const frame=follow?state?.live?.frame_url:step?.result_frame_url||step?.model_input_frame_url;
 $("frame").hidden=!frame;$("empty-frame").hidden=!!frame;
 if(frame&&$("frame").getAttribute("src")!==frame)$("frame").src=frame;
 if(!step){drawMap(null);lastSignature="";$("cameras").replaceChildren();$("scores").replaceChildren();$("evidence").replaceChildren();$("decision").textContent="";return;}
 const graph=step.topology_snapshot,pipe=graph?.node_score_pipeline,robot=pipe?.probabilistic_robot,choice=step.direction_suffix?.choice_review;
 $("motion").textContent=(step.executed_action||"preview")+" · "+(step.low_level_actions?.length||0)+" low-level actions · "+(step.collisions_added||0)+" collisions";
 $("decision").textContent=graph?.candidate_selection?.stop?"STOP":graph?.candidate_selection?.selected_vp||"";
 const signature=[run.id,step.high_level_step,pipe?.phase,robot?.state_digest,choice?.request_hash,graph?.candidate_selection?.selected_vp,follow?state.pending?.revision:null].join("|");
 if(signature!==lastSignature){
  lastSignature=signature;
  $("cameras").replaceChildren(...(choice?.views||[]).map(f=>{
   const card=document.createElement("div");card.className="camera";const img=document.createElement("img");img.src=f.url;img.alt="Camera "+f.camera_id+" "+f.direction;img.loading="lazy";
   const label=document.createElement("div"),name=document.createElement("span"),score=document.createElement("b");name.textContent=f.camera_id+" · "+f.direction;score.textContent=fmt(choice.choice_answer.probabilities[f.camera_id]);label.append(name,score);card.append(img,label);
   card.onclick=()=>{$("large-image").src=f.url;$("image-dialog").showModal();};return card;
  }));
  $("scores").replaceChildren(...(graph?.nodes||[]).filter(n=>n.kind==="frontier").map(n=>{
   const tr=document.createElement("tr"),chosen=n.vp===graph.candidate_selection?.selected_vp;if(chosen)tr.className="selected";
   [n.vp,fmt(n.probability),fmt(n.view_selection?.score),fmt(n.observed_selection?.score),chosen?"✓":""].forEach(v=>{const td=document.createElement("td");td.textContent=v;tr.append(td);});return tr;
  }));
  const evidence=[];
  if(choice?.stage_choice)evidence.push(audit("01 Stage hypothesis",choice.stage_choice.choice_answer?.choice,choice.stage_choice));
  if(choice)evidence.push(audit("02 Twelve-camera views",choice.choice_answer?.choice,choice));
  if(pipe?.fork_choice)evidence.push(audit("03 Original fork",pipe.fork_choice.choice_answer?.choice,pipe.fork_choice));
  if(robot?.fork_estimation)evidence.push(audit("04 Live routes",robot.fork_estimation.status,robot.fork_estimation.audit||robot.fork_estimation));
  for(const [h,a] of Object.entries(pipe?.observed_choices||{}))evidence.push(audit("Reassessment · H"+h,a.memory_reuse?"Memory reuse":"Current evidence",a));
  if(robot?.verification)evidence.push(audit("05 Local GMM disambiguation",robot.verification.status,robot.verification));
  if(robot?.fork_estimation?.state_estimation)evidence.push(audit("06 Joint state estimation",robot.fork_estimation.state_estimation.status,robot.fork_estimation.state_estimation));
  if(follow&&state.pending?.step===step.high_level_step){
   const labels={stage:"01 Stage hypothesis",camera:"02 Twelve-camera views",fork_location:"03 Original fork",qj_fork:"04 Live routes",qj_verify:"05 Disambiguation observation",verification:"05 Local GMM disambiguation",joint_state:"06 Joint state estimation"};
   for(const [role,a] of Object.entries(state.pending.audits)){
    const title=labels[role]||(role.startsWith("observed_")?"Reassessment · H"+role.split("_")[1]:role);
    if(!evidence.some(d=>d.querySelector("b").textContent===title))evidence.push(audit(title,a.status||a.choice_answer?.choice,a));
   }
  }
  $("evidence").replaceChildren(...evidence);
 }
 drawMap(step);
}
async function action(name,body={}){
 try{state=await api(name,body);follow=true;lastSignature="";render();}catch(e){error(e);}
}
$("search").oninput=()=>{clearTimeout(searchTimer);searchTimer=setTimeout(()=>episodes().catch(error),200);};
$("new").onclick=()=>action("run",{episode_id:selected.episode_id});
for(const id of ["play","step","preview","pause"])$(id).onclick=()=>action(id);
$("rewind").onclick=()=>action("rewind",{step:current()?.high_level_step||0});
$("timeline").oninput=()=>{follow=false;view=Number($("timeline").value);lastSignature="";render();};
$("follow").onclick=()=>{follow=true;lastSignature="";render();};
$("close-dialog").onclick=()=>$("image-dialog").close();
window.addEventListener("resize",()=>drawMap(current()));
async function poll(){try{state=await api("state");render();}catch(e){error(e);}setTimeout(poll,1000);}
episodes().catch(error);poll();
