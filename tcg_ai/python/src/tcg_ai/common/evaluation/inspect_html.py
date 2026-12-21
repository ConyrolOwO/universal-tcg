# ruff: noqa: E501
"""V4 冻结帧的离线可视化页面模板。"""

HTML = r"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>V4 单帧透视器</title>
<style>
:root{color-scheme:light;font:15px/1.55 system-ui,sans-serif;color:#172a34;background:#f4f6f5}
*{box-sizing:border-box}body{margin:0 auto;padding:20px;max-width:1500px}h1,h2,h3,p{margin:0 0 .6em}
h1{font:650 1.8rem/1.2 system-ui}h2{font-size:1.1rem}h3{font-size:1rem}small,.muted{color:#516075}
header,section{padding:18px;background:#fff;border:1px solid #cdd8da;border-radius:8px;margin-bottom:12px}
nav,.controls{display:flex;flex-wrap:wrap;align-items:end;gap:12px}label{font-size:.85rem;display:grid;gap:3px}
select,button{font:inherit;padding:4px 7px;max-width:100%;background:white;border:1px solid #a7b4ba;border-radius:4px}
.grid{display:grid;grid-template-columns:minmax(280px,1fr) minmax(350px,1.6fr);gap:12px}
@media(max-width:800px){.grid{grid-template-columns:1fr}body{padding:8px}}
table{border-collapse:collapse;width:100%;font-size:.81rem}th,td{text-align:left;padding:4px 7px;border-bottom:1px solid #e0e6e7}
td.num{font:12px ui-monospace,monospace;text-align:right}.scroll{max-height:36em;overflow:auto}
td.heat{padding:4px;text-align:center;font:11px ui-monospace,monospace}.bar{height:5px;min-width:1px;display:block}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.5 ui-monospace,monospace}
details{margin:6px 0}summary{cursor:pointer}#status{color:#284b5b}td button{padding:0;border:none;color:#175c71;text-align:left}
</style>
<header><h1>V4 单帧透视器</h1><nav><label>局面<select id="frame"></select></label><label>实体或公开历史<select id="token"></select></label>
<label>编码页<select id="page"></select></label></nav><p id="status"></p></header>
<div class="grid"><section><h2>实体与图边</h2><p id="title"></p><div id="edges" class="scroll"></div>
<details><summary>原始状态字段</summary><pre id="props"></pre></details></section>
<section><h2>节点读出</h2><div class="controls"><label>视图<select id="mode"></select></label>
<label>编码层<select id="layer"></select></label><label>头<select id="head"></select></label>
<label>方向<select id="direction"></select></label><label>干预指标<select id="stat"></select></label></div>
<p id="explain" class="muted"></p><div id="ranking" class="scroll"></div><details id="gradient"><summary>所选节点的原始梯度向量</summary>
<pre id="vector"></pre></details></section></div>
<section><h2>完整合法动作</h2><p id="leaf"></p><div id="actions"></div><h3>解码交叉注意力</h3>
<div class="controls"><label>动作<select id="action"></select></label><label>解码层<select id="dec"></select></label>
<label>前缀步<select id="step"></select></label><label>解码头<select id="dhead"></select></label></div>
<div id="cross" class="scroll"></div></section>
<section><h2>关系权重</h2><div class="controls"><label>冻结权重<select id="checkpoint"></select></label>
<label>数值<select id="magnitude"><option value="abs">绝对幅度</option><option value="signed">有符号权重</option></select></label></div>
<p class="muted">每格为对应编码层、头及关系位的线性偏置系数。颜色使用两套权重共享的绝对尺度。</p><div class="scroll" id="weights"></div></section>
<script type="application/json" id="data">/*V4_DATA*/</script>
<script>
"use strict";
const data=JSON.parse(document.getElementById("data").textContent),$=i=>document.getElementById(i),count=n=>Array.from({length:n},(_,i)=>i);
let epoch=0,decoded=new WeakMap();
function elem(tag,text){const e=document.createElement(tag);if(text!==undefined)e.textContent=text;return e}
function options(id,items){const e=$(id);e.replaceChildren();for(const [v,t] of items){const o=elem("option",t);o.value=v;e.add(o)}}
function heads(id,n){options(id,[[-1,"Mean"],...count(n).map(i=>[i,"H"+i])])}
function cell(row,t,header=false){const c=elem(header?"th":"td",t);row.append(c);return c}
function table(id,cols){const t=elem("table"),r=t.insertRow();for(const c of cols)cell(r,c,true);$(id).replaceChildren(t);return t}
async function array(blob){if(!decoded.has(blob)){const p=(async()=>{const bytes=Uint8Array.from(atob(blob.zlib_f32le),c=>c.charCodeAt(0));
const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"));return new Float32Array(await new Response(stream).arrayBuffer())})();decoded.set(blob,p)}return decoded.get(blob)}
const f=()=>data.frames[$("frame").value],n=()=>Number($("token").value),p=()=>f().pages[Number($("page").value)];
function ranking(id,ids,values){const t=table(id,["实体","值","相对幅度"]),m=Math.max(1e-9,...values.map(Math.abs));
const rows=ids.map((v,i)=>[v,values[i]]).sort((a,b)=>Math.abs(b[1])-Math.abs(a[1]));
for(const [idx,x] of rows){const r=t.insertRow(),button=elem("button","#"+idx+" "+f().nodes[idx].label);button.onclick=()=>{$("token").value=idx;selectToken()};cell(r,"").append(button);
cell(r,x.toPrecision(5)).className="num";const b=elem("span");b.className="bar";b.style.width=(100*Math.abs(x)/m)+"%";b.style.background=x<0?"#bf5652":"#287f69";cell(r,"").append(b)}}
function weights(){const w=data.weights[$("checkpoint").value],t=table("weights",["层 · 头",...data.relations]);
const m=Math.max(1e-12,...Object.values(data.weights).flat(4).map(Math.abs));
for(const [l,layer] of w.entries())for(const [h,row] of layer.entries()){const r=t.insertRow();cell(r,"L"+l+" H"+h);
for(const x of row){const y=$("magnitude").value==="abs"?Math.abs(x):x,c=cell(r,y.toFixed(3));c.className="heat";
c.style.backgroundColor=(y<0?"rgba(208,83,75,":"rgba(44,153,120,")+(Math.abs(y)/m*.78)+")"}}}
function initFrame(){decoded=new WeakMap();const v=f();options("token",v.nodes.map(z=>[z.id,"#"+z.id+" "+z.label]));
options("page",v.pages.map((pg,i)=>[i,"页 "+(i+1)+" · "+pg.ids.length+" 节点"]));
options("layer",v.pages[0].layers.map((_,i)=>[i,"L"+i]).concat([["roll","Rollout"]]));
heads("head",v.pages[0].layers[0].attention.shape[0]);$("status").textContent="行动方胜率 "+(v.v_pub*100).toFixed(2)+"% · "+v.nodes.length+
" 个节点 · FP32 最大表征误差 "+v.h_max_error.toExponential(2)+" · 价值 logit 误差 "+v.value_logit_error.toExponential(2);
$("leaf").textContent=(v.exhaustive?"完整枚举":"所给候选集内排名")+" · "+v.count+" 条叶路径 · 概率质量 "+v.leaf_mass.toFixed(6)+
(v.contrast_pair?" · 对比完整动作序号 "+v.contrast_pair.join(" vs "):" · 本帧无唯一 Pass 或可对比的响应");
const t=table("actions",["序号","合法动作","概率","联合 log π","前缀符号与 log p"]);v.actions.forEach((a,i)=>{const r=t.insertRow();
for(const v of [a.index,a.name,(100*Math.exp(a.log_pi)).toFixed(2)+"%",a.log_pi.toFixed(5),a.steps.map((s,j)=>s+" "+a.log_p_t[j].toFixed(4)).join(" → ")])cell(r,v)});
options("action",v.actions.map((a,i)=>[i,"#"+a.index+" "+a.name]));initAction();selectToken()}
function initAction(){const a=f().actions[Number($("action").value)];
options("dec",count(a.cross.shape[0]).map(i=>[i,"L"+i]));heads("dhead",a.cross.shape[1]);options("step",a.steps.map((s,i)=>[i,i+" · "+s]));}
function selectToken(){const v=f(),idx=n();const j=v.pages.findIndex(pg=>pg.ids.includes(idx)&&pg.owned[pg.ids.indexOf(idx)]);$("page").value=String(j);refresh()}
function refresh(){draw().catch(err=>{$("status").textContent="读取离线张量失败 · "+err})}
async function draw(){const ver=++epoch,v=f(),idx=n(),pg=p(),node=v.nodes[idx],mode=$("mode").value;
$("title").textContent="#"+idx+" "+node.label+" · "+node.kind+" / "+node.role;$("title").textContent += [node.zones?.join(" / "),node.controllers?.join(" / ")].filter(Boolean).map(z=>" · "+z).join("");
$("props").textContent=JSON.stringify(node.details,null,2);
const et=table("edges",["方向","实体","关系或有序目标"]);function edge(s,t,name){if(s!==idx&&t!==idx)return;
const dest=s===idx?t:s,r=et.insertRow();cell(r,s===idx?"出":"入");cell(r,"#"+dest+" "+v.nodes[dest].label);cell(r,name)}
for(const [s,t,b] of v.edges)edge(s,t,data.relations.filter((_,i)=>(b>>i)&1).join(" / "));
for(const [s,role,ord,t] of v.ordered)edge(s,t,"OrderedTargetLink · 角色 "+role+" · 序号 "+ord);
const h=Number($("head").value),out=$("direction").value==="out",roll=$("layer").value==="roll",all=v.nodes.map(z=>z.id);
$("head").disabled=mode==="attr";$("direction").disabled=["attr","focus"].includes(mode);
$("stat").disabled=mode!=="attr";$("layer").disabled=["attr","focus"].includes(mode);$("gradient").hidden=mode!=="attr";
let vals,ids=pg.ids;
if(mode==="attr"){ids=all;const field=$("stat").value;vals=v.attribution[field];$("explain").textContent="遮蔽差 = 编码后单节点置零的值减去原值。对数比固定使用原始最高概率响应与 Pass。梯度投影显示 ∇·h。";
const g=v.attribution[field.startsWith("contrast")?"contrast":"value"];if(g){const raw=await array(g);if(ver!==epoch)return;
$("vector").textContent=Array.from(raw.slice(idx*g.shape[1],(idx+1)*g.shape[1]),x=>x.toPrecision(5)).join(" ")}else $("vector").textContent="此帧无对比";}
else if(mode==="focus"){ids=all;const raw=await array(v.focus),[nh,m]=v.focus.shape;
vals=ids.map(i=>h>=0?raw[h*m+i]:count(nh).reduce((a,k)=>a+raw[k*m+i],0)/nh);
$("explain").textContent="公开价值查询的注意力。价值头还直接拼接前三个固定节点。";}
else{const pos=ids.indexOf(idx);if(pos>=0){const b=roll?(h<0?pg.rollout:pg.rollout_heads):pg.layers[Number($("layer").value)][mode],raw=await array(b);
const m=ids.length,nh=roll&&h<0?1:b.shape[0],chosen=h;
vals=ids.map((_,i)=>{const at=(out?pos*m+i:i*m+pos);return chosen>=0?raw[chosen*m*m+at]:count(nh).reduce((a,k)=>a+raw[k*m*m+at],0)/nh})}
$("explain").textContent=roll?"Mean 先逐层平均头再连乘；选 H 则沿同编号头连乘。两者均加入单位残差并归一，按页显示，跨页补偿与 MLP 未计入。":"按编码页显示。选中节点作为查询时读取出边，作为键时读取入边。";}
if(ver!==epoch)return;if(vals)ranking("ranking",ids,vals);else $("ranking").textContent="当前帧或页无该项数据。";
const a=v.actions[Number($("action").value)],raw=await array(a.cross);if(ver!==epoch)return;
const [,nh,nt,m]=a.cross.shape,l=Number($("dec").value),d=Number($("dhead").value),s=Number($("step").value);
ranking("cross",all,all.map(i=>{const at=k=>raw[((l*nh+k)*nt+s)*m+i];return d>=0?at(d):count(nh).reduce((a,k)=>a+at(k),0)/nh}));}
options("mode",[["attention","最终注意力"],["content","内容得分"],["bias","关系偏置"],["focus","胜率聚焦"],["attr","因果归因"]]);
options("stat",[["value_loo","Δ 胜率"],["contrast_loo","Δ 动作对数比"],["value_dot_h","胜率梯度投影"],["contrast_dot_h","动作梯度投影"]]);
options("direction",[["out","关注谁"],["in","被谁关注"]]);options("frame",Object.keys(data.frames).map(s=>[s,s]));
options("checkpoint",Object.keys(data.weights).map(s=>[s,s]));$("frame").onchange=initFrame;$("token").onchange=selectToken;
$("action").onchange=()=>{initAction();refresh()};for(const id of ["page","layer","direction","mode","head","stat","dec","dhead","step"])$(id).onchange=refresh;
$("checkpoint").onchange=weights;$("magnitude").onchange=weights;weights();initFrame();
</script></html>
"""
