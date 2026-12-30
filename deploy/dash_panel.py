"""脑部工作看板的面板 HTML（监督台首页）。

纯前端：数据来自 /api/inner（10 秒轮询），
JS 用模板字符串，无任何外部依赖。
"""

_DASH_HTML = r'''<style>
.dash{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px;margin-top:10px}
.dcard{background:#fff;border:1px solid #e5e7eb;border-radius:12px;padding:12px 14px}
.dcard h4{margin:0 0 8px;font-size:13px;color:#111827}
.stat{display:flex;gap:10px;flex-wrap:wrap}
.stat .b{flex:1;min-width:70px;background:#f6f7f9;border-radius:8px;padding:8px 10px;text-align:center}
.stat .b .v{font-size:18px;font-weight:700;color:#111827}
.stat .b .k{font-size:11px;color:#6b7280}
.bar-row{display:flex;align-items:center;gap:8px;margin:4px 0;font-size:12px;color:#374151}
.bar-line{flex:1;height:10px;background:#eef0f3;border-radius:6px;overflow:hidden}
.bar-fill{height:100%;border-radius:6px}
.picked{background:#eaf2fe;border-radius:8px;padding:4px 8px;margin:6px 0;font-size:12px;color:#1a5fb4}
.mod-row{display:flex;justify-content:space-between;font-size:12px;color:#374151;margin:3px 0}
.q-row{display:flex;justify-content:space-between;font-size:12px;color:#374151;margin:3px 0}
.tl{font-size:12px;color:#374151;max-height:240px;overflow:auto;line-height:1.7}
.mood{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11px;color:#fff}
</style>
<section style="max-width:1180px;margin:14px auto 0">
<div style="display:flex;align-items:baseline;gap:10px;margin-bottom:2px">
<span style="font-weight:700;font-size:16px">脑部工作看板</span>
<span style="font-size:12px;color:#6b7280">自主性 · 思维过程 · 各环节 · 学习 · 全部活动（10 秒刷新）</span></div>
<div class="dash" id="dash-box">加载中…</div>
</section>
<script>
const OPS={"dungeon_act":"遗迹·动手","dungeon_reward":"遗迹·决算","dungeon_run":"一局结束","dungeon_steps":"遗迹·一批动作",
"modulator":"情绪调节器","goal_close":"目标结算","task_deferred":"任务·延后",
"homeo_outcome":"身体稳态","trading_cycle":"交易","resident_beat":"他的一拍",
"reading":"阅读","affect_decay":"情绪衰减","idle":"闲逛","memory":"记忆"};
function moodBadge(m){const c=m==="沉"?"#6b7280":(m==="亮"?"#e0a13d":"#7bd88f");
return '<span class="mood" style="background:'+c+'">'+m+'</span>';}
function bars(opts,picked){return opts.map(function(o){
const w=Math.max(4,Math.round(o[1]*100));const pk=o[0]===picked;
return '<div class="bar-row"><span style="width:150px">'+o[0]+(pk?" ★":"")+'</span>'
+'<span class="bar-line"><span class="bar-fill" style="width:'+w+'%;background:'+(pk?"#1a5fb4":"#a8b3c4")+'"></span></span>'
+'<span>'+o[1]+'</span></div>';}).join("");}
function spark(series){if(!series||!series.length)
return '<div style="font-size:12px;color:#9ca3af">还没有决算数据</div>';
const w=260,h=46,mx=Math.max.apply(null,series.map(function(v){return Math.abs(v);}).concat([0.3]));
const pts=series.map(function(v,i){return (i/(series.length-1||1))*w+","+(h/2-(v/mx)*(h/2-3));}).join(" ");
return '<svg width="'+w+'" height="'+h+'" style="background:#f6f7f9;border-radius:6px">'
+'<line x1="0" y1="'+h/2+'" x2="'+w+'" y2="'+h/2+'" stroke="#d1d5db"/>'
+'<polyline points="'+pts+'" fill="none" stroke="#1a5fb4" stroke-width="2"/></svg>';}
async function refreshDash(){try{
const r=await fetch("/api/inner");const d=await r.json();const inn=d.inner||{};
const st=inn.stats||{};const lc=inn.last_choice;
let mapHtml=inn.dungeon_svg?("<h4>遗迹 · 他在哪</h4>"+inn.dungeon_svg):"";
let aut="";
if(st.tick!==undefined){
aut+='<div class="stat">'
+'<div class="b"><div class="v">'+st.tick+'</div><div class="k">这一局 tick</div></div>'
+'<div class="b"><div class="v">'+st.gold+'</div><div class="k">金币</div></div>'
+'<div class="b"><div class="v">'+st.hp+'</div><div class="k">血</div></div>'
+'<div class="b"><div class="v">'+st.kills+'</div><div class="k">清怪</div></div>'
+'<div class="b"><div class="v">'+st.runs+'</div><div class="k">完成局</div></div></div>';}
aut+='<div class="stat" style="margin-top:8px">'
+'<div class="b"><div class="v">'+(st.acts_24h||0)+'</div><div class="k">近24h 自主行动</div></div>'
+'<div class="b"><div class="v">'+(st.rewards_24h||0)+'</div><div class="k">近24h 决算</div></div>'
+'<div class="b"><div class="v">'+moodBadge(st.mood||"平")+'</div><div class="k">情绪 '+(st.valence||0)+'</div></div>'
+'<div class="b"><div class="v">'+(st.monster_alive?"在":"无")+'</div><div class="k">怪物</div></div></div>';
let think="";
if(lc){think+='<div class="picked">他选了：<b>'+lc.picked+'</b> → '+(lc.result||"")+'</div>';
think+=bars(lc.options||[],lc.picked);}
else{think+='<div style="font-size:12px;color:#9ca3af">还没到他的思考拍</div>';}
let mods="";
(st.modules||[]).slice(0,10).forEach(function(m){mods+='<div class="mod-row">'
+'<span>'+(OPS[m.op]||m.op)+'</span><span><b>'+m.n+'</b> 次 · 最近 '+String(m.latest||"").slice(11,19)+'</span></div>';});
if(!mods)mods='<div style="font-size:12px;color:#9ca3af">近 24 小时各环节还没有记录</div>';
let learn=spark(inn.reward_series);
(inn.q_top||[]).forEach(function(q){learn+='<div class="q-row"><span>'+q[0]+'</span><span>'+q[1]+'</span></div>';});
let mind="";
const lt=inn.last_thought;
if(lt&&lt.thought){mind+='<div class="picked">'+lt.thought+'</div>'
+'<div style="font-size:11px;color:#6b7280">依据：'
+((lt.q_pick!==undefined&&lt.q_pick!==null)?("Q(选)"+lt.q_pick
  +((lt.q_next!==undefined&&lt.q_next!==null)?(" vs 次选 "+lt.q_next):""))
 :"没有 Q 依据，如实说")
+' ｜ 情绪 '+(lt.mood||"平")
+((lt.last_same!==undefined&&lt.last_same!==null)?(" ｜ 上次同动作 "+lt.last_same):"")
+'</div>';}
else{mind='<div style="font-size:12px;color:#9ca3af">还没有内心话记录（agent_trace.on 开启后出现）</div>';}
let tr="";
(inn.trace||[]).slice(0,20).forEach(function(t){tr+='<div>'
+String(t.at||"").slice(11,19)+'　'+(t.thought||"")
+' → <b>'+(t.aid||"")+'</b>'
+((t.result!==undefined&&t.result!==null&&t.result!=="")?(" → "+t.result):"")+'</div>';});
if(!tr)tr='<div style="color:#9ca3af">身体日志暂时没有记录</div>';
let tl="";
(inn.feed||[]).slice(0,24).forEach(function(f){const a=f.after||{};let t=OPS[f.op]||f.op;
if(f.op==="dungeon_act")t+="："+(a.aid||"")+"（"+(a.result||"")+"）";
if(f.op==="dungeon_reward")t+="："+(a.aid||"")+" "+(a.reward>=0?"+":"")+(a.reward||0);
if(f.op==="dungeon_steps")t+="："+(a.n||0)+" 条动作/决算";
tl+='<div>'+String(f.at||"").slice(11,19)+" — "+t+'</div>';});
if(!tl)tl='<div style="color:#9ca3af">账本暂时没有新记录</div>';
document.getElementById("dash-box").innerHTML=
'<div class="dcard">'+mapHtml+'</div>'
+'<div class="dcard"><h4>自主性</h4>'+aut+'</div>'
+'<div class="dcard"><h4>内心话（他为什么这么选）</h4>'+mind+'</div>'
+'<div class="dcard"><h4>这一拍他在想（选项打分）</h4>'+think+'</div>'
+'<div class="dcard"><h4>大脑各环节 · 近24h</h4>'+mods+'</div>'
+'<div class="dcard"><h4>学习 · 决算曲线与手感</h4>'+learn+'</div>'
+'<div class="dcard"><h4>身体日志 · 思考→动作→结果</h4><div class="tl">'+tr+'</div></div>'
+'<div class="dcard"><h4>全部活动 · 时间线</h4><div class="tl">'+tl+'</div></div>';
}catch(e){}}
setInterval(refreshDash,10000);refreshDash();
</script>'''
