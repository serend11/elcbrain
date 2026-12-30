"""三个页面的统一版式（2026-11-26）——全部走 ui_shell，与交易台同一套设计。

main_page(data, host)   监督台
books_page()            他的书
chat_page()             与他说话
"""
from __future__ import annotations

import html as _html
import json
import os

import ui_shell
from dash_panel import _DASH_HTML

BOOKS_DIR = "<BRAIN_HOME>/books"


def _esc(s) -> str:
    return _html.escape(str(s if s is not None else ""))


def main_page(data: dict, host: str = "") -> str:
    s = data.get("services") or {}
    hb = data.get("heartbeat") or {}
    brain = data.get("brain") or {}
    ledger = data.get("ledger") or {}
    diag = data.get("diag") or {}
    ok = (s.get("mk-resident") == "active"
          and s.get("mk-journal-web") == "active"
          and (hb.get("last_beat_age_s") or 999) < 900
          and hb.get("errors_in_last_10_beats") == 0)
    color = "var(--down)" if ok else "#b3590f"
    beat = hb.get("beat_ms_recent") or {}
    lc = json.dumps(data.get("last_trading_cycle") or {}, ensure_ascii=False)
    accounts = "".join(
        "<tr><td>%s</td><td class='num'>%s</td></tr>"
        % (_esc(a.get("name") or a.get("id", "")), _esc(a.get("initial_balance")))
        for a in ledger.get("accounts") or []) or \
        "<tr><td>—</td><td class='num'>—</td></tr>"
    diag_rows = "".join(
        "<tr><td class='k' style='white-space:nowrap'>%s</td>"
        "<td class='num' style='text-align:left'>%s</td></tr>" % (t, v)
        for t, v in [
            ("错误分类（200 拍）",
             _esc(json.dumps(diag.get("errors_top", []), ensure_ascii=False)[:160])),
            ("分段耗时均值",
             _esc(json.dumps(diag.get("sections_avg_ms", {}), ensure_ascii=False))),
            ("工具使用分布",
             _esc(json.dumps(diag.get("tool_usage", []), ensure_ascii=False)[:160])),
            ("工具偏好 top",
             _esc(json.dumps(diag.get("tool_score_top", []), ensure_ascii=False)[:140])),
            ("规律笔记", "%s 条" % diag.get("principles", 0)),
            ("最近平仓归因",
             _esc(json.dumps(diag.get("recent_closes", [])[:3], ensure_ascii=False)[:200])),
            ("告警",
             _esc(json.dumps(diag.get("alerts", []), ensure_ascii=False)[:160])),
            ("情绪轨迹（v / 唤醒度）",
             _esc(json.dumps(diag.get("affect_series", [])[-6:], ensure_ascii=False)[:200])),
            ("目标构成（24h：市场/家务/其他）",
             _esc(json.dumps(diag.get("goal_mix", {}), ensure_ascii=False))),
        ])
    # 内心话（agent_trace）：他此刻在想什么——有据才显示，没有就说没有
    lt = data.get("last_thought") or {}
    thought_html = ""
    if lt.get("thought"):
        q = lt.get("q_pick")
        basis = ("Q(选) %+.2f" % q) if isinstance(q, (int, float)) else "无 Q 依据，如实说"
        if isinstance(lt.get("q_next"), (int, float)):
            basis += " ｜ 次选 %+.2f" % lt["q_next"]
        if lt.get("last_same") not in (None, ""):
            basis += " ｜ 上次同动作 %s" % _esc(lt["last_same"])
        thought_html = (
            '<section><h2>他此刻在想什么</h2>'
            '<div class="card" style="border-left:3px solid var(--up)">'
            '<div style="font-size:15px;line-height:1.6">%s</div>'
            '<div style="font-size:12px;color:#6b7280;margin-top:8px">'
            '依据：%s ｜ 情绪 %s ｜ 动作 %s</div>'
            '</div></section>'
            % (_esc(lt.get("thought")), _esc(basis),
               _esc(lt.get("mood") or "平"), _esc(lt.get("aid") or "")))
    else:
        thought_html = (
            '<section><h2>他此刻在想什么</h2>'
            '<div class="card"><div style="font-size:13px;color:#9ca3af">'
            '还没有内心话记录——agent_trace.on 打开后，他每一拍的思考会出现在这里。'
            '</div></div></section>')

    body = """
<section>
  <div class="card" style="display:flex;align-items:center;gap:14px;flex-wrap:wrap">
    <div style="font-size:22px;font-weight:650;color:%s">%s</div>
    <div class="sub">数据时刻 %s UTC · 最近一拍 %s 秒前 · 耗时 %s ms · 错误 %s 条</div>
  </div>
</section>

<section>
  <h2>生命体征</h2>
  <div class="tablewrap"><table>
    <tr><th>服务</th><th>状态</th></tr>
    <tr><td>mk-resident（大脑常驻）</td><td>%s</td></tr>
    <tr><td>mk-journal-web（交易复盘 :3000）</td><td>%s</td></tr>
    <tr><td>最近一拍</td><td class="num">%s 秒前 · %s ms · %s</td></tr>
    <tr><td>最近 10 拍错误数</td><td class="num">%s</td></tr>
  </table></div>
</section>


<section>
  <h2>大脑</h2>
  <div class="grid">
    <div class="card"><div class="k">情景记忆</div><div class="v">%s<small>条（自我 %s）</small></div></div>
    <div class="card"><div class="k">交易经历记忆</div><div class="v">%s<small>条</small></div></div>
    <div class="card"><div class="k">进行中的目标</div><div class="v">%s<small>个</small></div></div>
  </div>
</section>

<section>
  <h2>最近交易拍</h2>
  <pre>%s</pre>
</section>

<section>
  <h2>诊断<span>用于优化大脑</span></h2>
  <div class="tablewrap"><table>%s</table></div>
  <div class="sub" style="margin-top:6px">原始数据：<a href="/api/diag">/api/diag</a></div>
</section>

<section>
  <h2>学习与成长</h2>
  <div class="tablewrap"><table>
    <tr><td>他学会判断的情境</td><td class="num">%s</td></tr>
    <tr><td>交易经历记忆</td><td class="num">%s 条</td></tr>
    <tr><td>进行中目标</td><td class="num">%s</td></tr>
  </table></div>
  <div class="sub" style="margin:8px 0 4px">他的判断透视（|Q| 前 8）：</div>
  <pre>%s</pre>
  <div class="sub" style="margin-top:6px">趋势：<a href="/api/trends">/api/trends</a></div>
</section>

<section>
  <h2>账本</h2>
  <div class="tablewrap"><table>
    <tr><th>账户</th><th style="text-align:right">初始资金</th></tr>%s
  </table></div>
  <div class="sub" style="margin-top:6px">成交 %s 笔 · 回合 %s 个 ·
    交易复盘：<a href="http://%s:3000">http://%s:3000</a> ·
    JSON：<a href="/api">/api</a></div>
</section>
""" % (
        color, "● 运行正常" if ok else "● 需要检查",
        _esc(data.get("at")), _esc(hb.get("last_beat_age_s")),
        _esc(beat.get("ms")), _esc(hb.get("errors_in_last_10_beats")),
        _esc(s.get("mk-resident")), _esc(s.get("mk-journal-web")),
        _esc(hb.get("last_beat_age_s")), _esc(beat.get("ms")), _esc(beat.get("phase")),
        _esc(hb.get("errors_in_last_10_beats")),
        _esc(brain.get("raw")), _esc(brain.get("self")),
        _esc(brain.get("trade_memories")), _esc(brain.get("intent_active")),
        _esc(lc), diag_rows,
        len(data.get("q_top") or []), _esc(brain.get("trade_memories")),
        _esc(brain.get("intent_active")),
        _esc(json.dumps(data.get("q_top", []), ensure_ascii=False)),
        accounts, _esc(ledger.get("executions")), _esc(ledger.get("trades")),
        _esc(host.split(":")[0]), _esc(host.split(":")[0]))

    # 内心话（agent_trace）：他此刻在想什么——有据才显示，没有就说没有。
    # 放在格式化之后拼接：主 body 是 % 模板串，硬插会切断参数（踩过）。
    lt = data.get("last_thought") or {}
    if lt.get("thought"):
        q = lt.get("q_pick")
        basis = ("Q(选) %+.2f" % q) if isinstance(q, (int, float)) \
            else "无 Q 依据，如实说"
        if isinstance(lt.get("q_next"), (int, float)):
            basis += " ｜ 次选 %+.2f" % lt["q_next"]
        if lt.get("last_same") not in (None, ""):
            basis += " ｜ 上次同动作 %s" % _esc(lt["last_same"])
        body += (
            '<section><h2>他此刻在想什么</h2>'
            '<div class="card" style="border-left:3px solid var(--up)">'
            '<div style="font-size:15px;line-height:1.6">%s</div>'
            '<div style="font-size:12px;color:#6b7280;margin-top:8px">'
            '依据：%s ｜ 情绪 %s ｜ 动作 %s</div></div></section>'
            % (_esc(lt.get("thought")), _esc(basis),
               _esc(lt.get("mood") or "平"), _esc(lt.get("aid") or "")))
    else:
        body += (
            '<section><h2>他此刻在想什么</h2><div class="card">'
            '<div style="font-size:13px;color:#9ca3af">还没有内心话记录——'
            'agent_trace.on 打开后，他每一拍的思考会出现在这里。</div>'
            '</div></section>')

    body += _DASH_HTML
    return ui_shell.page("电子人 · 监督台", "/", body,
                         sub="他的生命体征、学习与诊断——用来反过来改大脑")


def books_page() -> str:
    cards = []
    try:
        for fn in sorted(os.listdir(BOOKS_DIR)):
            if not fn.endswith(".md"):
                continue
            text = open(os.path.join(BOOKS_DIR, fn), encoding="utf-8").read()
            lines = text.splitlines()
            title = lines[0].lstrip("# ").strip() if lines else fn
            cards.append(
                '<div class="card" style="padding:0">'
                '<details><summary style="cursor:pointer;padding:12px 14px;'
                'font-weight:600;font-size:13.5px">%s'
                '<span class="k" style="font-weight:400;margin-left:8px">%d 字</span>'
                '</summary><pre style="border:0;border-top:1px solid var(--line);'
                'border-radius:0;margin:0;padding:12px 16px;white-space:pre-wrap;'
                'line-height:1.8">%s</pre></details></div>'
                % (_esc(title), len(text), _esc(text)))
    except Exception as e:
        cards.append('<div class="card">书架读不到：%s</div>' % _esc(e))
    body = ('<section><h2>书架<span>读不读、先读哪本，他自己定</span></h2>'
            + "".join(cards) + "</section>")
    return ui_shell.page("他的书 · 电子人", "/books", body,
                         sub="书就放在这里。他读过的会进他的记忆；这里是给他的书架，也是给你看的。")


CHAT_CSS = """
.chatcard{background:var(--card);border:1px solid var(--line);border-radius:12px;
 display:flex;flex-direction:column;height:calc(100vh - 190px);min-height:420px;overflow:hidden}
.chatbox{flex:1;overflow-y:auto;padding:14px 16px}
.msg{display:flex;margin:10px 0}
.msg .b{max-width:80%;padding:9px 13px;border-radius:14px;font-size:13.5px;
 white-space:pre-wrap;line-height:1.6}
.me{justify-content:flex-end}
.me .b{background:#22272e;color:#fff;border-radius:14px 14px 4px 14px}
.him .b{background:#f4f5f7;border:1px solid var(--line);border-radius:14px 14px 14px 4px}
.who{font-size:11px;color:var(--muted);margin:0 6px 3px}
.msg .b.dim{color:var(--muted);font-style:italic}
.chatbar{display:flex;gap:8px;padding:10px 14px;border-top:1px solid var(--line);background:#fff}
.chatbar input{flex:1;border:1px solid var(--line);border-radius:999px;padding:9px 14px;
 font-size:13.5px;outline:none;font-family:inherit}
.chatbar input:focus{border-color:#c9ced6}
.chatbar button{border:0;border-radius:999px;background:#22272e;color:#fff;
 padding:0 20px;font-size:13.5px;cursor:pointer}
.chatbar button:disabled{opacity:.5}
"""

CHAT_JS = """<script>
var box=document.getElementById('box'),inp=document.getElementById('i'),
    btn=document.getElementById('s'),busy=false;
function esc(t){return (t||'').replace(/</g,'&lt;')}
function bubble(who,text,dim){
  var mine=(who==='你');
  var d=document.createElement('div');d.className='msg '+(mine?'me':'him');
  d.innerHTML='<div><div class="who" style="text-align:'+(mine?'right':'left')+'">'
    +esc(who)+'</div><div class="b'+(dim?' dim':'')+'">'+esc(text)+'</div></div>';
  box.appendChild(d);box.scrollTop=box.scrollHeight;return d;
}
function render(ms){
  box.innerHTML='';
  if(!ms.length){box.innerHTML='<div class="who">直接对他说点什么。</div>';return}
  ms.forEach(function(m){bubble(m.who,m.text)});
}
function load(){
  fetch('/api/chat/history',{cache:'no-store'}).then(function(r){return r.json()})
   .then(function(d){if(Array.isArray(d))render(d)}).catch(function(){});
}
function send(){
  var t=inp.value.trim();if(!t||busy)return;
  inp.value='';busy=true;btn.disabled=true;
  bubble('你',t);
  var wait=bubble('他','他在想…',true);
  var ctl=new AbortController();
  var to=setTimeout(function(){ctl.abort()},60000);
  fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify({text:t}),signal:ctl.signal})
   .then(function(r){return r.json().then(function(d){return {ok:r.ok,d:d}})})
   .then(function(x){
     if(x.ok&&x.d&&x.d.reply){wait.remove();bubble('他',x.d.reply);}
     else{wait.querySelector('.b').textContent='没接上话：'
       +((x.d&&x.d.error)||'服务异常')+'（再点发送可重试）';
       wait.querySelector('.b').classList.remove('dim');}
   })
   .catch(function(e){
     wait.querySelector('.b').textContent=(e.name==='AbortError'
       ?'他想了太久没回（超时）':'连不上大脑服务')+'，你的话已存进他的记忆。';
   })
   .finally(function(){clearTimeout(to);busy=false;btn.disabled=false;
     inp.focus();setTimeout(load,400);});
}
btn.onclick=send;
inp.addEventListener('keydown',function(e){if(e.key==='Enter')send()});
load();setInterval(load,8000);
</script>"""


def chat_page() -> str:
    body = """
<section>
  <div class="chatcard">
    <div class="chatbox" id="box"><div class="who">正在接通…</div></div>
    <div class="chatbar">
      <input id="i" placeholder="对他说点什么…" autocomplete="off">
      <button id="s">发送</button>
    </div>
  </div>
</section>
""" + CHAT_JS
    return ui_shell.page("与他说话 · 电子人", "/chat", body,
                         sub="你说的每句话他都记得；他说的每句话都走他自己的大脑。",
                         extra_css=CHAT_CSS)
