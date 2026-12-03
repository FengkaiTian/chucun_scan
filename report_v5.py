"""第五版网页：卡片式，先说明天买什么 / 手里哪只卖 / 方法靠不靠谱。
render_report(ctx) 只负责把 ctx 整理成 DATA（JSON），页面由模板里的 JS 画。
内部代号（SSS/A/B、组合编号）不上首页：主推 → "跌透掉头"，组合 5/6/8 → "急跌抢反弹"。"""
import json, re
import pandas as pd
from html import escape

GL = {'A': 'SSS', 'B': 'A', 'C': 'B'}
NAME_REBOUND_OK = True


def _bday():
    from pandas.tseries.holiday import USFederalHolidayCalendar
    return pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar())


def _vix_word(v):
    return '平静' if v < 15 else '正常' if v < 20 else '偏紧张' if v < 25 else '紧张' if v < 30 else '恐慌'


def _merge(rows, keys):
    g = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        if k in g:
            g[k]['combo'] += '、' + r['combo'][2:]
        else:
            g[k] = dict(r)
    return list(g.values())


def _d(t):
    return pd.Timestamp(t).strftime('%Y-%m-%d')


def _spy_ret(spy, a, b):
    """a→b 两个日期（含）的标普收盘涨幅%；缺数据返回 None"""
    try:
        sa, sb = spy.get(_d(a)), spy.get(_d(b))
        return None if not sa or not sb else (sb / sa - 1) * 100
    except Exception:
        return None


def _data(ctx):
    names = ctx.get('names') or {}
    spy = ctx.get('spy_ser') or {}
    nxt, sig = ctx['entry_day'], ctx['signal_day']
    hold_n = ctx['hold']
    bd = _bday()
    cp = ctx.get('combo_push') or {}
    v = ctx['vix_price']

    # ---- 手里的 ----
    holds = []
    for r in ctx.get('replay') or []:
        if r.get('status') != '持有中' or r.get('grade') == 'C' or 'buy' not in r:
            continue
        ext = _d(r['entry_day'] + hold_n * bd)
        holds.append({'code': r['ticker'], 'name': r.get('name') or r['ticker'], 'type': 'bottom',
                      'buy_date': _d(r['entry_day']), 'buy_price': r['buy'], 'price': r['now'],
                      'day': int(r['held']), 'days': hold_n, 'sell': {'kind': 'date', 'date': ext},
                      'due': bool(r['held'] >= hold_n - 1)})
    for r in _merge(cp.get('hold') or [], ('ticker', 'signal_day', 'rule')):
        todo = r['todo']; ent = pd.Timestamp(r['entry_day'])
        m = re.search(r'最晚 (\d\d)-(\d\d)', todo); lastd = None
        if m:
            y = ent.year + (1 if int(m.group(1)) < ent.month else 0)
            lastd = f'{y}-{m.group(1)}-{m.group(2)}'
        pm = re.search(r'高于 \$([\d.]+)', todo)
        due = todo.startswith('明天收盘卖')
        if pm and not due:
            sell = {'kind': 'price', 'price': float(pm.group(1)), 'date': lastd or nxt}
        else:
            sell = {'kind': 'date', 'date': nxt}
        holds.append({'code': r['ticker'], 'name': names.get(r['ticker'], r['ticker']), 'type': 'rebound',
                      'buy_date': _d(ent), 'buy_price': r['buy'], 'price': r['now'],
                      'day': int(r['held']), 'days': 10, 'sell': sell, 'due': due})
    seen, uniq = set(), []          # 同一只股票只留一张卡（主推在前、买入早的在前）
    for h in sorted(holds, key=lambda h: (h['type'] != 'bottom', h['buy_date'])):
        if h['code'] not in seen:
            seen.add(h['code']); uniq.append(h)
    holds = uniq
    held = {h['code'] for h in holds}

    # ---- 明天买 ----
    buys = []
    for r in ctx['results']:
        if not r.get('new_rule') or (r.get('main_grade') or 'C') == 'C':
            continue
        half = bool(r.get('earnings_warn')) or (r.get('atr_pct') or 0) >= 4
        buys.append({'code': r['ticker'], 'name': r.get('name') or r['ticker'], 'type': 'bottom',
                     'conf': '高' if r['main_grade'] == 'A' else '中', 'ref_price': r.get('price'),
                     'plan_sell': _d(ctx['exit_day']), 'half': half,
                     'open_buy': ctx['vix_price'] >= 30})
    for r in _merge(cp.get('new') or [], ('ticker', 'rule')):
        if r['ticker'] in held or any(b['code'] == r['ticker'] for b in buys):
            continue
        buys.append({'code': r['ticker'], 'name': names.get(r['ticker'], r['ticker']), 'type': 'rebound',
                     'conf': '中', 'ref_price': r['close'], 'plan_sell': None,
                     'rule': r['rule']})

    # ---- 2026 成绩（已卖出，扣 0.10% 成本）----
    tr = []
    for r in ctx.get('replay') or []:
        if r.get('status') == '完成' and r.get('grade') != 'C':
            tr.append((_d(r['exit_day']), r['ticker'], r.get('name') or r['ticker'], 'bottom', r['net'],
                       _spy_ret(spy, r['entry_day'], r['exit_day'])))
    for r in _merge(cp.get('done') or [], ('ticker', 'signal_day', 'rule')):
        tr.append((_d(r['exit_day']), r['ticker'], names.get(r['ticker'], r['ticker']), 'rebound', r['net'],
                   _spy_ret(spy, r['entry_day'], r['exit_day'])))
    tr.sort(key=lambda t: t[0], reverse=True)
    nets = [t[4] for t in tr]
    sp = [t[4] - t[5] for t in tr if t[5] is not None]
    perf = {'n': len(nets), 'win': sum(x > 0 for x in nets) / len(nets) if nets else None,
            'avg': sum(nets) / len(nets) if nets else None,
            'exc': sum(sp) / len(sp) if sp else None,
            'worst': min(nets) if nets else None,
            'by': {}}
    for ty in ('bottom', 'rebound'):
        x = [t[4] for t in tr if t[3] == ty]
        perf['by'][ty] = {'n': len(x), 'win': (sum(i > 0 for i in x) / len(x)) if x else None,
                          'avg': (sum(x) / len(x)) if x else None}

    watch = [{'code': w['ticker'], 'name': w.get('name') or w['ticker'], 'close': w['close'], 'need': w['need'],
              'need_pct': w['need_pct']} for w in (ctx.get('watch') or [])[:15]]
    return {
        'asof': sig, 'next_day': nxt, 'updated': ctx['date_str'],
        'market': {'name': '标普500', 'close': ctx['spy_price'], 'chg': ctx['spy_chg'],
                   'mood': f'比 200 日线 {ctx["spy_pct"]:+.1f}%，VIX {v:.1f}（{_vix_word(v)}）'},
        'buys': buys, 'holds': holds, 'perf': perf,
        'trades': [list(t[:5]) for t in tr], 'watch': watch, 'hold_days': hold_n,
        'n_watch': len(ctx.get('watch') or []),
    }


def render_report(ctx):
    data = json.dumps(_data(ctx), ensure_ascii=False, default=float).replace('</', '<\\/')
    return TEMPLATE.replace('/*__DATA__*/null', data)


TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<title>标普500 抄底信号</title>
<style>
:root{
  --bg:#f5f5f2; --card:#ffffff; --ink:#17181a; --ink2:#55585e; --ink3:#8a8d93; --line:#e6e6e1; --soft:#f0f0ec;
  --up:#d6332f; --up-bg:#fdecea; --down:#13894a; --down-bg:#e6f4ec;
  --warn:#b26a00; --warn-bg:#fff3dc; --acc:#2f5bd3; --acc-bg:#eaf0ff;
  --shadow:0 1px 2px rgba(0,0,0,.04),0 2px 8px rgba(0,0,0,.04);
}
@media (prefers-color-scheme:dark){
  :root:not([data-theme=light]){
    --bg:#111214; --card:#1b1c1f; --ink:#eceef1; --ink2:#a9adb4; --ink3:#767a82; --line:#2c2e33; --soft:#232428;
    --up:#ff5a52; --up-bg:#3a1d1c; --down:#35c47a; --down-bg:#16301f;
    --warn:#ffb340; --warn-bg:#3a2c12; --acc:#7c9cff; --acc-bg:#1e2742; --shadow:none;
  }
}
:root[data-theme=dark]{
  --bg:#111214; --card:#1b1c1f; --ink:#eceef1; --ink2:#a9adb4; --ink3:#767a82; --line:#2c2e33; --soft:#232428;
  --up:#ff5a52; --up-bg:#3a1d1c; --down:#35c47a; --down-bg:#16301f;
  --warn:#ffb340; --warn-bg:#3a2c12; --acc:#7c9cff; --acc-bg:#1e2742; --shadow:none;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);
  font:16px/1.55 -apple-system,BlinkMacSystemFont,"PingFang SC","Hiragino Sans GB","Microsoft YaHei","Noto Sans CJK SC",sans-serif;
  font-variant-numeric:tabular-nums}
.wrap{max-width:560px;margin:0 auto;padding:14px 14px 40px}
.n{font-variant-numeric:tabular-nums}
.up{color:var(--up)} .down{color:var(--down)} .m{color:var(--ink3)}
header{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;padding:4px 2px 12px}
h1{font-size:20px;margin:0;letter-spacing:.5px}
.asof{font-size:13px;color:var(--ink2);margin-top:2px}
.mkt{font-size:13px;color:var(--ink2);margin-top:2px}
.tbtn{flex:none;border:1px solid var(--line);background:var(--card);color:var(--ink2);border-radius:10px;height:36px;min-width:36px;font-size:16px;cursor:pointer}
.stale{background:var(--warn-bg);color:var(--warn);border-radius:10px;padding:8px 12px;font-size:14px;margin:0 0 10px;display:none}
.sum{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:12px}
.sum a{display:block;text-decoration:none;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:14px;padding:10px 12px;box-shadow:var(--shadow)}
.sum .k{font-size:12px;color:var(--ink3)}
.sum .v{font-size:20px;font-weight:700;line-height:1.3;white-space:nowrap}
.sum .v.warn{color:var(--warn)}
.card{background:var(--card);border-radius:16px;box-shadow:var(--shadow);border:1px solid var(--line);padding:16px;margin-bottom:12px}
.card h2{font-size:15px;margin:0 0 10px;color:var(--ink2);font-weight:600;display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.card h2 .r{font-weight:400;font-size:12px;color:var(--ink3)}
.verdict{font-size:28px;font-weight:700;line-height:1.25;margin:2px 0 4px}
.verdict small{font-size:15px;font-weight:400;color:var(--ink2);display:block;margin-top:6px;line-height:1.5}
.stock{border-top:1px solid var(--line);padding:14px 0 2px}
.stock:first-of-type{border-top:0}
.row1{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.nm{font-size:18px;font-weight:700}
.code{font-size:13px;color:var(--ink3);margin-left:6px;font-weight:400}
.big{font-size:22px;font-weight:700;white-space:nowrap}
.tags{margin:4px 0 6px;display:flex;flex-wrap:wrap;gap:6px}
.tag{font-size:12px;padding:2px 8px;border-radius:999px;background:var(--soft);color:var(--ink2);white-space:nowrap}
.tag.due{background:var(--warn-bg);color:var(--warn);font-weight:600}
.tag.hi{background:var(--acc-bg);color:var(--acc)}
.facts{font-size:14px;color:var(--ink2)}
.facts b{color:var(--ink);font-weight:600}
.todo{margin:8px 0 10px;padding:9px 12px;border-radius:10px;background:var(--soft);font-size:15px}
.todo.due{background:var(--warn-bg);color:var(--ink)}
.todo.due b{color:var(--warn)}
.todo .sub{display:block;font-size:13px;color:var(--ink3);margin-top:2px}
.bar{height:6px;border-radius:3px;background:var(--soft);overflow:hidden;margin:8px 0 2px}
.bar i{display:block;height:100%;background:var(--ink3);border-radius:3px}
.bar.due i{background:var(--warn)}
.barl{display:flex;justify-content:space-between;font-size:12px;color:var(--ink3)}
.hint{font-size:13px;color:var(--ink3);margin:10px 0 0;line-height:1.6}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:12px 0 4px}
.kpi{background:var(--soft);border-radius:12px;padding:10px 10px 8px}
.kpi .v{font-size:22px;font-weight:700;line-height:1.2}
.kpi .l{font-size:12px;color:var(--ink2);margin-top:2px}
.kpi .s{font-size:11px;color:var(--ink3)}
.lead{font-size:16px;margin:0 0 6px}
.lead b{font-weight:700}
.split{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px}
.split div{border:1px solid var(--line);border-radius:12px;padding:8px 10px;font-size:13px;color:var(--ink2)}
.split b{display:block;color:var(--ink);font-size:14px;margin-bottom:2px}
details{background:var(--card);border:1px solid var(--line);border-radius:14px;margin-bottom:10px;box-shadow:var(--shadow)}
summary{list-style:none;cursor:pointer;padding:14px 16px;font-size:15px;font-weight:600;display:flex;justify-content:space-between;align-items:center;min-height:48px}
summary::-webkit-details-marker{display:none}
summary::after{content:"";width:8px;height:8px;border-right:2px solid var(--ink3);border-bottom:2px solid var(--ink3);transform:rotate(45deg);margin-left:10px;transition:transform .15s}
details[open] summary::after{transform:rotate(-135deg)}
summary .m{font-weight:400;font-size:12px;margin-left:auto}
.dbody{padding:0 16px 14px;font-size:15px;color:var(--ink2)}
.dbody h4{color:var(--ink);font-size:15px;margin:12px 0 4px}
.dbody p{margin:4px 0}
.dbody ul{margin:4px 0;padding-left:20px}
.tl{display:flex;justify-content:space-between;gap:10px;padding:9px 0;border-top:1px solid var(--line);font-size:14px}
.tl:first-child{border-top:0}
.tl .d{color:var(--ink3);font-size:12px}
.foot{font-size:12px;color:var(--ink3);text-align:center;margin-top:18px;line-height:1.7}
@media (min-width:900px){
  .wrap{max-width:1040px;padding:24px 24px 48px}
  .grid{display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:16px;align-items:start}
  .side{position:sticky;top:16px}
  h1{font-size:22px}
}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>标普500 抄底信号</h1>
      <div class="asof" id="asof"></div>
      <div class="mkt" id="mkt"></div>
    </div>
    <button class="tbtn" id="theme" aria-label="切换亮暗色" title="切换亮暗色">◐</button>
  </header>
  <div class="stale" id="stale"></div>
  <div class="sum" id="sum"></div>
  <div class="grid">
    <main>
      <section class="card" id="buy"></section>
      <section class="card" id="hold"></section>
    </main>
    <aside class="side">
      <section class="card" id="perf"></section>
      <details id="trades"><summary>全部交易记录<span class="m" id="tcount"></span></summary><div class="dbody" id="tlist"></div></details>
      <details id="watchd"><summary>观察名单<span class="m" id="wcount"></span></summary><div class="dbody" id="wlist"></div></details>
      <details><summary>方法说明<span class="m">怎么选、怎么买卖</span></summary><div class="dbody">
        <h4>跌透掉头</h4>
        <p>股票跌到超卖后，第一次出现"止跌、往回拐"的迹象，同时当天低开。</p>
        <p><b>买：</b>出信号的第二天收盘价买。<b>卖：</b>拿满 10 个交易日，第 10 天收盘卖。中途不止损。</p>
        <h4>急跌抢反弹</h4>
        <p>标普500 里短期跌得特别急的股票，赌它弹一下就走。</p>
        <p><b>买：</b>第二天开盘买。<b>卖：</b>收盘站上 5 日均线，或者回本了（高出买价 0.2%），就卖；最多拿 10 天。</p>
        <h4>买多少</h4>
        <p>每只买多少、同时拿几只，由你自己定。页面只告诉你信号和卖点。</p>
        <h4>选股范围</h4>
        <p>标普500 成分股，成绩已扣每笔 0.10% 成本。</p>
      </div></details>
      <details><summary>风险说明</summary><div class="dbody">
        <p>规则是用 2000–2025 年数据定下的，2026 年起的成绩是规则定好之后的新数据，更可信，但样本还少。</p>
        <p>每笔赚钱的比例高，不等于账户一定跑赢标普：钱有一部分时间闲着，而且偶尔会有一笔亏得很深。</p>
        <p>仅供研究，不是投资建议。</p>
      </div></details>
    </aside>
  </div>
  <div class="foot">红涨绿跌 · 美股收盘后约 16:30（北京时间次日凌晨）更新<br><span id="upd"></span></div>
</div>
<script>
const DATA = /*__DATA__*/null;
const TYPE = { bottom: "跌透掉头", rebound: "急跌抢反弹" };
const WK = "日一二三四五六";
const d = s => new Date(s + "T00:00:00");
const day = (s, wk=true) => { const x=d(s); return `${x.getMonth()+1}月${x.getDate()}日` + (wk?`（周${WK[x.getDay()]}）`:""); };
const pct = (v, dp=1) => `${v>0?"+":v<0?"−":""}${Math.abs(v).toFixed(dp)}%`;
const cls = v => v>0?"up":v<0?"down":"";
const usd = v => "$" + v.toFixed(2);
const $ = id => document.getElementById(id);

function head(){
  $("asof").textContent = `按 ${day(DATA.asof)} 收盘，${day(DATA.next_day)} 操作（美国时间）`;
  const m = DATA.market;
  $("mkt").innerHTML = `${m.name} <span class="n">${m.close.toLocaleString("en-US",{maximumFractionDigits:0})}</span> <span class="${cls(m.chg)} n">${pct(m.chg,2)}</span> · ${m.mood}`;
  $("upd").textContent = `页面生成于 ${DATA.updated}`;
  // 数据太旧：信号日离明天操作日超过 4 个日历日
  const gap = (d(DATA.next_day) - d(DATA.asof)) / 864e5;
  if (gap > 4) { $("stale").style.display="block"; $("stale").textContent="注意：数据日期偏旧，可能没有按时更新。"; }
}

function buys(list){
  const nd = day(DATA.next_day);
  if(!list.length){
    $("buy").innerHTML = `<h2>明天买什么<span class="r">${nd}</span></h2>
      <div class="verdict">明天不用买<small>今天没有股票满足条件。没信号就空着，不硬买。${DATA.n_watch?`观察名单里有 ${DATA.n_watch} 只，明天收盘后再看。`:""}</small></div>`;
    return;
  }
  const rows = list.map(b => `<div class="stock">
      <div class="row1"><div><span class="nm">${b.code}</span><span class="code">${b.name}</span></div>
        ${b.ref_price?`<div class="n m" style="font-size:14px">今收 ${usd(b.ref_price)}</div>`:""}</div>
      <div class="tags"><span class="tag">${TYPE[b.type]}</span>${b.conf==="高"?`<span class="tag hi">把握 高</span>`:`<span class="tag">把握 中</span>`}${b.half?`<span class="tag due">波动大/有财报，买一半</span>`:""}</div>
      <div class="todo"><b>${b.type==="bottom"?(b.open_buy?"明天开盘买":"明天收盘前买"):"明天开盘买"}</b>
        <span class="sub">${b.type==="bottom" ? `拿满 10 个交易日，${day(b.plan_sell)}收盘卖` : (b.rule==="回本就卖"?"收盘高出买价 0.2% 就卖，最多拿 10 天":"收盘站上 5 日线就卖，最多拿 10 天")}</span></div>
    </div>`).join("");
  $("buy").innerHTML = `<h2>明天买什么<span class="r">${nd}</span></h2>
    <div class="verdict">明天买 ${list.length} 只</div>${rows}
    <p class="hint">每只买多少自己定，页面只给信号和卖点。</p>`;
}

function holds(list){
  list = [...list].sort((a,b)=> (b.due-a.due) || (d(a.sell.date)-d(b.sell.date)));
  const nDue = list.filter(h=>h.due).length;
  if(!list.length){
    $("hold").innerHTML = `<h2>手里的<span class="r"></span></h2><div class="verdict" style="font-size:22px">手里没有要管的股票</div>`;
    return;
  }
  const rows = list.map(h => {
    const p = (h.price/h.buy_price-1)*100, due = h.due;
    let todo;
    if(h.sell.kind==="date"){
      todo = due ? `<b>明天收盘前卖</b><span class="sub">${h.type==="bottom"?`拿满 ${h.days} 天了`:"到点了，不再等"}</span>`
                 : `${day(h.sell.date)}收盘卖<span class="sub">还剩 ${Math.max(h.days-h.day,0)} 个交易日，中途不用管</span>`;
    }else{
      const gap = (h.sell.price/h.price-1)*100;
      todo = `明天收盘 ≥ <b class="n">${usd(h.sell.price)}</b> 就卖<span class="sub">现价 ${usd(h.price)}，${gap>0?`还差 ${gap.toFixed(1)}%`:"已经高于这个价"}；最晚 ${day(h.sell.date)}卖</span>`;
    }
    return `<div class="stock">
      <div class="row1"><div><span class="nm">${h.code}</span><span class="code">${h.name}</span></div>
        <div class="big n ${cls(p)}">${pct(p)}</div></div>
      <div class="tags">${due?`<span class="tag due">明天卖</span>`:""}<span class="tag">${TYPE[h.type]}</span></div>
      <div class="facts n">${day(h.buy_date,false)} 买 <b>${usd(h.buy_price)}</b> → 现价 <b>${usd(h.price)}</b></div>
      <div class="bar ${due?"due":""}"><i style="width:${Math.min(h.day/h.days,1)*100}%"></i></div>
      <div class="barl"><span>第 ${h.day} 天</span><span>共 ${h.days} 天</span></div>
      <div class="todo ${due?"due":""}">${todo}</div>
    </div>`;
  }).join("");
  $("hold").innerHTML = `<h2>手里的 ${list.length} 只<span class="r">${nDue?`明天要卖 ${nDue} 只`:"明天都不用动"}</span></h2>${rows}`;
}

function perf(){
  const P = DATA.perf;
  if(!P.n){ $("perf").innerHTML = `<h2>这套方法靠不靠谱<span class="r">2026 年，新数据</span></h2><p class="hint">今年还没有已卖出的交易。</p>`; return; }
  const per10 = Math.round(P.win*10);
  const lead = P.exc==null ? "" : (P.exc>=0
    ? `平均每笔比<b>同期拿标普500</b><b class="up"> 多赚 ${P.exc.toFixed(1)} 个百分点</b>`
    : `平均每笔比<b>同期拿标普500</b><b class="down"> 少赚 ${(-P.exc).toFixed(1)} 个百分点</b>`);
  const by = (t)=>{ const x=P.by[t]; return x.n?`<div><b>${TYPE[t]}</b>${x.n} 笔，${Math.round(x.win*100)}% 赚钱，平均 <span class="${cls(x.avg)}">${pct(x.avg)}</span></div>`:`<div><b>${TYPE[t]}</b>今年还没卖出</div>`; };
  $("perf").innerHTML = `<h2>这套方法靠不靠谱<span class="r">2026 年，新数据</span></h2>
    <p class="lead">${lead||"今年已卖出 "+P.n+" 笔"}</p>
    <div class="kpis">
      <div class="kpi"><div class="v n">${Math.round(P.win*100)}%</div><div class="l">赚钱的比例</div><div class="s">10 笔约 ${per10} 笔赚</div></div>
      <div class="kpi"><div class="v n ${cls(P.avg)}">${pct(P.avg)}</div><div class="l">平均每笔</div><div class="s">已扣成本</div></div>
      <div class="kpi"><div class="v n down">${pct(P.worst)}</div><div class="l">最差一笔</div><div class="s">共 ${P.n} 笔</div></div>
    </div>
    <div class="split">${by("bottom")}${by("rebound")}</div>
    <p class="hint">"同期拿标普"按每笔的买入到卖出同样的天数算，钱闲着的时候没算进去。规则 2025 年底前就定好了，2026 年的成绩没有"事后挑选"。</p>`;
}

function trades(){
  $("tcount").textContent = `${DATA.trades.length} 笔`;
  $("tlist").innerHTML = DATA.trades.map(t=>`<div class="tl"><div><b style="color:var(--ink)">${t[1]}</b> <span class="m" style="font-size:12px">${t[2]===t[1]?"":t[2]}</span>
    <div class="d">${day(t[0],false)} 卖 · ${TYPE[t[3]]}</div></div><div class="n ${cls(t[4])}" style="font-weight:600">${pct(t[4])}</div></div>`).join("");
}

function watch(){
  const w = DATA.watch;
  $("wcount").textContent = DATA.n_watch ? `${DATA.n_watch} 只` : "";
  $("wlist").innerHTML = w.length ? `<p class="m" style="font-size:13px;margin-bottom:6px">明天如果低开、再收涨过下面的价，就会出"跌透掉头"信号。</p>` + w.map(x=>`<div class="tl"><div><b style="color:var(--ink)">${x.code}</b> <span class="m" style="font-size:12px">${x.name}</span></div><div class="n" style="text-align:right">收盘需 ≥ ${usd(x.need)}<div class="d">今收 ${usd(x.close)}</div></div></div>`).join("") : `<p class="m">今天没有。</p>`;
}

function summary(){
  const nb=DATA.buys.length, nd=DATA.holds.filter(h=>h.due).length, P=DATA.perf;
  $("sum").innerHTML=`<a href="#buy"><div class="k">明天买</div><div class="v">${nb} 只</div></a>
    <a href="#hold"><div class="k">明天卖</div><div class="v ${nd?"warn":""}">${nd} 只</div></a>
    <a href="#perf"><div class="k">每笔 vs 标普</div><div class="v n ${P.exc==null?"":cls(P.exc)}">${P.exc==null?"—":pct(P.exc)}</div></a>`;
}
head(); summary(); buys(DATA.buys); holds(DATA.holds); perf(); trades(); watch();
$("theme").onclick=()=>{
  const r=document.documentElement, cur=r.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light");
  r.dataset.theme = cur==="dark"?"light":"dark";
};
</script>
</body>
</html>'''
