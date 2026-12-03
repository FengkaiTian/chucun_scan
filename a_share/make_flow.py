# -*- coding: utf-8 -*-
"""A 股研究总流程图 → a_pipeline.svg（手写 SVG，不依赖任何库）"""
import sys, html
W = 1560
FS, LH = 13, 19
def tw(s):
    return sum(FS if ord(c) > 255 else FS * .56 for c in s)
E = html.escape
out, boxes, bands = [], {}, []
COL = {  # 填充, 描边
 'gray': ('#f1f1ee', '#8a8d93'), 'blue': ('#e7efff', '#2f5bd3'), 'orange': ('#fff0dc', '#c77a00'),
 'purple': ('#f0e9ff', '#7a4fd0'), 'green': ('#e4f5ea', '#1f8f4d'), 'teal': ('#dff4f4', '#14808a'),
 'red': ('#fdeaea', '#c93a35'), 'yellow': ('#fff8d6', '#b59300'), 'white': ('#ffffff', '#555')}
def box(i, cx, y, lines, color='white', title=None, minw=0, bold=False):
    L = ([title] if title else []) + list(lines)
    w = max(minw, max(tw(l) for l in L) + 26); h = len(L) * LH + 16
    x = cx - w / 2; f, s = COL[color]
    out.append(f'<rect x="{x:.0f}" y="{y}" width="{w:.0f}" height="{h}" rx="9" fill="{f}" stroke="{s}" stroke-width="1.6"/>')
    for k, l in enumerate(L):
        b = (title and k == 0) or bold
        out.append(f'<text x="{cx}" y="{y + 20 + k * LH}" text-anchor="middle" font-size="{FS}" '
                   f'{"font-weight=\"700\" fill=\"" + s + "\"" if b else "fill=\"#222\""}>{E(l)}</text>')
    boxes[i] = (x, y, w, h)
def dia(i, cx, y, lines, color='white', minw=0):
    w = max(minw, max(tw(l) for l in lines) + 70); h = len(lines) * LH + 46
    f, s = COL[color]; cy = y + h / 2
    out.append(f'<polygon points="{cx},{y} {cx + w / 2:.0f},{cy:.0f} {cx},{y + h} {cx - w / 2:.0f},{cy:.0f}" fill="{f}" stroke="{s}" stroke-width="1.8"/>')
    for k, l in enumerate(lines):
        out.append(f'<text x="{cx}" y="{cy - (len(lines) - 1) * LH / 2 + k * LH + 4:.0f}" text-anchor="middle" font-size="{FS}" font-weight="700" fill="#222">{E(l)}</text>')
    boxes[i] = (cx - w / 2, y, w, h)
def band(name, y0, y1, color):
    bands.append((name, y0, y1, color))
def pt(i, side):
    x, y, w, h = boxes[i]
    return {'t': (x + w / 2, y), 'b': (x + w / 2, y + h), 'l': (x, y + h / 2), 'r': (x + w, y + h / 2)}[side]
def arrow(pts, label=None, color='#444', dash=False, lx=None, ly=None, anchor='middle'):
    d = 'M' + ' L'.join(f'{x:.0f},{y:.0f}' for x, y in pts)
    out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.7" {"stroke-dasharray=\"6 4\"" if dash else ""} marker-end="url(#ah{"d" if dash else ""})"/>')
    if label:
        x, y = (lx, ly) if lx is not None else ((pts[0][0] + pts[1][0]) / 2 + 4, (pts[0][1] + pts[1][1]) / 2 - 4)
        out.append(f'<text x="{x:.0f}" y="{y:.0f}" font-size="12" font-weight="700" fill="{color}" text-anchor="{anchor}">{E(label)}</text>')
def conn(a, b, sa='b', sb='t', label=None, color='#444', dash=False, **k):
    p, q = pt(a, sa), pt(b, sb)
    if sa in 'bt' and sb in 'bt':
        if abs(p[0] - q[0]) < 2: pts = [p, q]
        else:
            m = (p[1] + q[1]) / 2; pts = [p, (p[0], m), (q[0], m), q]
    elif sa in 'lr' and sb in 'lr':
        if abs(p[1] - q[1]) < 2: pts = [p, q]
        else:
            m = (p[0] + q[0]) / 2; pts = [p, (m, p[1]), (m, q[1]), q]
    else: pts = [p, (q[0], p[1]), q] if sa in 'lr' else [p, (p[0], q[1]), q]
    arrow(pts, label, color, dash, **k)

# ===================== 内容 =====================
TOP = 250
# --- 0 准备
y = TOP + 40
box('a1', 330, y, ['读任务书 AGENT_PROMPT.md', '用户要什么 · 9 条铁律'], 'gray', '① 读任务书')
box('a2', 700, y, ['PLAN / PLAN2 / REPORT / REPORT2', 'a_combo 报告 · 各复查报告', '美股教训 5 条'], 'gray', '② 读前三轮材料')
box('a3', 1060, y, ['Python · akshare · 磁盘空间', '新建 round4/ 目录', '只读 data/panel · 不改别人的文件'], 'gray', '③ 检查环境')
band('0 准备', TOP, y + 110, 'gray'); b0 = y + 110

# --- 1 数据
y = b0 + 30; y1 = y
box('d1', 300, y, ['已有 panel：5893 只（含退市 311）', '日线 OHLC · 成交额 · 流通股本', '2005-01 ~ 2026-12 · ST · 涨跌停标记', '指数：沪深300/中证500/800 + 全收益'], 'blue', '读 data/README.md')
box('d2', 760, y, ['ST 判断有 1–2% 误差', '2026-07-06 起主板 ST 改 ±10%（数据未跟上）', '约 335 个股票日 |涨跌|>35%：剔除或封顶', '北交所只有 2021-11 以后'], 'blue', '已知数据问题')
dia('d3', 1230, y, ['要不要', '补数据？'], 'blue')
y += 130
names = [('财务报表', '利润·资产负债·现金流', 'ROE · 增速 · PE/PB/PS · 股息率', '★ 必须按【公告日】对齐'),
         ('分红送转 / 事件', '分红 · 解禁 · 增减持 · 回购', '业绩预告 · 机构调研', ''),
         ('行业与指数', '申万一/二级（含历史调整）', '指数成分历史', ''),
         ('ETF', '行业 ETF · 宽基 ETF', '红利 / 低波 ETF', '可交易 · 成本低 · 无停牌困扰'),
         ('可转债', '日线 · 转股价 · 溢价率', '下有保底', 'A 股特色'),
         ('资金面', '北向持股 · 融资融券余额', '龙虎榜', ''),
         ('涨停数据', '涨停 · 连板 · 炸板', '"打板"要评估', '买得到吗？如实报告')]
xs = [190, 470, 750, 1030, 1310]
for k, (t, *ls) in enumerate(names):
    cx = xs[k] if k < 5 else [330, 700][k - 5]
    yy = y if k < 5 else y + 118
    box(f'x{k}', cx, yy, [l for l in ls if l], 'blue', t, minw=235)
y += 118 + 150
box('d4', 400, y, ['写明原因 · 不用猜的数据', '换别的方向继续'], 'red', '拿不到 / 质量不可靠')
box('d5', 900, y, ['财务按公告日 · 退市股保留', '复权 / 异常日 / 停牌检查', '落盘 data/extra/（不改已有 panel）'], 'blue', '数据质量检查')
band('1 数据', b0, y + 90, 'blue'); b1 = y + 90

# --- 2 诊断
y = b1 + 30
box('q1', 250, y, ['散户占比 · 涨跌停 · T+1', '重组 / ST / 退市风险', '小盘壳价值'], 'orange', '随机买入为什么只赢 46%？', minw=250)
box('q2', 620, y, ['真规律？小盘壳效应？数据问题？', '(停牌 · 一字板 · 退市前价格)', '★ 事后发现，不能直接当结论'], 'orange', '最热 800 只年化 5% vs 最冷 800 只 28%', minw=290)
box('q3', 990, y, ['国九条 · 退市新规 · 量化监管', '2024 小微盘崩盘', '规律是不是已经变了'], 'orange', '制度变化让规律失效了吗？', minw=250)
box('q4', 1330, y, ['线索 → 候选方向', '必须预先登记再检验'], 'orange', '诊断结论', minw=190)
band('2 诊断：A股为什么难', b1, y + 105, 'orange'); b2 = y + 105

# --- 3 候选方向
y = b2 + 30
cand = [('基本面因子', '价值 · 质量 · 成长', '红利 · 分红稳定性', '小市值 + 质量过滤'),
        ('价量因子细化', 'MAX · 偏度 · 52 周高点', '特质波动 · 行业内相对强弱', '换手 / 流动性新定义'),
        ('行业 / ETF 轮动', '月度 / 季度轮动', '宽基择时：均线 · 估值分位', '股债性价比'),
        ('事件驱动', '业绩预告 · 回购 · 增持', '解禁前后 · 指数调整', '涨停后次日'),
        ('机器学习选股', 'LightGBM / 线性', '★ 滚动训练 walk-forward', '和简单因子对比')]
for k, (t, *ls) in enumerate(cand):
    box(f'c{k}', 190 + k * 280, y, ls, 'purple', t, minw=225)
y += 140
box('c5', 450, y, ['可转债 · ETF 低风险方向'], 'purple', '低风险特色', minw=240)
box('c6', 850, y, ['不测的方向也要写理由'], 'purple', '自拟方向', minw=240)
dia('c7', 1250, y - 10, ['每个方向各走一遍', '④ → ⑦ 流水线'], 'purple')
band('3 候选方向（至少这些，可自加）', b2, y + 100, 'purple'); b3 = y + 100

# --- 4 预先登记
y = b3 + 30
box('r1', 330, y, ['规则 · 参数 · 股票池 · 成本', '买卖时点 · 通过标准', '不搞网格；或登记整个网格并校正'], 'green', '写 PLAN_x.md（跑回测之前）', minw=300)
box('r2', 760, y, ['如 2006–2018 选规则 / 2019–2025 检验', '2026 再检验一次', '看过 2026 再改 → 只算探索'], 'green', '留出自己从没看过的期间', minw=300)
box('r3', 1190, y, ['写死后不改', '要改须写修订记录并声明', '改之前没看过结果'], 'green', '算 SHA256 → 冻结', minw=260)
conn('r1', 'r2', 'r', 'l'); conn('r2', 'r3', 'r', 'l')
band('4 预先登记（强制）', b3, y + 100, 'green'); b4 = y + 100

# --- 5 回测
y = b4 + 30
box('e1', 260, y, ['T 日收盘后算信号', '只用 T 日及以前的数据', '财务数据按公告日'], 'teal', '信号', minw=215)
box('e2', 560, y, ['T+1 开盘买', '一字涨停开盘 → 买不进，跳过', '停牌不能买'], 'teal', '买入', minw=215)
box('e3', 860, y, ['买入当天不能卖（T+1）', '不止损（美股试过更差）'], 'teal', '持有', minw=215)
box('e4', 1160, y, ['按登记的卖法', '一字跌停 → 卖不出，顺延', '停牌顺延'], 'teal', '卖出', minw=215)
conn('e1', 'e2', 'r', 'l'); conn('e2', 'e3', 'r', 'l'); conn('e3', 'e4', 'r', 'l')
y += 110
box('f1', 290, y, ['单边约 0.15%（佣金+滑点）', '卖出印花税 0.1%（2023-08-28 后 0.05%）', '成本翻倍做敏感性'], 'teal', '成本', minw=270)
box('f2', 560, y, ['含退市股 · 定义写死', '★ 报告对【池内等权】的超额', '（否则小盘偏好冒充信号）'], 'teal', '股票池', minw=240)
box('f3', 880, y, ['主板 ±10% · 创业板 ±20%（2020-08-24 后）', '科创 ±20% · 北交所 ±30% · ST ±5%', '|涨跌|>35% 异常日剔除'], 'teal', '涨跌停与异常日', minw=290)
box('f4', 1250, y, ['份数 · 闲钱放现金 / 指数', '年化 · 最大回撤 · 卡玛', '对沪深300 / 中证800 全收益', '每年胜负 · 换手率'], 'teal', '账户层面', minw=230)
band('5 回测引擎', b4, y + 140, 'teal'); b5 = y + 140

# --- 6 判定
y = b5 + 30
box('g1', 190, y, ['按 PLAN 里写死的门槛', '逐项判定 · 过 / 不过'], 'red', '门槛判定', minw=200)
box('g2', 440, y, ['Holm / FDR 校正', '测过多少条就报告多少条', '含失败的'], 'red', '多重比较', minw=190)
box('g3', 700, y, ['随机挑同样个数的条件 / 股票', '看分布：是不是运气', '错位标签再搜一遍'], 'red', '随机对照', minw=240)
box('g4', 1000, y, ['参数 ±一档 · 成本翻倍 · 换池子', '去掉 2008/2015/2018/2024', '前后半段分开看'], 'red', '稳健性', minw=270)
box('g5', 1330, y, ['看过 2026 之后的改动', '一律记为探索', '不能拿来判通过'], 'red', '样本外', minw=190)
y += 120
dia('g6', 780, y, ['全部门槛通过？'], 'red', minw=230)
for k in ('g1', 'g2', 'g3', 'g4', 'g5'):
    conn(k, 'g6', 'b', 't')
band('6 判定', b5, y + 100, 'red'); b6 = y + 100

# --- 7 复查
y = b6 + 30
box('h1', 300, y, ['不看原代码', '用最简代码从原始数据重算', '全部月度收益 / 全部交易'], 'yellow', '怀疑派（另一个 agent）', minw=260)
box('h2', 650, y, ['随机抽 20 笔交易', '手工核对信号 · 买价 · 卖价 · 成本'], 'yellow', '手工抽查', minw=250)
box('h3', 1010, y, ['偷看未来 · 幸存者偏差 · 复权错误', '涨跌停处理 · 成本漏扣', '数据对不齐 · 公告日对齐'], 'yellow', '专查这几类坑', minw=300)
conn('h1', 'h2', 'r', 'l'); conn('h2', 'h3', 'r', 'l')
y += 110
dia('h4', 780, y, ['发现 bug？'], 'yellow', minw=200)
box('h5', 1190, y + 6, ['修复并记录', '改前 / 改后数字都列出'], 'yellow', '修 bug', minw=210)
conn('h3', 'h4', 'b', 't')
conn('h4', 'h5', 'r', 'l', '是')
band('7 独立复查（强制）', b6, y + 125, 'yellow'); b7 = y + 125

# --- 8 分支
y = b7 + 30
dia('s0', 780, y, ['复查结论'], 'white', minw=170)
y2 = y + 90
box('k1', 330, y2, ['事后想到的新规则 / 参数', '重新走 ④ 预先登记', '只能等 2027 年新数据检验', '不能用现有数据判通过'], 'purple', '探索类', minw=270)
box('j1', 780, y2, ['为什么 A 股难 · 试过什么', '没通过的原因 · 还没验证的方向', '★ 不硬凑一个"观察"'], 'red', '没通过 → 写失败报告', minw=280)
box('i1', 1230, y2, ['最严口径重测一遍'], 'green', '通过 → 继续', minw=210)
conn('s0', 'k1', 'l', 't', '探索', lx=560, ly=y + 32 + 20)
conn('s0', 'j1', 'b', 't', '未过', lx=792, ly=y + 80, anchor='start')
conn('s0', 'i1', 'r', 't', '过', lx=1000, ly=y + 32 + 20)
y3 = y2 + 90
box('i2', 1230, y3, ['容量：小盘能买多少钱', '换手 · 每笔滑点', '涨停买不到的比例'], 'green', '实盘可行性', minw=230)
y3 += 105
box('i3', 1230, y3, ['卡片式 · 手机优先 · 白话', '每个数字带参照（对比沪深300）', '诚实显示回撤和样本外', '参考 mock.html / report_v5.py'], 'green', '做网页样稿', minw=270)
y3 += 120
dia('i4', 1230, y3, ['用户确认', '可以发布？'], 'green')
y3 += 108
box('i5', 1230, y3, ['GitHub Pages 发布', '每日收盘后更新脚本', 'Windows 定时任务'], 'green', '发布 + 每日更新', minw=230)
conn('i1', 'i2'); conn('i2', 'i3'); conn('i3', 'i4'); conn('i4', 'i5', 'b', 't', '是')
box('i6', 880, y3 - 108 + 10, ['按意见改 → 再给用户看', '不自己直接发布'], 'gray', '否', minw=230)
conn('i4', 'i6', 'l', 'r', '否')
band('8 结果分支', b7, y3 + 95, 'white'); b8 = y3 + 95

# --- 9 交付
y = b8 + 30
dl = [('报告', 'ROUNDn_REPORT.md', '中文 · 短 · 开头给结论'), ('登记文件', 'PLAN_*.md + SHA256', ''), ('代码与结果', '脚本 · csv · 净值图', ''),
      ('复查报告', '怀疑派 REVIEW.md', ''), ('网页（如通过）', '样稿 + 每日脚本', '说明如何定时运行'), ('阶段汇报', '每阶段 3–5 句中文', '只在真要拍板时问，一次问全')]
for k, (t, *ls) in enumerate(dl):
    box(f'z{k}', 160 + k * 245, y, [l for l in ls if l], 'gray', t, minw=215)
band('9 交付物', b8, y + 100, 'gray'); b9 = y + 100
H = b9 + 40

# ===================== 跨阶段的箭头 =====================
def group(ids, pad=10, label=None):
    xs0 = min(boxes[i][0] for i in ids) - pad; ys0 = min(boxes[i][1] for i in ids) - pad
    xs1 = max(boxes[i][0] + boxes[i][2] for i in ids) + pad; ys1 = max(boxes[i][1] + boxes[i][3] for i in ids) + pad
    out.append(f'<rect x="{xs0:.0f}" y="{ys0:.0f}" width="{xs1 - xs0:.0f}" height="{ys1 - ys0:.0f}" rx="12" fill="none" stroke="#999" stroke-dasharray="5 4" stroke-width="1.2"/>')
    return (xs0, ys0, xs1, ys1)
G_x = group(['x0','x1','x2','x3','x4','x5','x6'])
G_c = group(['c0','c1','c2','c3','c4'])
G_f = group(['f1','f2','f3','f4'])
G_g = group(['g1','g2','g3','g4','g5'], pad=8)
mid = lambda g: (g[0] + g[2]) / 2

conn('a1', 'a2', 'r', 'l'); conn('a2', 'a3', 'r', 'l')
conn('a3', 'd1', 'b', 't')
conn('d1', 'd2', 'r', 'l'); conn('d2', 'd3', 'r', 'l')
arrow([(pt('d3', 'b')[0], pt('d3', 'b')[1]), (pt('d3', 'b')[0], G_x[1])], '要', lx=pt('d3', 'b')[0] + 8, ly=G_x[1] - 6, anchor='start')
d5y = boxes['d5'][1] + boxes['d5'][3] / 2
arrow([pt('d3', 'r'), (1520, pt('d3', 'r')[1]), (1520, d5y), pt('d5', 'r')], '不补，直接用已有数据', lx=1515, ly=pt('d3', 'r')[1] - 6, anchor='end')
arrow([(mid(G_x) + 150, G_x[3]), (mid(G_x) + 150, pt('d5', 't')[1])], None) if False else None
arrow([(900, G_x[3]), pt('d5', 't')], '拿到的')
arrow([(400, G_x[3]), pt('d4', 't')], '拿不到的', dash=True, lx=410, ly=G_x[3] + 16, anchor='start')
conn('d4', 'd5', 'r', 'l', color='#c93a35', dash=True)
conn('d5', 'q2', 'b', 't')
conn('q1', 'q2', 'r', 'l'); conn('q2', 'q3', 'r', 'l'); conn('q3', 'q4', 'r', 'l')
arrow([pt('q4', 'b'), (pt('q4', 'b')[0], G_c[1])])
arrow([(mid(G_c), G_c[3]), (mid(G_c), G_c[3] + 8), (pt('c7', 't')[0], G_c[3] + 8), pt('c7', 't')])
arrow([pt('c7', 'b'), (pt('c7', 'b')[0], boxes['c7'][1] + boxes['c7'][3] + 14), (boxes['r1'][0] + boxes['r1'][2] / 2, boxes['c7'][1] + boxes['c7'][3] + 14), pt('r1', 't')])
conn('r3', 'e1', 'b', 't')
arrow([pt('e3', 'b'), (pt('e3', 'b')[0], G_f[1])], '按下面这些规则执行', lx=pt('e3', 'b')[0] + 8, ly=G_f[1] - 6, anchor='start')
arrow([(mid(G_f), G_f[3]), (mid(G_f), G_g[1])])
for k in ('g1', 'g2', 'g3', 'g4', 'g5'):
    pass
for k in ('g1','g2','g3','g4','g5'):
    conn(k, 'g6', 'b', 't')
arrow([pt('g6', 'b'), (pt('g6', 'b')[0], pt('g6', 'b')[1] + 14), (boxes['h1'][0] + boxes['h1'][2] / 2 + 0, pt('g6', 'b')[1] + 14), pt('h1', 't')], '过 / 不过 都要复查', lx=600, ly=pt('g6', 'b')[1] + 10, anchor='middle')
# 复查 → 分支
arrow([pt('h4', 'b'), pt('s0', 't')], '否', lx=pt('h4', 'b')[0] + 8, ly=pt('h4', 'b')[1] + 16, anchor='start')
# 修 bug → 回到回测（右侧走廊）
fy = (G_f[1] + G_f[3]) / 2
arrow([pt('h5', 'r'), (1525, pt('h5', 'r')[1]), (1525, fy), (G_f[2], fy)], '改好重跑 ⑤', color='#b59300', lx=1520, ly=pt('h5', 'r')[1] - 6, anchor='end')
# 探索 → 回到预先登记（左侧走廊）
ry = boxes['r1'][1] + boxes['r1'][3] / 2
arrow([pt('k1', 'l'), (26, pt('k1', 'l')[1]), (26, ry), pt('r1', 'l')], '新 PLAN → 回 ④', color='#7a4fd0', dash=True, lx=34, ly=pt('k1', 'l')[1] - 6, anchor='start')
# 没改好 / 否 → 改网页
i3y = boxes['i3'][1] + boxes['i3'][3] / 2
arrow([pt('i6', 't'), (pt('i6', 't')[0], i3y), pt('i3', 'l')], '改完再给用户看', lx=pt('i6', 't')[0] + 8, ly=i3y + 18, anchor='start')
conn('j1', 'z0', 'b', 't'); conn('i5', 'z4', 'b', 't')

# ===================== 输出 =====================
head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H:.0f}" width="{W}" height="{H:.0f}" font-family="-apple-system,BlinkMacSystemFont,\'PingFang SC\',\'Microsoft YaHei\',\'Noto Sans CJK SC\',sans-serif">',
        '<defs><marker id="ah" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker>'
        '<marker id="ahd" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 z" fill="#444"/></marker></defs>',
        f'<rect width="{W}" height="{H:.0f}" fill="#fcfcfa"/>',
        f'<text x="{W/2}" y="40" text-anchor="middle" font-size="26" font-weight="700" fill="#17181a">A 股研究总流程图</text>',
        f'<text x="{W/2}" y="66" text-anchor="middle" font-size="14" fill="#55585e">从读任务书到每日网页：预先登记 → 回测 → 独立复查，每一步都不能跳</text>']
rules = ['① 诚实第一：失败写失败，不挑结果，事后发现不冒充事先预测', '② 预先登记 → 回测 → 复查，顺序不能乱；看完结果再改只算探索',
         '③ 不偷看未来：财务数据一定按公告日，信号只用 T 日及以前', '④ 退市股必须在样本里（幸存者偏差）',
         '⑤ 以账户年化、回撤、对指数超额为准；和池内等权、闲钱放指数对比', '⑥ 不改别人的文件；研究过程只放本机，网页发布要用户点头',
         '⑦ 不接券商、不做真实交易，只做研究和信号展示，不是投资建议', '⑧ 每个"有效"结论都要独立复查：自己用最简代码重算']
head.append(f'<rect x="30" y="84" width="{W-60}" height="144" rx="12" fill="#fff" stroke="#c93a35" stroke-width="1.6"/>')
head.append('<text x="50" y="108" font-size="15" font-weight="700" fill="#c93a35">铁律（违反就是失败）</text>')
for k, r in enumerate(rules):
    head.append(f'<text x="{50 + (k % 2) * 750}" y="{132 + (k // 2) * 24}" font-size="13" fill="#222">{E(r)}</text>')
bg = []
for name, y0, y1, c in bands:
    f, s = COL[c]
    bg.append(f'<rect x="14" y="{y0}" width="{W-28}" height="{y1-y0}" rx="14" fill="{f}" fill-opacity=".45" stroke="{s}" stroke-opacity=".5" stroke-width="1"/>')
    bg.append(f'<text x="60" y="{y0+20}" font-size="14" font-weight="700" fill="{s}">{E(name)}</text>')
open('a_pipeline.svg', 'w', encoding='utf-8').write('\n'.join(head + bg + out + ['</svg>']))
print('size', W, H)
