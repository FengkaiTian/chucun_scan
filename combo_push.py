"""组合信号：全市场扫 3 个"暴跌后"组合（研究见 analysis/private：旧1–6、Y7、C3），每个组合按自己的卖法。
和主推完全分开，不改主推。份数/仓位由用户自己定。
combo_signals(data, spy, vix_hist, bday) → {'new': [...], 'hold': [...], 'done': [...], 'stats': [...]}"""
import numpy as np, pandas as pd

# 名字, 条件（cond_library 里的名字）, 卖法
ALL_COMBOS = [
    ('组合1', '昨天跌>3%＋BIAS60<-25%＋BB带宽扩张1.5x＋IBS<0.3＋阴线＋OBV创20日新低', '第3天'),
    ('组合2', 'ConnorsRSI<20＋今天跌>2%＋昨天跌>3%＋Stoch%K<10＋BIAS60<-25%＋BB带宽扩张1.5x', '第3天'),
    ('组合3', 'ConnorsRSI<20＋昨天跌>3%＋BIAS60<-25%＋BIAS5/10/20全负＋BB带宽扩张1.5x＋IBS<0.3', '第5天'),
    ('组合4', 'RSI2<20＋ConnorsRSI<20＋昨天跌>3%＋BIAS60<-25%＋BB带宽扩张1.5x＋IBS<0.3', '第5天'),
    ('组合5', 'ConnorsRSI<20＋BB带宽扩张1.5x＋距20日高点<-20%＋2日跌>5%＋NR4＋OBV创20日新低', '站上5日线'),
    ('组合6', 'RSI2连续2天<10＋MACD线<-5%股价＋BIAS5<-5%＋10日跌>15%＋MA50>MA200＋MA200上升', '站上5日线'),
    ('组合7', 'ConnorsRSI<20＋今天跌>2%＋昨天跌>3%＋BIAS60<-25%＋BB带宽扩张1.5x＋距252日高点<-40%', '第3天'),
    ('组合8', 'RSI2<5＋RSI2连续2天<10＋KDJ_K<20＋MACD线<-5%股价＋MA200上升＋ATR%>4%', '回本就卖'),
]
# 网站只推稳的 3 个（2000–2025 每笔胜率 74–91%，最差 5% 笔约 -8%～-12%）；组合 1/2/3/4/7 单笔常亏 20%，不推
COMBOS8 = [c for c in ALL_COMBOS if c[0] in ('组合5', '组合6', '组合8')]
HOLD = {'第3天': 3, '第5天': 5, '站上5日线': 10, '回本就卖': 10}   # 同一只股票在这么多天内只算一次（和研究一致）
RULE_TXT = {'第3天': '买入后第 3 个交易日收盘卖', '第5天': '买入后第 5 个交易日收盘卖',
            '站上5日线': '收盘站上 5 日线就卖，最多拿 10 天', '回本就卖': '收盘比买价高 0.2% 就卖，最多拿 10 天'}
COST = 0.10
WINDOW = 280   # 往回算多少个交易日（覆盖 2026 年全年）


def combo_signals(data, spy, vix_hist, bday, since='2026-01-01'):
    from cond_library import library
    fr = {k: data.xs(k, axis=1, level=1).astype('float64') for k in ('Open', 'High', 'Low', 'Close', 'Volume')}
    O, C = fr['Open'], fr['Close']
    T = len(C); d0 = max(0, T - WINDOW)
    days, tks = C.index[d0:], list(C.columns)
    sd = np.repeat(days, len(tks)); st = np.tile(tks, len(days))
    F, _ = library(fr['Open'], fr['High'], fr['Low'], C, fr['Volume'], spy.astype('float64'), vix_hist.astype('float64'), sd, st)
    shape = (len(days), len(tks))
    Cv, Ov = C.values, O.values
    ma5 = C.rolling(5).mean().values
    last = T - 1; sig_day = C.index[last]
    fut = lambda n: (sig_day + n * bday) if n > 0 else C.index[last + n]   # 第 last+n 天的日期
    out = {'new': [], 'hold': [], 'done': [], 'stats': []}
    for name, combo, rule in COMBOS8:
        conds = combo.split('＋')
        miss = [c for c in conds if c not in F]
        if miss:
            print(f'  {name} 找不到条件 {miss}，跳过'); continue
        m = np.logical_and.reduce([F[c].reshape(shape) for c in conds])
        rr, kk = np.nonzero(m)
        o = np.lexsort((rr, kk)); rr, kk = rr[o], kk[o]
        lastk = {}; done = []
        for r, k in zip(rr, kk):
            d = d0 + r
            if k in lastk and d - lastk[k] <= HOLD[rule]:
                continue
            lastk[k] = d
            tk = tks[k]
            base = {'combo': name, 'rule': rule, 'ticker': tk, 'signal_day': C.index[d]}
            if d == last:
                if np.isnan(Cv[d, k]):
                    continue
                out['new'].append({**base, 'close': float(Cv[d, k])}); continue
            e = d + 1; bp = Ov[e, k]
            if not bp > 0:
                continue
            # 卖出那天的下标 x（可能在将来）
            if rule in ('第3天', '第5天'):
                x = d + HOLD[rule]
            elif rule == '站上5日线':
                x = d + 10
                for h in range(1, 10):
                    if d + h <= last and Cv[d + h, k] > ma5[d + h, k]:
                        x = d + h; break
            else:
                x = e + 9
                for j in range(10):
                    if e + j <= last and Cv[e + j, k] / bp - 1 > 0.002:
                        x = e + j; break
            row = {**base, 'entry_day': C.index[e], 'buy': float(bp)}
            if x <= last:
                if np.isnan(Cv[x, k]):
                    continue
                row.update(exit_day=C.index[x], sell=float(Cv[x, k]), net=(Cv[x, k] / bp - 1) * 100 - COST)
                out['done'].append(row); done.append(row)
            else:
                now = float(Cv[last, k])
                if np.isnan(now):
                    continue
                held = last - e + 1   # 已拿了几天（含今天）
                if rule in ('第3天', '第5天'):
                    todo = f'{fut(x - last):%m-%d} 收盘卖' if x > last + 1 else '明天收盘卖'
                elif rule == '站上5日线':
                    need = float(np.mean(Cv[last - 3:last + 1, k]))   # 明天收盘 > 这 4 天均价 ⇔ 站上 5 日线
                    todo = (f'明天收盘高于 ${need:.2f} 就卖' if x > last + 1 else '明天收盘卖') + (f'，最晚 {fut(x - last):%m-%d}' if x > last + 1 else '')
                else:
                    todo = (f'明天收盘高于 ${bp * 1.002:.2f} 就卖' if x > last + 1 else '明天收盘卖') + (f'，最晚 {fut(x - last):%m-%d}' if x > last + 1 else '')
                row.update(now=now, pnl=(now / bp - 1) * 100 - COST, held=held, todo=todo)
                out['hold'].append(row)
        v = [r['net'] for r in done if r['signal_day'] >= pd.Timestamp(since)]
        out['stats'].append({'combo': name, 'conds': combo, 'rule': rule, 'n': len(v),
                             'win': (np.mean([x > 0 for x in v]) * 100) if v else None, 'avg': float(np.mean(v)) if v else None})
    out['done'] = [r for r in out['done'] if r['signal_day'] >= pd.Timestamp(since)]
    for key in ('new', 'hold', 'done'):
        out[key].sort(key=lambda r: (r['signal_day'], r['ticker']), reverse=True)
    return out
