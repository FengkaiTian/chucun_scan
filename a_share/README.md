# A 股研究总流程图

![A 股研究总流程图](a_pipeline.svg)

从读任务书到每日网页的完整流程：数据 → 诊断 → 候选方向 → 预先登记（SHA256 冻结）→ 回测引擎（T+1、涨跌停、成本、退市股）→ 判定（多重比较、随机对照、稳健性）→ 独立复查 → 分支（通过 / 没通过 / 探索）→ 交付。

- 矢量图：[a_pipeline.svg](a_pipeline.svg)　位图：[a_pipeline.png](a_pipeline.png)
- 生成脚本：`python make_flow.py`（手写 SVG，无依赖）
