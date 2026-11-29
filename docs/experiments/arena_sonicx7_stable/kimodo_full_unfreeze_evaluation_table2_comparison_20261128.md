# 全解冻 Kimodo 训练的 Arena 评估与论文 Table 2 对比

整理日期：2026-11-28

本报告汇总 Kimodo N1.7 VLM + Cross-Attention 方案中 kimodo_unfreeze_layers=16 的 100k、125k、150k 全解冻 checkpoint。三个 checkpoint 都完成了七任务正式评估，每个任务 60 回合，共 420 回合。

## 统计口径

- 每个任务的成功率为三个评估 seed 的均值，± 为三个 seed 成功率的样本标准差。
- HOI 包含 Football、DoubleDesk、P&P Box。HSI 包含 OpenDoor、SitSofa、Boxing、VisNavi。
- HOI、HSI 和 Overall 的 ± 使用三个 seed 的分组成功率计算。Overall 先在每个 seed 内合并七个任务的 140 回合，再计算三个 seed 的均值和样本标准差。
- AFR 按全部任务中的 fall 回合比例计算。表中 ± 是三个 seed 的任务平均 fall rate 样本标准差。timeout 不计入 AFR。
- 论文 Table 2 的任务级 ± 使用论文报告值。论文的 AFR 没有报告标准差，Overall 也没有报告 ±，因此保留论文原始写法。

## 论文 Table 2 scratch 基线

| 指标 | Kimodo-Policy Table 2 Ours scratch |
|---|---:|
| AFR | 5.0% |
| Football | 35.0±7.1% |
| DoubleDesk | 40.0±0.0% |
| P&P Box | 80.0±4.1% |
| OpenDoor | 93.3±6.2% |
| SitSofa | 96.7±4.7% |
| Boxing | 66.7±4.7% |
| VisNavi | 61.7±6.2% |
| HOIAvg | 51.7±20.7% |
| HSIAvg | 79.6±16.5% |
| Overall | 67.6% |

论文来源为 /root/workspace/kimodo-policy-paper/main_arxiv_codex.md 的 Table 2。

## Table 2 风格总表

| 方法 / checkpoint | AFR | Football | DoubleDesk | P&P Box | HOIAvg | OpenDoor | SitSofa | Boxing | VisNavi | HSIAvg | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 论文 Ours scratch | 5.0% | 35.0±7.1% | 40.0±0.0% | 80.0±4.1% | 51.7±20.7% | 93.3±6.2% | 96.7±4.7% | 66.7±4.7% | 61.7±6.2% | 79.6±16.5% | 67.6% |
| Full-unfreeze 100k | 6.0±0.4% | 20.0±5.0% | 36.7±5.8% | 73.3±7.6% | 43.3±3.3% | 65.0±8.7% | 73.3±11.5% | 71.7±15.3% | 63.3±11.5% | 68.3±4.7% | 57.6±2.9% |
| Full-unfreeze 125k | 6.0±1.5% | 35.0±5.0% | 35.0±5.0% | 66.7±7.6% | 45.6±2.5% | 78.3±2.9% | 88.3±7.6% | 80.0±10.0% | 65.0±13.2% | 77.9±1.4% | 64.0±0.4% |
| Full-unfreeze 150k | 5.7±1.9% | 43.3±7.6% | 33.3±15.3% | 76.7±12.6% | 51.1±10.7% | 58.3±5.8% | 78.3±7.6% | 70.0±8.7% | 60.0±15.0% | 66.7±2.6% | 60.0±5.4% |

125k 的 Football 和 DoubleDesk 各成功 21/60 回合。两项在 seed 0、1、2 下各成功 6、8、7 回合，因此均为 35.0±5.0%。

## 相对论文 scratch 的差值

| checkpoint | AFR | Football | DoubleDesk | P&P Box | HOIAvg | OpenDoor | SitSofa | Boxing | VisNavi | HSIAvg | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100k | +1.0 pp | -15.0 pp | -3.3 pp | -6.7 pp | -8.4 pp | -28.3 pp | -23.4 pp | +5.0 pp | +1.6 pp | -11.3 pp | -10.0 pp |
| 125k | +1.0 pp | +0.0 pp | -5.0 pp | -13.3 pp | -6.1 pp | -15.0 pp | -8.4 pp | +13.3 pp | +3.3 pp | -1.7 pp | -3.6 pp |
| 150k | +0.7 pp | +8.3 pp | -6.7 pp | -3.3 pp | -0.6 pp | -35.0 pp | -18.4 pp | +3.3 pp | -1.7 pp | -12.9 pp | -7.6 pp |

## 各任务逐 seed 成功数

每个单元格为 seed0 / seed1 / seed2 的成功回合数，分母均为 20。

| checkpoint | Football | DoubleDesk | P&P Box | OpenDoor | SitSofa | Boxing | VisNavi |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100k | 3/5/4 | 8/8/6 | 13/15/16 | 12/15/12 | 12/16/16 | 15/11/17 | 14/10/14 |
| 125k | 6/8/7 | 6/8/7 | 15/13/12 | 16/16/15 | 18/19/16 | 18/14/16 | 11/12/16 |
| 150k | 10/9/7 | 10/4/6 | 18/13/15 | 13/11/11 | 17/16/14 | 15/12/15 | 9/12/15 |

## AFR 细分

| checkpoint | seed0 | seed1 | seed2 | AFR 均值±SD | fall 回合 / 420 |
|---|---:|---:|---:|---:|---:|
| 100k | 5.7% | 6.4% | 5.7% | 6.0±0.4% | 25/420 |
| 125k | 7.1% | 6.4% | 4.3% | 6.0±1.5% | 25/420 |
| 150k | 6.4% | 7.1% | 3.6% | 5.7±1.9% | 24/420 |

## 结果来源

- [100k 正式评估](/root/workspace/kimodo-policy-vlm-version/log/arena_sonicx7_groot_kimodo16/kimodo16_20261125_ddp8/arena7_formal_100k/summary.json)
- [125k 正式评估](/root/workspace/kimodo-policy-vlm-version/log/arena_sonicx7_groot_kimodo16/kimodo16_20261125_ddp8/arena7_formal_125k/summary.json)
- [150k 正式评估](/root/workspace/kimodo-policy-vlm-version/log/arena_sonicx7_groot_kimodo16/kimodo16_20261125_ddp8/arena7_formal/summary.json)
- [论文 Table 2 源文档](/root/workspace/kimodo-policy-paper/main_arxiv_codex.md)

## 结论

三个 checkpoint 中，125k 的 Overall 最高，为 64.0±0.4%（269/420），比论文 scratch 的 67.6% 低 3.6 个百分点。125k 的 HSIAvg 也最高，为 77.9±1.4%。150k 的 HOIAvg 最高，为 51.1±10.7%，比论文的 51.7% 低 0.6 个百分点。

100k、125k、150k 的 AFR 分别为 6.0±0.4%、6.0±1.5%、5.7±1.9%，论文报告值为 5.0%。当前差距主要来自任务超时与任务完成率，AFR 本身接近论文水平。

这些 ± 表示评估 seed 之间的波动。三个 checkpoint 来自同一训练轨迹，因此它们反映 checkpoint 差异和评估抽样波动，不构成独立训练 seed 之间的方差估计。
