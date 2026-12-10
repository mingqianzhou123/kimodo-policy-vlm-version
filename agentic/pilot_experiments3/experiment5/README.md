# 第三批实验 5：同一个规划器、同一批指令，只换底层控制器（HEFT 对 SONIC），站定以后的抓取段

前期实验，不是正式研究结果。分支 `claude/p3-exp5-sonic-fixed-stance-2fc0d4`（从 `claude/exp5-split-causes-b6a375` 切出）。

## 问的是什么

研究想说“一条指令做不做得成取决于底层控制器”。现有数据里没有干净的对照：SONIC 早期的数据用的是另一个规划器（Kimodo）；11-27 的开发回合里 SONIC 配 HITCH 规划器时根本没走到能伸手的位置（4 个布局 3 个一步没迈，见第二批实验 3 README 的“HEFT 对比”一节），伸手、抓、搬都没轮到测。

这里只问一件事：**同一个规划器（HITCH）、同一份参考脚本、同一个站位，只把底层控制器从 HEFT 换成 SONIC，“站定以后伸手、夹紧、抬起、保持 2 s”这一段的结果差多少。** 不问走路、不问搬运和放上货架、不问 SONIC 为什么不跟 HITCH 的走路参考。

## 做法（开跑前写定）

### 开局：直接放到站位上，两个控制器一样

SONIC 不跟这个规划器的走路参考，所以不让任何一格走路：回合开局时把机器人的根部直接放到参考脚本自己为这个布局算出的站位上，再站稳，然后从那里执行参考的抓取段。**HEFT 和 SONIC 都这样开局**，没有一格是走过去的。

- **站位**：参考脚本 `scripted_hitch_hold`（第二批实验 3 的 `TaskScript`，`stop_after='hold'`）的 `final_stance`——它本来让机器人走到的骨盆位置：第一批的站位规则往后、往左各挪 5 cm，再往前 8 cm，离桌沿不近于 0.17 m（再留 2 cm）；朝向 +x（参考脚本先 `face(0)` 再走）。只用箱子质心的 x、y 和桌子碰撞盒的近沿，和参考脚本从观测里读的是同一组量。主线 `scripted_hitch_main2` 到“往身前收箱子”为止和它完全一样（`stance_closer_m`、`min_clearance`、`tuck_m` 三个选项相同，测试里核对）。
- **怎么放**：仿真开局、站稳之前，把根部的 x、y 改成站位（高度、朝向、关节角都保持 Arena 重置时的样子，速度清零），然后走原来的“站稳”流程（`agentic/arena/settled_start.py`，双脚着地、不动 0.5 s），动作积分器和 HEFT 的参考帧在放好的位置重新对齐（和 DoubleDesk 锤子布局、实验 2 回放用的是同一条路径 `any_heading`）。这一步写在新文件 `agentic/arena/stance_start.py`，由环境变量 `COMMAND_START_AT_STANCE` 打开，默认关闭；`agentic/scripts/command_sim_bootstrap.py` 只加了这一个开关，不设时和以前完全一样。放了什么写进运行文件夹的 `start-at-stance.json`。
- **指令来源**：`placed_hold`（`p3e5_placed.py` 的 `PlacedHoldScript`，配置 `p3e5_harness.json`，在第二批实验 3 的配置上只加这一个指令来源，其余设置、预算、规划器设置、判定阈值都继承）。它就是 `scripted_hitch_hold` 的规则、选项原样，只多两点：给仿真钩子提供站位（`start_stance`）；开局不转身、不走路，直接进抓取段（参考脚本里“站位附近还差几厘米就补走”那一步在这里不做，因为 SONIC 不跟走路参考；站稳后离站位差多少作为读数记下）。抓取段的每条指令仍按**站稳后实测的骨盆位置**算，和参考脚本一样。测试核对：站在站位上时，它发出的指令和 `scripted_hitch_hold` 逐条相同。
- **抓取段**（参考脚本原样）：三条靠近路径（手腕先抬到箱侧上方 `via`、从上方到箱侧 `over`、下到抓取高度 `pre`），合手，往里压（`squeeze`），抬起（`lift`），往身前收 10 cm（`tuck`），再回到抬起的手位保持 2 s（`stop_after='hold'`）。然后脚本说“结束”，回合停。
- **两格**：`--tracker heft` 和 `--tracker sonic`，其余完全相同（规划器 HITCH、HEFT 默认往前看 8 帧、`--steps 3000`、同一份配置、同一套代码提交）。

### 在哪跑、跑多少

- T2M-PLUS（总控通知镜像做完以后），DDS 域 `KVLA_DDS_DOMAIN=85`，代码副本 `_local/worktrees/p3-exp5`，运行文件夹 `_local/runs/p3e5{dev,eval}-pp_box-placed_hold-<标签>-<回合>`。
- **开发回合**（只为确认“放上去开局”跑得通，不算结果）：先在开发布局 90002 上两格各一次；通了再在 90000、90004、90005 上各一次（11-27 SONIC × HITCH 用的那 4 个）。开发阶段最多占 1 张卡、同时最多 2 个回合。开发回合里如果发现放置、站稳这类基础设施有问题可以改代码；**读数定义、判定线、参考脚本的规则不因开发回合的结果改**，要改先写进本文件再跑正式回合。
- **正式回合**：固定的 30 个官方 P&PBox 回合（`exp3eval-pp_box-episodes-sub30.json`：组种子 0–2 × 重复 0–9，用 `exp3_eval_episodes.py` 生成 60 个、按 `repeat_idx < 10` 取出、`json.dumps(indent=1)` 写出；2026-12-11 在 Mac 上重建，sha256 `6a03ffc49fe0afecd905a2aa18dacb9e5dffe2a205cb2342e2900ff060179cdc`，前 20 位和第二批记录一致；开跑前在开发机上再算一次，对不上就停），HEFT、SONIC 两格各跑一次，逐回合配对。只测不调：跑的过程中和跑完以后都不按这 30 个回合改任何东西，不挑回合重跑。只有基础设施故障（进程崩、卡被占）导致没有结果的回合原样重跑（启动器自带，最多 2 次），逐个写明。**放上去以后 5 s 内站不稳**（站稳流程报 “Double support did not stabilize”）不算基础设施故障，算这一格这个回合的结果：所有读数记“否”，单列出来。

### 读数（每个回合一行，`p3e5_readings.py` 从运行记录算）

带“冻结”的数从第二批实验 3 的冻结阈值 `exp3_thresholds.json` 读，不另定。

| 读数 | 定义 |
|---|---|
| 站稳后离站位 | 第一条指令开始时实测骨盆（地面上）离放的站位多远；同时记朝向。只作核对，不进比较 |
| 规划器接没接 | 这一回合发出的指令有没有被规划器拒收（`planner_refused`）；另记抓取段 8 条是否全部执行完 |
| 伸手到位时实测手腕离目标 | 第三条靠近路径（`pre`，合手前最后一个手位）结束时，实测手腕离指令目标的距离，左右手取大的；“到位” = 两手都不超过 5 cm（冻结的 `wrist_arrival_m`） |
| 伸手过程中根部后退 | 从第一条靠近路径开始到第三条结束，根部沿开始时朝向往后退的最大距离 |
| 合手之前箱子被碰动 | 从第一条靠近路径开始到合手指令开始，箱子在地面上离开始位置的最大距离；超过 1 cm 记“被碰动” |
| 抬起 5 cm | 合手以后箱子比开局时放在桌上的高度高出至少 5 cm、持续至少 0.5 s（冻结的 `lifted_height_m`、`lifted_hold_s`，即判定程序第 4 环的规则） |
| 保持 2 s 后还拿着（**主读数**） | 抬起了，保持 2 s 那条指令执行完，结束时箱子仍高出至少 5 cm，并且从抬起到那一刻箱子相对两手腕中点的偏移变化从没超过 8 cm（冻结的 `dropped_drift_m`，判定程序第 5 环的量）、没有摔倒 |

另外照列：冻结判定程序（`exp3_judge.py`）对每个回合的结论（它是按完整取放写的，分阶段跑会把“没松手”判成没完成，只作参考，和我的读数不一致的地方两边都列）、两手对箱子的力、摔倒。

### 比较和判定线

- 两格逐回合配对。是/否读数（主读数“保持 2 s 后还拿着”，以及“抬起”“手腕到位”“箱子被碰动”“规划器全部接了”）：差值（HEFT 减 SONIC，百分点）和精确 McNemar 检验（双侧）。**判定线沿用本批的门槛：差 25 个百分点以上且 p < 0.01 才算“两格有差别”**；没过线的写“这一批分不开”。
- 连续读数（手腕误差、根部后退、箱子被碰动距离）只报两格的中位数和范围，以及逐回合差值的中位数和范围，不做检验、不下结论。
- 说明不了的写“说明不了”。

### 限定语（结果里每一条都带着）

1. 只比了站定以后的抓取段（伸手、合手、压、抬、收、保持 2 s），不含走路、搬运、放上货架。
2. 开局是直接放到站位上的，不是走到的；走过去时脚下和身体的状态（例如走完骨盆比脚靠前约 8 cm、站位差几厘米）这里都没有。
3. SONIC 没在 HITCH 这种参考上训练过，HEFT 是 HITCH 自己的控制器；所以这是“这一套参考下两个控制器的差”，不是“两个控制器一般意义上谁好”。
4. 一个任务（P&PBox）、30 个布局、每格每回合一次。

### 止损

这是试一下的项目。“直接放到站位上开局”如果实打实做了约 3 小时还不通，就停，把卡在哪、试过什么、还差什么写在这里，报告总控。不查 SONIC 为什么不走路，不引入 Kimodo。

### 怎么跑（开发机上，代码副本目录里）

```bash
export KVLA_DDS_DOMAIN=85
export COMMAND_START_AT_STANCE='{"config": "<副本>/agentic/pilot_experiments3/experiment5/p3e5_harness.json", "commander": "placed_hold"}'
python agentic/pilot_experiments2/experiment3/exp3_run.py --task pp_box --commander placed_hold --prefix p3e5 \
    --config agentic/pilot_experiments3/experiment5/p3e5_harness.json --tag d1heft --gpus <卡> --seeds 90002 \
    -- --tracker heft --gpu-min-free-mib 16384
python agentic/pilot_experiments2/experiment3/exp3_judge.py 'p3e5dev-pp_box-placed_hold-d1*'
python agentic/pilot_experiments3/experiment5/p3e5_readings.py --cell heft 'p3e5dev-pp_box-placed_hold-d1heft-*' \
    --cell sonic 'p3e5dev-pp_box-placed_hold-d1sonic-*'
```

正式回合把 `--seeds` 换成 `--episodes <sub30 清单> --formal`，标签 `f1heft` / `f1sonic`。

## 结果

### 开发回合（只用来调通，不算结果）

T2M-PLUS，代码 e0c0fbd，运行文件夹在开发机 `/root/workspace/humanoidVLA/_local/runs/p3e5dev-pp_box-placed_hold-d1*`。

| 回合 | 控制器 | 放上站位 | 指令 | 手腕到位（大的一只） | 后退 | 首次伸手后箱子动 | 抬起 | 2 s 后还握着 |
|---|---|---|---|---|---|---|---|---|
| 90002 | HEFT | 是，离站位 0.022 m，朝向 −0.56° | 8 条全接受，没走路没转身 | 0.021 m | 0.026 m | 0.006 m | 是（最高 0.209 m） | 是 |
| 90004 | HEFT | 是，离站位 0.022 m，朝向 −0.57° | 8 条全接受，没走路没转身 | 0.012 m | 0.016 m | 0.002 m | 是（最高 0.232 m） | 是 |
| 90002 | SONIC | 是，离站位 0.014 m，朝向 2.41° | 8 条全接受，没走路没转身 | 0.014 m | 0.013 m | 0.000 m | 是（最高 0.261 m） | 是 |

- HEFT：两个开发布局都通了，放上站位、5 s 内站稳、整段抓取跑完，判定程序“每项检查都过”。
- SONIC：第四次启动（04:35，2 号卡，单独跑）通了：放上站位、5 s 内站稳、整段抓取跑完，判定程序“每项检查都过”。说明不了的一点：hold 结束时两手接触力只有 2.1 / 0.1 N（HEFT 两回合 11–21 N），箱子却还在 0.226 m 高；正式回合照读数规则读，不另作解释。
- SONIC 前三次没有跑到“放上站位”这一步，三次失败都是同一类：模拟器渲染初始化时显卡显存不够，跟 SONIC 本身、跟放站位的代码都没关系。
  1. 01:24，3 号卡，启动时显存不够，直接退出。
  2. 01:39，3 号卡，01:43 渲染管线建不起来（Vulkan 初始化失败），之后进程卡住不退，到 04:09 才被启动器 2.5 小时超时杀掉。
  3. 04:11，1 号卡，和 HEFT 两个开发回合同卡并跑，04:15 显存不够（ERROR_OUT_OF_DEVICE_MEMORY），又卡住；04:35 我按自己的进程号停掉。同时 HEFT 90000、90005 也因同样原因没跑起来。
  - 这几个文件夹都挪到了 `_local/runs/infra-failed/`，不算回合。
- 04:35 起改成一次只跑一个回合，换到当时最空的 2 号卡：先 SONIC 90002（通了），再 HEFT 90000、90005，再 SONIC 90004。以后自己起的回合 10 分钟没放上站位就按进程号停掉重排。
- 固定 30 个回合的清单已在开发机上重新生成：`/root/workspace/humanoidVLA/_local/setup/p3e5/exp3eval-pp_box-episodes-sub30.json`，sha256 与记录一致（6a03ffc4…）。

### 正式回合

（还没跑。）
