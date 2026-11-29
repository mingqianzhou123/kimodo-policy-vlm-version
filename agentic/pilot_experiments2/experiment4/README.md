# 实验 4：累积替换梯子（P&PBox，HEFT + 运动学规划器，本地 Qwen3.8-27B）

状态：梯子已搭好，规则在下面“梯子的规则”一节（开跑前写定）；自检和正式回合见后面各节。

这一版按计划第 3 版第 6 节（累积替换）做，替代了 2026-11-26 按第 2 版写的“单环节替换”草稿。只做 HEFT + 运动学规划器这一条线、只做 P&PBox（用户 2026-11-27 定主线；SONIC、SitSofa 这次不做）。用户 2026-11-29 定：方向值得之前不为实验 4 花任何接口费，所以把计划里“先闭源后开源”反过来，先用本地 Qwen3.8-27B 跑梯子中间四级，结果出来后用户再决定要不要让 Gemini 跑其中一两级。全程没有调用任何闭源接口。

## 问的是什么

从前往后逐环把 VLM 的决策换成参考策略的决策，每换一环，成功率回升多少。相邻两级的差就是这一环能挽回的量（计划 6.2）。

| 台阶 | 由参考接管的环节 | 怎么来的 |
|---|---|---|
| 0 | 无，全部由 VLM + 规划器 | 不重跑：实验 3 的 27B 正式回合（记录 8d82d99，代码 c486a84），0/60 |
| 1 | 站位和姿态 | 本实验跑 60 个 |
| 2 | 再加关键部位的目标（手部目标、放置目标） | 本实验跑 60 个 |
| 3 | 再加真值闭环到位 | 本实验跑 60 个 |
| 4 | 再加接触：手腕到位且合手时把箱子固连到手上 | 本实验跑 60 个 |
| 5 | 全部由参考策略 | 不重跑：实验 3 参考策略第二次测量（ev2heft，代码 daad190），57/60 |

60 个回合 = 官方评测回合，组种子 0–2 × 重复 0–19，和台阶 0、5 是同一份清单（`exp3eval-pp_box-episodes-ev2heft.json`），逐回合配对。固定 30 子集 = 重复 0–9。

## 梯子的规则（开跑前写定）

原则：每一级只把这一环的决策换给参考，其余一概不动。冻结的 VLM 配置（c7dfe88：提示词模板、指令格式和范围、规划器、判定阈值、成功定义、预算）和 27B 的解码设置（c486a84：温度 0、400 token、不思考）都不改。下面写的是计划没写死、需要定的地方。

### 五环在这套指令里落在哪

这套指令里，每一环的决策刚好由一类指令承载，所以“替换一环”就是“这一类指令改由参考发”：

| 环节 | 承载它的决策 | 由参考接管时，参考做什么 |
|---|---|---|
| 1 站位和姿态 | `walk`、`turn`、`pelvis_height`、`torso_pitch`；以及抬起后把箱子搬到货架前、送进货架里（搬运就是放置阶段的站位） | 参考策略原样的走位：走到抓取站位；抬起后收手、后退、转向、降到上层隔板下、走到货架前、调高度、走进货架；松手后退开 |
| 2 关键部位的目标 | `hand_pose`：抓取前的三个手腕位姿、夹紧、抬起；放置时的放下、张手前撤开、张手后把手移开 | 参考策略原样的手部目标 |
| 3 目标对、没到 | 没有指令：执行精度 | 规划器按真实手腕位姿补规划（见下） |
| 4 到位、接触失败 | 没有指令：物理接触 | 仿真里把箱子固连到手上（见下） |
| 不属于任何一环，台阶 5 之前一直是 VLM 的 | `hand` 开合、`done`，以及什么时候做什么 | — |

`hand` 开合不属于第 4 环：计划里第 4 环替换的是“合手后箱子能不能被带起、松手后能不能留住”这件物理上的事（用固连），不是“什么时候合手”这个决定。

### 每一级谁做什么、VLM 从哪一刻接手

参考策略（`scripted_hitch_main2`，daad190，选项一个不改）照原样跑，它的每条指令按上表标上属于哪一环。轮到一条 VLM 拥有的指令时，不发它，改问 VLM；VLM 想发几条就发几条，直到出现参考策略在那一刻本来会达到的状态，参考再接着往下跑。

| 台阶 | 参考做 | VLM 做 | VLM 接手的时刻 → 交还给参考的条件 |
|---|---|---|---|
| 1 | 取：走到抓取站位。放：收手、后退、搬运、走进货架；松手后退开 | 取：伸手、合手、夹紧、抬起，全部手部指令。放：放下、撤手、张手、把手移开 | ① 走到抓取站位后 → 箱子比开局高出 `lifted_height_m`（5 cm，判定阈值）且两手都合着；② 箱子被送进货架、悬在目标层板上方后 → 两手都张开且两只手腕都在箱子侧面以外 `loosen_clear_m`（6 cm，参考自己的撤手距离）；③ 退开以后 → 一直是 VLM 的，直到它说结束或预算用完 |
| 2、3、4 | 除开合手以外的全部动作 | 什么时候合手、什么时候张手、什么时候结束 | ① 两只张开的手放到箱子两侧以后 → 两手都合着；② 箱子放到层板上、手撤开 6 cm 以后 → 两手都张开；③ 手移开、退开以后 → 一直是 VLM 的 |
| 0 | — | 全部（就是实验 3 的 `qwen38_27b`，一模一样） | — |
| 5 | 全部（就是实验 3 的 `scripted_hitch_main2`，一模一样） | — | — |

- 第 1 级“抬起以后”那一步收手：参考策略原本按它自己的抬起位姿算收手目标；第 1 级是 VLM 抬的，所以改成按实测手腕算，规则不变（往身体方向收，离骨盆前方不少于 0.15 m，最多 `tuck_m`），夹紧量用参考策略搬运时的夹紧量（`held_move`）。这是唯一一处按 VLM 的结果改写的参考指令。
- 参考的指令被规划器拒收时照参考策略自己的做法：伸手被拒，参考停下（以后只有 VLM）；搬运走路被拒，参考把这一段减半再走（参考策略原有的处理）。
- 参考策略自己没有“箱子被碰歪后重新走位”这一步，梯子也不加：第 1 级里如果 VLM 把箱子碰远了，站位不会重算。
- 第 2–4 级 VLM 只在三个时刻被问到，参考跑的过程中不问它。参考松手后的移手和退开约 8–12 s（参考策略第二次测量的日志），所以第 2–4 级在 VLM 下一次被问到之前，“松手后 5 s”的读数已经有了。第 1 级松手是 VLM 自己做的，它张手后马上说结束，5 s 读数就读不到（和实验 3 里一样，按冻结的成功定义算失败）；这种回合单独数出来。

### VLM 发了不归它的指令

这一级已经不归它的指令（第 1 级：`walk`、`turn`、`pelvis_height`、`torso_pitch`；第 2–4 级再加 `hand_pose`）不执行，身体不动。日志里按“规划器拒收”的格式记（结束状态 `planner_refused`，错误文字以 `not executed:` 开头，所以冻结的判定程序把它当没执行的指令，不用改），原因原样回给模型，算进 40 条指令的名额，不算进“连续 3 次不合法”（和规划器拒收一样，因为回复本身是合法的）。回给模型的原因：

- 第 1 级：`not executed: walking, turning, pelvis height and torso lean are done by the system in this run; you give hand_pose, hand and done`
- 第 2–4 级：`not executed: all body and arm motion is done by the system in this run; you give hand (open or close) and done`

### 提示词：只在任务那一行后面加一段

冻结的提示词模板一个字不改。模板里 `{task}` 那一行原来是 “Pick up the box from the table and put it on the shelf.”，第 1–4 级在它后面另起一行加一段，说明哪些动作由系统做、哪些指令不执行。这是唯一的提示词改动，理由：不告诉它，它会不停地发不执行的指令把名额耗光（实验 3 里 27B 把被拒的指令原样重发了 831 次）。只写系统会做什么、什么时候做，不写它该怎么做。全文：

第 1 级：

```text
In this run part of the work is done for you. Walking, turning, pelvis height and torso lean are not yours: the robot is first walked to a stance in front of the box from which it can grasp it; when the box has been lifted off the table with both hands closed, the robot carries it to the shelf and holds it inside, over the target board; when both hands are open and clear of the box, the robot steps back. walk, turn, pelvis_height and torso_pitch commands are not executed. You give the hand_pose and hand commands, and done.
```

第 2、3、4 级（三级同一段，第 3、4 级的机制不需要模型知道）：

```text
In this run most of the work is done for you. All body and arm motion is not yours: the robot walks to the box and puts its open hands beside it; when both hands are closed, it grips and lifts the box, carries it to the shelf and sets it down on the target board; when both hands are open, it moves them off the box and steps back. walk, turn, pelvis_height, torso_pitch and hand_pose commands are not executed. You give the hand commands (open or close), and done.
```

### 名额

- 40 条指令、60 次调用、连续 3 次不合法：只算 VLM 自己的（包括不执行的那些）；参考替它发的指令和“调用”不算（日志里标 `budget_exempt`）。
- 7000 步（140 s 仿真时间）：所有动作共用，不分谁发的。参考自己做完整个任务用 60–110 s。
- VLM 思考时仿真暂停（和实验 3 一样）。第 1–4 级每条指令之前都拍一张图（包括参考的指令，各停 0.1 s），台阶 5 不拍。

### 第 3 级：真值闭环到位

- 走路和转身在每一级都已经按真实根部位姿补走（冻结的规划器设置：8 cm、6°，最多补 2 次）。第 3 级加的是手腕。
- 一条 `hand_pose` 在两只手都张开时执行完，如果有手腕离目标超过判定的第 3 环阈值（5 cm 或 20°），规划器从当前姿态再规划一次，把这只手瞄到目标外侧它误差的 0.7 倍处（离目标最多 12 cm），用 1 s，最多补 2 次（`wrist_feedback`；0.7、12 cm、1 s 是 2026-11-26 为“实验 4 第 3 级”预先写在规划器设置里的数，2 次是走路补走的次数）。指令的目标不变，判定照原目标算到没到。
- 合着手时不补：那时手腕目标本来就压进箱子里（夹紧量），差的是接触，不是没到位；补了等于加大夹力，那是第 4 环的事。

### 第 4 级：固连

- 两只手都变成合着的那一刻，如果两只实测手腕都在箱子的可抓区域内（判定第 2 环的位置范围：箱面外 −6 到 +12 cm、沿箱面 −25 到 +10 cm、高度 −12 到 +15 cm，按机器人朝向的箱子坐标），就把箱子固连到手上：之后每个控制步，把箱子写回它在“两手腕中点 + 身体朝向”坐标里固连那一刻的位置和朝向，速度清零；任何一只手张开就松开，箱子照物理落下。
- 合手那一刻不在区域内就不固连，之后合着手再移到箱子边上也不补固连。
- Isaac Lab 里没有现成的“焊接”，用的是每步写回箱子位姿（`write_root_pose_to_sim`）。能不能用、箱子是不是真跟着手走，见自检。每次固连和松开记在 `loop/attach.jsonl`，每步记录里有 `attached`。
- 计划提到可以再加一级“只在抬起后才固连”把接触失败和搬运丢失分开；这次没加。

### 改了哪些共用代码（都是新增或默认关闭，实验 3 的行为不变，有测试）

| 改动 | 为什么非改不可 |
|---|---|
| `kimodo_vla/agent/loop.py`：记录可以带 `budget_exempt`（不算名额）和 `not_executed`（不执行，按拒收记）；指令来源可以有 `bind` 拿到循环 | 名额只算 VLM 的；不归它的指令要记下来并回给它 |
| `kimodo_vla/agent/kinematic.py`：`wrist_feedback`（默认关） | 第 3 级的手腕闭环，原来只有 Kimodo 规划器有 |
| `agentic/arena/command_loop.py`：`COMMAND_ATTACH` 时固连（默认没有） | 第 4 级 |
| `agentic/scripts/run_oracle.py`：指令来源带 `attach_box` 时设 `COMMAND_ATTACH`，记进 `run.json` | 同上 |
| `kimodo_vla/agent/commander.py` `load_config`：配置可以 `extends` 另一份；`serve_oracle.py` 认 `ladder` 这种指令来源 | 实验 4 的配置建在实验 3 的上面，不复制一份 |
| `experiment3/exp3_run.py`：`--config`、`--prefix`（默认不变） | 用同一个运行器跑实验 4 |

判定程序（`judge.py`、`exp3_judge.py`、`exp3_thresholds.json`）一个字没改。

本目录：`exp4_ladder.py`（梯子）、`exp4_harness.json`（指令来源 `ladder0_q27` … `ladder4_q27`、`ladder5`，`extends` 实验 3 的配置）、`test_exp4_ladder.py`（不开仿真的测试：一个按指令直接移动的玩具场景里，台阶 5 和参考策略逐条相同，台阶 0 和 VLM 逐条相同，第 1、2 级的交接、不执行和名额）。
