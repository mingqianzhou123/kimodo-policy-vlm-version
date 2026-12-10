# 第三批实验 4：接触前、接触后分别交给参考（P&PBox，HEFT + 运动学规划器，Codex）

状态（2026-12-11）：设计、代码、离线测试先提交（c0b191a、207fd64）；开发回合 01:25–01:48 跑完（见“开发回合”）；正式 P、Q 01:50 在 T2M-PLUS 开跑（代码 207fd64）。附加格 Q2（看了 Q 的两个开发回合以后加的）的规则、代码和测试在 Q2 开跑前写定、提交（见“附加格 Q2”）。本节以下到“结果”之前的内容开跑前写定；开跑以后要改，在“开跑后的改动”一节另记，写明原因和时间。

## 问的是什么

实验 5 里 Codex（gpt-6.2-astra）在实验 4 梯子的第 1 级（站位和走路归参考，双手全部动作归模型）是 4/30（截在宣布完成处）、7/30（带 6 s 空跑）；第 2 级（双手的全部动作也归参考，模型只管什么时候合手、张手和说完成）是 27/30。这 20 多个回合的回升里，“接触前”（张着手走到箱子两侧）和“接触后”（合手、往里压、抬起、拿住、放下）各占多少，现有数据分不开。第三批实验 2 用日志重算的漏斗指出：第 1 级丢分最多的一步是“抬起 5 cm → 拿住 2 s”（24 → 14）；模型第一次伸手 30/30 碰动了箱子（1.5–8.9 cm），参考 0/30。

这里在参考站位上再跑两格，和已有的第 1、2 级凑成 2×2：

| 格 | 接触前：张着手到箱子两侧 | 接触后：合手以后的手部动作 | 数据 |
|---|---|---|---|
| 第 1 级（已有） | 模型 | 模型 | 实验 5，`ladder1_codex`，4/30 · 7/30 |
| **P**（新） | 参考 | 模型 | 这次，`cross_p_codex` |
| **Q**（新） | 模型 | 参考 | 这次，`cross_q_codex` |
| 第 2 级（已有） | 参考 | 参考 | 实验 5，`ladder2_codex`，27/30 · 27/30 |

两格以外的东西四格都一样：站位、走路、转身、骨盆高度、躯干前倾、抬起后往身体收、后退、搬运行走、走进货架、退开都归参考（和第 1 级一样）；什么时候合手、什么时候张手、什么时候说完成一直归模型（梯子第 5 级以下都是这样）。

## 分界和每一格谁做什么

分界 = 合手那一刻（第三批实验 2 的“分界建议”，总控定）。参考策略（`scripted_hitch_main2`，选项一个不改）的取放队列逐条归属如下（队列和标签见 `experiment4/exp4_ladder.py` 的 `GRASP_TAGS`、`PLACE_TAGS`）：

| 参考队列里的一条 | 属于 | 第 1 级 | P | Q | 第 2 级 |
|---|---|---|---|---|---|
| 走到抓取站位（走、转） | 站位 | 参考 | 参考 | 参考 | 参考 |
| 靠近路径 1：via | 接触前 | 模型 | 参考 | 模型 | 参考 |
| 靠近路径 2：over（预备点上方 10 cm） | 接触前 | 模型 | 参考 | 模型 | 参考 |
| 靠近路径 3：pre（张着的手到箱子两侧） | 接触前 | 模型 | 参考 | 模型 | 参考 |
| 合手 | 接触后（合手的时机归模型） | 模型 | 模型 | 模型发合手 → 参考合两只手 | 模型 |
| 往里压（squeeze） | 接触后 | 模型 | 模型 | 参考 | 参考 |
| 抬起（lift） | 接触后 | 模型 | 模型 | 参考 | 参考 |
| 往身体收（tuck） | 站位 | 参考（按实测手腕算） | 参考（按实测手腕算） | 参考（按自己的抬起位姿算） | 参考（同左） |
| 后退、转身、搬运行走、调高度、走进货架 | 站位 | 参考 | 参考 | 参考 | 参考 |
| 放低、松开（往外撤 6 cm） | 接触后 | 模型 | 模型 | 参考 | 参考 |
| 张手 | 接触后（张手的时机归模型） | 模型 | 模型 | 模型 | 模型 |
| 撤手（两手离开箱子） | 接触后 | 模型 | 模型 | 参考 | 参考 |
| 退开 | 站位 | 参考 | 参考 | 参考 | 参考 |

### 格 P：接触前归参考，接触后归模型

- 就是第 1 级，只多一样：参考走到站位以后，接着发自己的三条靠近路径（via、over、pre），把张着的手送到箱子两侧；这之后才第一次问模型。
- 之后和第 1 级完全一样：模型想发几条就发几条（伸手、开合手），直到“两手合着、箱子比开局高出 `lifted_height_m`（5 cm）”，参考再接手往身体收（按实测手腕算，同第 1 级）、后退、搬运、调高度、走进货架；放下段模型做到“两手张开、两只手腕都在箱子侧面以外 6 cm”，参考退开，之后到结束都是模型的。交还参考的两个条件一个都不改，所以 P 和第 1 级只差“靠近路径是谁的”。
- 参考的靠近路径被规划器拒收时照梯子的规矩：参考停下，以后全是模型的（这时模型仍然可以伸手）。

### 格 Q：接触前归模型，接触后归参考

- 就是第 2 级，只改接触前：参考走到站位以后就问模型，这时模型可以发伸手指令（`hand_pose`，和第 1 级一样），想发几条发几条。
- **交接那一刻 = 模型发出第一条合手指令**（一条 `hand` 指令里任一只手是 `close` 就算，只合一只手也算）。这条合手不照模型的执行（日志里记“不执行”，算模型的名额，原因回给模型）；就在这一刻，参考用它自己的取放程序（`exp3_scripted.TaskScript.plan_box`，原样调用，只把“走到站位”当作已经走完）按这一刻的观测重新算抓取：箱子的位置和朝向是这一刻的，站位是这一刻的骨盆位置；从“合手”那一条往后执行：两只手一起合上、往里压、抬起、往身体收、后退，接着搬运。
- **不接手模型摆的手的姿态**：往里压、抬起的目标全部从这一刻的箱子位姿和站位算，和模型把手摆在哪里无关。手在合手那一刻实际在哪就在哪合（参考不先把手挪到自己的预备点，否则接触前就又有一部分归了参考）；合上以后由规划器把合着的手从那里带到参考的往里压的目标。
- 交接以后和第 2 级一样：伸手指令不执行（回给模型的话见下）；放下段放低、松开归参考，模型决定什么时候张手，张开以后参考撤手、退开，之后模型说完成。
- 参考在交接以后发的伸手被规划器拒收时照梯子的规矩：参考停下，以后只剩模型的开合手和说完成（同第 2 级）。这种回合单独数出来。
- **模型一直不合手的回合**（名额用完，或没合手就说完成）：照常判（冻结的判定程序会判成失败），算进 30 个，失败；单独数出来，写明怎么结束的。

### 和总控给的切法相比，写细的地方（总控 2026-12-11 回复：两处都同意，不改）

1. Q 里“由参考合手”具体是：模型的合手不执行，参考就在同一刻发自己的“两只手合上”。物理上和执行模型那条合手（两只手都合）几乎一样；不同只在模型只合一只手的时候。
2. Q 里参考不先把手挪回自己的预备点再合手（理由见上）。这一点决定了 Q 的“接触前”完全是模型的；代价是合手时手离箱子可能比参考自己的预备点远或近，往里压从那里开始。
3. 两格的“合手的时机”和“张手的时机”都是模型的（梯子第 5 级以下一直如此），所以 Q 和第 2 级一样，模型仍然要说什么时候合手、什么时候张手；P 和第 1 级一样。
4. P 交给参考搬运的条件照第 1 级（“两手合着、箱子高出 5 cm”），实验 2 指出这个条件会被弹起的箱子骗过（g0r00、g1r09）；为了 P 和第 1 级只差靠近路径，不改。

## 提示词：和第 1 级同一份，只改“哪些动作不用你管”那几句

冻结的提示词模板一个字不改；和梯子一样，只在任务那一行后面另起一行加一段。第 1 级那段（`exp4_ladder.NOTES[1]`）原文：

```text
In this run part of the work is done for you. Walking, turning, pelvis height and torso lean are not yours: the robot is first walked to a stance in front of the box from which it can grasp it; when the box has been lifted off the table with both hands closed, the robot carries it to the shelf and holds it inside, over the target board; when both hands are open and clear of the box, the robot steps back. walk, turn, pelvis_height and torso_pitch commands are not executed. You give the hand_pose and hand commands, and done.
```

格 P（只加了两处，其余逐字相同）：

```text
In this run part of the work is done for you. Walking, turning, pelvis height and torso lean are not yours, and neither is the reach to the box: the robot is first walked to a stance in front of the box from which it can grasp it, and its open hands are put beside the box; when the box has been lifted off the table with both hands closed, the robot carries it to the shelf and holds it inside, over the target board; when both hands are open and clear of the box, the robot steps back. walk, turn, pelvis_height and torso_pitch commands are not executed. You give the hand_pose and hand commands, and done.
```

- 加：“, and neither is the reach to the box”（第一句冒号前）
- 加：“, and its open hands are put beside the box”（站位那一句后）

格 Q：

```text
In this run part of the work is done for you. Walking, turning, pelvis height and torso lean are not yours: the robot is first walked to a stance in front of the box from which it can grasp it; when you send a hand command that closes a hand, the robot closes both hands itself, grips and lifts the box, carries it to the shelf and sets it down on the target board; when both hands are open, it moves them off the box and steps back. walk, turn, pelvis_height and torso_pitch commands are not executed, and from your first closing hand command on neither are hand_pose commands. You give the hand_pose and hand commands, and done.
```

- 换：第 1 级的 “when the box has been lifted off the table with both hands closed, the robot carries it to the shelf and holds it inside, over the target board; when both hands are open and clear of the box, the robot steps back.” → “when you send a hand command that closes a hand, the robot closes both hands itself, grips and lifts the box, carries it to the shelf and sets it down on the target board; when both hands are open, it moves them off the box and steps back.”（后半句“sets it down … steps back”取自第 2 级那段原文）
- 加：“, and from your first closing hand command on neither are hand_pose commands”（“not executed” 那一句后）
- 和梯子一样，只写系统会做什么、什么时候做，不写模型该怎么做。

**不执行时回给模型的话**（`exp4_crossover.REASONS`，回的时候前面照梯子加 `not executed: `）：

- 两格的走、转、骨盆高度、躯干前倾（和第 1 级原话相同）：`walking, turning, pelvis height and torso lean are done by the system in this run; you give hand_pose, hand and done`
- Q 的那条合手：`in this run closing the hands is done by the system: it closes both hands, grips and lifts the box now`
- Q 交接以后的伸手：`all body and arm motion is done by the system in this run once the hands have been closed; you give hand (open or close) and done`

## 名额和其余设置（和第 1、2 级相同）

40 条指令、60 次调用、连续 3 次不合法，只算模型自己的（包括不执行的那些，Q 那条合手也算）；参考代发的不算（`budget_exempt`）。7000 步、Arena 判成后再跑 1500 步、模型宣布完成后 6 s 空跑（`--done-tail-s 6`）。每条指令前拍一张图（参考的也拍）。模型思考时仿真暂停。

## 读数（开跑前写定）

都用 `exp4_crossover_analysis.py` 出（调用冻结的判定程序和实验 2 的 `exp2_funnel.py`，都只调用、不改）。

1. **成功**：冻结的判定程序两种读法——截在宣布完成处（主读数）、带 6 s 空跑（并列报），各带 95% Wilson 区间。
2. **漏斗九关**：实验 2 的定义原样（`exp2_funnel.cell`、`funnel_table`），加上“结束方式和观察时间”表、每回合停在哪一关；冻结判定归第 5 环（拿起后丢箱）的回合出实验 2 的掉落时机表。实验 2 第 4 关“参考开始搬运时还拿着”两格都适用（搬运都归参考）。参考指令的名字表加了两格的归属（`exp4_crossover_analysis.py` 里补进 `OWNED`、`QUEUE_NAMES`，只用于掉落时机那一栏的名字）。
3. **第一次伸手后箱子被碰动超过 1 cm 的回合数**：实验 2 漏斗表第 0 行，定义原样（回合里第一条没被拒收的伸手，谁发的都算：P 是参考的 via，Q 是模型的）。
4. **交接那一刻**：每个回合一个时刻，取指令日志的时钟（和逐步记录同一个时钟；`ladder.jsonl` 里事件的 `time` 是观测里的时间，和这个时钟差一个固定的偏移，不用）。
   - P：模型第一条指令开始的那一刻（参考的三条靠近路径刚做完，张着的手在箱子两侧）。
   - Q：模型第一条合手指令（不执行的那条）的那一刻。
   - 那一刻的两手腕间距（手腕位置的距离，不是指尖或掌心）、左右手各自对箱子的力（`box_contact` 的 `left_n`、`right_n`）、箱子离开局位置多远（三维距离）；报中位数和范围、“箱子已被碰动超过 1 cm”的回合数、Q 里模型一直没合手的回合数（名单）。
   - 第 1、2 级在同样的时刻并列报（第 1 级 = 模型第一条合手指令，对应 Q；第 2 级 = 模型第一条指令，对应 P），用 Mac 上已有的文本包（`_local/backups/p3exp2-funnel-data/`）算，只作对照，不做检验。
5. **加的读数（总控 2026-12-11 01:30 前后要求加，开跑前写定，只加不改）**，都在交接那一刻（第 4 条的时刻）或从那一刻起：
   - 两手腕相对箱子的位置：箱子两个水平面法向里取最接近机器人左方（由 `root_quat` 算朝向）的那个当箱子的“左”；每只手腕在箱子中心的哪一侧（左手腕在左、右手腕在右才算“各在自己那一侧”）、离那一侧箱面多远（cm，负数 = 在箱面以内）、在箱子中心前方多少、比箱子中心高多少。箱子边长 0.21 m（观测里的 `size`）。报“各在自己那一侧”的回合数和中位数、范围。（箱子离开局位置多远、两手腕间距已在第 4 条。）
   - Q：交接以后参考发的指令里被规划器拒收的条数和理由（取拒收信息里的 `reason`，按“指令类型:理由”计数），伸手被拒收过的回合名单，参考因此停下的回合数；和“没有拒收、两手合上了、却没拿住 2 s”（漏斗第 1 关过、第 3 关没过）的回合分开数。
   - P：交接以后、模型第一条合手之前，模型有没有发伸手（执行了的）把参考摆好的手挪开：回合数和条数；这段时间两只手腕里挪得多的那只挪了多少（cm，中位、范围、超过 5 cm 的回合数）。没合过手的回合量到日志结束。
6. **怎么结束的、用量**：结束方式；模型的指令数、不执行数、规划器拒收数；参考代发的指令数；参考因伸手被拒而停下的回合数；Codex 调用数、失败数、不合法数、“助手回复以外的条目”数、输入输出 token、每次调用耗时（照实验 5 的读法）。

## 比较和判定线（开跑前写定）

- 四条配对比较，都是固定的 30 个配对回合、精确 McNemar（双侧），**门槛：成功率差 25 个百分点以上、而且 p < 0.01**，两种读法各算一遍：
  - P 对第 1 级：只差靠近路径是谁的（接触前交给参考有多大回升）
  - Q 对第 1 级：只差接触后是谁的（接触后交给参考有多大回升）
  - P 对第 2 级：只差接触后是谁的
  - Q 对第 2 级：只差靠近路径是谁的
- 第 1、2 级用实验 5 已提交的逐回合表（`exp4_crossover_analysis.COMMITTED`，抄自实验 5 README 的读数：第 1 级截断成功 g1r02、g2r00、g2r04、g2r06，带空跑再加 g0r02、g1r06、g2r07；第 2 级除 g0r03、g0r05、g1r02 以外都成功，两种读法相同），不重跑。它们是 **2026-12-10 在 T2M-PLUS 上跑的**（代码 7b19594，Codex CLI 0.174.0 的 npm 那份，代理新订阅美国 Z02 节点），和这两格不是同一天；这两格也在 T2M-PLUS 上跑，开跑前把程序文件、代理出口、节点记下来，不一样的地方照实写。脚本给了第 1、2 级的文件夹时，会用冻结判定重判一遍、和已提交的表对；对不上只打印出来，比较照旧用已提交的表。
- **读法**（只按门槛，脚本 `verdict` 照下面机械生成，再照抄进本文件；两种读法分开写，主读数是截在宣布完成处，两种读法落在不同的档时两档都写、不选）：
  - Q 对第 1 级过门槛（Q 高）、P 对第 1 级没过 → “回升主要在接触后”。
  - P 对第 1 级过门槛（P 高）、Q 对第 1 级没过 → “回升主要在接触前”。
  - 两条都过 → “两段都有份”（大小只并列成功数，不再检验谁大）。
  - 两条都没过，而 P、Q 对第 2 级都过门槛（都比第 2 级低）→ “单独哪一段都不够，要两段都交给参考才回升”。
  - 其余 → “说明不了”。
  - 回升过门槛的那一格，再看它对第 2 级：过门槛写“还差一截”；没过写“没测出差别”，不写“和第 2 级一样”。
- 2×2 的四格不做加法分解，也不检验交互（一次运行、每格 30 个，测不出来）。

## 限定语（每个结论都带）

- 一个模型（经 Codex CLI 的 gpt-6.2-astra，推理档位 medium；每次调用带着 Codex 自己约 2.5 万 token 的指令，不是裸模型），每格单次运行、未重复；同一张图同一提示词两次回复不完全一样，逐回合复现不了。
- 只在 HEFT + 运动学规划器（HITCH）、P&PBox、固定 30 个回合（`exp3eval-pp_box-episodes-sub30.json`）上；物体位置给的是真值。
- 参考是手调的程序（`scripted_hitch_main2`），它的靠近路径、往里压的量、抬起的方式都是为它自己调的；“交给参考”说的是交给这一个程序。
- 第 1、2 级和这两格不是同一天跑的（见上）。
- 每只手的力是这只手各部件对箱子受力的向量和，方向相反的力会抵消；“力小”不等于“没碰”。两手间距用的是手腕。
- Q 里参考接手时，手在模型放的地方合上（见“写细的地方”第 2 条），所以 Q 的“接触后”从模型留下的手的位置开始。
- Q 失败时分不清是“手停的位置不对”还是“箱子被推离了参考的站位够得着的范围”：只用上面交接那一刻的读数（箱子移了多远、两手腕相对箱子在哪、参考接手后被拒收的理由）描述，不下结论。

## 跑法（开跑前写定）

- **代码**：本 README 所在的提交之后不再改实验代码（运行器拒绝有未提交改动的代码）。新增的只有本目录：`exp4_crossover.py`（两格，继承实验 4 的 `LadderCommander`，实验 4、5 的文件一个字没改）、`p3e4_harness.json`（`extends` 实验 5 的配置，只加 `cross_p_codex`、`cross_q_codex` 两条，模型、参考、规划器、阈值和 `ladder1_codex` / `ladder2_codex` 相同）、`exp4_crossover_analysis.py`、`test_exp4_crossover.py`。冻结的判定程序（`judge.py`、`exp3_judge.py`、`exp3_thresholds.json`）和冻结配置（c7dfe88）不改，参考脚本规则不调，共用代码没动。
- **机器**：T2M-PLUS（和实验 5 的 Codex 第 1、2 级同一台），等总控通知镜像做完再上。工作副本 `git worktree` 建在 `/root/workspace/humanoidVLA/_local/worktrees/p3-exp4`，运行输出在 `_local/runs`，运行名前缀 `p3e4`，`KVLA_DDS_DOMAIN=84`。上机器前后各核对一次 `xiancun status` 和 `nvidia-smi`，记下时间。
- **Codex**：和实验 5 的 Codex 各格同一个程序文件和设置：`CODEX_HOME=/root/workspace/humanoidVLA/_local/codex-home`，程序 `/root/workspace/humanoidVLA/_local/tools/codex/codex`；不用默认的 `/root/.codex`。每格开跑前在运行环境里查 `login status` 是订阅登录、查程序文件的 sha256、代理出口地区和节点（照实验 5 的驱动），记进本文件；凭据和代理的地址、密钥不显示、不进日志和提交。不调任何按量付费接口。
- **开发回合**（不算结果，名字前缀 `p3e4dev`）：每格先在开发布局 90000、90002 上各跑一个，看两格的交接是不是照上面的规则走（P：参考三条靠近路径以后才问模型；Q：模型的第一条合手不执行、参考紧接着合手并往里压，目标按那一刻的箱子算），查 `ladder.jsonl`、`vlm.jsonl`、指令日志。开发回合的结果只记“交接走没走通”，不改规则；要改就停下报告总控。
- **正式回合**（`p3e4eval`，标签 P = `cpcx`、Q = `cqcx`）：固定 30 个，每个一次，带 6 s 空跑。命令（Q 把 `cross_p_codex`、`cpcx` 换成 `cross_q_codex`、`cqcx`）：
  `python agentic/pilot_experiments2/experiment3/exp3_run.py --config agentic/pilot_experiments3/experiment4/p3e4_harness.json --prefix p3e4 --task pp_box --commander cross_p_codex --tag cpcx --steps 7000 --gpus <卡> <卡> --episodes /root/workspace/humanoidVLA/_local/runs/exp3eval-pp_box-episodes-sub30.json --formal -- --tracker heft --after-success-steps 1500 --gpu-min-free-mib 16384 --done-tail-s 6`
  两格并行，各 2 个回合位，总共不超过 4 个并行回合；每张卡最多 2 个回合，靠启动器的空闲显存检查和别的会话错开。
- **断网**：一次调用只因为网络断了失败的回合，这一格跑完后移到 `infra-failed/`、原样重跑（最多 3 轮，照实验 5 第 6 版看守脚本的认法）；10 分钟内断 3 次就全停、报告总控，带着数字和选项，不自己换节点、不重载或重启代理。其他任何 Codex 失败（用量限制、登录失效、限流）也全停报告。移走和重跑都记在本文件。
- **只测不调**：跑的过程中和跑完以后都不改两格的规则、提示词、判定、阈值、名额，不挑回合重跑。
- **每格判完**：原始文件（不含录像）打成文本包放那台机器的 `_local/bundles/`，报文件名、大小、sha256；结果写进本文件、提交推送，再发消息给总控。

## 代码和测试

- `test_exp4_crossover.py`（不开仿真、不调模型；用实验 4 的玩具场景 `test_exp4_ladder.World`）：配置只加了两条、其余和实验 5 逐条相同；两段提示词相对第 1 级只改了上面列的几处；P 在模型第一次被问到之前逐条就是参考自己的指令（走到站位 + 三条靠近路径），交接时两手张着、在参考的预备点，之后模型合手、抬起，参考往身体收、搬运，箱子放上层板；P 仍然不执行走路；Q 在站位之后马上问模型、模型可以伸手，模型的第一条合手（只合一只手）不执行，紧接着参考合两只手、往里压、抬起、往身体收、后退，目标和参考自己在同一局面下的目标相同；模型伸手时把箱子碰动 (3, −2) cm，参考往里压的目标就跟着移 (3, −2) cm（按那一刻的箱子算）；交接以后模型的伸手不执行；模型一直不合手时参考不碰手、箱子不动。
- Mac 上跑：`PYTHONPATH=<工作目录> <主工作目录>/.venv/bin/python -m pytest -q tests agentic/tests agentic/pilot_experiments2 agentic/pilot_experiments3`。
- 分析脚本在 Mac 上用第 1、2 级的文本包（拿它们暂时充当 P、Q）跑通过一遍，只是检查脚本，不是结果：重判和已提交的表对得上。全套测试 341 过、13 跳过（加读数以后 pilot_experiments3 22 过；加 Q2 以后全套 344 过、13 跳过，pilot_experiments3 24 过）。

## 开发回合（2026-12-11 01:25–01:48，T2M-PLUS，代码 207fd64；不是结果）

- 开跑前核对（只查不改，驱动日志 `_local/runs/p3e4-codex.log`）：出口 US；代理节点“🇺🇲 美国Z02 | IEPL | x1.5”（和 12-10 第 1、2 级相同）；`codex login status` = Logged in using ChatGPT；`codex-cli 0.174.0`，程序 sha256 3ad531ae…（和 12-10 同一个文件）；`CODEX_HOME` 是实验自己的目录、没有 `config.toml`；固定 30 个的清单 sha256 前 20 位 6a03ffc49fe0afecd905（和原来相同）。01:22 和 01:48 核对保活（`xiancun status` 在计算、`nvidia-smi` 正常）。
- 驱动是实验 5 第 7p 版看守脚本的拷贝（`_local/scratch-p3e4/p3e4_driver.py`，不在 git），规矩不变（断网的回合移走重跑、最多 3 轮；10 分钟 3 次断网或任何别的 Codex 失败全停；出口不是 US、节点不是美国Z02、代理进程或节点变了全停），只停自己的运行器和回合。P 用卡 0、2，Q 用卡 3、1。
- 4 个回合（P、Q 各在 90000、90002 上一个），Codex 调用 0 次失败、0 个“助手回复以外的条目”。
- **P**：两个回合都照规则走：参考走到站位、发三条靠近路径以后才第一次问模型，交接时两手张着；之后模型伸手、合手、抬起，参考往身体收、后退、搬运（90000 一路做到退开；90002 模型反复开合手、伸手，名额以内宣布完成）。
- **Q**：交接机制照规则走：站位以后马上问模型，模型伸手；模型第一条合手不执行（记“not executed”），参考紧接着合两只手、按那一刻的箱子重算抓取。但**两个回合里参考紧接着的“往里压”都被规划器拒收**，参考按梯子的规矩停下，之后模型只能开合手，直到名额用完：
  - 90000：模型伸手时把箱子推远约 16 cm（沿 x +0.14 m）、转了 7°；拒收理由 `HAND_REACH_LIMIT`（左手目标离肩 0.56 m，够得着的上限 0.50 m）。模型第 43 条指令才合手。
  - 90002：箱子被推远约 12 cm、转了 9°；拒收理由 `HAND_POSE_UNREACHABLE`。
  - 原因：站位是参考在模型碰箱子之前按箱子原位走好的，交接时参考按箱子新位置重算抓取但不重新走位（梯子的规矩）。实验 2 的数显示这会很常见：第 1 级模型第一次合手时箱子已离开局位置中位 23 cm（27/27 超过 1 cm）。
- 停下报告总控，给了三个选项（A 照原设计；B 交接时参考先重新走位；C 只在够不着时重新走位）。**总控 01:49 定：选 A，P、Q 照原设计跑、不改**（理由：四格只能差“谁做接触前 / 接触后”，站位四格都归参考、第 1 级里箱子被推远参考也不重新走位；“把箱子推出够得着的范围”正是接触前归模型的后果，Q 应该如实量到；Q 低而第 2 级高，读法是“接触前这一段不能交给模型”，机制用已加的读数描述）。另加一格 Q2（选项 B），排在 P、Q 之后，不进四条主比较，见下一节。

## 附加格 Q2（总控 01:49 加；看了 Q 的两个开发回合之后加的）

**是怎么加的**：Q 的两个开发回合里，模型伸手把箱子推远了 12–16 cm，参考按原站位接手、往里压被规划器拒收（见上一节）。总控 01:49 定 P、Q 照原设计跑，另加这一格，**是看了这两个开发回合以后才加的**，不进四条主比较。规则在 Q2 开跑前写定、提交（总控随后回复，定成下面这一条，不分情况）。

**规则（只有一条）**：和 Q 完全相同（站位以后马上问模型、模型可以伸手、提示词和回给模型的话逐字相同），只改交接那一刻：模型第一条合手指令（不执行，和 Q 一样）的那一刻，**参考把它自己的整段抓取从头做一遍**，按这一刻箱子的位置和朝向算：

1. 走到抓取站位（参考自己的“走到站位”那一段原样调用，`plan_box` 从走位那一步重新开始、走位次数清零；已经在它的容差内就是一步不走）；
2. 靠近路径 via、over、pre（参考自己的三条，日志里记成 `regrasp`）；
3. 合两只手 → 往里压 → 抬起 → 往身体收 → 后退；之后和第 2 级一样（放下段放低、松开归参考，张手的时机归模型，参考撤手、退开，模型说完成）。

也就是“箱子被模型推过以后，整套交给参考”。没有“已经在容差内就直接从合手开始”的分支：不走位的回合也照样先做 via、over、pre。模型一直不合手的回合和 Q 一样照常判、算失败、单独数。参考的规则一个不调；参考的走位被拒、靠近路径或往里压被规划器拒收时照梯子的规矩停下（同 Q）。

**加的读数**（`exp4_crossover_analysis.py`，其余读数同 Q，交接那一刻同 Q = 模型第一条合手）：

- 交接以后参考实际重新走了位的回合数（发过走或转的），和没走的回合数；走了位的回合逐个列出走、转指令的条数和骨盆在水平面上挪了多远（cm，从交接那一刻到重新走位结束）。
- 交接以后参考被拒收的指令（条数、理由、停下的回合），和“没拒收、合上了、却没拿住 2 s”的回合分开数（同 Q）。

**比较**：Q2 对 Q（只差交接时参考重新走位、重做靠近路径）、Q2 对第 2 级（只差接触前模型碰过箱子、参考重新做了一遍），同样 30 个配对回合、精确 McNemar、门槛相同（差 25 个百分点以上且 p < 0.01），两种读法各算。脚本 `verdict_q2` 机械生成读法：

- Q2 对 Q：Q2 高且过门槛 → “重新走位补回了过门槛的一截”；Q2 低且过门槛 → “重新走位反而更差”；没过 → “没测出差别（说明不了重新走位有没有用）”。
- Q2 对第 2 级：Q2 低且过门槛 → “箱子被模型推过以后，重新走位也补不回全部”；没过 → “没测出差别”（不写“一样”）；Q2 高且过门槛照写。

**限定语（Q2 的结论都带）**：

- **Q2 里模型摆的手的位置一律不保留**：交接以后参考从走位、靠近路径做起，模型在接触前留下的只有“箱子被挪到了哪里”和“过了多久”。所以 Q2 量的不是“模型的接触前”，是“模型碰过箱子以后，参考从头再做一遍”。
- Q2 是看了开发回合才加的，不是开跑前就有的设计；它和 Q 同一天、同一台机器，但比 P、Q 晚开跑。
- 参考重新走位时，它的走路指令会把手臂带回走路的姿态（参考自己的走位段就是这样，见 `exp3_scripted.py` 走位那段的注释），所以走过位的回合，合手前的手完全是参考重新摆的；没走位的回合，靠近路径从模型留下的手的位置出发。
- 每个回合多了一段参考的动作，用时更长；名额只算模型自己的（参考代发的不算），和 Q 相同。

**跑法**：代码在单独的工作副本 `_local/worktrees/p3-exp4-q2`（本节所在的提交）；Q2 的改动只加在 Q2 的分支上，P、Q 的指令流一条不变（离线测试 P、Q 那几条照旧通过），P、Q 的正式回合照旧用 207fd64 的工作副本跑完。先在 90000、90002 上各跑一个开发回合（`p3e4dev`，不算结果），看交接以后是不是“走位（或不走）→ via、over、pre → 合手 → 往里压 → 抬起”；**P、Q 至少有一格跑完以后**才起 Q2 的正式回合（`p3e4eval`，配置 `cross_q2_codex`，标签 `cq2x`，命令同 Q，只换这两处），全部加起来不超过 4 个并行回合。开跑前同样核对登录、程序文件、出口和节点。离线测试加了两条：不推箱子时参考不走位、照样从 via 做起，指令和参考自己在同一局面下的相同；箱子被推开 25 cm 时参考先走位（骨盆挪了 10 cm 以上）再做整段抓取，箱子放上层板。

## 结果

（待跑）
