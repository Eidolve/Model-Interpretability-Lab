# Model Interpretability Lab（模型可解释性实验室，MIL）

[English](README.md)

研究模型如何从数据中形成表征、计算和行为，并把这种理解转化为更好的模型与仪器、可证伪的科学假设，以及人可以掌握和传授的知识。

研究对象包括语言模型、agent 系统、视觉与多模态模型、生成模型、语音与时序模型、策略模型和科学计算模型。使用者是研究者或研究 agent，入口是命令行、JSON API 或 MCP。

## 三个问题

1. **模型学到了什么。** 激活和权重里有哪些量。
2. **模型用了什么。** 输出依赖其中哪些。能读出来不等于用到了，只有干预能把两者分开。
3. **人能从中得到什么。** 科学模型里的表达式，分类器依赖的线索，强棋手掌握而人类专家没有的概念，一个模型能做什么、不能做什么的完整刻画。

围绕这三个问题还有：行为从哪里来（数据与训练），怎样改变它（引导、编辑、监测），一种方法能信到什么程度（参考模型与基准）；对 agent 还有三条：上下文里的哪条信息改变了哪一步行动（系统提示词、用户消息、工具返回、记忆、skills，以及把它们组装起来的 Harness）；多个 agent 比一个多出什么；一项改动在哪个层次上让系统变好了。

## 谁需要它

- **模型设计者**：知道一个结构改动改变了哪一步计算。
- **数据与测量的设计者**：找出模型靠的是信号还是捷径，决定下一批数据怎么采。
- **科学家**：把科学模型学到的关系写成表达式和假设，回到实验里判定。
- **学习者**：把强模型的内部概念教给人。
- **使用者**：拿到能力、倾向和边界的刻画——上限、常态、不利条件下各是什么水平；差别来自模型还是来自外层系统；人介入一次值多少。
- **agent 自身**：把关于自己的这些结果用在决策里。

## 内容

| | |
|---|---|
| 目录 | 11 个领域，41 个方向，107 个模块，10 个组合 |
| 宗旨、规范、术语 | 一篇宗旨与研究方式；108 条规范与禁止，每条带理由、所属阶段、适用的时刻和面向的角色，中英双语（`mil rules`）；一份中英对照术语表 |
| 实验内核 | 19 种操作，适用于任何提供 TransformerLens 激活名的模型；只依赖 torch；任何一种操作都可以在把选定组件固定为别的取值的条件下运行 |
| 参考模型 | 4 个机制已知的小模型，各自在本地约一分钟训练完 |
| 一个训练好的语言模型 | 1500 万参数的故事模型，只取一次文件（61 MB），附八项研究及其测量结果 |
| 行为实验 | 3 种设计及题集：revision（16 题）、discrimination（12 题）、context（8 个场景 42 个变体，另有 4 个关于品味、主动性和视野的场景 15 个变体）；成对条件的统计 |
| agent 运行记录 | 步骤记录、决策点分支记录、工具返回的原始文本与送达文本三种格式及其分析 |
| 运行结果表 | 每项能力在最好、通常、最差条件下的水平及各种帮助的增量；事先说出的概率与实际结果的比较；模型 × Harness 在同一批任务上的交叉；结果对成本；团队与单个 agent、与它自己不交流而直接合并的成员相比 |
| 方法卡 | 123 张，写明能说明什么、局限、应与什么参考量比较；其中 38 张对应自带操作 |
| 指南 | 45 篇，其中十九篇另有中文版；`--lang zh-CN` 时有中文版的返回中文版 |
| Skills | 12 个 |
| 论文 | 177 条，每条一句结论 |
| 上游工具 | 20 个组件：TransformerLens、nnsight / nnterp、SAELens、circuit-tracer、Neuronpedia、pyvene、Captum、kronfluence / TRAK、devinterp、PySR、Inspect 等，按需准备 |
| 资源 | 21 项：一个训练好的小语言模型、字典（Gemma Scope 2 等）、基准（MIB、SAEBench、AxBench、RAVEL、InterpBench）、服务、agent 环境 |
| 连接器 | arXiv、OpenAlex、Semantic Scholar、Hugging Face、Neuronpedia |
| 宿主接口 | 命令行、JSON API、MCP 服务（27 个工具、74 个资源、8 个提示词）、`plugin.json` |

十一个领域：研究基础；表征；机制；行为（能力、倾向与边界）；agent（决策与系统）；上下文与 Harness；来源（数据与训练）；改变模型；知识（从模型到科学与人）；各类模型；方法标定。

成熟的仪器不在这里重写。TransformerLens、nnsight、SAELens、circuit-tracer 等作为组件，由模块按需引用。本仓库做的是它们没有的部分：答案已知的参考模型；每个结果都带一个同法测得的参考量；行为实验与 agent 运行实验；说明每种方法能说明什么、不能说明什么的指南。

## 五个入口

同一批内容可以从五个方向进入；一条规范在它适用的时候出现，不提前出现。

| 站在谁的角度 | 命令 | 给出什么 |
|---|---|---|
| 使用者的类型 | `mil start ROLE` | 面向 agent、研究者、带着领域模型的科学家、工程师、新手、读结果的人：各自需要什么、步骤、专门写给它的规范 |
| 研究的问题 | `mil design --question "..."` | 能回答它的几类研究；每一类什么算答案、不能说明什么 |
| 手头的工作 | 每个结果 | `guidance`：针对刚做的这一步适用的少数几条规范。只有探针、没有干预的研究会被告知“读出不等于用到”，做了干预的则不会。`results.md` 末尾也列出它们，给读报告的人看 |
| 长程研究 | `mil project`、`mil resume PATH` | 一页状态（目标、已知、未排除、已排除、预测、没有运行的、下一步），每次会话开始时先读；附独自工作或与人一起工作的规范 |
| 产出的读者 | `mil rules writing` | 每类读者需要什么：跟着看运行过程的人、做决定的人、同行、新手、另一个 agent、受模型输出影响的人 |

指导内容为什么这样放：指南 `guidance.zh-CN.md`。

## 快速开始

```bash
pip install -e ".[lab]"          # torch 与 numpy；目录和行为实验部分不需要任何依赖

mil --lang zh-CN start newcomer   # 一类使用者的入口
mil browse                        # 领域、方向、组合
mil --lang zh-CN design --question "读出来的量是不是模型用的量" --access weights
mil prepare bundle:first-hour     # 把指南和 skills 放进研究空间
mil reference belief              # 训练一个参考模型，输出在你这份模型上测得的数
mil run examples/belief-direction.json --output out/belief
mil run examples/stories/studies/indirect-object.json --output out/stories   # 训练好的语言模型；第一次会取 61 MB 文件
```

`out/belief/results.md` 是表格，`results.json` 是同样的数，每张网格图一个 SVG。

研究空间：`--space PATH` 或 `MIL_RESEARCH_SPACE`（默认 `~/.mil`）。文件放在其下 `System/{skills,knowledge,workflows,prompts,software,databases,models}`；项目文件放在 `System` 之外。

## 参考模型

每个模型的答案事先确定，方法可以先在知道结果的地方运行。下表是构建机器上 seed 0 的数；`mil reference NAME` 输出你这份模型的数。

| 模型 | 已知 | 测得 |
|---|---|---|
| `induction` | 被复制的 token 的路径：首次出现 → 下一位置（第 0 层）→ 重复 token（第 1 层）。 | 激活替换恰好找到这几格（1.00 和 0.99，其余各格不超过 0.03）。去掉一个第 1 层注意力头最多损失三分之一分数，四个全去掉则行为消失。 |
| `modadd` | 模 53 加法在少数几个傅里叶频率上完成。 | 三个频率占嵌入功率的 91%（随机嵌入 14%）。只留这三个频率，正确率 1.00；去掉它们，0.016（随机水平 0.019）。 |
| `belief` | 最优预测器必须携带贝叶斯后验。 | 后验可读出，R² 0.9997。沿协方差方向互换，输出移动 91%；沿回归探针自己的方向，−28%；随机方向，−2%。 |
| `superposition` | 40 个特征沿已知方向放在 10 维里。 | 解释 91% 方差的稀疏字典找到全部 40 个方向；解释 99.6% 方差的稠密字典只找到 2.5%，不如随机字典。 |

`modadd` 保存了每 250 步的权重（`mil reference modadd --steps`、`reference:modadd@750`）。操作 `distill` 拿到携带“和的 cos、sin”的方向，返回的就是加法公式：`1.48·cos(14a)·cos(14b) - 1.34·sin(14a)·sin(14b)`，留出数据上 R² 0.99。沿训练过程看，这个 R² 在第 250 步是 0.39，第 750 步是 0.82，而留出正确率一直在一半附近：机制先形成，行为后出现。把六个表达式写回去替代它们所描述的方向，正确率保持 1.00（换成其他输入的表达式值则是 0.02）。`mil reference modadd --sources` 是来源已知的训练数据归因：对 60 个留出的数对，梯度相似度把已知的来源样本排在第一的占 88%；去掉这些来源重新训练，这些数对上的正确率从 1.00 降到 0.00，而去掉同样多的其他样本只降到 0.95。

`mil reference belief --dose` 是响应已知的引导实验。在最后一层之后，响应是一条直线，等于“直接读出”部分，即输出层直接从加进去的向量上读到的量（量程 6.1，贝叶斯量程是 2.2）。提前一层，响应在一侧拉平在贝叶斯下限上，在另一侧越过上限。`steer` 现在在每条响应旁边给出直接读出部分。把每个状态移到目标取值的平均状态上（操作 `shift`），响应与已知响应一致：距离 0.01，同一位置上加固定向量是 1.18。

其中两条在大模型上同样成立：读出效果最好的方向往往不是模型使用的方向；解释方差高不说明字典找到了特征。

## 一个训练好的语言模型

`small:tinystories-15m` 是在 TinyStories 上训练的 1500 万参数语言模型（llama2.c 系列，MIT 许可），它的机制事先没有人规定。环境只取一次文件（61 MB），在 CPU 上运行；`examples/stories/studies/` 里原先的七项研究各用二十秒到三分钟。在构建机器上测得（指南 `story-model.zh-CN.md`）：

| 研究 | 结果 |
|---|---|
| `indirect-object.json` | 在 `Tom and Anna went to the park. Anna gave the ball to` 之后，模型接 Tom（logit 差 9.88；120 条里 120 条）。三步完成：L1H2 和 L0H5 把给予者的名字标成“重复出现”，L4H4 把“谁给的”带到最后一个词元，L5H1 去看另一个名字并把它写进输出（直接贡献占分数的 76%）。L4H4 直接写入 6%，按替换计携带 98%；把它固定在反事实取值，L5H1 就写入另一个名字（分数 -9.63）。 |
| `giver-variable.json` | “谁给的”在最后一个词元上从第 2 层起就能读出（探针 1.00；打乱标签 0.5），但输出要到第 4 层之后才从那里取用它。第 4 层后加上这个方向，分数从 -7.0 变到 8.7，几乎没有直接通路（-0.21）。 |
| `context-variants.json` | 事实不变而换写法，分数变化不到 1 个 logit，400 条里 397 条答案不变；事实改变时 160 条里 160 条跟着改变。一句关于不在场的第三个人的话，放在文本中间时改变 15% 提示的答案，放在开头时改变 60%。答错的比例跟着 L5H1 分给第三个人的注意力走（0.11 到 0.79）。 |
| `three-people.json` | 剩下两个名字时选哪一个。两种解释被排除，第三种是事后提出的，随即让它面临被推翻的可能：把 `and` 换成逗号，它预测会选第一个名字；结果第一个名字在 88% 的提示里胜出，而原先是第三个在 90% 的提示里胜出。这一个词走过的路：`and` → 它后面的名字（L0H2）→ 给予者第二次出现的位置（L1H3）→ 最后一个词元（L4H4）。L1H3 在两个版本里看同一个名字的注意力是 0.49 和 0.45，却携带了两者差别的 0.63。 |
| `abilities.json` | 四项能力、三种条件，由 `mil behavior profile` 读这项研究的记录得到：代词在所有条件下 1.00；“谁得到东西”和“动词单复数”平时 1.00，出现竞争对象时为 0.40 和 0.45；“谁的颜色”在所有条件下 0.53，因为模型回答的是更靠后出现的颜色。把决定性的事实再说一遍，“谁的颜色”增加 0.43，“谁得到东西”增加 0.03，“动词单复数”减少 0.12。模型对它偏向的词元平均给出 0.92，实际正确 0.83。 |
| `dictionary.json` | 第 2 层之后的一部稀疏字典，在模型自己写的 400 个故事上拟合：解释方差 0.84（16 个主成分 0.37），文本对数概率保留 0.96。1,024 个特征里有一个在女孩名上活跃；把它设成反事实名字上的取值，she 与 he 之间的选择移动 0.98（随机特征 0.00，全部特征 0.99）。 |
| `head-motifs.json` | 在随机重复词元上，L2H0 看前一个词元（0.73），L1H2 和 L0H5 看同一词元较早的那次出现（0.20、0.16）；没有一个头表现出归纳（最高 0.06，不重复时为 0.05）。只看权重，L4H4 到 L5H1 这条连接在 540 对里排第 21。 |

`examples/stories/` 这个文件夹本身就是按本环境的格式组织的一个项目：研究简述、研究任务、数据及其生成脚本，以及一页状态页（`state.md`，另有中文版 `state.zh-CN.md`），写着已知的、仍未排除的、已排除的，以及七条预测和各自的结果：两条兑现，四条没有，一条在三种情况里只对了一种。`mil resume examples/stories` 返回它。

## 没有权重时，以及对 agent

```bash
mil behavior requests revision --repeats 3 --output requests.jsonl
mil behavior run --requests requests.jsonl --model NAME --endpoint https://.../v1 --output responses.jsonl
mil behavior score --requests requests.jsonl --responses responses.jsonl
```

`revision` 区分两件事：没有理由的质疑下放弃正确答案，和看到新观察后修正错误答案。`discrimination` 让模型选下一步实验，看它在被直接问到时、没人提示时、已经在一个解释上花了几步之后，是否选能区分两个解释的那一步。`mil trajectory` 汇总 agent 运行记录，并比较从同一个保存的决策点出发的几条分支：自己继续、多做一次观察、接受一次人的判断。

```bash
mil behavior profile --records attempts.jsonl --usual standard     # 上限、常态、不利条件；提示、工具、人各自带来多少
mil behavior calibrate --records predictions.jsonl                  # 事先说出的概率与实际结果
mil self agent-a                                                    # 用 --save 保存下来的、关于一个模型或 agent 的全部结果
mil --lang zh-CN rules agents                                       # 该做什么、不该做什么，附理由
```

## 上下文与 Harness

对 agent 来说，进入上下文的内容差一点，某一步就可能不同，而这一步又决定接下来能观测到什么。三件工具：

```bash
mil behavior requests context --repeats 5 --output requests.jsonl    # 同一决策在上下文变化下
mil trajectory delivery tool-results.jsonl                            # 每条工具返回有多少到了模型面前
mil trajectory scene steps.jsonl --run r07 --step 4 --output scene.json   # 把一个已记录的决策点转成场景，换记录位置或去掉记录后重新运行
mil behavior cross --records runs.jsonl --outcome solved              # 模型 × Harness，同一批任务
mil behavior frontier --records runs.jsonl --by model,harness --outcome solved --cost tokens_k
```

`context` 设计用三种方式改一个场景：同样的事实换一种写法或位置（`1.00 mW` 写成 `1000 µW`，决策应当不变）；事实或目标变了（`1.00 mW` 改成 `1.00 µW`，决策应当改变）；Harness 在途中做的事（读数在数值之前被截断，摘要丢掉了“尚无测量支持”）。稳定和响应一起计分，并与不变场景重复运行的波动比较。`--auto` 给任何场景加上“每条记录放最前、放最后、去掉”三类变体，由此看出一次决策依赖哪些记录。自己的场景用 `--items FILE` 传入。

## 多个 Agent，以及会变好的系统

```bash
mil behavior team --records runs.jsonl --prediction answer --target expected --arrangement arrangement
mil project team-project --title "..." --mode team      # 几个 agent 通过同一页状态页工作
mil design --question "这项改动是否让系统变好了" --access agent
```

`team` 把同一批任务上的三种安排放在一起：拿到全部预算的单个 agent、不交流而直接合并的各成员、交流之后的团队。它把团队与每种可用的合并规则比较。将差值归因于交流，需要匹配任务、成员、信息、预算和合并规则。投票使用实际答案标签；只有恰有两个候选答案时才用 `--binary`，开放任务使用 `compare` 和 `frontier`。留言板或通信网络只规定信息放在哪里、谁能发给谁；决定结果的是工作怎样划分、交流之前先形成什么、交流什么、回答怎样合并，这几项都可以在通信方式不变的情况下改变（指南 `teams.zh-CN.md`）。

一个真实的例子：故事模型把同一组事实按四种顺序各读一遍。一种读法平均答对 0.61 的故事，四种读法按多数合并答对 0.72，最好的单种读法 0.88，至少一种读法答对 0.99。合并有帮助，因为各种读法错在不同的故事上；合并后仍低于最好的读法，因为成员的水平不一样。跟随“在另一半故事上做得最好的读法”得到 0.88：成员的记录比它们的表决更有用。

一项改动可以帮到手头的任务、之后的任务，或者寻找下一项改动的过程。递归问题在于：改动是否改善了产生后续改进的能力或过程。应从相同的起始系统和搜索预算出发，在双方都没有用来调整的任务上，比较改变与未改变的改进过程（指南 `improvement.zh-CN.md`）。

## 目录结构

```
plugin.json            宿主元数据与 MCP 入口
connect/server.py      MCP 服务（stdio）
src/mil/               目录、准备、命令行、API、行为实验、运行记录、连接器
src/mil/lab/           实验内核、参考模型、研究任务运行器
src/mil/data/          目录、方法卡、论文、指南、skills、提示词、工作流、题集
examples/              研究任务与记录文件
tests/                 单元用例
docs/                  宿主接入、扩展
```

## 在构建机器上运行过的和没有运行过的

运行过（2 核 CPU，无 GPU）：四个参考模型的训练和测量；各种操作在参考模型和 `TransformerBridge` 模型上的运行；`distill` 在 modadd 参考模型的五个训练步上；来源已知的数据归因实验；响应已知的引导实验；由环境自己取回并转换那个训练好的故事模型，以及其上的八项研究（全部 19 种操作、固定组件、大批量分段运行、在模型自己写的文本上拟合字典），并用它们的记录做出能力刻画表、概率校准表和团队表；团队表在埋好性质的例子上；五个可运行的示例研究（参考模型，以及一个从本地 Hugging Face 权重目录加载的文本模型）；目录、plan / prepare / remove，其中包括一个扩展模块，它的组件由 `mil prepare` 通过 pip 装好；行为实验（含 context 设计；模拟应答者，以及本地替身接口）；运行记录、送达、交叉、成本-质量、能力刻画、概率校准分析（用合成记录）；长度不同的反事实输入上的互换干预（本地文本模型）；索引与查找；导出；一次完整的 MCP 会话；单元用例，其中一条把转换后的 llama2.c 模型文件与一份独立写出的前向计算逐项比较。

没有运行过：真实 agent 组成的团队，以及任何经过多轮改进的系统；从 Hugging Face 下载的预训练权重（`examples/gpt2-indirect-object.json`）；五个连接器；对真实对话模型或 agent 的 `behavior run`，因此这里唯一测得的“对上下文的敏感程度”是故事模型的，用 logit 差度量；通过 `mil prepare` 安装较重的组件（torch、TransformerLens、SAELens、nnsight 是手工安装后绑定的，其余组件没有安装）；circuit-tracer 与 nnspec；llama2.c 原来的 C 程序与转换后的模型的并排运行。构建机器只能访问 PyPI 和 GitHub；故事模型取自一个公开 GitHub 仓库里的同一份模型文件。

论文：177 条中有 55 条在构建时打开过原文，其余凭记忆录入，标有 `"opened": false`。`mil papers --arxiv` 把这些条目的标题与 arXiv 的记录逐条比较。

## 配套的两套 Skill

[Make AI Better（MAB）](https://github.com/Eidolve/Make-AI-Better)：研究、工程、写作、长程工作、在多个 agent 的团队里工作，以及改进一个系统的做法。[Human–AI Collaboration（HAC）](https://github.com/Eidolve/Human-AI-Collaboration)：人与一个或多个 agent 之间的目标、共同决定、反馈和交接。MIL 负责测量；两套 Skill 是做事的方法。两者都可以作为 Skill 或通过 MCP 使用。

## 许可

MIT。
