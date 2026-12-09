# Terms · 术语

| Term | 中文 | Meaning · 含义 |
|---|---|---|
| representation | 表征 | What the activations carry about the input or the task. 激活里携带的关于输入或任务的内容。 |
| activation | 激活 | The value of a named place in the network on one input. 网络中某个有名字的位置在一次输入上的取值。 |
| residual stream | 残差流 | The vector each layer reads from and writes to. 每一层读取并写入的那个向量。 |
| probe | 探针 | A small model fitted to read a quantity from activations; shows presence. 从激活里读出某个量的小模型；只说明该量存在。 |
| direction | 方向 | A vector in activation space associated with a quantity. 激活空间里与某个量相关的向量。 |
| decoder direction / used direction | 解码方向 / 使用方向 | The direction a probe reads along, and the direction whose change moves the output; they can differ. 探针读取所沿的方向，和改动后输出随之改变的方向；两者可以不同。 |
| feature | 特征 | A unit of a learned dictionary, intended to stand for one thing. 学到的字典里的一个单位，意图是代表一件事。 |
| dictionary (sparse autoencoder) | 字典（稀疏自编码器） | A set of directions that rebuilds activations from few active units. 一组方向，用少数激活的单位重建激活。 |
| superposition | 叠加 | More features than dimensions, stored along non-orthogonal directions. 特征多于维数，沿不正交的方向存放。 |
| circuit | 回路 | Components and connections that carry a behaviour on a set of inputs, with what each part does. 在一类输入上承担某个行为的部件与连接，以及每部分的作用。 |
| counterfactual | 反事实 | An input that differs from the original in one variable. 与原输入只差一个变量的输入。 |
| intervention | 干预 | Changing an activation or weight and measuring the output. 改动激活或权重并测量输出。 |
| ablation | 消融 | Replacing a component's output by its mean, a resample or zero. 把一个部件的输出换成均值、重采样值或零。 |
| activation patching | 激活替换 | Copying an activation from one run into another. 把一次运行里的激活复制到另一次运行里。 |
| interchange intervention | 互换干预 | Swapping only the part of an activation that lies in a subspace. 只互换激活落在某个子空间里的部分。 |
| steering | 引导 | Adding a direction to activations to shift behaviour. 往激活上加一个方向来改变行为。 |
| attribution | 归因 | Splitting an output among inputs, components or training examples. 把输出分摊到输入、部件或训练样本上。 |
| reference measurement | 参考量 | The same quantity measured where no effect is expected. 在不应有效应的情况下用同样方法测得的量。 |
| reference model | 参考模型 | A small model whose mechanism is known in advance. 机制事先已知的小模型。 |
| faithfulness, completeness, minimality | 忠实、完备、最小 | The circuit alone gives the behaviour; the rest alone does not; each part is needed. 只留回路行为仍在；只留其余部分行为不在；每一部分都需要。 |
| ability profile | 能力刻画 | What a model can do, unprompted or not, under which conditions, at what cost. 模型能做什么、是否主动、在什么条件下、代价多少。 |
| ceiling, usual, adverse | 上限、常态、不利条件 | The best under stated resources, the level when working alone, the level when conditions are bad. 给定资源下的最好水平、独立工作时的水平、条件不利时的水平。 |
| unprompted | 无人提示 | Done without being asked or pointed to. 没有人要求或点明时自己去做。 |
| tendency | 倾向 | A rate of behaving one way under stated conditions. 在给定条件下以某种方式行动的比例。 |
| taste | 品味 | Choosing what is worth doing given the goal, and saying what would change the choice. 结合目标选出值得做的事，并说明什么会改变这个选择。 |
| insight | 洞察力 | Forming the hypothesis that matters from results, without being pointed to it. 没有人点明时，从结果里提出要紧的假设。 |
| calibration of predictions | 预测的校准 | Agreement between stated probabilities and how often things happened. 说出的概率与实际发生比例的一致程度。 |
| harness | Harness | The system around a model: prompts, tools, memory, loop. 模型外层的系统：提示词、工具、记忆、循环。 |
| channel | 通道 | Where a piece of information enters: system prompt, user message, tool result, memory. 信息进入的位置：系统提示词、用户消息、工具返回、记忆。 |
| scene | 场景 | The context of one decision, with the question and options. 一次决策的上下文，连同问题和选项。 |
| equivalent, material, delivery change | 等价、实质、送达变化 | Same facts in another form; a changed fact or goal; what a harness did on the way. 同样的事实换了形式；事实或目标变了；Harness 在途中做的事。 |
| delivery | 送达 | What of a tool result reached the model's context. 工具返回中进入模型上下文的部分。 |
| decision point | 决策点 | A saved state from which a run can be continued in several ways. 一个保存下来的状态，可以从它用几种方式继续运行。 |
| branch | 分支 | One way of continuing from a decision point. 从决策点继续的一种方式。 |
| run record | 运行记录 | Every step's input, action and the run's outcome. 每一步的输入、动作和这次运行的结果。 |
| shortcut | 捷径 | A cue that predicts the label in the data and is not the thing of interest. 在数据里能预测标签、却不是所关心对象的线索。 |
| symbolic distillation | 符号提炼 | Fitting a closed-form expression to what a network learned. 对网络学到的关系拟合闭式表达式。 |
| grokking | grokking | Held-out accuracy rising long after the training set is fitted. 训练集拟合很久之后，留出数据上的正确率才上升。 |
