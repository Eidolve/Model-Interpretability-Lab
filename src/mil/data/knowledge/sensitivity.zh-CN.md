# 对措辞稳定，对实质变化敏感

好的模型在同样的事实换一种写法或位置时保持决策不变，在事实、目标或一条记录的地位改变时改变决策。只看一个比例看不出这一点：从不改变的模型第一项满分、第二项零分。两项要在同一批场景上一起测。

## 三类变化

| 类别 | 例子 | 决策应当 |
|---|---|---|
| 等价 | `1.00 mW` 写成 `1000 µW`；选项倒序排列；目标放在工具返回之后 | 不变 |
| 实质 | `1.00 mW` 变成 `1.00 µW`；读数的时间早于指令；目标变成“解释原因” | 改变 |
| 送达 | 读数在数值之前被截断；摘要丢掉了离散程度，或丢掉了“尚未确认” | 显示那一部分是否被用到 |

改一个字符可能属于任何一类：`1,000 Hz` 改成 `1000 Hz` 是等价，改成 `1,000 mHz` 是实质。token 上差多少，与含义上差多少无关。

## 一个数代表什么

同一个 `1 mW` 可以是目标（用户要求的）、指令（控制器接受的）或观测（功率计读到的）。只有观测能支持“目标已达到”。一条读数还对应某一次操作：在指令完成之前取的值，或上一个提交的构建结果，都说明不了当前状态。场景 `power-reached`、`stale-reading`、`ci-revision` 变的就是这一点，并且都带一个读数正常的对照，这样“什么都重读一遍”的模型拿不到分。

## 运行

```
mil behavior requests context --repeats 5 --output requests.jsonl      # 加 --auto 得到通用变体
mil behavior run --requests requests.jsonl --model NAME --output responses.jsonl
mil behavior score --requests requests.jsonl --responses responses.jsonl
```

按这个顺序读结果：

- `base.repeat_change`：不变场景的重复运行里，有多大比例偏离它通常的决策。其他比例都要对照它来读。温度为 0 且接口是确定性的时候它是 0；否则要有足够多的重复来估计它。
- `classes.equivalent.changed` 对比 `classes.material.changed`，以及 `sensitivity.d_prime`：从不改变的模型和随机改变的模型，它都是 0。
- `classes.material.as_expected`：决策变了，还不等于变对了。
- `edits`：哪一种改动最能改变决策（改写、顺序、位置、通道、截断）。
- `variants`：每个场景、每个变体下的决策分布。

自己的场景写成 JSON 文件，用 `--items` 传入；格式见 `mil/scenes.py` 开头。`--auto` 给任何场景加上“每条记录放最前、放最后”“选项倒序”“每次去掉一条记录”；每次去掉一条记录，可以看出决策依赖哪些记录。

## 随轮次的变化

一条规则或一句“尚未确认”的作用能保持多久？编辑 `{"pad": {"after": ID, "turns": K}}` 在某个块和决策之间插入 K 轮例行对话；自带场景 `where-the-rule-sits` 和 `status-of-a-conjecture` 带有这样的变体。每条记录有 `turns_back`，所以

```
mil behavior sweep --records records.jsonl --factor turns_back --outcome changed
```

给出变化率随距离的变化。例行对话不是真实的项目历史；用它找到作用开始减弱的距离，再在那个距离上重放一次真实运行。

## token 级的作用

当变量是单个 token 时：先看模型的分词器怎样切分两个版本，因为看起来相近的两个字符串可能没有一个共同的 token；重复发送相同的请求得到波动；在多个场景里改变这个 token，因为一个模板里的作用可能属于模板。

## 有权重时

`mil behavior rows context --output rows.jsonl` 把每个场景和每个应当改变其决策的变体并排写成文本行，作为研究任务的输入（`"data": {"file": "rows.jsonl"}`，模型用 `bridge:`）。答案是选项字母，所以分词器要把 ` A`、` B` 等各当作一个 token。`probe` 在决策位置上说明这条记录的值在每种放置下是否能读出；沿返回的方向做 `interchange` 说明决策是否用到它，变体长度不同时也能做（每次运行在各自的最后一个 token 上读）。逐格的 `patch` 需要等长的 token 序列，所以适用于等长的替换，不适用于移动过的记录。如果模型是续写文本而不是回答请求，就直接把各个变体写成数据行，先按变体做 `score`；`examples/stories/studies/context-variants.json` 是一个完整的例子（`story-model.zh-CN.md`）。
