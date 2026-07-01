**OFT = Optimized Fine-Tuning**。

OpenVLA-OFT 不是 ACT 的变体，它和 ACT 的关系更准确地说是：

> **OpenVLA-OFT 借鉴了 ACT 里最核心、最有效的机器人控制 trick：action chunking，但它的主体仍然是 OpenVLA/VLA，不是 ACT。**

---

## 1. ACT 是什么？

ACT = **Action Chunking with Transformers**。

它是 ALOHA 系列里很重要的 imitation learning 方法。核心思想是：

[
\pi(a_{t:t+H-1} \mid o_t)
]

也就是模型不只预测当前一步动作 (a_t)，而是一次预测未来一段动作：

[
a_t, a_{t+1}, ..., a_{t+H-1}
]

这就叫 **action chunking**。

ACT 的典型特点：

1. 输入通常是多相机图像 + 机器人状态；
2. 用 transformer encoder-decoder；
3. 一次输出一个动作序列 chunk；
4. 动作是连续动作，例如关节位置、末端位姿、夹爪状态；
5. 主要做行为克隆 imitation learning；
6. 本身不是 VLA，因为它通常没有大规模语言视觉预训练能力。

你可以把 ACT 理解为：

> 一个面向机器人模仿学习的 transformer policy，擅长高频、连续、稳定地模仿遥操作轨迹。

---

## 2. OpenVLA 原版的问题

原版 OpenVLA 更接近 RT-2 路线：

[
\text{image + language} \rightarrow \text{LLM} \rightarrow \text{action tokens}
]

也就是把动作离散化成 token，然后像生成文本一样自回归生成动作 token。

问题是：

1. **动作是离散 token**，连续控制有量化误差；
2. **自回归生成慢**，一个动作维度一个维度吐 token；
3. **每次只生成较短动作**，高频控制不够舒服；
4. 对 ALOHA 这种高频、灵巧、双臂任务不太友好。

所以 OpenVLA-OFT 要解决的问题是：

> 怎么让 OpenVLA 从“像 LLM 一样吐动作 token”，变成“像机器人 policy 一样快速输出连续动作 chunk”。

---

## 3. OpenVLA-OFT 做了什么？

OpenVLA-OFT 的 OFT 是：

> **Optimized Fine-Tuning**

它是一个针对 VLA 微调的优化 recipe，主要包含：

| 改动                               | 作用                   | 和 ACT 的关系                  |
| -------------------------------- | -------------------- | -------------------------- |
| parallel decoding                | 不再逐 token 串行生成动作     | ACT 也不是自回归逐维吐动作            |
| action chunking                  | 一次预测未来多步动作           | 直接借鉴 ACT 的核心思想             |
| continuous action representation | 输出连续动作，不再只依赖离散 token | ACT 本来就是连续动作               |
| L1 regression loss               | 用回归损失训练动作头           | 和普通 imitation learning 更接近 |
| proprioception input             | 加入机器人本体状态            | ACT 也强依赖 proprioception    |

论文摘要里也明确说，OFT recipe 整合了 **parallel decoding、action chunking、continuous action representation、L1 regression objective**，并在 OpenVLA 上实例化为 OpenVLA-OFT。([arXiv][1])

---

## 4. 所以 OpenVLA-OFT 和 ACT 的关系是什么？

最准确的对比是：

| 维度                 | ACT                               | OpenVLA-OFT                        |
| ------------------ | --------------------------------- | ---------------------------------- |
| 全称                 | Action Chunking with Transformers | OpenVLA with Optimized Fine-Tuning |
| 本质                 | 从零训练的 imitation learning policy   | 预训练 VLA 的微调版本                      |
| 是否 VLA             | 通常不是                              | 是                                  |
| 是否用语言              | 一般弱或不用                            | 强语言条件                              |
| 是否用大规模 VLM/LLM 预训练 | 不用                                | 用 OpenVLA 的 VLM/LLM backbone       |
| 动作输出               | 连续 action chunk                   | 连续 action chunk                    |
| 训练目标               | 行为克隆，常见 L1/L2                     | L1 regression                      |
| 优势                 | 稳、快、适合特定任务                        | 有语言理解和跨任务泛化能力                      |
| 劣势                 | 泛化依赖数据覆盖                          | 模型大、部署复杂                           |

一句话：

> **ACT 是一个强 imitation learning baseline；OpenVLA-OFT 是把 OpenVLA 调成更像 ACT 那样输出连续动作 chunk 的 VLA fine-tuning 方法。**

---

## 5. 更直观的类比

你可以这么理解：

### 原版 OpenVLA

像一个会看图、听指令的大语言模型：

```text
image + language -> action token 1 -> action token 2 -> action token 3 ...
```

它的问题是动作生成偏“语言模型化”。

### ACT

像一个专业机器人模仿学习 policy：

```text
image + robot state -> [未来 50 步动作]
```

它的问题是语义理解和开放泛化弱。

### OpenVLA-OFT

就是想把两者结合：

```text
image + language + robot state
    -> OpenVLA backbone
    -> continuous action head
    -> [未来 H 步动作]
```

也就是：

> **保留 OpenVLA 的视觉语言泛化能力，吸收 ACT 的 action chunking 和连续控制优势。**

---

## 6. 面试里怎么说最稳？

你可以这样回答：

> OpenVLA-OFT 不是 ACT 的升级版，而是 OpenVLA 的一个 optimized fine-tuning recipe。它和 ACT 的关系主要体现在 action decoding 方式上：OFT 放弃了原版 OpenVLA 中较慢的自回归离散动作 token 生成，改成 parallel decoding、continuous action representation 和 action chunking，这些设计和 ACT 的核心思想非常接近。ACT 是从零训练的 transformer imitation policy，而 OpenVLA-OFT 是在预训练 VLA backbone 上加连续动作头做 fine-tuning，所以它同时具备语言视觉预训练能力和类似 ACT 的高频连续控制能力。

---

## 7. 一个关键判断

看到模型名字时可以这么分：

```text
ACT:
    robot imitation learning baseline
    transformer + action chunking
    no large VLM/LLM pretraining

OpenVLA:
    VLA foundation model
    image + language -> discrete action tokens

OpenVLA-OFT:
    OpenVLA backbone
    + optimized fine-tuning
    + continuous action chunking
    + parallel decoding
```

所以你问的核心答案是：

> **OFT = Optimized Fine-Tuning。OpenVLA-OFT 借鉴了 ACT 的 action chunking 和连续动作回归思想，但它不是 ACT；它是把 OpenVLA 微调成更适合真实机器人连续控制的版本。**

[1]: https://arxiv.org/abs/2502.19645?utm_source=chatgpt.com "Fine-Tuning Vision-Language-Action Models: Optimizing Speed and Success"
