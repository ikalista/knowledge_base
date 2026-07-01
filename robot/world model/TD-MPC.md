这篇是 **TD-MPC: Temporal Difference Learning for Model Predictive Control**，作者 Nicklas Hansen、Xiaolong Wang、Hao Su，arXiv 版本最后修订于 2022-07-19。它的核心不是“又一个 Dreamer”，而是把 **model-based planning 的短期精确性** 和 **model-free TD learning 的长期价值估计** 拼在一起，用一个任务导向 latent dynamics model 做 MPC。([arXiv][1])

## 1. 先给结论：这篇论文到底解决什么问题？

TD-MPC 想解决的是：

> 传统 model-based RL 如果做长 horizon rollout，模型误差会累积；如果只做短 horizon MPC，又太短视。
> TD-MPC 的做法是：**短期交给 learned latent dynamics + MPC，长期交给 learned Q/value function。**

所以它的规划目标可以理解成：

[
\max_{a_{t:t+H-1}}
\sum_{h=0}^{H-1}\gamma^h \hat r(z_{t+h}, a_{t+h})
+
\gamma^H \hat Q(z_{t+H}, a_{t+H})
]

其中前半段是短 horizon latent rollout 得到的 reward，后半段是 terminal value / Q，用来补足 planning horizon 之后的长期收益。

论文明确说，TD-MPC 使用 **task-oriented latent dynamics model** 做短期轨迹优化，并用 **learned terminal value function** 估计长期 return，二者通过 TD learning 联合训练。([arXiv][1])

一句话概括：

> **TD-MPC = latent world model + MPPI/CEM-style MPC + Q-learning/actor-critic。**

它不是纯世界模型，也不是纯 actor-critic，而是一个典型的 **model-based / model-free hybrid**。

---

## 2. 背景：为什么普通 MPC 不够？

MPC 的基本思想是，每一步都重新规划未来 (H) 步动作，只执行第一步：

[
a_t = \arg\max_{a_{t:t+H-1}}
\sum_{h=0}^{H-1} r(s_{t+h}, a_{t+h})
]

这个东西的优点是：
你不用学一个全局 policy，只要当前状态下在线优化动作序列即可。

但缺点很明显：

第一，**H 不能太长**。长了以后采样规划成本爆炸，learned model 的误差也会越滚越大。

第二，**H 太短就 myopic**。比如 Humanoid 跑步，短期最优可能只是站稳，但长期目标是往前跑。

论文也明确指出，MPC 做有限 horizon 规划通常只是局部最优，terminal value function 可以用来近似 planning horizon 之后的长期 return。([ar5iv][2])

所以 TD-MPC 的核心工程判断是：

> 不要强迫 world model 预测很远；只让它预测短期局部动力学。
> 长期价值不要靠 model rollout，而靠 TD learning 学出来的 Q function。

这点非常重要。它是 TD-MPC 和 Dreamer/PlaNet 这一路的关键差异之一。

---

## 3. TD-MPC 的模型结构：TOLD model

论文把它的 latent dynamics model 叫 **TOLD**：

> **Task-Oriented Latent Dynamics**

它不是普通的 reconstruction-based world model，不是预测 pixel，也不是预测完整 state。它只学习和 reward / value 相关的 latent dynamics。论文明确说，TOLD 只建模对 reward 有预测性的环境元素，而不是试图建模整个环境。([ar5iv][2])

TOLD 主要有 5 个模块：

| 模块                              | 作用                             | 类似于                     |
| ------------------------------- | ------------------------------ | ----------------------- |
| Encoder (h_\theta(o_t))         | 把 observation 编码成 latent (z_t) | representation model    |
| Dynamics (d_\theta(z_t, a_t))   | 预测下一 latent (z_{t+1})          | latent transition       |
| Reward (R_\theta(z_t, a_t))     | 预测单步 reward                    | reward head             |
| Q function (Q_\theta(z_t, a_t)) | 估计 state-action value          | critic                  |
| Policy (\pi_\theta(z_t))        | 给出候选动作，引导 planning             | actor / proposal policy |

论文强调，这些模块都可以用 **deterministic MLP** 实现，不需要 RNN gating，也不需要 probabilistic model。([ar5iv][2])

这点很硬核：
PlaNet/Dreamer 用 RSSM，有 stochastic latent，有 reconstruction loss；TD-MPC 则说：我不预测图像，不预测完整状态，我只要一个对控制任务有用的 latent dynamics。

---

## 4. 推理阶段：TD-MPC 怎么选动作？

推理时，它不是直接用 policy network 输出动作，而是做 planning。

流程大概是：

```text
当前 observation o_t
    ↓ encoder
latent z_t
    ↓
采样多条 action sequence: a_t, ..., a_{t+H-1}
    ↓ TOLD latent rollout
预测 reward + terminal Q
    ↓
选 return 高的 action sequence
    ↓
只执行第一步 a_t
    ↓
下一时刻重新规划
```

论文用的是 **MPPI: Model Predictive Path Integral control**，它类似 CEM/MPC 的采样优化：
先维护一个 action sequence distribution，比如高斯分布，然后采样很多 action trajectories，用 learned model rollout 评估 return，挑 top-K，再用这些 top-K 更新高斯分布参数。论文说 TD-MPC 在每个 decision step 都做 trajectory optimization，并只执行第一个动作，也就是 receding-horizon MPC。([ar5iv][2])

重点在 return 评估：

[
G =
\sum_{h=0}^{H-1}
\gamma^h \hat r(z_h, a_h)
+
\gamma^H \hat Q(z_H, \pi(z_H))
]

前面是短期 model rollout reward，最后是 terminal Q。

这就是它名字里 **TD learning for MPC** 的含义：
MPC 负责搜索短期动作序列，TD 学出来的 Q 负责估计长期价值。

---

## 5. 为什么还要学一个 policy？

TD-MPC 里面有一个 policy (\pi_\theta)，但它不是最终唯一执行的 actor。

它有两个用途：

第一，用来计算 Q target。
标准 Q-learning target 需要：

[
y_t = r_t + \gamma Q_{\bar\theta}(z_{t+1}, \pi_\theta(z_{t+1}))
]

如果每次 target 都靠 MPC 搜索动作，会非常贵。论文也说，TD objective 需要估计下一步动作价值，但用 planning 来计算会非常昂贵，所以改为学习一个 policy 来近似最大化 Q。([ar5iv][3])

第二，用来引导 planning。
推理时不只从高斯分布里采样动作序列，也会加入 policy 产生的候选轨迹。如果 policy 轨迹好，它会进入 top-K；如果不好，就被排除。论文称这是 policy-guided trajectory optimization。([ar5iv][2])

所以这里的 policy 更像：

> 一个 proposal policy / amortized planner / Q target helper。

不是 SAC 里那种“部署时直接 actor 一把梭”的角色。

---

## 6. 训练目标：TD-MPC 到底怎么训？

训练时，从 replay buffer 里采一段长度 (H) 的真实 trajectory：

[
(o_t, a_t, r_t, o_{t+1}, ..., o_{t+H})
]

然后：

1. 只把第一个 observation 编码成 latent：

[
z_t = h_\theta(o_t)
]

2. 后面全部用 learned dynamics 递推：

[
\hat z_{t+1} = d_\theta(z_t, a_t)
]

[
\hat z_{t+2} = d_\theta(\hat z_{t+1}, a_{t+1})
]

3. 每一步都预测 reward、Q、policy，并计算 loss。

论文的总 loss 是 temporal weighted objective，近端预测权重大，远端预测权重小。它包含三类核心 loss：reward prediction、value prediction、latent state consistency。([ar5iv][3])

可以简化写成：

[
\mathcal{L}
===========

\sum_{h=0}^{H}
\rho^h
\left(
\lambda_r \mathcal{L}_r
+
\lambda_Q \mathcal{L}_Q
+
\lambda_z \mathcal{L}_z
\right)
]

### 6.1 Reward loss

[
\mathcal{L}_r
=============

\left|
\hat r_{t+h} - r_{t+h}
\right|^2
]

它让 latent dynamics 预测出来的 latent 对 reward 有用。

### 6.2 Q / TD loss

[
\mathcal{L}_Q
=============

\left|
Q_\theta(\hat z_{t+h}, a_{t+h})
-------------------------------

\left(
r_{t+h}
+
\gamma Q_{\bar\theta}
(
z_{t+h+1},
\pi_\theta(z_{t+h+1})
)
\right)
\right|^2
]

这里 (\bar\theta) 是 target network，也就是 slow-moving average / EMA 网络。论文说 value target 和 latent consistency target 都用了 target network。([ar5iv][3])

### 6.3 Latent consistency loss

这是 TD-MPC 非常关键的设计。

它不是让 model 预测 (o_{t+1}) 或 pixel，而是让 predicted latent 对齐 target encoder 编码出来的真实 next latent：

[
\mathcal{L}_z
=============

\left|
\hat z_{t+h}
------------

\text{sg}(h_{\bar\theta}(o_{t+h}))
\right|^2
]

其中 sg 是 stop-gradient。

这相当于：

> model rollout 出来的 latent，要和真实 observation 编出来的 latent 保持一致。
> 但不需要重建 observation。

论文明确说，latent consistency loss 避免了直接预测 observation，使 model learning 与输入模态无关。([ar5iv][3])

这点和 Dreamer 很不一样。Dreamer 的 RSSM 通常有 image reconstruction / reward / continuation 等目标；TD-MPC 认为预测 pixel 太浪费，因为 shading、texture、background 这些东西对控制可能没用。论文在 introduction 里明确批评了 state/video prediction 会建模无关细节，并提出用 reward-driven latent representation 和 latent consistency 来替代。([ar5iv][2])

---

## 7. 和 Dreamer / PlaNet 的关键差异

你可以这样记：

| 方法                   | 学什么 model                                   | 怎么用 model                          | 动作怎么来                   |
| -------------------- | ------------------------------------------- | ---------------------------------- | ----------------------- |
| PlaNet               | RSSM + reconstruction                       | latent planning                    | CEM/MPC                 |
| Dreamer              | RSSM + reconstruction                       | latent imagination 训练 actor-critic | actor 直接输出              |
| TD-MPC               | TOLD: reward/value-oriented latent dynamics | online latent MPC + terminal Q     | MPPI planning，policy 辅助 |
| MuZero/EfficientZero | reward/value/policy latent model            | MCTS                               | 离散动作搜索                  |
| TD-MPC2              | TD-MPC 的 scalable 后续版本                      | 类似方向，更大规模                          | continuous control      |

TD-MPC 和 Dreamer 最大的差异不是“有没有 latent model”，而是：

**Dreamer 学的是 generative world model，TD-MPC 学的是 control-oriented predictive model。**

Dreamer 的想法是：
我学一个比较完整的 latent world model，然后在 dream rollout 里面训练 actor 和 critic。

TD-MPC 的想法是：
我只学对任务 reward/value 有用的 latent dynamics，然后在线用 MPC 搜动作，长期靠 Q 补。

论文实验部分也把 PlaNet、Dreamer、Dreamer-v2 作为 baseline，指出它们学习模型时使用 reconstruction loss，而 TD-MPC 选择 latent consistency + reward/value learning。([ar5iv][3])

---

## 8. 为什么它适合连续控制？

这是 TD-MPC 的一个很重要卖点。

MuZero / EfficientZero 也学 latent dynamics + reward + value，但它们通常依赖 MCTS，天然适合 discrete action。连续动作一旦离散化，维度爆炸。论文指出 MuZero/EfficientZero 需要离散动作空间，在高维连续动作任务，比如 Walker Walk、Cheetah Run，离散化不可行；而 TD-MPC 可以处理高维连续动作。([ar5iv][3])

TD-MPC 用 MPPI / sampling-based MPC，本质是在连续 action sequence 空间里优化：

[
a_{t:t+H-1} \sim \mathcal{N}(\mu, \sigma)
]

每次采样、rollout、筛 top-K、更新 (\mu,\sigma)。

所以它更适合机器人控制、MuJoCo、DMControl 这种 continuous control。

论文还特别强调 TD-MPC 能扩展到 Dog 任务的 38 维连续动作空间。([ar5iv][3])

---

## 9. 实验结果怎么看？

论文在 DMControl 和 Meta-World 上评估 TD-MPC，覆盖 state-based、image-based、multi-modal、goal-conditioned、multi-task 等设置。([ar5iv][3])

比较重要的结论：

1. **在复杂连续控制任务上，TD-MPC 通常优于或匹配 model-free / model-based baseline。**
   论文说在 Humanoid、Dog、Meta-World Bin Picking 等复杂任务上收益更明显。([ar5iv][3])

2. **Dog / Humanoid 是亮点。**
   论文称 TD-MPC 可以在 1M environment steps 内解决高维 Humanoid 和 Dog locomotion 任务，其中 Dog 动作空间可到 38 维。([ar5iv][3])

3. **image-based RL 上也能打。**
   TD-MPC 没有专门为 image-based RL 大量调参，但在 DMControl pixel benchmark 上能和 DrQ-v2 / Dreamer-v2 竞争。([ar5iv][3])

4. **hard exploration 仍然是弱点。**
   论文也承认在 Finger Turn Hard 这种 hard exploration 任务上，TD-MPC 的 sample efficiency 不如 SAC / LOOP，说明它的 exploration 机制还比较朴素。([ar5iv][3])

5. **更多 planning compute 通常更好，但可以降推理成本。**
   论文分析了 planning horizon 和 iterations 的影响，发现复杂任务上更多 planning 往往提升性能；但训练后推理时可以减少 iterations 而不明显掉性能，甚至可以直接用 learned policy，只是通常弱于 planning。([ar5iv][3])

---

## 10. 从代码/工程视角理解 TD-MPC

如果你要自己实现，可以把它拆成四个循环：

### 10.1 数据采集循环

```python
obs = env.reset()

while not done:
    z = encoder(obs)
    action = plan_with_mppi(z, model, reward_head, q_head, policy)
    next_obs, reward, done, info = env.step(action)
    replay.add(obs, action, reward, next_obs, done)
    obs = next_obs
```

### 10.2 MPPI planning

```python
def plan_with_mppi(z0):
    # action sequence distribution
    mu = previous_mu_shifted
    sigma = large_init_sigma

    for _ in range(num_iterations):
        action_sequences = sample_gaussian(mu, sigma)

        # add policy-guided trajectories
        policy_sequences = rollout_policy(z0, policy, dynamics)

        candidates = concat(action_sequences, policy_sequences)

        returns = []
        for actions in candidates:
            z = z0
            G = 0
            for h, a in enumerate(actions):
                r_hat = reward_head(z, a)
                G += gamma ** h * r_hat
                z = dynamics(z, a)

            terminal_a = policy(z)
            G += gamma ** H * q_head(z, terminal_a)
            returns.append(G)

        topk = select_topk(candidates, returns)
        mu, sigma = refit_distribution(topk, returns)

    return sample_or_mean(mu)[0]
```

### 10.3 Model / critic training

```python
batch = replay.sample_trajectory(H)

z = encoder(batch.obs[0])
loss = 0

for h in range(H):
    a = batch.action[h]

    r_pred = reward_head(z, a)
    q_pred = q_head(z, a)

    with torch.no_grad():
        z_target_next = target_encoder(batch.obs[h + 1])
        a_next = policy(z_target_next)
        q_target = batch.reward[h] + gamma * target_q(z_target_next, a_next)

    z_next_pred = dynamics(z, a)

    loss += (
        lambda_r * mse(r_pred, batch.reward[h])
        + lambda_q * mse(q_pred, q_target)
        + lambda_z * mse(z_next_pred, stopgrad(z_target_next))
    )

    z = z_next_pred

loss.backward()
optimizer.step()
ema_update(target, online)
```

### 10.4 Policy training

```python
z = stopgrad(z)
a = policy(z)
policy_loss = -q_head(z, a).mean()
```

这个实现轮廓基本就是 TD-MPC 的工程骨架。

官方 GitHub 也把 TD-MPC 描述为使用 TOLD model 和 terminal value function 做 MPC 的框架，并提供了 PyTorch 实现。([GitHub][4])

---

## 11. 这篇论文真正的贡献点

我认为有四个：

### 贡献 1：把 TD-learning 和 MPC 的接口做得很干净

传统 MPC 是：

[
短期 reward rollout
]

TD-MPC 是：

[
短期 reward rollout + terminal Q
]

这让短 horizon MPC 不再那么短视。

### 贡献 2：latent model 不做 reconstruction

它明确反对“预测整个环境”。
不预测 image，不预测完整 state，而是学 reward/value-oriented latent。

这非常符合机器人控制里的工程直觉：
机械臂抓杯子时，桌面纹理、光照阴影、背景墙颜色并不重要；重要的是 object pose、hand-object relation、contact dynamics、任务进度。

### 贡献 3：model、critic、policy 联合训练

TOLD 不是单独训练一个 dynamics model，再拿去给 planner 用。
它的 latent 是被 reward loss、TD loss、consistency loss 共同塑造的。

这会让 latent 更像一个 **control state**，而不是视觉表征。

### 贡献 4：continuous action 下的 learned-model planning

MuZero-style latent planning 在离散动作空间很好，但连续高维动作很麻烦。TD-MPC 用 MPPI/CEM-style sampling MPC，天然适合 continuous control。论文也强调 TD-MPC 可以扩展到 38 维连续动作的 Dog 任务。([ar5iv][3])

---

## 12. 它有什么局限？

### 局限 1：online planning 推理成本高

TD-MPC 每一步都要 sample 多条 action sequence，并在 latent dynamics 里 rollout。
虽然 latent MLP 很快，但它仍然比直接 actor forward 贵。

论文也承认可以推理时减少 planning iterations，或者直接用 policy，但 policy 通常弱于 planning。([ar5iv][3])

### 局限 2：依赖 reward 质量

TOLD 是 task-oriented。如果 reward 稠密、设计合理，它很强；如果 reward sparse 或 delayed，它的 latent 学习信号会弱。论文虽然说 TD-MPC 支持 sparse reward，但实验中也指出 hard exploration 任务 Finger Turn Hard 上不如 SAC/LOOP。([ar5iv][2])

### 局限 3：不是通用世界模型

它不会学完整环境生成模型。
所以如果你希望模型具备“换任务、换 reward、做视觉预测、做语言条件规划”的能力，TD-MPC 原版不是这个定位。

论文也说 TOLD 的 task-centric objective 适合相似 reward 结构的数据共享，但 general-purpose model 在不相关任务上可能更有优势。([ar5iv][3])

### 局限 4：对真实机器人还缺 sim2real/安全约束闭环

TD-MPC 原论文主要在 DMControl / Meta-World 上验证。真实机器人里还要考虑 action delay、contact discontinuity、observation latency、安全约束、domain shift、reset 成本等。它提供了很好的算法范式，但不是直接拿来就能跑真机量产的完整系统。

---

## 13. 和你最近看的机器人路线怎么连接？

你之前问过：
LLM 里的 pretrain → SFT → RL，在机器人里对应什么？

TD-MPC 处在“RL / online control”这一端，不是 VLA pretrain 这一端。

可以这样放：

```text
机器人 foundation/VLA 路线：
大规模视觉-语言-动作预训练
    ↓
behavior cloning / instruction tuning
    ↓
少量真实数据微调 / RL / online adaptation

世界模型 / 控制路线：
交互数据
    ↓
学习 latent dynamics / reward / value
    ↓
MPC 或 imagined rollout
    ↓
online control
```

TD-MPC 的定位是：

> 用交互数据学一个 task-oriented world model，然后通过 MPC 在线规划动作。

它和 ACT / Diffusion Policy / π0 这类 imitation policy 的关系是：

| 方法                      | 主训练信号                            | 是否显式学 dynamics | 部署时是否 planning           |
| ----------------------- | -------------------------------- | -------------- | ------------------------ |
| ACT                     | demonstration BC                 | 否              | 否                        |
| Diffusion Policy        | demonstration BC                 | 否              | 否，生成 action chunk        |
| π0 / VLA                | 大规模 robot data + VLM/VLA         | 通常不显式          | 通常否                      |
| Dreamer                 | reward + world model             | 是              | actor 执行，训练时 imagination |
| TD-MPC                  | reward + TD + latent consistency | 是              | 是，online MPC             |
| DreamZero / TD-MPC2 类方向 | world model + planning/control   | 是              | 取决于方法                    |

所以 TD-MPC 可以理解为机器人学习中的另一条路线：

> 不是“学一个强 policy 直接输出动作”，而是“学一个控制相关的 latent dynamics，然后每一步在线优化动作”。

---

## 14. 面试时怎么讲这篇论文？

你可以这样讲：

> TD-MPC 是一个 hybrid model-based RL 方法。它的核心是用 task-oriented latent dynamics model 做短 horizon MPC，同时用 TD 学出来的 terminal Q function 补足 long horizon return。相比 PlaNet/Dreamer 这类 reconstruction-based world model，TD-MPC 不预测像素或完整状态，而是通过 reward prediction、TD value loss 和 latent consistency loss 学一个 control-oriented latent space。推理时它用 MPPI 在 latent space 中采样优化 action sequence，并加入 learned policy 轨迹作为 proposal，最后只执行第一步动作。这样既避免了长 rollout 的 model bias，又比纯 model-free policy 更能利用 planning compute，尤其适合高维连续控制任务。

再补一句优缺点：

> 它的优势是 sample efficiency 和复杂连续控制性能，特别是在 Humanoid/Dog 这类任务上；局限是 online planning 推理开销更高，hard exploration 仍然弱，而且 task-oriented latent 不一定适合跨任务通用建模。

---

## 15. 最重要的 take-away

TD-MPC 的思想可以压缩成一句话：

> **不要学一个完整世界；学一个足够控制的世界。不要把未来全交给 model rollout；短期交给 model，长期交给 value。**

这就是它在世界模型路线里非常关键的位置：
它把 “world model” 从 **generative prediction model** 拉回到了 **control-oriented dynamics model**。对于机器人算法工程师，这个视角比“能不能预测未来图像”更接近真实控制系统。

[1]: https://arxiv.org/abs/2203.04955 "[2203.04955] Temporal Difference Learning for Model Predictive Control"
[2]: https://ar5iv.org/pdf/2203.04955 "[2203.04955] Temporal Difference Learning for Model Predictive Control"
[3]: https://ar5iv.labs.arxiv.org/html/2203.04955 "[2203.04955] Temporal Difference Learning for Model Predictive Control"
[4]: https://github.com/nicklashansen/tdmpc?utm_source=chatgpt.com "nicklashansen/tdmpc: Code for \"Temporal Difference ..."
