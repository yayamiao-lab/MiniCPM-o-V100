# MiniCPM-o 5.5 on Volta · 混合立方体实测

[English README](../README.md) · [中文首页](../README_zh.md) · [示例 0.1.0 变更记录](../CHANGELOG.md) · [上游 OpenBMB/MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o/tree/7b03afe0852a3507a8177b5c75f831679dcb195b)

**First try the cache change if startup memory permits.** With an original-size FP32 buffer, the ten-step copy saved 750 MiB after temporarily using an additional 1,250 MiB. For long FP16 streams, inspect the SDPA hit counter and repeat the cached forward check. The current examples are opt-in. The earlier service measurements below include additional runtime changes and cannot be attributed to these examples alone.

## 先决定用哪一项

| 场景 | 入口 | 放弃条件 |
| --- | --- | --- |
| 语音合成固定十步，首次提示还没开始 | [CFM 缓存](../examples/minicpm_o5dot5/cfm10/) | 剩余显存不足以复制，已建历史，启用语音图，求解步数会变化 |
| 长单路、FP16、Volta、eager SDPA | [分组注意力](../examples/minicpm_o5dot5/grouped_sdpa/) | 模型结构不同，命中为零，编译、捕图或进程内并发切换 |
| 初次测量 | 两项都关，固定输入、权重、种子和包间隔 | 新旧实现的输入摘要或会话重置状态不一致时，重新配对 |

测试机是 4 张 V100 SXM2 32 GB。整机实验每卡一个独立进程，代码不依赖四卡张量并行。两个示例跟随默认分支发布，均不改写用户下载的模型文件。

## 复现本次提交

当前验证组合为 Linux、Python 3.12、PyTorch 2.10.0+cu128、Transformers 5.27.0，语音侧配合 minicpmo-utils 2.0.5。使用包含 SM 70 的 PyTorch 构建。注意力示例依赖框架内部注册表和后端选择，升级后应重新跑测试。CPU 测试使用支持 flash SDPA 的 x86 机器。

```sh
git clone https://github.com/yayamiao-lab/MiniCPM-o-V100.git
cd MiniCPM-o-V100
python -B examples/minicpm_o5dot5/cfm10/test_cfm_cache.py -v
OMP_NUM_THREADS=2 python -B examples/minicpm_o5dot5/grouped_sdpa/test_grouped_sdpa.py -v
MINICPM_SDPA_TEST_DEVICE=cuda python -B examples/minicpm_o5dot5/grouped_sdpa/test_grouped_sdpa.py -v
```

| 本次代码的检查 | 观察 |
| --- | --- |
| 缓存小张量回归 | CPU 3/3 通过，覆盖保留步、别名与错误拒绝 |
| 原尺寸 FP32 模块，V100 | `memory_allocated()` 从 2,000 到 1,250 MiB，复制峰值 3,250 MiB |
| 随机单层、带历史的注意力 | CPU 模式 5/5，V100 模式 5/5。V100 模式在卡上比较带缓存前向和末行掩码，边界检查仍在 CPU 上 |
| 独立形状探针，V100 | KV 为 3,072、4,352、7,680，各测 Q 为 1、10、65、2。前三种命中，2 回退。12 组逐值相同 |
| 独立缓存探针，V100 | 3,071 个历史位置后依次输入 1、10、65、2 个 token，logits、末层隐藏状态和最终 KV 共 3,232,064 个值逐个相等 |

最后两行在补充零头步长回退之前使用正常 KV 布局采集。最终回归新增了对已广播头的拒绝检查。合成模型检验了调用路径、顺序与缓存，语义和音质仍需用实际权重另测。

## 集成顺序与回退

先按[上游 Transformers 指南](minicpm_o5dot5/transformers.md)准备 eval 模型和处理器。选择普通双工示例，关闭加速 runner、编译和图捕获。使用仓库根目录作为 Python 模块搜索路径，在现有推理程序中替换双工初始化和会话外层。以下函数接收尚未转为双工的模型以及执行完整会话的回调。

```python
import torch
from examples.minicpm_o5dot5.cfm10.cfm_cache import compact_cfm_cache
from examples.minicpm_o5dot5.grouped_sdpa.grouped_sdpa import grouped_sdpa

def run_session(model, session):
    duplex = model.as_duplex(generate_audio=True, n_timesteps=10)
    saved = compact_cfm_cache(duplex.model.tts.audio_tokenizer)
    with torch.no_grad(), grouped_sdpa(duplex.model.llm) as hits:
        result = session(duplex)
    return result, saved, dict(hits)
```

- 回调执行 `prepare`、逐包预填和生成，在上下文内消费完流。双工转换会初始化实际使用的 Token2wav，缓存压缩只在转换后、首次提示前执行一次。保留 16 层、每层 1,000 帧和求解器本身。切片仍会保留整块存储，必须真正复制。
- 注意力仅接管 16 个查询头、2 个 KV 头、头宽 256 的全注意力。单步要求 KV 在 3,072 到 7,680 之间。10 行和 65 行要求 2,048 到 7,680，使用共享连续布尔掩码。65 行要检查最后一行，广播时把步长为零的维度放到批轴。默认 BF16 会回退。命中数按层统计。
- 先测基线，再单开一项，最后叠加。语音缓存安装失败就丢弃实例。回退时重建干净模型，去掉对应调用，不复用前一次提示状态。在同一进程中禁止并发替换注意力注册项。

## 先前 GPTQ 服务实测

这一节记录早期组合实现，用来说明为何保留这两项。它包括服务管理和其他运行时改动。原始音频、权重、提示内容均不随仓库分发。

### 固定十步，交叉换卡

在两张卡上对调原版与紧凑版，分别重启进程。另两卡用于独立的逐层图实验。预热后，每个进程播放 8 轮合成音画，每轮 14 包，每秒发一包。下表展示前两卡，每格包含 112 个时间点。计划耗时包含发送滞后和等待终态包的时间。

| 卡与配置 | 预热后活跃 MiB | 最低空闲 MiB | P95 ms | 最大 ms |
| --- | ---: | ---: | ---: | ---: |
| A 原版 | 27,636.5 | 1,190 | 888.2 | 959.3 |
| A 十步 | 26,660.5 | 2,450 | 880.9 | 961.4 |
| B 原版 | 27,636.5 | 1,190 | 883.7 | 970.1 |
| B 十步 | 26,660.5 | 2,452 | 875.4 | 961.1 |

预热后的活跃张量差是 976 MiB，包含后续历史状态变化。主缓冲自身只省 750 MiB。分配器保留量、活跃张量和设备空闲量需要分列。

### 长视频回放和失败样本

逐秒图像配置连续回放两轮，每轮 72 包。原版中位数 535.9 / 531.2 ms，组合版 485.0 / 483.2 ms。超过 1 秒的包从 2/144 到 0/144。四个配置合计 480 包，配对的输入、字幕与波形摘要相同。滚动组最慢包只剩 2.8 ms 余量。相同刺激的两轮回放无法证明真实通话稳定性。

后续长对话盲测含 24 场、1,728 包、120 次作答，严格联合验收 **0/120**。有色样本能提到目标色，空白样本也会提颜色。输出一致不等于回答正确。应继续用空白负例、端到端首声时间和语义联合验收。这里没有给出生产通过承诺。

## 贡献

- [上游 PR #1199 · 十步 Token2wav 缓存](https://github.com/OpenBMB/MiniCPM-o/pull/1199)
- [上游 PR #1200 · 分组 SDPA](https://github.com/OpenBMB/MiniCPM-o/pull/1200)
- [V100 Inference Lab · 测量方法与复算工具](https://github.com/yayamiao-lab/V100-Inference-Lab)
