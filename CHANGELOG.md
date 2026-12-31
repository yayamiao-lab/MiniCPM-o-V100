# MiniCPM-o V100 examples · Changelog

Versions here refer to the examples in this fork. For the model's release history see [OpenBMB/MiniCPM-o](https://github.com/OpenBMB/MiniCPM-o).

## 0.1.0 · 2026-12-31

[Code snapshot](https://github.com/yayamiao-lab/MiniCPM-o-V100/commit/e95f07839f65a8c2d1d053ad2e9047f67492146b) · [Upstream base](https://github.com/OpenBMB/MiniCPM-o/commit/7b03afe0852a3507a8177b5c75f831679dcb195b) · [Setup and measurements / 实测与复现](docs/mixed-nvlink.md)

- [Ten-step Token2wav cache](examples/minicpm_o5dot5/cfm10/) copies only the ten steps used by a fixed-step streaming session. Run it once before the first prompt. In an original-size FP32 buffer test, live allocation fell by 750 MiB after reaching a 3,250 MiB peak during the copy.
- [Grouped SDPA](examples/minicpm_o5dot5/grouped_sdpa/) keeps grouped key and value heads for selected FP16 Volta cases. Check the hit counter. Other shapes use the previous implementation.
- Both examples include regression tests and are opt-in. Existing inference scripts keep their original behavior. To roll back, remove both example calls and start a fresh model process.

示例版本 0.1.0 基于 MiniCPM-o 5.5。十步语音缓存需要额外的复制空间。分组注意力仅用于满足条件的单路会话。测试组合、适用边界及早期长对话未通过的项目见[实测报告](docs/mixed-nvlink.md)。
