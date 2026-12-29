# Qwen-SVG 复现 — Code2Media

**基于 Qwen3.5-9B 的非官方部分复现。** 我们让模型用代码画 SVG 动画、合成普通话，再尝试把两项能力放进同一个模型。

[English](README.md) · [六个 LoRA](https://huggingface.co/EstarHash/code2media-qwen3.5-9b-loras) · [训练路线与权重对应表](METHODS.md) · [踩坑复盘](LESSONS.zh-CN.md) · [实验数据](results.csv)

## 先听语音：11 条精选、5 组同句对照

**[在线试听](https://estrellajer.github.io/Qwen-SVG-Reproduction/demos/)** · [35 s · WAV](demos/highlights.wav) · [Audio / 逐条试听](demos/README.md) · [Offline player / 下载后打开](demos/index.html)

建议先听第 01 条「院子里的桃花开得很美」，再听第 03 条「明天早上记得带伞」。这是早期 **HNMDEC** 模型的生成结果，不是六个 HF 适配器的输出，也不是下文联合实验的成绩。

一个模型能同时写动画和台词的声音吗？在 16 道留出题上，蒸馏后的学生有 10 道画面会动，4 道声画都能播放，**没有一道通过语音可懂度检查**。我们公开这组负结果，也把检查失败原因的工具拆出来。

这是独立研究，不是 Qwen 官方模型。[Qwen-SVG 报告](https://github.com/QwenLM/Qwen-SVG/blob/main/Qwen-SVG-tech-report.pdf)介绍了 SVG 与基于 MDCT 的 CodeAudio。我们的六个适配器中，语音分支改用 WORLD-JS；数字不是与官方模型的对比。

## 不用 GPU 可以验证什么？

安装 Python 和 Node.js 后，在虚拟环境中执行：

    git clone https://github.com/Estrellajer/Qwen-SVG-Reproduction.git
    cd Qwen-SVG-Reproduction

    python -m pip install numpy
    python -m unittest -v
    python world_js_vocoder.py
    python generate.py "海面上扫过一道灯塔的光" --animated --prompt-only

前三步检查提示格式、SVG 结构、GRPO 否决逻辑和编解码一致性。最后一步只打印提示。测试音来自程序合成，并非模型生成的语音。要跑模型见[英文推理步骤](README.md#try-the-visual-branch)，尚待独立 GPU 环境验证。

## 从哪个实验开始？

- **画面**：[Anchor 提示与推理](generate.py)先描述图层、位置和运动关系，再写 SVG。[结构检查](svg_structural_verifier.py)能发现重复图元、错误嵌套或未使用关键帧；通过不代表画面好看、真的会动或适合直接打开。
- **声音**：[WORLD-JS](world_js_vocoder.py)将 16 kHz 单声道波形编码为基频、频谱包络和非周期性等参数，再用 Python 或 JavaScript 合成。编解码通过不代表模型能从文字预测这些参数。
- **联合生成**：先做单项，再做合写；按相同题目追踪能力丢失。视觉教师用 Anchor SFT，语音教师用 p03，而非 GRPO 和 p04。[完整路线与检查点映射](METHODS.md)

当前未包含训练集、完整训练器、语音与联合模型推理入口或逐题回放。完整率与音质请分开判断；尚无真人盲听结论。

## 许可范围

本项目自有源代码采用 [Apache-2.0](LICENSE)。权重、音频（含播放器内嵌样例）和第三方材料不在本次代码授权范围内。[详细说明](LICENSE-SCOPE.md)
