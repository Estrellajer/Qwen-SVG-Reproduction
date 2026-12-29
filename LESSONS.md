# Qwen-SVG partial reproduction: four lessons from generating SVG and speech with Qwen3.5-9B

[中文复盘](LESSONS.zh-CN.md) · [Aggregate CSV](results.csv) · [Six LoRAs](https://huggingface.co/EstarHash/code2media-qwen3.5-9b-loras)

## What did Qwen-SVG disclose?

The [official report, section 3](https://github.com/QwenLM/Qwen-SVG/blob/main/Qwen-SVG-tech-report.pdf) describes media representations, including MDCT windows, quantized coefficients and gain for CodeAudio. We did not find a complete recipe for retraining the model. Code2Media independently explores code generation with SVG and WORLD-JS speech. Our checkpoints are not official Qwen-SVG weights. All numbers below describe Code2Media only.

## Did fixing playback fix speech?

On 16 legacy emotion prompts, p03 played 10 clips and p04 played 13. Only seven played in both versions: six gained playback and three lost it. Neither version had a single exact sentence match on both recognizers. Mean character error rate (CER) changed from 87.40% to 87.45% (paired bootstrap 95% interval for the difference: −12.40 to +12.37 percentage points). Track regressions by prompt. We changed clipping and utterance diversity together, so we cannot isolate their effects.

## Does a low Mandarin CER predict acting performance?

The 2.57% p03 CER comes from 64 Mandarin items, not the acting set. To isolate the prompt contrast, we used the same 16 new lines with p04: reading scored 68.51% CER, acting 89.67% (+21.16 points). Even reading was difficult. We have no blind human ratings of naturalness.

## Is synchronization the first thing to fix?

Both students produced zero playable standalone voices on 16 held-out scenes. After 24 distillation steps, 14 standalone SVGs moved. Only eight of those still moved in the joint answer, though ten joint SVGs moved overall. Four joint answers played both tracks and none passed intelligibility. Test the same student separately on each modality before tuning synchronization.

## When does an 80 ms threshold double the pass count?

Among 137 playable pairs sampled during training, floating-point seconds gave six passes. Recomputing with integer nanoseconds included six more boundary cases. This was a diagnostic, not a held-out gain or a retroactive reward change. Specify units and test below, at and above the inclusive threshold.

## How to read the data

Frozen evaluation, 2026-12-22. First greedy responses, no reranking. Speech CER averages Whisper large-v3 and Qwen3-ASR per sentence. Unplayable speech incurs 100%; insertions can push CER above 100%. Blank CSV cells mean unreported, not zero. Aggregates do not support independent recomputation of paired intervals.
