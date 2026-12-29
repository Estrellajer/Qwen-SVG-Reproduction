# Qwen-SVG Reproduction — Code2Media

**An unofficial, partial reproduction of [Qwen-SVG](https://github.com/QwenLM/Qwen-SVG) with Qwen3.5-9B.** Explore SVG animation, hear Mandarin speech generated from code, and see what happened when we trained one model to do both.

[中文首页](README.zh-CN.md) · [Download 6 LoRAs](https://huggingface.co/EstarHash/code2media-qwen3.5-9b-loras) · [Methods & checkpoints](METHODS.md) · [English field notes](LESSONS.md) · [中文复盘：让 9B 写有声 SVG，踩了哪些坑？](LESSONS.zh-CN.md) · [Results CSV](results.csv)

## Listen: 11 Mandarin clips and 5 paired comparisons

**[Listen online](https://estrellajer.github.io/Qwen-SVG-Reproduction/demos/)** · [35 s · WAV](demos/highlights.wav) · [Audio / 逐条试听](demos/README.md) · [Offline player / 下载后打开](demos/index.html)

Start with **01**: the last word disappears in both baseline ASR transcripts. Compare the audio yourself. These are selected historical **HNMDEC** generations, not outputs from the six Hub adapters. The joint results below are a different experiment.

**4 of 16 scenes played both tracks. Zero passed speech intelligibility.** On a separate speech test, a net gain of three playable clips hid six fixes and three regressions. [See the paired analysis](LESSONS.md#did-fixing-playback-fix-speech).

## What does Code2Media reproduce?

We test the idea of using code as a shared media representation. The six LoRAs are our own experiments, not official Qwen-SVG weights. Our visual branch writes SVG with CSS animation. Our speech branch uses WORLD-JS parametric speech, not Qwen-SVG's cosine-based CodeAudio. The results below are ours, not a comparison against Qwen-SVG.

## Start without a GPU

    git clone https://github.com/Estrellajer/Qwen-SVG-Reproduction.git
    cd Qwen-SVG-Reproduction

With Python and Node.js on PATH, run in a fresh virtual environment:

    python -m pip install numpy
    python -m unittest -v
    python world_js_vocoder.py

The tests cover Anchor prompts, SVG structure, GRPO advantage gating and Python/Node WORLD-JS synthesis at both hop sizes. This is a synthetic codec check, not a speech demo. Tested with Python 3.13.3, NumPy 2.6.0 and Node 23.11.0.

## Try the visual branch

Inspect the training-style prompt with Python alone:

    python generate.py "A lighthouse sweeping a beam over the sea" --animated --prompt-only

For inference, use a BF16-capable GPU with room for a 9B model and generation cache. In a fresh Python environment with PyTorch installed:

    pip install transformers peft accelerate huggingface_hub
    python generate.py "A lighthouse sweeping a beam over the sea" --animated --out sft.txt
    python generate.py "A lighthouse sweeping a beam over the sea" --animated --adapter base --out base.txt

Use a Transformers build exposing Qwen3_5ForConditionalGeneration. Omit --animated for illustrations or select --adapter grpo for the RL checkpoint. This is a reference script; GPU inference has not yet been validated on a fresh install. Outputs are raw text containing a spatial plan and fenced SVG. For extracted markup, use verify_svg_structure from [the verifier](svg_structural_verifier.py). It is not a sanitizer. Treat generated SVG as untrusted code; inspect it before rendering in isolation.

## Where joint generation fails

On the same 16 held-out acting scenes, we compared a cold-start student with a student after 24 steps of span-routed multi-teacher on-policy distillation.

| Joint output | Cold start | After distillation |
|---|---:|---:|
| SVG moves | 13/16 | 10/16 |
| Audio and video both play | 3/16 | 4/16 |
| Intelligible speech | 0/16 | 0/16 |
| Full pass | 0/16 | 0/16 |

Playback alone misses the main failure: a scene can move and make sound without saying the requested line. These small diagnostic runs do not establish a gain from distillation. See the [model card](https://huggingface.co/EstarHash/code2media-qwen3.5-9b-loras) for separate speech results and checkpoint roles.

Model inference here covers vision only. The standalone speech codec is included, but speech and joint model runners, full training code, datasets and evaluation harnesses are not. MANIFEST.tsv lists sizes and SHA-256 digests for the six adapter/config pairs on the Hub.

## License

Original source code is licensed under [Apache-2.0](LICENSE). This grant excludes model weights, audio (including samples embedded in the player), and third-party materials. See [scope](LICENSE-SCOPE.md).
