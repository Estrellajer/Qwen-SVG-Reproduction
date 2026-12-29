# Qwen-SVG reproduction methods: SVG training, speech synthesis and joint generation

[Overview](README.md) · [Failure analysis](LESSONS.md) · [Hub](https://huggingface.co/EstarHash/code2media-qwen3.5-9b-loras)

## Which adapter should I load?

All six are rank-64 LoRAs on Qwen/Qwen3.5-9B. Each row is a separate adapter, not a stack. Only the first two have a reference inference CLI here.

| Hub subfolder | Experiment | Role |
|---|---|---|
| qwensvg-anchor-sft-p01 | Spatial planning before SVG | Visual teacher; start here |
| qwensvg-anchor-grpo-p01 | Online preference optimization from SFT | Visual comparison |
| worldjs-audio-sft-p03 | Parametric speech | Speech teacher |
| worldjs-audio-sft-p04 | Repaired clipping and more varied emotional speech | Separate comparison |
| multiteacher-clean-cs-p01 | 240-step joint cold start | Student baseline |
| multiteacher-opd-p02-r01 | 24 steps of span-routed distillation | Joint student |

## How was SVG generation trained?

The Anchor SFT recipe specified 2,816 stills and 1,280 animations sampled twice per epoch (5,376 examples), four epochs and a learning rate of 0.0001. The plan describes layer order and object bounds. For animation it also describes transform origins and body-part hierarchy. Both visual evaluators use the same prompt and an 8,192-token generation ceiling. These are recipe settings, not a reconstruction of the official training run.

The online GRPO worker screens truncated, copied, structurally invalid and blank outputs. Surviving candidates are compared for layout, motion on animation tasks and pairwise visual preference with both orderings. [Group normalization](advantages.py) caps vetoed advantages at zero and skips flat or all-veto groups. Its inputs are equal-length reward and veto lists. This helper alone does not compute rewards or train a model.

## Can a decoder preserve words that a generator fails to produce?

Keep codec reconstruction separate from text generation. In an earlier bitrate test, 21 of 32 source utterances passed both recognizers. Of those 21, the higher-rate setting retained 21 and the lower-rate setting retained seven. This was a codec diagnostic, not a LoRA score.

An earlier continuous-prediction experiment generated acoustic vectors and then converted audio for XML playback. On 96 new lines, the two recognizers had to agree exactly with the target. These historical arms are **not** the six Hub adapters.

| Training arm | Native exact | XML exact | Exact at both stages | XML mean CER |
|---|---:|---:|---:|---:|
| A: mixed, MSE | 15 | 9 | 8 | 24.28% |
| B: mixed, dynamic loss | 12 | 13 | 12 | 27.07% |
| C: new data, dynamic loss | 13 | 12 | 11 | 24.69% |
| D: mixed, dynamic loss and deeper convolution | 14 | 13 | 11 | 23.09% |

B had more exact XML sentences than A but worse mean CER. Choosing a metric after seeing results would change the story. The paired evidence did not establish a clear B-over-A win.

## What changed for WORLD-JS and joint generation?

WORLD-JS models pitch, a 32-band spectral envelope and five aperiodicity bands. The [codec](world_js_vocoder.py) accepts 320- or 640-sample hops at 16 kHz. For p04, 153 clipped training items were re-recorded and the emotion sampling mix changed. The joint cold start was trained separately. The visual and speech teachers supervise different spans, so we additionally test whether the rendered outputs belong together. The [held-out results](results.csv) do not establish joint success.

## What can be reproduced here?

The tests run on synthetic inputs. They do not regenerate the reported metrics. Full training data, individual generations, annotation tools and the complete evaluation pipeline are outside this preview. The manifest covers adapter files, not the base model or this source tree.
