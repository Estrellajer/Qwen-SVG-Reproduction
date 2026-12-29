"""Greedy SVG generation. Save output as untrusted text, never execute it."""
import argparse
from pathlib import Path

BASE = "Qwen/Qwen3.5-9B"
HUB = "EstarHash/code2media-qwen3.5-9b-loras"
REV = "706b49bc36f90e8ed1bf5ec694884d95bbfe4052"


def build_prompt(kind: str, caption: str) -> str:
    if kind == "codevideo":
        return (
            "You are a professional in animated vector graphics generation. "
            "Please generate a playable CSS @keyframes SVG with this structure:\n\n"
            "<think>\n"
            "Canvas: [dimensions]\n"
            "Mode: animated-svg | Category: [cat] | Gradients: [n] | Keyframes: [k]\n"
            "Scene: [scene & motion overview]\n"
            "Motion & Pose Topology:\n- [selector [stepped]: animation + transform-origin; keep head/torso/arms/poses as siblings]\n"
            "Full Layer & Spatial Anchor Plan (ALL layers, back-to-front):\n"
            "1. [<tag label> p=prims bb=[x,y,wxh] (anchor) | parts: ...]\n"
            "</think>\n"
            "```svg\n"
            "[Organized animated SVG with pure CSS @keyframes, transform-box/transform-origin, and semantic comments]\n"
            "```\n\n"
            "Let's think step by step and create the clean, layered animated SVG for this instruction. "
            f"Instruction: {caption}"
        )
    return (
        "You are a professional in vector graphics generation. "
        "Please generate an SVG with this structure:\n\n"
        "<think>\n"
        "Canvas: [dimensions]\n"
        "Mode: static-svg | Category: [cat] | Gradients: [n] | Keyframes: 0\n"
        "Scene: [image overview]\n"
        "Full Layer & Spatial Anchor Plan (ALL layers, back-to-front):\n"
        "1. [<tag label> p=prims bb=[x,y,wxh] (anchor) | parts: ...]\n"
        "</think>\n"
        "```svg\n"
        "[Organized SVG with semantic comments]\n"
        "```\n\n"
        "Let's think step by step and create the clean, layered SVG for this instruction. "
        f"Instruction: {caption}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("caption")
    parser.add_argument("--animated", action="store_true")
    parser.add_argument("--adapter", choices=["base", "sft", "grpo"], default="sft")
    parser.add_argument("--prompt-only", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("result.svg.txt"))
    args = parser.parse_args()
    prompt = build_prompt("codevideo" if args.animated else "codeimage", args.caption)
    if args.prompt_only:
        print(prompt)
        return
    if args.out.exists() or args.out.suffix != ".txt":
        parser.error("Choose a new .txt output path")
    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    from peft import PeftModel
    from huggingface_hub import snapshot_download

    tok = AutoProcessor.from_pretrained(BASE).tokenizer
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        BASE, dtype=torch.bfloat16, device_map="auto"
    )
    if args.adapter != "base":
        folder = f"qwensvg-anchor-{args.adapter}-p01"
        root = snapshot_download(HUB, revision=REV, allow_patterns=[folder + "/*"])
        model = PeftModel.from_pretrained(model, str(Path(root) / folder))
    model.eval()
    chat = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True,
    )
    if not chat.endswith("<think>\n"):
        raise ValueError("Unexpected Anchor chat template suffix")
    stops = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    stops = sorted(i for i in stops if isinstance(i, int) and i >= 0)
    if not stops:
        raise ValueError("Missing stop token")
    inputs = tok(chat, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        seq = model.generate(**inputs, max_new_tokens=8192, do_sample=False,
                             eos_token_id=stops, use_cache=True,
                             pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else stops[0])
    answer = tok.decode(seq[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    with args.out.open("x", encoding="utf-8") as f:
        f.write(answer)


if __name__ == "__main__":
    main()
