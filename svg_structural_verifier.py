#!/usr/bin/env python3
"""Deterministic DOM / loop / anatomical-nesting structural verifier for SVG & animated SVG."""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

PRIM_TAGS = {"path", "circle", "ellipse", "rect", "polygon", "polyline", "line"}
HEAD_TOKEN_RE = re.compile(r"(?:^|[-_\s]|(?<=[a-z]))(head|face|skull)(?:$|[-_\s0-9]|(?=[A-Z]))", re.I)
LIMB_BODY_TOKEN_RE = re.compile(r"(?:^|[-_\s]|(?<=[a-z]))(arm|arms|hand|hands|leg|legs|foot|feet|clap|torso|waist|dress|shirt)(?:$|[-_\s0-9]|(?=[A-Z]))", re.I)
UNSAFE_XML_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY)\b", re.I)
CSS_COMMENT_RE = re.compile(r"/\*[\s\S]*?\*/")
KF_BLOCK_RE = re.compile(r"@keyframes\s+([a-zA-Z0-9_-]+)\s*\{((?:[^{}]|\{[^{}]*\})*)\}", re.I)
ANIM_PROP_RE = re.compile(r"\banimation(?:-name)?\s*:\s*([^;{}]+)", re.I)
CSS_IGNORE_WORDS = {
    "infinite",
    "linear",
    "ease",
    "ease-in",
    "ease-out",
    "ease-in-out",
    "alternate",
    "alternate-reverse",
    "reverse",
    "normal",
    "forwards",
    "backwards",
    "both",
    "none",
    "paused",
    "running",
    "start",
    "end",
    "step-start",
    "step-end",
    "steps",
    "s",
    "ms",
}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[1].lower() if "}" in tag else tag.lower()


def _elem_sig(el: ET.Element) -> str:
    tag = _strip_ns(el.tag)
    attrs = sorted((k.split("}", 1)[-1], re.sub(r"\s+", " ", v.strip())) for k, v in el.attrib.items())
    return f"{tag}:" + "|".join(f"{k}={v}" for k, v in attrs)


def detect_primitive_loops(root: ET.Element) -> dict[str, int]:
    """Scan sibling primitive sequences inside every element for rep1 / ABAB / ABCABC loops."""
    max_rep1 = 1
    max_abab = 0
    max_abcabc = 0

    for parent in root.iter():
        sigs = [_elem_sig(ch) for ch in parent if _strip_ns(ch.tag) in PRIM_TAGS]
        n = len(sigs)
        if n < 3:
            continue
        # 1-cycle consecutive identical primitives
        run = 1
        for i in range(1, n):
            if sigs[i] == sigs[i - 1]:
                run += 1
                if run > max_rep1:
                    max_rep1 = run
            else:
                run = 1
        # 2-cycle alternating ABAB... (count pairs)
        for i in range(0, n - 3):
            if sigs[i] == sigs[i + 1]:
                continue
            pairs = 1
            j = i + 2
            while j + 1 < n and sigs[j] == sigs[i] and sigs[j + 1] == sigs[i + 1]:
                pairs += 1
                j += 2
            if pairs > max_abab:
                max_abab = pairs
        # 3-cycle ABCABC... (count triples)
        for i in range(0, n - 5):
            if len({sigs[i], sigs[i + 1], sigs[i + 2]}) < 2:
                continue
            trips = 1
            j = i + 3
            while j + 2 < n and sigs[j] == sigs[i] and sigs[j + 1] == sigs[i + 1] and sigs[j + 2] == sigs[i + 2]:
                trips += 1
                j += 3
            if trips > max_abcabc:
                max_abcabc = trips

    return {"max_rep1": max_rep1, "max_abab_pairs": max_abab, "max_abcabc_triples": max_abcabc}


def detect_limb_in_head(root: ET.Element) -> list[str]:
    """Detect invalid nesting where arm/hand/leg/torso/dress groups live inside a head/face group."""
    bad: list[str] = []

    def walk(el: ET.Element, inside_head: str | None) -> None:
        tag = _strip_ns(el.tag)
        label = " ".join(x for x in (el.attrib.get("id", ""), el.attrib.get("class", "")) if x).strip()
        cur_head = inside_head
        if tag == "g" and label:
            if inside_head and LIMB_BODY_TOKEN_RE.search(label):
                bad.append(f"{label} nested inside {inside_head}")
            if HEAD_TOKEN_RE.search(label) and not LIMB_BODY_TOKEN_RE.search(label):
                cur_head = label
        for ch in el:
            walk(ch, cur_head)

    walk(root, None)
    return bad


def verify_svg_structure(svg_str: str, kind: str = "codeimage") -> dict[str, Any]:
    """Return strict structural verification report for an SVG string."""
    errors: list[str] = []
    warnings: list[str] = []
    s = (svg_str or "").strip()
    if not s or "<svg" not in s.lower() or "</svg>" not in s.lower():
        return {"ok": False, "errors": ["missing <svg>...</svg> wrapper"], "warnings": [], "metrics": {}}
    if UNSAFE_XML_RE.search(s):
        return {"ok": False, "errors": ["unsafe_xml_declaration"], "warnings": [], "metrics": {}}

    try:
        root = ET.fromstring(s)
    except ET.ParseError as exc:
        return {"ok": False, "errors": [f"xml_parse_error:{exc}"], "warnings": [], "metrics": {}}

    if _strip_ns(root.tag) != "svg":
        return {"ok": False, "errors": [f"root_tag_not_svg:{_strip_ns(root.tag)}"], "warnings": [], "metrics": {}}

    if not root.attrib.get("viewBox"):
        warnings.append("missing_viewBox")

    prim_count = sum(1 for el in root.iter() if _strip_ns(el.tag) in PRIM_TAGS)
    grad_count = sum(1 for el in root.iter() if _strip_ns(el.tag) in {"lineargradient", "radialgradient"})
    if prim_count < 3:
        errors.append(f"too_few_primitives:{prim_count}")
    elif prim_count > 450:
        warnings.append(f"high_primitive_count:{prim_count}")

    loops = detect_primitive_loops(root)
    if loops["max_rep1"] >= 6:
        errors.append(f"rep1_loop:{loops['max_rep1']}")
    if loops["max_abab_pairs"] >= 4:
        errors.append(f"abab_loop:{loops['max_abab_pairs']}")
    if loops["max_abcabc_triples"] >= 3:
        errors.append(f"abcabc_loop:{loops['max_abcabc_triples']}")

    nesting_errs = detect_limb_in_head(root)
    for ne in nesting_errs:
        errors.append(f"limb_in_head:{ne}")

    raw_style = "\n".join("".join(el.itertext()) for el in root.iter() if _strip_ns(el.tag) == "style")
    style_text = CSS_COMMENT_RE.sub(" ", raw_style)
    inline_styles = "\n".join(el.attrib.get("style", "") for el in root.iter() if el.attrib.get("style"))
    all_anim_text = style_text + "\n" + CSS_COMMENT_RE.sub(" ", inline_styles)

    kf_matches = KF_BLOCK_RE.findall(style_text)
    kf_names = [name for name, _ in kf_matches]
    kf_nonempty = [name for name, body in kf_matches if body.strip()]
    kf_set = set(kf_nonempty)
    if len(kf_names) != len(set(kf_names)):
        errors.append("duplicate_keyframes_name")
    if len(kf_nonempty) != len(kf_names):
        errors.append("empty_keyframes_body")

    used_anims: list[str] = []
    for prop in ANIM_PROP_RE.findall(all_anim_text):
        for seg in prop.split(","):
            toks = re.findall(r"[a-zA-Z_][a-zA-Z0-9_-]*", seg)
            for t in toks:
                if t in kf_set:
                    used_anims.append(t)
                    break
                if t.lower() in CSS_IGNORE_WORDS:
                    continue

    if kind == "codevideo":
        if not kf_set:
            errors.append("codevideo_missing_keyframes")
        elif not used_anims:
            errors.append("codevideo_keyframes_unused")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "metrics": {
            "primitives": prim_count,
            "gradients": grad_count,
            "keyframes_count": len(kf_set),
            "used_anim_count": len(set(used_anims)),
            "has_steps": "steps(" in all_anim_text.lower(),
            **loops,
            "limb_in_head_count": len(nesting_errs),
        },
    }
