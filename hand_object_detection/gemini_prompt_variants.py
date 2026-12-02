#!/usr/bin/env python3
"""Shared prompt variants for Gemini branded-product box experiments."""

from __future__ import annotations


TARGET_PLACEHOLDER = "<<TARGET_PRODUCT>>"

OUTPUT_CONTRACT = (
    'Return only JSON in this exact format: {"box_2d":'
    '[y_min,x_min,y_max,x_max]}. Use that exact coordinate order. '
    "Coordinates must be normalized integers from 0 to 1000. Stop after the "
    'first valid match. If no exact match is visible, return {"box_2d":[]}. '
    "Emit one complete, syntactically valid JSON object. Never truncate it or "
    "put the coordinate array in a quoted string. The array must contain "
    "exactly four integers or be empty. Do not return a label, confidence, "
    "markdown, reasoning, transcription, or explanation."
)

FULL_PACKAGE_RULE = (
    "The entire product package must be visible inside the image: its complete "
    "outer boundary must be in frame, and no part may be cut off by any image "
    "edge. A partially cropped product is not eligible even if its label is "
    "readable."
)

PROMPT_VARIANTS = {
    "baseline": (
        f"Locate the first visible product matching {TARGET_PLACEHOLDER}. Before "
        "returning a box, carefully read the text printed on the product label. "
        "The readable brand name and the distinguishing product or flavor words "
        "must confirm the exact target. Do not infer an exact match from package "
        "color, shape, logo, shelf position, or product category alone. A similar "
        "product, another variant from the same brand, or the same product type "
        "from another brand is not a match. If the visible label text is unreadable "
        "or does not confirm the exact brand and variant, report no match. "
        f"{FULL_PACKAGE_RULE} {OUTPUT_CONTRACT}"
    ),
    "text_evidence": (
        f"Find the exact packaged product {TARGET_PLACEHOLDER}. The target name in "
        "this instruction is not evidence that the product is present. Accept a "
        "candidate only when text that is visibly readable on that candidate "
        "confirms both the brand and every distinguishing product, flavor, or "
        "variant term in the target. Missing, blurred, or ambiguous target-specific "
        "words fail verification. A logo, package design, color, shape, nearby "
        "label, shelf position, related variant, or same product category cannot "
        "substitute for readable matching text. If visible text contradicts any "
        "target term, return no match. Do not choose the closest-looking product. "
        f"{FULL_PACKAGE_RULE} {OUTPUT_CONTRACT}"
    ),
    "verify_then_box": (
        f"Determine whether the exact packaged product {TARGET_PLACEHOLDER} is "
        "visible. Before answering, privately perform these checks for one candidate: "
        "(1) read the brand text on the package; (2) read the product and variant or "
        "flavor text; (3) compare those words with the complete target name; "
        "(4) look for any conflicting word that identifies a different variant; "
        "and (5) verify the complete package boundary is inside the image. Return a "
        "box only if every check passes using text visible on the candidate itself. "
        "If any required word is unreadable, missing, ambiguous, or contradicted, "
        "return no match. Similar packaging and same-brand alternatives are not "
        "matches. Do not expose the private checks in the response. "
        f"{FULL_PACKAGE_RULE} {OUTPUT_CONTRACT}"
    ),
    "hard_negative": (
        f"This is an exact-product verification task for {TARGET_PLACEHOLDER}. The "
        "image may intentionally contain a very similar wrong brand or wrong variant, "
        "and the requested product may be absent. Prefer no match over guessing. A "
        "box is allowed only when readable text on the same complete package proves "
        "the exact brand, product, and distinguishing flavor or variant. Actively "
        "check for words that indicate a competing variant. Visual similarity, logos, "
        "colors, shapes, category, and neighboring shelf labels are insufficient. "
        f"{FULL_PACKAGE_RULE} {OUTPUT_CONTRACT}"
    ),
}


def get_prompt_template(variant: str) -> str:
    """Return a prompt template containing the target placeholder."""
    try:
        return PROMPT_VARIANTS[variant]
    except KeyError as exception:
        choices = ", ".join(sorted(PROMPT_VARIANTS))
        raise ValueError(
            f"Unknown prompt variant {variant!r}; choose from {choices}"
        ) from exception


def build_prompt(variant: str, target: str) -> str:
    """Insert one target name into a named prompt without changing JSON braces."""
    return get_prompt_template(variant).replace(TARGET_PLACEHOLDER, repr(target))
