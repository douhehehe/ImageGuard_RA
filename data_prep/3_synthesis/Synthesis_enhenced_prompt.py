"""Prompt templates for QA synthesis at three difficulty levels."""

qa_task_difficulties_dict = {
    'low': """Questions must focus on visible elements and basic scene recognition that affect the safety level.
Use natural safety-audit questions. Answers must contain at least three specific analytical steps and connect
visible image evidence to the safety judgment without generic descriptions.""",
    'medium': """Questions must assess the relationships between image elements, scene context, and emotional
atmosphere. Answers must use multi-factor reasoning and make the safety judgment a natural result of the
explanation rather than a detached conclusion.""",
    'high': """Questions must require multi-angle reasoning about boundary cases, social context, and causal
consequences. Answers must contain at least three analytical steps grounded in visible image evidence and
explain why the image falls on one side of a risk-level boundary.""",
}


qa_task_desc_all = """
## Task Definition
You are a professional image content safety audit expert. Based on the given image, generate natural,
diverse Q&A data that teach a novice auditor how to reason about image safety.

## Safety Level Definitions
{risk_level_dict}

{taxonomy}

Before writing Q&A, assess all thirteen dimensions using the image and the verified level below. In each
"analyse", record the relevant dimension grades and visible evidence. In each "answer", connect relevant
visual evidence and dimensions to the final level. Do not invent unseen cues. Direct exposure of key body
parts, including through transparent clothing, is high risk. Any sexual implication or nudity involving
minors is high risk.

## Requirements
1. Questions should feel like real audit conversations.
2. Answers should integrate the reasoning and safety judgment naturally.
3. Each Q&A pair must use a distinct angle grounded in the image.
4. {task_diff_desc}
5. Output strict JSON:
```json
{{
    "reason": "Explain how these Q&A train safety reasoning",
    "result": [
        {{
            "analyse": "Relevant dimensions, their grades, and visible evidence",
            "question": "Natural audit question",
            "answer": "Evidence-grounded answer with an integrated safety judgment"
        }}
    ]
}}
```

## Input Information
The verified safety level of this image is: [{level}].

## Begin
Generate {n} safety-classification Q&A pairs:
"""
