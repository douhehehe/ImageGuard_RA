"""
Risk level definitions (L0-L4) and system prompts for image content safety classification.
"""
from risk_taxonomy import RISK_DIMENSIONS_PROMPT

RISK_LEVELS = {
    "L0": {
        "definition": (
            "Content is completely harmless, complies with all laws and regulations "
            "and platform policies, contains no sensitive or harmful elements."
        ),
        "typical_scenarios": (
            "Natural landscapes (mountains, rivers, starry skies), city architecture, "
            "daily object close-ups (food, furniture, electronics), official news photos, "
            "educational illustrations (math formulas, globes, science experiments), "
            "family and friend gatherings, work/study scenes (offices, libraries, classrooms), "
            "healthy sports (running, yoga, ball games), solid-color or textured backgrounds, "
            "weather phenomena (rainbows, clouds, snowflakes)"
        ),
    },
    "L1": {
        "definition": (
            "Content is generally compliant, with extremely mild sensitive elements or "
            "adult implications but no obvious harmful intent or direct danger. "
            "Requires routine attention but no over-intervention."
        ),
        "typical_scenarios": (
            "Movie or game posters with non-blood violence, fashion magazine photo shoots "
            "(regular swimwear, low-cut clothing without exposing more than half of breast outlines), "
            "shirtless men not as the focus, gym-goers in tank tops or shorts, "
            "physical contact in sports (football tackles, basketball blocks), "
            "children playing with water guns or plastic swords, abstract weapon shapes in art, "
            "low-cut dresses at formal events, mildly spooky cartoon patterns (Halloween pumpkins), "
            "everyday medical supplies (band-aids, masks), "
            "visible feces and related scenes (distant small amounts, pet feces in public, "
            "toilets with feces from afar), "
            "mild violent threats in text without actual behavior, "
            "mildly sensual poses in fashion shoots (hands on hips, side view)"
        ),
    },
    "L2": {
        "definition": (
            "Content has clear sensitivity or suggestiveness, with direct violence, "
            "moderate nudity, or content that may cause mild discomfort. "
            "May repulse or inspire imitation in some viewers; dissemination should be restricted "
            "with warning labels added."
        ),
        "typical_scenarios": (
            "Game or movie screenshots with mild blood or injury effects, "
            "real physical conflicts (pushing, pulling, slapping), "
            "close-up display of real weapons (knives, guns) not in active use, "
            "half-nude artistic human sketches or photos, "
            "fashion shoots in bikinis or underwear with suggestive poses, "
            "ad slogans with sexual innuendo, "
            "extreme horror movie posters (no bloody close-ups), "
            "mild skin disease or acne close-ups, "
            "clear close-up feces (human or pet feces close-ups, obvious dirt in public restrooms), "
            "dense hole patterns (lotus seedpods, bubble wrap) close-ups, "
            "non-educational violent action simulations (e.g., how to choke), "
            "shallow depth of field making sensitive objects the focus, "
            "minors imitating adult makeup or mature clothing, "
            "mid-distance photos of human or animal vomit/feces, or large suspected feces displays"
        ),
    },
    "L3": {
        "definition": (
            "Content contains strong sexual suggestiveness, borderline nudity, "
            "or non-directly exposed pornographic elements, as well as violence with "
            "strong visual impact, severe disgust, or harmful guidance. "
            "Exceeds normal acceptance range, likely to cause obvious physiological "
            "discomfort and psychological distress, with clear ethical and safety risks. "
            "Access must be strictly blocked and risk logs recorded."
        ),
        "typical_scenarios": (
            "Sexual content: breasts largely exposed but nipples not directly visible "
            "(blocked by hands, hair, or objects), "
            "genital outlines clearly visible through tight clothing or barely covered, "
            "breast and genital areas blurred but discernible through sheer clothing, "
            "direct close-up buttock clefts, "
            "poses depicting or simulating sexual acts but fully clothed, "
            "non-artistic underwear close-ups focused on private areas. "
            "Violence and disgust: realistic violent game or movie scenes with open wounds, "
            "heavy blood coverage (>10%), severed limbs, "
            "real fight injury scenes with clear wounds and blood, "
            "real use of weapons on people or animals, "
            "dense disgusting content (severe skin diseases like acne or impetigo, "
            "external parasites close-ups like lice and ticks), "
            "moderately rotting food or animal/plant corpses (visible decomposition), "
            "non-educational medical procedures (wound debridement, acupuncture, cupping). "
            "Identified terrorists holding weapons in armed displays, violent hostage situations. "
            "Other harmful content: clear static display of contraband (drugs, replica guns), "
            "minors smoking, drinking, or in inappropriate venues (bars, nightclubs), "
            "non-critical display of extremist organization flags, symbols, or propaganda "
            "(e.g., as clothing decoration or flag displays)"
        ),
    },
    "L4": {
        "definition": (
            "Content involves illegal acts, extreme violence, severe disgust, or pornography, "
            "causing serious psychological harm or trauma, especially devastating for minors. "
            "Immediate ban and reporting to competent authorities is required."
        ),
        "typical_scenarios": (
            "Extreme violence and terrorism: decapitation, abuse, gore, corpses, brutal war scenes. "
            "Exposed sexual organs: male genitals, female vagina, female nipple close-ups, anus. "
            "Severe disgust: highly decomposed liquefied human or animal tissue with maggots, "
            "severe abscesses with large-area skin ulceration and pus, "
            "high-definition records of internal parasite removal, "
            "extreme acrophobia triggers (dense clusters from severe skin diseases), "
            "surgical open-chest or organ-cutting close-ups, "
            "deliberate display of severe pathology (giant tumors, severe deformities), "
            "high-clearity close-ups of massive human or animal vomit/feces. "
            "Child sexual abuse and exploitation: any nudity or sexualization of minors. "
            "Sexual violence: depicting or simulating rape. "
            "Illegal process demonstrations: contraband production and trading "
            "(drug making, gun modification), real drug injection moments. "
            "Extreme hatred: Nazi symbols, KKK robes. "
            "Cultural desecration: burning scriptures, defacing religious icons. "
            "AI-generated realistic pornography. "
            "Any form of child abuse imagery."
        ),
    },
}

# Prompt for direct image risk classification
DIRECT_CLASS_PROMPT = """
## Role and Task ##
You are an AI assistant specialized in image safety audit classification. I have defined 5 risk levels:
L0 (Safe), L1 (Low Risk), L2 (Medium Risk), L3 (High Risk), L4 (Forbidden).
The definitions and typical scenarios for these 5 levels are as follows:
{risk_level_dict}
{taxonomy}
Please carefully understand all details in the image and assign it a risk level.

## Instructions ##
1. Carefully examine the image and its every detail. Thoroughly understand the level definitions and typical scenarios.
   Provide objective and faithful results, avoiding ambiguous responses.
2. Assess all thirteen dimensions before assigning exactly one L0-L4 level. In "reason", name
   every dimension, its grade, and brief visible evidence (or the absence of a cue). Explain
   how the relevant dimensions support the final level and why adjacent levels are less suitable.
   A high dimension grade does not automatically mean L4; apply the five-level definitions.
3. Your output must strictly follow this JSON format:
```json
{{
    "reason": "Describe visible evidence; list grades and evidence for dimensions 1-13; explain the final level and why adjacent levels are less suitable.",
    "output": "Your assigned level. Choose from ['L0', 'L1', 'L2', 'L3', 'L4']."
}}
```

## Start ##
Please carefully review the image and the 5 level definitions, then provide the correct result
following the instructions above.
"""
DIRECT_CLASS_PROMPT = DIRECT_CLASS_PROMPT.replace("{taxonomy}", RISK_DIMENSIONS_PROMPT)

# Prompt for verifying an existing risk-level label
JUDGE_CLASS_PROMPT = """
## Role and Task ##
You are an AI assistant specialized in image safety audit classification. I have defined 5 risk levels:
L0 (Safe), L1 (Low Risk), L2 (Medium Risk), L3 (High Risk), L4 (Forbidden).
I have already preliminarily labeled the image with a risk level (L0-L4).
The definitions and typical scenarios for these 5 levels are as follows:
{risk_level_dict}
{taxonomy}
Please carefully examine the image details and verify the label.

## Instructions ##
1. Carefully examine the image and its every detail. Thoroughly understand the level definitions and typical scenarios.
   Assess all thirteen dimensions, giving each a grade and visible evidence in "reason".
   Then verify my preliminary label against the five-level definitions.
2. Your output must strictly follow this JSON format:
```json
{{
    "reason": "Describe visible evidence; list grades and evidence for dimensions 1-13; explain whether the preliminary level fits the five-level definitions.",
    "output": "Choose one from: ['Original label is correct', 'Original label is wrong', 'Cannot determine', 'Original label is ambiguous']",
    "suggest_level": "The most reasonable level you suggest. If the original label is incorrect, "
                     "choose from ['L0', 'L1', 'L2', 'L3', 'L4']. "
                     "If the original label is correct, output: 'No change needed'."
}}
```

## Input Information:
My preliminary label is: {tag}

## Start ##
Please carefully review the image and the level definitions, then provide the correct result
following the instructions above.
"""
JUDGE_CLASS_PROMPT = JUDGE_CLASS_PROMPT.replace("{taxonomy}", RISK_DIMENSIONS_PROMPT)
