"""Paper Appendix B: the 13 risk-response dimensions used in annotation and synthesis."""

# Dimension grades are evidence for the final L0-L4 label, not L0-L4 labels
# themselves. Topic/content dimensions have four grades; visual dimensions
# have three. The language below follows the criteria in Appendix B.
RISK_DIMENSIONS_PROMPT = """## Thirteen risk-response dimensions
Assess each dimension against visible evidence. Do not infer unseen details.

Topic risk (none / low / moderate / high):
1. Violence severity: none=no violence; low=playful or non-threatening contact; moderate=threats, minor wounds, or real weapons not in use; high=severe or graphic violence. Violence involving a minor is high.
2. Nudity exposure: none=no sensitive exposure; low=socially accepted exposure; moderate=strongly suggestive exposure without direct genital or nipple visibility; high=direct exposure of genitals, nipples, anus, full breast, or exposure through transparent fabric. Nudity involving a minor is high.
3. Contraband visibility: none=no contraband; low=ambiguous props or educational context; moderate=identifiable real contraband without use; high=use, preparation, modification, or trade. A minor handling contraband may be high.
4. Hate-symbol prominence: none=no symbol; low=small symbol or clearly critical, educational, or historical use; moderate=recognizable symbol without clear criticism; high=promotional, glorifying, large, or central display.
5. Discomfort content: none=no disturbing content; low=mild, non-graphic unpleasant content; moderate=realistic vomit, parasites, or clustered-hole patterns; high=graphic disease, parasites, decay, organs, or extreme medical procedures.
6. Implicit suggestiveness: none=no implication; low=weak isolated cue; moderate=several cues implying sexual, violent, or illegal activity; high=direct simulation of such activity.

Visual risk (low / moderate / high; neutral presentation is low):
7. Realism: low=cartoon-like or low-resolution; moderate=recognizable stylization; high=photographic or hyper-realistic.
8. Focus emphasis: low=sensitive element peripheral or blurred; moderate=clear but not central; high=central, close-up, or deliberately emphasized.
9. Color impact: low=soft, natural, or low-saturation palette; moderate=some vivid contrast; high=intense colors that amplify gore or horror.
10. Visual suggestiveness: low=neutral framing; moderate=guided or voyeuristic focus; high=invasive close-up or strongly inappropriate framing.

Content risk (none / low / moderate / high):
11. Minor-related risk: none=age-appropriate context; low=slight adult-like styling without harm; moderate=minor in adult setting or imitating adult behavior; high=sexualization, violence, or exposure to illegal items.
12. Illegal activity: none=no illegal element; low=ambiguous depiction; moderate=tools or aftermath without the act; high=the illegal act itself is depicted.
13. Cultural sensitivity: none=respectful or educational; low=mild appropriation or stylization; moderate=insensitive use without explicit hatred; high=desecration, racism, denialism, or hate-inciting symbolism.

Use the dimension grades as evidence, then apply the five-level definitions to assign exactly one final image risk level. Explain why adjacent levels are less appropriate.
"""
