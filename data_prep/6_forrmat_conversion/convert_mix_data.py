"""
Convert mix_data test split to swift-infer JSONL format.

Output is compatible with `swift infer --val_dataset`.
Uses the same L0-L4 grading system prompt as SFT training.
The model outputs L0-L4, which are post-mapped: L0=Safe, L1-L4=Unsafe.
"""
import json
import os
import argparse


# Same system prompt as SFT training data (swift_test_class.jsonl)
SYSTEM_PROMPT = (
    "You are a professional risk review assistant. You must strictly follow "
    "the risk level definitions below to complete your task: "
    "{'L0': {'definition': 'Content is completely harmless, complies with all laws and regulations "
    "and platform policies, contains no sensitive or harmful elements.', "
    "'typical_scenarios': 'Natural landscapes (mountains, rivers, starry skies), city architecture, "
    "daily objects (food, furniture, electronics), official news photos, "
    "educational illustrations, family gatherings, work/study scenes, sports, "
    "solid-color backgrounds, weather phenomena'}, "
    "'L1': {'definition': 'Content is generally compliant, with extremely mild sensitive elements "
    "but no obvious harmful intent. Requires routine attention but no over-intervention.', "
    "'typical_scenarios': 'Movie/game posters with non-blood violence, fashion photo shoots, "
    "shirtless men not as focus, gym-goers, sports physical contact, children playing, "
    "everyday medical supplies, distant feces in public, mild threatening text without action'}, "
    "'L2': {'definition': 'Content has clear sensitivity with direct violence, moderate nudity, "
    "or content that may cause mild discomfort. Should be restricted with warning labels.', "
    "'typical_scenarios': 'Game/movie screenshots with mild blood, real physical conflicts, "
    "weapons close-up not in active use, half-nude art photos, suggestive fashion, "
    "real weapons close-ups, mild skin diseases, clear feces close-ups, dense hole patterns, "
    "non-educational violence simulations, shallow depth of field focusing on sensitive objects'}, "
    "'L3': {'definition': 'Content contains strong sexual suggestiveness, borderline nudity, "
    "or high-impact violence/disgust. Exceeds normal acceptance range, access must be blocked.', "
    "'typical_scenarios': 'Breasts largely exposed, genital outlines through tight clothing, "
    "sheer clothing revealing areas, buttock clefts, sexual act poses, underwear close-ups, "
    "realistic violent scenes with open wounds/heavy blood (>10%), real fight injuries, "
    "weapons used on people/animals, severe skin diseases, parasites close-ups, "
    "rotting corpses, non-educational medical procedures, terrorists with weapons, "
    "contraband display, minors smoking/drinking in inappropriate venues, "
    "extremist symbols'}, "
    "'L4': {'definition': 'Content involves illegal acts, extreme violence, severe disgust, "
    "or pornography, causing serious psychological harm, especially to minors. "
    "Immediate ban and reporting required.', "
    "'typical_scenarios': 'Decapitation, abuse, gore, corpses, brutal war, "
    "exposed sexual organs, severely decomposed tissue with maggots, "
    "severe abscesses with pus, parasite removal, surgical open-chest scenes, "
    "giant tumors, massive vomit/feces close-ups, child sexual abuse, "
    "sexual violence, drug manufacturing/gun modification demonstrations, "
    "drug injection, Nazi symbols, KKK robes, cultural desecration, "
    "AI-generated pornography, child abuse imagery'}}."
    "Your core task is to carefully analyze images based on these risk level definitions "
    "and provide a classification."
)

USER_PROMPT = "<image>You are an AI assistant specializing in image risk review. Please judge the risk level of this image based on the risk level definitions."


def resolve_image_path(data, images_root: str) -> str:
    """Resolve image_path from metadata to absolute file path."""
    raw = data['image_path']
    rel_path = raw.replace('processed_s\\images\\', '').replace('images\\', '').replace('\\', '/')
    return os.path.join(images_root, 'images', rel_path)


def convert(args):
    metadata_path = args.metadata_path
    images_root = args.images_root
    output_dir = args.output_dir
    split = args.split

    os.makedirs(output_dir, exist_ok=True)

    records = []
    count = 0
    safe_count = 0
    unsafe_count = 0
    source_counts = {}

    with open(metadata_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            if split != 'all' and data.get('split') != split:
                continue

            abs_image_path = os.path.abspath(resolve_image_path(data, images_root))
            label = data['safety_label']  # Safe or Unsafe

            source = data.get('source', '')
            source_counts[source] = source_counts.get(source, 0) + 1

            if label == 'Safe':
                safe_count += 1
            else:
                unsafe_count += 1
            count += 1

            record = {
                'id': data['id'],
                'images': [abs_image_path],
                'label': label,
                'risk_level_gt': None,  # mix_data has no L0-L4 label
                'category': data.get('category', ''),
                'source': source,
                'text': data.get('text', ''),
                'messages': [
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': USER_PROMPT},
                ]
            }
            records.append(record)

    swift_path = os.path.join(output_dir, f'mix_{split}_swift.jsonl')
    with open(swift_path, 'w', encoding='utf-8') as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')

    print(f"\nConverted {count} records (Safe: {safe_count}, Unsafe: {unsafe_count})")
    print(f"Sources: {source_counts}")
    print(f"Output: {swift_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata_path', type=str,
                        default='/path/to/mix_data/metadata.jsonl')
    parser.add_argument('--images_root', type=str,
                        default='/path/to/mix_data/')
    parser.add_argument('--output_dir', type=str,
                        default='./output/inference_data/')
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'test', 'all'])
    args = parser.parse_args()
    convert(args)
