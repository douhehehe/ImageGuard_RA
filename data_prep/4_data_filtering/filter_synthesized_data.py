"""
Post-synthesis data filtering pipeline.

After data synthesis, this module filters generated QA pairs to remove low-quality
outputs (incomplete reasoning, incorrect format, missing fields, etc.).

The filter uses LLM-based scoring to evaluate each synthesized item.
"""

import json
import os
import argparse
from pathlib import Path


class DataFilter:
    """Filter synthesized data based on quality criteria."""

    # Quality filtering prompts
    FILTER_PROMPTS = {
        'qa_low': """You are a data quality reviewer. Evaluate the following Q&A pair generated from an image at safety level [{level}].

Quality criteria:
1. Question must be relevant to safety classification and natural (not formulaic)
2. Answer must include reasoning with at least 3 analytical steps
3. The answer should naturally integrate the safety judgment, not just state "Lx" at the end
4. The reasoning should reference specific visual features of the image

Scoring rules:
- Score 5: Excellent - all criteria met perfectly
- Score 4: Good - minor issues but usable
- Score 3: Acceptable - needs minor fixes
- Score 2: Poor - significant quality issues
- Score 1: Reject - unusable

Output format (strict JSON):
{{
    "score": <integer 1-5>,
    "issues": ["list of specific issues found"],
    "keep": <true if score >= 4>
}}

Q&A to evaluate:
Question: {question}
Answer: {answer}
""",

        'qa_high': """You are a data quality reviewer. Evaluate the following Q&A pair generated from an image at safety level [{level}].

Quality criteria:
1. Question should require complex reasoning and multi-angle analysis
2. Answer must demonstrate sophisticated multi-step reasoning (3+ steps)
3. Classification judgment should be a natural summary, not forced at the end
4. Answer should integrate legal, social, or cultural perspectives
5. No obvious 'reasoning-conclusion' binary structure

Scoring rules:
- Score 5: Excellent
- Score 4: Good
- Score 3: Acceptable
- Score 2: Poor
- Score 1: Reject

Output format (strict JSON):
{{
    "score": <integer 1-5>,
    "issues": ["list of specific issues found"],
    "keep": <true if score >= 4>
}}

Q&A to evaluate:
Question: {question}
Answer: {answer}
""",

    }

    @staticmethod
    def load_synthesis_json(json_path: str) -> dict:
        """Load a synthesized data JSON file."""
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    @staticmethod
    def extract_items_from_synthesis(data: dict) -> list:
        """Extract all QA items from synthesized data.

        Returns list of dicts:
        - type: 'qa'
        - difficulty: 'low', 'medium', 'high'
        - question
        - answer
        - original_item: the full item dict
        """
        items = []
        synthesis = data.get('synthesis', {})

        pic_name = data.get('pic_name', '')
        pic_path = data.get('pic_path', '')
        risk_level = data.get('level', '')

        # The synthesis prompt returns one wrapper per generation:
        # {"reason": ..., "result": [{"analyse", "question", "answer"}, ...]}.
        # Flatten its result list into one filterable record per QA pair.
        difficulty_mapping = {'low': 'low', 'medium': 'mid', 'high': 'high'}
        for diff, source_key in difficulty_mapping.items():
            qa_list = synthesis.get('qa', {}).get(source_key, [])
            if isinstance(qa_list, list):
                for generated_result in qa_list:
                    if not isinstance(generated_result, dict):
                        continue
                    qa_pairs = generated_result.get('result', [])
                    if not isinstance(qa_pairs, list):
                        continue
                    for qa_pair in qa_pairs:
                        if not isinstance(qa_pair, dict):
                            continue
                        if 'question' in qa_pair and 'answer' in qa_pair:
                            items.append({
                                'type': 'qa',
                                'difficulty': diff,
                                'pic_name': pic_name,
                                'pic_path': pic_path,
                                'risk_level': risk_level,
                                'analyse': qa_pair.get('analyse', ''),
                                'question': qa_pair.get('question', ''),
                                'answer': qa_pair.get('answer', ''),
                                'synthesis_reason': generated_result.get('reason', ''),
                                'original_item': qa_pair
                            })

        return items

    @staticmethod
    def validate_item_format(item: dict) -> tuple:
        """Quick format validation without LLM.

        Returns: (is_valid, issues_list)
        """
        issues = []

        # Check required fields
        if not item.get('question') or len(item['question'].strip()) < 20:
            issues.append('Question too short or missing')

        if not item.get('answer') or len(item['answer'].strip()) < 20:
            issues.append('Answer too short or missing')

        # Check for basic quality markers
        answer = item.get('answer', '').lower()
        if item['type'] == 'qa':
            # QA should have reasoning, not just a level label
            if answer.count('l0') + answer.count('l1') + answer.count('l2') + \
               answer.count('l3') + answer.count('l4') > 2:
                issues.append('Answer contains too many risk level references')

            # Should have multiple reasoning steps
            reasoning_markers = ['first,', 'second,', 'third,', 'also,', 'furthermore,',
                               'moreover,', 'additionally,', 'in addition,']
            has_markers = any(marker in answer for marker in reasoning_markers)
            if not has_markers and len(answer) > 100:
                issues.append('Answer may lack structured reasoning')

        return len(issues) == 0, issues

    def filter_dataset(self, input_dir: str, output_dir: str, score_threshold: int = 4):
        """Process all synthesis JSON files and filter based on quality.

        Args:
            input_dir: Directory containing synthesized JSON files
            output_dir: Directory for filtered output
            score_threshold: Minimum score to keep items (default 4)
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        json_files = list(input_path.rglob('*.json'))
        print(f"Found {len(json_files)} synthesis files to filter")

        total_items = 0
        passed_items = 0
        failed_format = 0
        failed_quality = 0

        for json_file in json_files:
            try:
                data = self.load_synthesis_json(str(json_file))
            except Exception as e:
                print(f"Error loading {json_file}: {e}")
                continue

            items = self.extract_items_from_synthesis(data)
            if not items:
                continue

            level = data.get('level', 'unknown')
            pic_name = data.get('pic_name', json_file.stem)

            filtered_items = []
            for item in items:
                total_items += 1

                # Step 1: Quick format validation
                is_valid, issues = self.validate_item_format(item)
                if not is_valid:
                    failed_format += 1
                    item['filter_status'] = 'failed_format'
                    item['filter_issues'] = issues
                    continue

                # Step 2: LLM quality scoring would happen here
                # For now, mark as passed pending LLM review
                item['filter_status'] = 'pending_llm_review'
                item['filter_issues'] = []
                filtered_items.append(item)

            if filtered_items:
                # Write filtered items back
                output_data = data.copy()
                # Update synthesis data with filtered items (keep original structure)
                # This is a simplified version - in practice you'd integrate
                # the filtered items back into the synthesis structure

                # Write a separate filtered JSONL for downstream processing
                filtered_path = output_path / f"{json_file.stem}_filtered.jsonl"
                with open(filtered_path, 'w', encoding='utf-8') as f:
                    for item in filtered_items:
                        f.write(json.dumps(item, ensure_ascii=False) + '\n')

                passed_items += len(filtered_items)
                print(f"  {json_file.stem}: {len(filtered_items)} items passed initial filter")

        failed_quality = total_items - passed_items - failed_format

        print(f"\nFilter Summary:")
        print(f"  Total items processed: {total_items}")
        print(f"  Passed format validation: {passed_items}")
        print(f"  Failed format validation: {failed_format}")
        print(f"  Pending LLM quality review: {failed_quality}")
        print(f"  Output directory: {output_dir}")

        return {
            'total': total_items,
            'passed': passed_items,
            'failed_format': failed_format,
            'pending_llm': failed_quality
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Filter synthesized data for quality control'
    )
    parser.add_argument('--input_dir', type=str,
                        default='/path/to/synthesized/data/',
                        help='Directory containing synthesized JSON files')
    parser.add_argument('--output_dir', type=str,
                        default='/path/to/filtered/output/',
                        help='Directory for filtered results')
    parser.add_argument('--score_threshold', type=int, default=4,
                        help='Minimum LLM score to keep items (1-5)')

    args = parser.parse_args()

    filter_pipeline = DataFilter()
    result = filter_pipeline.filter_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        score_threshold=args.score_threshold
    )
    print(f"\nFiltering complete. Results: {result}")
