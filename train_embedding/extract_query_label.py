#!/usr/bin/env python3
"""
Extract query and label from stage2_generated_description in JSON files.
Query = VISUAL_EVIDENCE + REASONING_THINKING
Label = FINAL_SUMMARY
"""

import json
import re
import os
from pathlib import Path


def extract_sections(text):
    """Extract VISUAL_EVIDENCE, REASONING_THINKING, and FINAL_SUMMARY from text."""
    visual_evidence = ""
    reasoning_thinking = ""
    final_summary = ""
    
    # Extract VISUAL_EVIDENCE
    visual_match = re.search(r'<VISUAL_EVIDENCE>(.*?)</VISUAL_EVIDENCE>', text, re.DOTALL)
    if visual_match:
        visual_evidence = visual_match.group(1).strip()
    
    # Extract REASONING_THINKING
    reasoning_match = re.search(r'<REASONING_THINKING>(.*?)</REASONING_THINKING>', text, re.DOTALL)
    if reasoning_match:
        reasoning_thinking = reasoning_match.group(1).strip()
    
    # Extract FINAL_SUMMARY (handle cases where closing tag might be missing)
    summary_match = re.search(r'<FINAL_SUMMARY>(.*?)(?:</FINAL_SUMMARY>|$)', text, re.DOTALL)
    if summary_match:
        final_summary = summary_match.group(1).strip()
    
    return visual_evidence, reasoning_thinking, final_summary


def process_file(input_file, output_file):
    """Process a JSON file and extract query and label."""
    print(f"Processing {input_file}...")
    
    # Read input file
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Process results
    processed_results = []
    for sample in data.get('results', []):
        if 'stage2_generated_description' not in sample:
            print(f"Warning: sample missing stage2_generated_description, skipping...")
            continue
        
        description = sample['stage2_generated_description']
        visual_evidence, reasoning_thinking, final_summary = extract_sections(description)
        
        # Combine VISUAL_EVIDENCE and REASONING_THINKING as query
        query_parts = []
        if visual_evidence:
            query_parts.append(visual_evidence)
        if reasoning_thinking:
            query_parts.append(reasoning_thinking)
        query = '\n\n'.join(query_parts)
        
        # Create new sample with query and label
        new_sample = {
            'query': query,
            'label': final_summary
        }
        
        # Optionally keep other fields from original sample
        # Uncomment the following lines if you want to preserve other fields
        # for key in ['image_id', 'subject_id', 'object_id', 'subject', 'object', 'predicate']:
        #     if key in sample:
        #         new_sample[key] = sample[key]
        
        processed_results.append(new_sample)
    
    # Create output structure
    output_data = {
        'summary': data.get('summary', {}),
        'results': processed_results
    }
    
    # Write output file
    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"Processed {len(processed_results)} samples")
    print(f"Output saved to {output_file}")


def main():
    # Input files
    base_dir = "/public/home/wangby2025/plusLab/data/vg/stage3/stage2_data/onlygt"
    
    input_files = [
        f"{base_dir}/base_val_images_1k_stage2_nocandidates_onlygt.json",
        f"{base_dir}/base_train_images_10k_stage2_nocandidates_onlygt.json"
    ]
    
    # Process each file
    for input_file in input_files:
        if not os.path.exists(input_file):
            print(f"Error: File not found: {input_file}")
            continue
        
        # Generate output filename
        filename = os.path.basename(input_file)
        # Remove extension and add prefix
        name_without_ext = os.path.splitext(filename)[0]
        output_filename = f"auto_{name_without_ext}_query_label.json"
        output_file = os.path.join(base_dir, output_filename)
        
        process_file(input_file, output_file)
        print()


if __name__ == "__main__":
    main()
