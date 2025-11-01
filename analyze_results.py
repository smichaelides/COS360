"""
Analysis script for experiment results.
Produces summary statistics and comparisons.
"""

import json
import os
import argparse
from typing import Dict, List
from collections import defaultdict


def load_results(results_dir: str = 'results') -> List[Dict]:
    """Load all result files from directory."""
    results = []
    if not os.path.exists(results_dir):
        print(f"Results directory {results_dir} does not exist.")
        return results
    
    for filename in os.listdir(results_dir):
        if filename.endswith('.json') and filename != 'summary.json':
            filepath = os.path.join(results_dir, filename)
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    data['filename'] = filename
                    results.append(data)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
    
    return results


def analyze_single_result(result: Dict) -> Dict:
    """Analyze a single result file."""
    llm_responses = result.get('llm_responses', [])
    comparison = result.get('comparison', {})
    
    # Category distribution
    category_dist = defaultdict(int)
    confidence_sum = 0
    for resp in llm_responses:
        category_dist[resp['category']] += 1
        confidence_sum += resp.get('confidence', 0)
    
    avg_confidence = confidence_sum / len(llm_responses) if llm_responses else 0
    
    return {
        'model': result.get('model_name', 'unknown'),
        'rationale': result.get('with_rationale', False),
        'test_set': result.get('test_set', 'unknown'),
        'n_items': len(llm_responses),
        'category_distribution': dict(category_dist),
        'avg_confidence': avg_confidence,
        'prototype_agreement': comparison.get('prototype_agreement', 0),
        'exemplar_agreement': comparison.get('exemplar_agreement', 0),
        'prototype_correlation': comparison.get('prototype_correlation', 0),
        'exemplar_correlation': comparison.get('exemplar_correlation', 0),
    }


def compare_conditions(results: List[Dict]) -> Dict:
    """Compare across different experimental conditions."""
    analysis = {
        'by_model': defaultdict(list),
        'by_rationale': defaultdict(list),
        'by_test_set': defaultdict(list),
    }
    
    for result in results:
        analyzed = analyze_single_result(result)
        
        analysis['by_model'][analyzed['model']].append(analyzed)
        rationale_key = 'with_rationale' if analyzed['rationale'] else 'no_rationale'
        analysis['by_rationale'][rationale_key].append(analyzed)
        analysis['by_test_set'][analyzed['test_set']].append(analyzed)
    
    return analysis


def print_summary(analysis: Dict):
    """Print summary statistics."""
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    
    # By model
    print("\n--- By Model ---")
    for model, results in analysis['by_model'].items():
        print(f"\n{model}:")
        avg_proto_agree = sum(r['prototype_agreement'] for r in results) / len(results)
        avg_exem_agree = sum(r['exemplar_agreement'] for r in results) / len(results)
        avg_proto_corr = sum(r['prototype_correlation'] for r in results) / len(results)
        avg_exem_corr = sum(r['exemplar_correlation'] for r in results) / len(results)
        
        print(f"  Avg Prototype Agreement: {avg_proto_agree:.2%}")
        print(f"  Avg Exemplar Agreement: {avg_exem_agree:.2%}")
        print(f"  Avg Prototype Correlation: {avg_proto_corr:.3f}")
        print(f"  Avg Exemplar Correlation: {avg_exem_corr:.3f}")
        print(f"  Conditions run: {len(results)}")
    
    # By rationale
    print("\n--- By Rationale Condition ---")
    for rationale, results in analysis['by_rationale'].items():
        print(f"\n{rationale}:")
        avg_proto_agree = sum(r['prototype_agreement'] for r in results) / len(results)
        avg_exem_agree = sum(r['exemplar_agreement'] for r in results) / len(results)
        
        print(f"  Avg Prototype Agreement: {avg_proto_agree:.2%}")
        print(f"  Avg Exemplar Agreement: {avg_exem_agree:.2%}")
        print(f"  Conditions run: {len(results)}")
    
    # By test set
    print("\n--- By Test Set ---")
    for test_set, results in analysis['by_test_set'].items():
        print(f"\n{test_set}:")
        avg_proto_agree = sum(r['prototype_agreement'] for r in results) / len(results)
        avg_exem_agree = sum(r['exemplar_agreement'] for r in results) / len(results)
        
        print(f"  Avg Prototype Agreement: {avg_proto_agree:.2%}")
        print(f"  Avg Exemplar Agreement: {avg_exem_agree:.2%}")
        print(f"  Conditions run: {len(results)}")
    
    # Overall
    all_results = []
    for model_results in analysis['by_model'].values():
        all_results.extend(model_results)
    
    if all_results:
        print("\n--- Overall ---")
        overall_proto_agree = sum(r['prototype_agreement'] for r in all_results) / len(all_results)
        overall_exem_agree = sum(r['exemplar_agreement'] for r in all_results) / len(all_results)
        
        print(f"  Overall Prototype Agreement: {overall_proto_agree:.2%}")
        print(f"  Overall Exemplar Agreement: {overall_exem_agree:.2%}")
        
        if overall_proto_agree > overall_exem_agree:
            print(f"  → LLM behavior is more consistent with PROTOTYPE model")
        elif overall_exem_agree > overall_proto_agree:
            print(f"  → LLM behavior is more consistent with EXEMPLAR model")
        else:
            print(f"  → LLM behavior is equally consistent with both models")
    
    print("\n" + "="*70)


def main():
    parser = argparse.ArgumentParser(description='Analyze experiment results')
    parser.add_argument(
        '--results-dir',
        type=str,
        default='results',
        help='Directory containing result files (default: results)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Output file for analysis JSON (optional)'
    )
    
    args = parser.parse_args()
    
    results = load_results(args.results_dir)
    
    if not results:
        print("No results found.")
        return
    
    print(f"Loaded {len(results)} result files.")
    
    analysis = compare_conditions(results)
    print_summary(analysis)
    
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(analysis, f, indent=2, default=str)
        print(f"\nAnalysis saved to {args.output}")


if __name__ == '__main__':
    main()

