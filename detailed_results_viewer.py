"""
Detailed results viewer with interpretation help.
Shows what the results mean in plain language.
"""

import json
import argparse
from typing import Dict, List


def interpret_single_result(result: Dict) -> str:
    """Generate interpretation of a single result."""
    comparison = result.get('comparison', {})
    
    proto_agree = comparison.get('prototype_agreement', 0)
    exem_agree = comparison.get('exemplar_agreement', 0)
    proto_corr = comparison.get('prototype_correlation', 0)
    exem_corr = comparison.get('exemplar_correlation', 0)
    n_items = comparison.get('n_items', 0)
    
    interpretation = []
    interpretation.append("\n" + "="*70)
    interpretation.append("RESULTS INTERPRETATION")
    interpretation.append("="*70)
    
    interpretation.append(f"\nModel: {result.get('model_name', 'unknown')}")
    interpretation.append(f"Rationale condition: {'Yes' if result.get('with_rationale') else 'No'}")
    interpretation.append(f"Test set: {result.get('test_set', 'unknown')}")
    interpretation.append(f"Items tested: {n_items}")
    
    interpretation.append("\n--- Agreement Rates ---")
    interpretation.append(f"Prototype agreement: {proto_agree:.1%}")
    interpretation.append(f"Exemplar agreement: {exem_agree:.1%}")
    
    diff = abs(proto_agree - exem_agree)
    if diff < 0.05:
        interpretation.append("→ Similar agreement with both models (mixed strategy possible)")
    elif proto_agree > exem_agree:
        interpretation.append(f"→ {diff:.1%} higher agreement with PROTOTYPE model")
        interpretation.append("  This suggests the LLM uses abstracted category prototypes")
    else:
        interpretation.append(f"→ {diff:.1%} higher agreement with EXEMPLAR model")
        interpretation.append("  This suggests the LLM compares to specific training examples")
    
    interpretation.append("\n--- Confidence Correlations ---")
    interpretation.append(f"Prototype correlation: {proto_corr:.3f}")
    interpretation.append(f"Exemplar correlation: {exem_corr:.3f}")
    
    if abs(proto_corr) < 0.3 and abs(exem_corr) < 0.3:
        interpretation.append("→ Low correlations: LLM confidence patterns don't match either model")
    elif abs(proto_corr) > abs(exem_corr):
        interpretation.append("→ Confidence patterns match PROTOTYPE model better")
    elif abs(exem_corr) > abs(proto_corr):
        interpretation.append("→ Confidence patterns match EXEMPLAR model better")
    else:
        interpretation.append("→ Similar confidence correlations with both models")
    
    interpretation.append("\n--- Overall Assessment ---")
    
    # Combine evidence
    proto_evidence = 0
    exem_evidence = 0
    
    if proto_agree > exem_agree:
        proto_evidence += 1
    elif exem_agree > proto_agree:
        exem_evidence += 1
    
    if abs(proto_corr) > abs(exem_corr):
        proto_evidence += 1
    elif abs(exem_corr) > abs(proto_corr):
        exem_evidence += 1
    
    if proto_evidence > exem_evidence:
        interpretation.append("→ STRONGER EVIDENCE FOR PROTOTYPE-BASED CATEGORIZATION")
        interpretation.append("  The LLM appears to categorize using abstracted category")
        interpretation.append("  representations (prototypes) rather than specific examples.")
    elif exem_evidence > proto_evidence:
        interpretation.append("→ STRONGER EVIDENCE FOR EXEMPLAR-BASED CATEGORIZATION")
        interpretation.append("  The LLM appears to categorize by comparing test items")
        interpretation.append("  to specific training examples (exemplars).")
        interpretation.append("  This is more similar to human categorization behavior!")
    else:
        interpretation.append("→ MIXED EVIDENCE: No clear prototype or exemplar pattern")
        interpretation.append("  The LLM might be using a hybrid strategy or neither pattern.")
    
    # Quality assessment
    if n_items < 10:
        interpretation.append("\n⚠️  WARNING: Small sample size. Results may not be reliable.")
    elif proto_agree > 0.9 or exem_agree > 0.9:
        interpretation.append("\n✓ High agreement rates suggest strong model fit.")
    elif proto_agree < 0.5 and exem_agree < 0.5:
        interpretation.append("\n⚠️  Low agreement: LLM might be using a different strategy.")
        interpretation.append("   Check raw responses to understand what it's doing.")
    
    interpretation.append("\n" + "="*70)
    
    return "\n".join(interpretation)


def compare_conditions(results: List[Dict]):
    """Compare multiple result files."""
    print("\n" + "="*70)
    print("CROSS-CONDITION COMPARISON")
    print("="*70)
    
    by_model = {}
    by_rationale = {'with': [], 'without': []}
    
    for result in results:
        model = result.get('model_name', 'unknown')
        if model not in by_model:
            by_model[model] = []
        by_model[model].append(result)
        
        if result.get('with_rationale'):
            by_rationale['with'].append(result)
        else:
            by_rationale['without'].append(result)
    
    print("\n--- By Model ---")
    for model, model_results in by_model.items():
        if not model_results:
            continue
        avg_proto = sum(r.get('comparison', {}).get('prototype_agreement', 0) for r in model_results) / len(model_results)
        avg_exem = sum(r.get('comparison', {}).get('exemplar_agreement', 0) for r in model_results) / len(model_results)
        
        print(f"\n{model}:")
        print(f"  Avg prototype agreement: {avg_proto:.1%}")
        print(f"  Avg exemplar agreement: {avg_exem:.1%}")
        if avg_proto > avg_exem:
            print(f"  → More prototype-like ({avg_proto - avg_exem:.1%} difference)")
        else:
            print(f"  → More exemplar-like ({avg_exem - avg_proto:.1%} difference)")
    
    print("\n--- Rationale Effect ---")
    if by_rationale['with'] and by_rationale['without']:
        with_proto = sum(r.get('comparison', {}).get('prototype_agreement', 0) for r in by_rationale['with']) / len(by_rationale['with'])
        with_exem = sum(r.get('comparison', {}).get('exemplar_agreement', 0) for r in by_rationale['with']) / len(by_rationale['with'])
        without_proto = sum(r.get('comparison', {}).get('prototype_agreement', 0) for r in by_rationale['without']) / len(by_rationale['without'])
        without_exem = sum(r.get('comparison', {}).get('exemplar_agreement', 0) for r in by_rationale['without']) / len(by_rationale['without'])
        
        print(f"With rationale:")
        print(f"  Prototype: {with_proto:.1%}, Exemplar: {with_exem:.1%}")
        print(f"Without rationale:")
        print(f"  Prototype: {without_proto:.1%}, Exemplar: {without_exem:.1%}")
        
        diff = (with_proto - without_proto) - (with_exem - without_exem)
        if abs(diff) > 0.05:
            print(f"\n→ Rationale requirement changed strategy by {abs(diff):.1%}")


def main():
    parser = argparse.ArgumentParser(
        description='View and interpret experiment results'
    )
    parser.add_argument(
        'result_file',
        type=str,
        help='Path to result JSON file (or "all" to analyze all results in results/)'
    )
    parser.add_argument(
        '--compare',
        action='store_true',
        help='Compare multiple result files'
    )
    
    args = parser.parse_args()
    
    if args.result_file == 'all':
        import os
        results_dir = 'results'
        result_files = [f for f in os.listdir(results_dir) if f.endswith('.json') and f != 'summary.json']
        results = []
        for f in result_files:
            with open(os.path.join(results_dir, f), 'r') as file:
                results.append(json.load(file))
        
        if args.compare:
            for result in results:
                print(interpret_single_result(result))
            compare_conditions(results)
        else:
            print(f"Found {len(results)} result files. Use --compare to see comparisons.")
            print("\nIndividual interpretations:")
            for result in results:
                print(interpret_single_result(result))
    else:
        with open(args.result_file, 'r') as f:
            result = json.load(f)
        print(interpret_single_result(result))


if __name__ == '__main__':
    main()

