"""
Main script to run the LLM categorization experiment.
"""

import argparse
import json
import os
from typing import List
from category_structures import CategorySpace
from llm_experiment import LLMExperiment, Response
from model_fits import PrototypeModel, ExemplarModel, compare_models_to_llm


def run_full_experiment(
    model_name: str,
    with_rationale: bool = False,
    test_set_name: str = 'all_test',
    max_items: int = None,
    output_dir: str = 'results'
) -> dict:
    """
    Run full experiment with LLM and compare to models.
    
    Args:
        model_name: Name of LLM model
        with_rationale: Whether to require rationale
        test_set_name: Which test set to use ('all_test', 'prototype_gradient_a', etc.)
        max_items: Maximum number of items to test (None = all)
        output_dir: Directory to save results
    
    Returns:
        Dictionary with experiment results
    """
    print(f"\n{'='*60}")
    print(f"Running experiment: Model={model_name}, Rationale={with_rationale}, TestSet={test_set_name}")
    print(f"{'='*60}\n")
    
    # Initialize
    category_space = CategorySpace()
    experiment = LLMExperiment(model_name=model_name)
    
    # Get test items
    if test_set_name == 'all_test':
        test_items = category_space.test_sets['all_test']
    elif test_set_name in category_space.test_sets:
        test_items = category_space.test_sets[test_set_name]
    else:
        raise ValueError(f"Unknown test set: {test_set_name}")
    
    print(f"Testing {len(test_items)} items (limiting to {max_items or 'all'})")
    
    # Run LLM experiment
    llm_responses = experiment.run_experiment(
        test_items,
        with_rationale=with_rationale,
        max_items=max_items
    )
    
    # Run model predictions
    print("\nCalculating prototype model predictions...")
    prototype_model = PrototypeModel(category_space)
    prototype_predictions = prototype_model.predict_batch(test_items[:len(llm_responses)])
    
    print("Calculating exemplar model predictions...")
    exemplar_model = ExemplarModel(category_space)
    exemplar_predictions = exemplar_model.predict_batch(test_items[:len(llm_responses)])
    
    # Compare models
    print("\nComparing models...")
    comparison = compare_models_to_llm(llm_responses, prototype_predictions, exemplar_predictions)
    
    # Prepare results
    results = {
        'model_name': model_name,
        'with_rationale': with_rationale,
        'test_set': test_set_name,
        'n_items': len(llm_responses),
        'comparison': comparison,
        'llm_responses': [
            {
                'item': list(r.item.features),
                'category': r.category,
                'confidence': r.confidence,
                'rationale': r.rationale
            }
            for r in llm_responses
        ],
        'prototype_predictions': prototype_predictions,
        'exemplar_predictions': exemplar_predictions
    }
    
    # Save results
    os.makedirs(output_dir, exist_ok=True)
    rationale_suffix = '_rationale' if with_rationale else '_no_rationale'
    filename = f"{output_dir}/{model_name}_{test_set_name}{rationale_suffix}.json"
    
    with open(filename, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {filename}")
    print(f"\nModel Comparison:")
    print(f"  Prototype agreement: {comparison['prototype_agreement']:.2%}")
    print(f"  Exemplar agreement: {comparison['exemplar_agreement']:.2%}")
    print(f"  Prototype correlation: {comparison['prototype_correlation']:.3f}")
    print(f"  Exemplar correlation: {comparison['exemplar_correlation']:.3f}")
    
    return results


def analyze_all_conditions(
    models: List[str],
    test_sets: List[str] = None,
    max_items_per_set: int = 20,
    output_dir: str = 'results'
):
    """Run all experimental conditions."""
    if test_sets is None:
        test_sets = [
            'all_test',
            'prototype_gradient_a',
            'prototype_gradient_b',
            'nearest_neighbor_probes'
        ]
    
    all_results = []
    
    for model in models:
        for test_set in test_sets:
            for with_rationale in [False, True]:
                try:
                    results = run_full_experiment(
                        model_name=model,
                        with_rationale=with_rationale,
                        test_set_name=test_set,
                        max_items=max_items_per_set,
                        output_dir=output_dir
                    )
                    all_results.append(results)
                except Exception as e:
                    print(f"Error running {model}/{test_set}/{with_rationale}: {e}")
                    continue
    
    # Save summary
    summary = {
        'conditions_run': len(all_results),
        'results': all_results
    }
    
    summary_file = f"{output_dir}/summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"All experiments complete. Summary saved to {summary_file}")
    print(f"{'='*60}\n")
    
    return all_results


def main():
    parser = argparse.ArgumentParser(
        description='Run LLM categorization experiments (Medin & Schaffer 5-4 task)'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='gpt-4',
        help='LLM model name (default: gpt-4)'
    )
    parser.add_argument(
        '--rationale',
        action='store_true',
        help='Include rationale condition'
    )
    parser.add_argument(
        '--test-set',
        type=str,
        default='all_test',
        help='Test set to use (default: all_test)'
    )
    parser.add_argument(
        '--max-items',
        type=int,
        default=None,
        help='Maximum number of items to test (default: all)'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='results',
        help='Output directory for results (default: results)'
    )
    parser.add_argument(
        '--all-conditions',
        action='store_true',
        help='Run all experimental conditions'
    )
    parser.add_argument(
        '--models',
        nargs='+',
        default=['gpt-4', 'gpt-3.5-turbo'],
        help='Models to test (for --all-conditions)'
    )
    
    args = parser.parse_args()
    
    if args.all_conditions:
        analyze_all_conditions(
            models=args.models,
            max_items_per_set=args.max_items or 20,
            output_dir=args.output_dir
        )
    else:
        run_full_experiment(
            model_name=args.model,
            with_rationale=args.rationale,
            test_set_name=args.test_set,
            max_items=args.max_items,
            output_dir=args.output_dir
        )


if __name__ == '__main__':
    main()

