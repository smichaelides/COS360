# LLM Categorization Experiment (Medin & Schaffer 5-4 Task)

This program implements a replication of the Medin & Schaffer (1978) 5-4 category-learning task with Large Language Models to investigate whether LLMs exhibit prototype- or exemplar-based categorization behavior.

## Overview

The experiment tests LLMs on a categorization task with:
- **6 binary features**: Shape, Fill, Border, Size, Orientation, Corner
- **Training set**: 9 items (5 in Category A, 4 in Category B)
- **Test sets**: Multiple test sets including prototype gradients, old-item advantage pairs, and nearest-neighbor probes

## Structure

- `category_structures.py`: Defines the 5-4 category structure and test set generation
- `llm_experiment.py`: Handles LLM prompting and response parsing
- `model_fits.py`: Implements prototype and exemplar models for comparison
- `main.py`: Main experiment runner

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set API key (for OpenAI or Anthropic):
```bash
export OPENAI_API_KEY=your_key_here
# or
export ANTHROPIC_API_KEY=your_key_here
```

## Usage

### Single Experiment

Run a single condition:
```bash
python main.py --model gpt-4 --test-set all_test --max-items 10
```

With rationale condition:
```bash
python main.py --model gpt-4 --rationale --test-set prototype_gradient_a
```

### All Conditions

Run all experimental conditions:
```bash
python main.py --all-conditions --models gpt-4 gpt-3.5-turbo --max-items 20
```

### Available Test Sets

- `all_test`: All test items not in training set
- `prototype_gradient_a`: Items at Hamming distance 0-3 from Category A prototype
- `prototype_gradient_b`: Items at Hamming distance 0-3 from Category B prototype
- `nearest_neighbor_probes`: Items where prototype and exemplar models make different predictions

## Output

Results are saved to JSON files in the `results/` directory (or specified `--output-dir`). Each file contains:
- LLM responses (category, confidence, rationale if applicable)
- Prototype model predictions
- Exemplar model predictions
- Comparison metrics (agreement rates and correlations)

## Interpreting Results

### Quick Interpretation Guide

**Agreement Rates** (0-100%):
- **Prototype Agreement**: % of items where LLM matches prototype model's category choice
- **Exemplar Agreement**: % of items where LLM matches exemplar model's category choice
- **Higher = Better match**: If prototype agreement > exemplar agreement → LLM is more prototype-like

**Correlations** (-1 to +1):
- How well LLM confidence scores match each model's confidence patterns
- **Positive correlation**: Similar confidence patterns
- **Higher correlation**: Better match to that model's uncertainty patterns

### Example Interpretations

```
Prototype agreement: 85%, Exemplar agreement: 60%
→ LLM categorizes more like a PROTOTYPE model (uses abstracted category patterns)

Prototype agreement: 55%, Exemplar agreement: 88%
→ LLM categorizes more like an EXEMPLAR model (compares to specific examples)
This is more similar to human categorization behavior!
```

### Detailed Interpretation

For detailed interpretation of your results:
```bash
python detailed_results_viewer.py results/your_result_file.json
```

Or see `interpret_results.md` for a complete guide.

## Notes

- The program uses a mock mode if API libraries are not installed (for testing structure)
- For production use, ensure proper API credentials are set
- Large test sets may take significant time and API costs

