# Interpreting Experiment Results

## Understanding the Metrics

When you run the experiment with a real LLM, you'll get several metrics that tell you whether the LLM categorizes more like a **prototype model** or an **exemplar model**.

### 1. Agreement Rates

**Prototype Agreement**: Percentage of test items where the LLM's category choice matches the prototype model's prediction.

**Exemplar Agreement**: Percentage of test items where the LLM's category choice matches the exemplar model's prediction.

**What this tells you:**
- If **Prototype Agreement > Exemplar Agreement**: The LLM is categorizing more like a prototype model (using abstracted central tendencies)
- If **Exemplar Agreement > Prototype Agreement**: The LLM is categorizing more like an exemplar model (comparing to specific remembered examples)
- If they're **similar**: The LLM might be using a mixed strategy or neither pattern clearly

### 2. Confidence Correlations

**Prototype Correlation**: How well the LLM's confidence scores correlate with the prototype model's confidence scores (Pearson correlation, -1 to +1).

**Exemplar Correlation**: How well the LLM's confidence scores correlate with the exemplar model's confidence scores.

**What this tells you:**
- **Positive correlation (close to +1)**: The LLM's confidence pattern closely matches that model
- **Negative correlation (close to -1)**: The LLM's confidence pattern is opposite to that model
- **Near zero**: No relationship between confidence patterns
- **Higher correlation with one model**: Suggests the LLM's uncertainty patterns match that model better

### 3. Example Interpretations

#### Scenario A: Strong Prototype Pattern
```
Prototype agreement: 85%
Exemplar agreement: 60%
Prototype correlation: 0.78
Exemplar correlation: 0.45
```
**Interpretation**: The LLM is strongly matching prototype-based categorization. It appears to be using abstracted category representations (what a "typical" Category A item looks like) rather than comparing to specific training examples.

#### Scenario B: Strong Exemplar Pattern
```
Prototype agreement: 55%
Exemplar agreement: 88%
Prototype correlation: 0.32
Exemplar correlation: 0.82
```
**Interpretation**: The LLM is strongly matching exemplar-based categorization. It appears to be comparing test items to the specific training examples it saw, rather than using abstracted prototypes.

#### Scenario C: Mixed Pattern
```
Prototype agreement: 72%
Exemplar agreement: 70%
Prototype correlation: 0.65
Exemplar correlation: 0.68
```
**Interpretation**: The LLM shows similar agreement with both models. This could mean:
- It's using a hybrid strategy
- The models make similar predictions for these items
- The LLM is using neither pattern clearly (maybe rule-based or feature-based)

### 4. What to Look For in Specific Test Sets

#### Prototype Gradient Test Sets
Items at different distances from prototypes (0-3 Hamming distance).

**Expected pattern if prototype-based:**
- LLMs should show higher confidence for items closer to prototype
- Category choice should follow prototype distance (closer to A prototype → choose A)

**Expected pattern if exemplar-based:**
- Patterns might be less smooth/more variable
- Nearest exemplar distance matters more than prototype distance

#### Nearest-Neighbor Probes
Items where prototype and exemplar models make **different** predictions.

**Key insight**: These are the most diagnostic items!
- If LLM matches prototype prediction → prototype-like
- If LLM matches exemplar prediction → exemplar-like
- If LLM chooses differently → using neither strategy clearly

#### Old-Item Advantage Pairs
Comparing performance on seen vs. unseen items at similar prototype distances.

**Expected pattern if exemplar-based:**
- Should show advantage for previously seen items (memory effect)
- Higher confidence for familiar items

**Expected pattern if prototype-based:**
- Should treat seen and unseen items similarly
- Performance depends on prototype distance, not familiarity

### 5. Rationale vs. No-Rationale Comparison

Compare results across the two conditions:

**No Rationale**: Pure categorization behavior (what the LLM "thinks" without explaining)

**With Rationale**: When LLMs must explain, they might:
- Use different strategies
- Be more consistent with one model type
- Reveal whether they're actually using prototype or exemplar reasoning

**What to look for:**
- Do agreement rates change between conditions?
- Does requiring rationale push them toward one model type?
- What features do they mention in rationales (abstract patterns vs. specific exemplar features)?

### 6. Statistical Significance

For robust conclusions:
- Test on multiple items (not just 5-10)
- Run multiple trials
- Compare across different models
- Look for consistent patterns across test sets

A single run might have noise; patterns across multiple runs are more reliable.

### 7. Comparison to Human Data

In the original Medin & Schaffer study:
- Humans typically showed **exemplar-based** patterns
- They remembered specific training items
- Old-item advantage was strong

If LLMs show:
- **Prototype patterns**: They might be categorizing differently than humans
- **Exemplar patterns**: They might be more similar to human categorization
- **Mixed patterns**: More complex relationship to human cognition

### 8. Practical Example: Reading Your Results

When you get results like:
```json
{
  "comparison": {
    "prototype_agreement": 0.72,
    "exemplar_agreement": 0.88,
    "prototype_correlation": 0.45,
    "exemplar_correlation": 0.79,
    "n_items": 55
  }
}
```

**Step-by-step interpretation:**
1. **Agreement rates**: Exemplar (88%) > Prototype (72%) → LLM matches exemplar model better
2. **Correlations**: Exemplar (0.79) > Prototype (0.45) → Confidence patterns also match exemplar better
3. **Conclusion**: This LLM appears to be using exemplar-based categorization, similar to how humans categorize in this task
4. **Confidence**: With 55 items, this is a reasonably sized sample

### 9. What About Low Agreement?

If both agreement rates are low (e.g., both < 60%):
- The LLM might be using a different strategy entirely (rule-based, feature counting, etc.)
- The LLM might not have learned the categories well from examples
- Check the raw responses to see what it's actually doing

### 10. Model Comparisons

Compare different LLMs (GPT-4 vs GPT-3.5, etc.):
- Do different models show different patterns?
- Are larger models more prototype-like or exemplar-like?
- Does model architecture influence categorization strategy?

---

## Quick Reference: What High Values Mean

| Metric | High Value Means |
|--------|------------------|
| Prototype Agreement > 75% | LLM categorizes like prototype model |
| Exemplar Agreement > 75% | LLM categorizes like exemplar model |
| Prototype Correlation > 0.7 | LLM confidence matches prototype confidence |
| Exemplar Correlation > 0.7 | LLM confidence matches exemplar confidence |

**Golden Rule**: Look for patterns across multiple metrics, not just one number!

