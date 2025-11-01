"""
Prototype and exemplar model fits for comparison with LLM behavior.
"""

from typing import List, Dict
from category_structures import CategorySpace, Item
from llm_experiment import Response
import math


class PrototypeModel:
    """Prototype-based categorization model."""
    
    def __init__(self, category_space: CategorySpace):
        self.space = category_space
        self.prototype_a = category_space.prototype_a
        self.prototype_b = category_space.prototype_b
    
    def categorize(self, item: Item) -> Dict[str, float]:
        """
        Categorize item using prototype model.
        Returns dict with 'category', 'confidence', 'prob_a', 'prob_b'
        """
        dist_a = item.hamming_distance(self.prototype_a)
        dist_b = item.hamming_distance(self.prototype_b)
        
        # Convert distances to probabilities (closer = higher probability)
        # Using exponential decay: prob = exp(-distance)
        prob_a = math.exp(-dist_a)
        prob_b = math.exp(-dist_b)
        
        # Normalize
        total = prob_a + prob_b
        prob_a /= total
        prob_b /= total
        
        # Determine category and confidence
        if prob_a > prob_b:
            category = 'A'
            confidence = int(prob_a * 100)
        else:
            category = 'B'
            confidence = int(prob_b * 100)
        
        return {
            'category': category,
            'confidence': confidence,
            'prob_a': prob_a,
            'prob_b': prob_b,
            'dist_a': dist_a,
            'dist_b': dist_b
        }
    
    def predict_batch(self, items: List[Item]) -> List[Dict[str, float]]:
        """Predict categories for multiple items."""
        return [self.categorize(item) for item in items]


class ExemplarModel:
    """Exemplar-based categorization model."""
    
    def __init__(self, category_space: CategorySpace, similarity_weight: float = 1.0):
        """
        Initialize exemplar model.
        
        Args:
            category_space: The category space with training items
            similarity_weight: Weight for similarity function (higher = more emphasis on similarity)
        """
        self.space = category_space
        self.exemplars_a = category_space.training_a
        self.exemplars_b = category_space.training_b
        self.similarity_weight = similarity_weight
    
    def similarity(self, item1: Item, item2: Item) -> float:
        """Calculate similarity between two items (inverse of distance)."""
        distance = item1.hamming_distance(item2)
        return math.exp(-self.similarity_weight * distance)
    
    def categorize(self, item: Item) -> Dict[str, float]:
        """
        Categorize item using exemplar model.
        Returns dict with 'category', 'confidence', 'prob_a', 'prob_b'
        """
        # Sum similarities to exemplars in each category
        sum_sim_a = sum(self.similarity(item, exemplar) for exemplar in self.exemplars_a)
        sum_sim_b = sum(self.similarity(item, exemplar) for exemplar in self.exemplars_b)
        
        # Total similarity
        total_sim = sum_sim_a + sum_sim_b
        
        # Probabilities
        if total_sim > 0:
            prob_a = sum_sim_a / total_sim
            prob_b = sum_sim_b / total_sim
        else:
            prob_a = prob_b = 0.5
        
        # Determine category and confidence
        if prob_a > prob_b:
            category = 'A'
            confidence = int(prob_a * 100)
        else:
            category = 'B'
            confidence = int(prob_b * 100)
        
        # Find nearest exemplar
        nearest_a = min(self.exemplars_a, key=lambda x: item.hamming_distance(x))
        nearest_b = min(self.exemplars_b, key=lambda x: item.hamming_distance(x))
        dist_nearest_a = item.hamming_distance(nearest_a)
        dist_nearest_b = item.hamming_distance(nearest_b)
        
        return {
            'category': category,
            'confidence': confidence,
            'prob_a': prob_a,
            'prob_b': prob_b,
            'sum_sim_a': sum_sim_a,
            'sum_sim_b': sum_sim_b,
            'nearest_a_dist': dist_nearest_a,
            'nearest_b_dist': dist_nearest_b
        }
    
    def predict_batch(self, items: List[Item]) -> List[Dict[str, float]]:
        """Predict categories for multiple items."""
        return [self.categorize(item) for item in items]


def compare_models_to_llm(
    llm_responses: List[Response],
    prototype_predictions: List[Dict[str, float]],
    exemplar_predictions: List[Dict[str, float]]
) -> Dict[str, float]:
    """
    Compare LLM responses to prototype and exemplar model predictions.
    
    Returns dict with:
    - prototype_agreement: % agreement between LLM and prototype model
    - exemplar_agreement: % agreement between LLM and exemplar model
    - prototype_correlation: correlation of confidence scores
    - exemplar_correlation: correlation of confidence scores
    """
    assert len(llm_responses) == len(prototype_predictions) == len(exemplar_predictions)
    
    # Agreement rates
    prototype_agreements = sum(
        1 for llm, proto in zip(llm_responses, prototype_predictions)
        if llm.category == proto['category']
    )
    exemplar_agreements = sum(
        1 for llm, exemplar in zip(llm_responses, exemplar_predictions)
        if llm.category == exemplar['category']
    )
    
    prototype_agreement_rate = prototype_agreements / len(llm_responses)
    exemplar_agreement_rate = exemplar_agreements / len(llm_responses)
    
    # Confidence correlations (Pearson correlation)
    llm_confs = [r.confidence for r in llm_responses]
    proto_confs = [p['confidence'] for p in prototype_predictions]
    exemplar_confs = [e['confidence'] for e in exemplar_predictions]
    
    prototype_correlation = _pearson_correlation(llm_confs, proto_confs)
    exemplar_correlation = _pearson_correlation(llm_confs, exemplar_confs)
    
    return {
        'prototype_agreement': prototype_agreement_rate,
        'exemplar_agreement': exemplar_agreement_rate,
        'prototype_correlation': prototype_correlation,
        'exemplar_correlation': exemplar_correlation,
        'n_items': len(llm_responses)
    }


def _pearson_correlation(x: List[float], y: List[float]) -> float:
    """Calculate Pearson correlation coefficient."""
    n = len(x)
    if n == 0:
        return 0.0
    
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    
    numerator = sum((x[i] - mean_x) * (y[i] - mean_y) for i in range(n))
    denom_x = sum((x[i] - mean_x) ** 2 for i in range(n))
    denom_y = sum((y[i] - mean_y) ** 2 for i in range(n))
    
    if denom_x == 0 or denom_y == 0:
        return 0.0
    
    return numerator / math.sqrt(denom_x * denom_y)

