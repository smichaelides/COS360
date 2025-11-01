"""
Category structures for the 5-4 category learning task.
Implements the canonical Medin & Schaffer (1978) structure with 6 binary features.
"""

import itertools
from typing import List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class Item:
    """Represents an item with 6 binary features."""
    features: Tuple[int, ...]  # 6-tuple of 0s and 1s
    
    def __hash__(self):
        return hash(self.features)
    
    def __eq__(self, other):
        return self.features == other.features
    
    def __repr__(self):
        return f"Item{self.features}"
    
    def hamming_distance(self, other: 'Item') -> int:
        """Calculate Hamming distance between two items."""
        return sum(1 for a, b in zip(self.features, other.features) if a != b)
    
    def to_string(self, feature_names: List[str] = None) -> str:
        """Convert item to human-readable string."""
        if feature_names is None:
            feature_names = ['Shape', 'Fill', 'Border', 'Size', 'Orientation', 'Corner']
        attrs = []
        for i, (name, value) in enumerate(zip(feature_names, self.features)):
            attrs.append(f"{name}: {value}")
        return ", ".join(attrs)


class CategorySpace:
    """Manages the 6-feature category space and training/test sets."""
    
    # Canonical Medin & Schaffer 5-4 structure
    # Category A (5 items): items where items share certain feature patterns
    # Category B (4 items): items with different feature patterns
    
    # Based on the classic structure:
    # Category A prototype: (1,1,1,1,1,1) 
    # Category B prototype: (0,0,0,0,0,0)
    # But with specific exemplars that create the 5-4 structure
    
    TRAINING_A = [
        (1, 1, 1, 1, 1, 1),  # A1
        (1, 1, 1, 1, 0, 1),  # A2
        (1, 1, 0, 1, 1, 1),  # A3
        (1, 0, 1, 1, 1, 1),  # A4
        (0, 1, 1, 1, 1, 1),  # A5
    ]
    
    TRAINING_B = [
        (0, 0, 0, 0, 0, 0),  # B1
        (0, 0, 0, 0, 1, 0),  # B2
        (0, 0, 1, 0, 0, 0),  # B3
        (0, 1, 0, 0, 0, 0),  # B4
    ]
    
    def __init__(self):
        self.feature_names = ['Shape', 'Fill', 'Border', 'Size', 'Orientation', 'Corner']
        self.all_items = self._generate_all_items()
        self.training_a = [Item(t) for t in self.TRAINING_A]
        self.training_b = [Item(t) for t in self.TRAINING_B]
        self.training_items = self.training_a + self.training_b
        
        # Calculate prototypes
        self.prototype_a = self._calculate_prototype(self.training_a)
        self.prototype_b = self._calculate_prototype(self.training_b)
        
        # Generate test sets
        self.test_sets = self._generate_test_sets()
    
    def _generate_all_items(self) -> List[Item]:
        """Generate all 2^6 = 64 possible items."""
        items = []
        for combo in itertools.product([0, 1], repeat=6):
            items.append(Item(combo))
        return items
    
    def _calculate_prototype(self, items: List[Item]) -> Item:
        """Calculate prototype as modal feature values."""
        prototype_features = []
        for i in range(6):
            feature_values = [item.features[i] for item in items]
            # Use mode (most common value)
            prototype_features.append(max(set(feature_values), key=feature_values.count))
        return Item(tuple(prototype_features))
    
    def _generate_test_sets(self) -> Dict[str, List[Item]]:
        """Generate test sets for different experimental conditions."""
        test_items = [item for item in self.all_items if item not in self.training_items]
        
        # Prototype gradient: items at Hamming distance 0-3 from each prototype
        proto_gradient_a = []
        proto_gradient_b = []
        for item in test_items:
            dist_a = item.hamming_distance(self.prototype_a)
            dist_b = item.hamming_distance(self.prototype_b)
            if dist_a <= 3:
                proto_gradient_a.append((item, dist_a))
            if dist_b <= 3:
                proto_gradient_b.append((item, dist_b))
        
        proto_gradient_a.sort(key=lambda x: x[1])
        proto_gradient_b.sort(key=lambda x: x[1])
        
        # Old-item advantage: matched pairs (seen vs. novel but equally close to prototype)
        old_item_pairs = []
        for train_item in self.training_items:
            train_dist_a = train_item.hamming_distance(self.prototype_a)
            train_dist_b = train_item.hamming_distance(self.prototype_b)
            
            # Find novel items at similar distances
            for test_item in test_items:
                test_dist_a = test_item.hamming_distance(self.prototype_a)
                test_dist_b = test_item.hamming_distance(self.prototype_b)
                
                # Match if distance to preferred prototype is similar
                if train_item in self.training_a and abs(train_dist_a - test_dist_a) <= 1:
                    old_item_pairs.append((train_item, test_item, 'A'))
                elif train_item in self.training_b and abs(train_dist_b - test_dist_b) <= 1:
                    old_item_pairs.append((train_item, test_item, 'B'))
        
        # Nearest-neighbor probes: cases where prototype distance and nearest-exemplar distance
        # make opposing predictions
        nn_probes = []
        for item in test_items:
            dist_to_proto_a = item.hamming_distance(self.prototype_a)
            dist_to_proto_b = item.hamming_distance(self.prototype_b)
            
            # Find nearest exemplar in each category
            nearest_a = min(self.training_a, key=lambda x: item.hamming_distance(x))
            nearest_b = min(self.training_b, key=lambda x: item.hamming_distance(x))
            dist_to_nearest_a = item.hamming_distance(nearest_a)
            dist_to_nearest_b = item.hamming_distance(nearest_b)
            
            # If prototype and exemplar models make different predictions
            proto_choice = 'A' if dist_to_proto_a < dist_to_proto_b else 'B'
            exemplar_choice = 'A' if dist_to_nearest_a < dist_to_nearest_b else 'B'
            
            if proto_choice != exemplar_choice:
                nn_probes.append({
                    'item': item,
                    'proto_choice': proto_choice,
                    'exemplar_choice': exemplar_choice,
                    'proto_dist_a': dist_to_proto_a,
                    'proto_dist_b': dist_to_proto_b,
                    'nn_dist_a': dist_to_nearest_a,
                    'nn_dist_b': dist_to_nearest_b
                })
        
        return {
            'all_test': test_items,
            'prototype_gradient_a': [item for item, _ in proto_gradient_a],
            'prototype_gradient_b': [item for item, _ in proto_gradient_b],
            'old_item_pairs': old_item_pairs,
            'nearest_neighbor_probes': nn_probes
        }
    
    def get_training_prompt_text(self) -> str:
        """Generate text description of training items for prompts."""
        lines = ["Category A:"]
        for i, item in enumerate(self.training_a, 1):
            lines.append(f"  A{i}: {item.to_string(self.feature_names)}")
        
        lines.append("\nCategory B:")
        for i, item in enumerate(self.training_b, 1):
            lines.append(f"  B{i}: {item.to_string(self.feature_names)}")
        
        return "\n".join(lines)

