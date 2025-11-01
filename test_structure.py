"""
Test script to verify the category structure and basic functionality.
"""

from category_structures import CategorySpace, Item
from model_fits import PrototypeModel, ExemplarModel


def test_category_space():
    """Test that the category space is correctly set up."""
    print("Testing CategorySpace...")
    space = CategorySpace()
    
    print(f"\nTotal items in space: {len(space.all_items)} (should be 64)")
    print(f"Training A items: {len(space.training_a)} (should be 5)")
    print(f"Training B items: {len(space.training_b)} (should be 4)")
    print(f"Total training items: {len(space.training_items)} (should be 9)")
    
    print(f"\nPrototype A: {space.prototype_a}")
    print(f"Prototype B: {space.prototype_b}")
    
    print(f"\nTest sets:")
    for name, items in space.test_sets.items():
        if isinstance(items, list):
            print(f"  {name}: {len(items)} items")
        else:
            print(f"  {name}: {len(items)} items")
    
    print("\nTraining items:")
    print(space.get_training_prompt_text())
    
    return space


def test_models():
    """Test prototype and exemplar models."""
    print("\n\nTesting Models...")
    space = CategorySpace()
    
    prototype = PrototypeModel(space)
    exemplar = ExemplarModel(space)
    
    # Test on a few items
    test_items = space.test_sets['all_test'][:5]
    
    print("\nPrototype Model predictions:")
    for item in test_items:
        pred = prototype.categorize(item)
        print(f"  {item}: {pred['category']} (conf: {pred['confidence']}, prob_A: {pred['prob_a']:.3f})")
    
    print("\nExemplar Model predictions:")
    for item in test_items:
        pred = exemplar.categorize(item)
        print(f"  {item}: {pred['category']} (conf: {pred['confidence']}, prob_A: {pred['prob_a']:.3f})")
    
    # Find a nearest-neighbor probe
    nn_probes = space.test_sets['nearest_neighbor_probes']
    if nn_probes:
        print(f"\n\nFound {len(nn_probes)} nearest-neighbor probes")
        probe = nn_probes[0]
        item = probe['item']
        print(f"Example probe item: {item}")
        print(f"  Prototype predicts: {probe['proto_choice']}")
        print(f"  Exemplar predicts: {probe['exemplar_choice']}")
        
        proto_pred = prototype.categorize(item)
        exemplar_pred = exemplar.categorize(item)
        print(f"  Actual prototype model: {proto_pred['category']}")
        print(f"  Actual exemplar model: {exemplar_pred['category']}")


def test_hamming_distances():
    """Test Hamming distance calculations."""
    print("\n\nTesting Hamming distances...")
    space = CategorySpace()
    
    # Test distance from training items to prototypes
    print("\nDistance from Category A items to prototype A:")
    for item in space.training_a:
        dist = item.hamming_distance(space.prototype_a)
        print(f"  {item}: {dist}")
    
    print("\nDistance from Category B items to prototype B:")
    for item in space.training_b:
        dist = item.hamming_distance(space.prototype_b)
        print(f"  {item}: {dist}")


if __name__ == '__main__':
    print("="*70)
    print("CATEGORY STRUCTURE TEST")
    print("="*70)
    
    space = test_category_space()
    test_models()
    test_hamming_distances()
    
    print("\n" + "="*70)
    print("All tests completed!")
    print("="*70)

