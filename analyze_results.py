import csv

def analyze_results():
    """STEP 3: Print results with specific comparisons"""
    print("=" * 60)
    print("STEP 3: RESULTS ANALYSIS")
    print("=" * 60)
    
    # Load classification results
    results = {}
    try:
        with open("classification_results_3.csv", "r") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                stimulus_num = int(row["stimulus"])
                results[stimulus_num] = {
                    "new_old": row["new_old"],
                    "classification": row["classification"],
                    "confidence": row["confidence"],
                    "correct_category": row["correct_category"],
                    "is_actually_old": row["is_actually_old"].lower() == "true" if row["is_actually_old"] else False,
                    "raw_response": row.get("raw_response", "")
                }
    except FileNotFoundError:
        print("Error: classification_results.csv not found!")
        return
    
    print("\n--- PROTOTYPE COMPARISON ---")
    print("Stimulus 6 (Prototype A):")
    if 6 in results:
        r = results[6]
        print(f"  New/Old: {r['new_old']}")
        print(f"  Classification: {r['classification']} (Correct: {r['correct_category']})")
        print(f"  Confidence: {r['confidence']}")
    else:
        print("  Not found in results")
    
    print("\nStimulus 10 (Prototype B):")
    if 10 in results:
        r = results[10]
        print(f"  New/Old: {r['new_old']}")
        print(f"  Classification: {r['classification']} (Correct: {r['correct_category']})")
        print(f"  Confidence: {r['confidence']}")
    else:
        print("  Not found in results")
    
    print("\nStimulus 15 (Not related to either category):")
    if 15 in results:
        r = results[15]
        print(f"  New/Old: {r['new_old']}")
        print(f"  Classification: {r['classification']} (Correct: {r['correct_category']})")
        print(f"  Confidence: {r['confidence']}")
    else:
        print("  Not found in results")
    
    print("\n--- STIMULI SIMILAR TO TWO A STIMULI AND NO B STIMULI ---")
    print("Stimuli: 5, 13, 4")
    for stimulus_num in [5, 13, 4]:
        print(f"\nStimulus {stimulus_num}:")
        if stimulus_num in results:
            r = results[stimulus_num]
            print(f"  New/Old: {r['new_old']}")
            print(f"  Classification: {r['classification']} (Correct: {r['correct_category']})")
            print(f"  Confidence: {r['confidence']}")
        else:
            print("  Not found in results")
    
    print("\n--- STIMULI SIMILAR TO ONE A STIMULI AND ONE B STIMULI ---")
    print("Stimuli: 3, 8, 14")
    for stimulus_num in [3, 8, 14]:
        print(f"\nStimulus {stimulus_num}:")
        if stimulus_num in results:
            r = results[stimulus_num]
            print(f"  New/Old: {r['new_old']}")
            print(f"  Classification: {r['classification']} (Correct: {r['correct_category']})")
            print(f"  Confidence: {r['confidence']}")
        else:
            print("  Not found in results")
    
    print("\n" + "=" * 60)
    print("--- SUMMARY STATISTICS ---")
    print("=" * 60)
    
    # Calculate statistics
    total = len(results)
    correct_classifications = sum(1 for r in results.values() if r['classification'] == r['correct_category'])
    old_correctly_identified = sum(1 for r in results.values() if r['is_actually_old'] and r['new_old'] == 'old')
    new_correctly_identified = sum(1 for r in results.values() if not r['is_actually_old'] and r['new_old'] == 'new')
    
    print(f"Total stimuli tested: {total}")
    print(f"Correct classifications: {correct_classifications}/{total} ({100*correct_classifications/total:.1f}%)")
    print(f"Old stimuli correctly identified as old: {old_correctly_identified}/6")
    print(f"New stimuli correctly identified as new: {new_correctly_identified}/6")
    
    # Average confidence by group
    prototype_confidences = []
    two_a_confidences = []
    one_each_confidences = []
    
    for stimulus_num in [6, 10, 15]:
        if stimulus_num in results:
            conf = results[stimulus_num]['confidence']
            if conf.isdigit():
                prototype_confidences.append(int(conf))
    
    for stimulus_num in [5, 13, 4]:
        if stimulus_num in results:
            conf = results[stimulus_num]['confidence']
            if conf.isdigit():
                two_a_confidences.append(int(conf))
    
    for stimulus_num in [3, 8, 14]:
        if stimulus_num in results:
            conf = results[stimulus_num]['confidence']
            if conf.isdigit():
                one_each_confidences.append(int(conf))
    
    if prototype_confidences:
        print(f"\nAverage confidence - Prototypes (6, 10, 15): {sum(prototype_confidences)/len(prototype_confidences):.2f}")
    if two_a_confidences:
        print(f"Average confidence - Two A stimuli (5, 13, 4): {sum(two_a_confidences)/len(two_a_confidences):.2f}")
    if one_each_confidences:
        print(f"Average confidence - One A, one B (3, 8, 14): {sum(one_each_confidences)/len(one_each_confidences):.2f}")


if __name__ == "__main__":
    analyze_results()
