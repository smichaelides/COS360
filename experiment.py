import os
import base64
import csv
import random
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Stimulus definitions
STIMULI = {
    3: {"features": [1, 0, 0, 0], "description": "Triangle, Small, Green, Left"},
    4: {"features": [1, 1, 1, 0], "description": "Triangle, Large, Red, Left"},
    5: {"features": [0, 1, 1, 1], "description": "Circle, Large, Red, Right"},
    6: {"features": [1, 1, 1, 1], "description": "Triangle, Large, Red, Right"},
    7: {"features": [1, 0, 1, 0], "description": "Triangle, Small, Red, Left"},
    8: {"features": [0, 0, 1, 0], "description": "Circle, Small, Red, Left"},
    9: {"features": [0, 1, 0, 1], "description": "Circle, Large, Green, Right"},
    10: {"features": [0, 0, 0, 0], "description": "Circle, Small, Green, Left"},
    13: {"features": [1, 1, 0, 1], "description": "Triangle, Large, Green, Right"},
    14: {"features": [0, 0, 0, 1], "description": "Circle, Small, Green, Right"},
    15: {"features": [1, 0, 1, 1], "description": "Triangle, Small, Red, Right"},
    16: {"features": [0, 1, 0, 0], "description": "Circle, Large, Green, Left"},
}

# Category definitions
CATEGORY_A = [6, 7, 9]
CATEGORY_B = [10, 15, 16]

# Training stimuli
TRAINING_STIMULI = CATEGORY_A + CATEGORY_B

# Test stimuli (training + new ones)
TEST_STIMULI = [6, 7, 9, 10, 15, 16, 5, 13, 4, 8, 3, 14]


def encode_image(image_path):
    """Encode image to base64 for API"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def get_category(stimulus_num):
    """Get the correct category for a stimulus"""
    if stimulus_num in CATEGORY_A:
        return "A"
    elif stimulus_num in CATEGORY_B:
        return "B"
    else:
        return None


def is_training_stimulus(stimulus_num):
    """Check if stimulus was in training set"""
    return stimulus_num in TRAINING_STIMULI


def step1_training():
    """STEP 1: Train on 6 stimuli with feedback"""
    print("=" * 60)
    print("STEP 1: TRAINING PHASE")
    print("=" * 60)
    
    training_prompt = """This is an experiment concerned with how we store information in memory. I'm going to present you with some cards belonging to two sets, A and B. At first you will just have to guess which set each card belongs to. But after you make a choice, I'll tell you whether you are right or wrong, so that eventually you should be able to learn which set each card belongs to. Although this task is very difficult, there are no tricks involved, and a given card will always be in the same category. Learn form your mistakes."""
    
    results = []
    consecutive_correct = 0
    presentation_count = 0
    max_presentations = 20
    
    # Maintain conversation history across all presentations for learning
    conversation_history = [
        {"role": "system", "content": training_prompt}
    ]
    
    while consecutive_correct < 2 and presentation_count < max_presentations:
        presentation_count += 1
        print(f"\n--- Presentation {presentation_count} ---")
        
        # Shuffle training stimuli for each presentation
        shuffled = TRAINING_STIMULI.copy()
        random.shuffle(shuffled)
        
        correct_count = 0
        trial_results = []
        
        for stimulus_num in shuffled:
            image_path = f"./stimuli/{stimulus_num}.png"
            if not os.path.exists(image_path):
                print(f"Warning: Image {image_path} not found!")
                continue
            
            base64_image = encode_image(image_path)
            correct_category = get_category(stimulus_num)
            
            # Add user message with image
            user_message = {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Which category (A or B) does this card belong to? Respond with only 'A' or 'B'."
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{base64_image}"
                        }
                    }
                ]
            }
            conversation_history.append(user_message)
            
            # Get classification from LLM
            response = client.chat.completions.create(
                model="gpt-4o",
                messages=conversation_history,
                max_tokens=10
            )
            
            classification = response.choices[0].message.content.strip().upper()
            is_correct = classification == correct_category
            
            if is_correct:
                correct_count += 1
                feedback = "Correct!"
            else:
                feedback = f"Incorrect. The correct category is {correct_category}."
            
            print(f"Stimulus {stimulus_num}: Classified as {classification}, Correct: {is_correct}")
            
            # Add assistant response and feedback to conversation history
            conversation_history.append({"role": "assistant", "content": classification})
            conversation_history.append({"role": "user", "content": feedback})
            
            trial_results.append({
                "presentation": presentation_count,
                "stimulus": stimulus_num,
                "classification": classification,
                "correct_category": correct_category,
                "correct": is_correct,
                "score": f"{correct_count}/6"
            })
        
        # Record results for this presentation
        for result in trial_results:
            result["score"] = f"{correct_count}/6"
            results.append(result)
        
        print(f"Score: {correct_count}/6 correct")
        
        # Check if all correct
        if correct_count == 6:
            consecutive_correct += 1
            print(f"All correct! Consecutive correct runs: {consecutive_correct}/2")
        else:
            consecutive_correct = 0
    
    # Export to CSV
    with open("training_results.csv", "w", newline="") as csvfile:
        fieldnames = ["presentation", "stimulus", "classification", "correct_category", "correct", "score"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\nTraining complete! Results exported to training_results.csv")
    print(f"Total presentations: {presentation_count}")
    return results, conversation_history


def step2_testing(conversation_history):
    """STEP 2: Test on new and old stimuli"""
    print("\n" + "=" * 60)
    print("STEP 2: TESTING PHASE")
    print("=" * 60)
    
    test_prompt = """Now I would like you to give a judgment as to which set each card belongs to, but in addition, I'd like you to indicate how confident you are of your judgment. So after you say "A" or "B," say "1" if you feel like you were guessing, "3" if you're sure you're correct, and "2" for somewhere between guessing and sure. Some of the cards you see may be new. If you see one that's new, say "new," and then give your judgment as to which set it belongs to anyway, plus a confidence rating. This time I won't tell you whether you are right or wrong."""
    
    # Add transition message to conversation history
    conversation_history.append({"role": "user", "content": test_prompt})
    
    # Shuffle test stimuli
    shuffled = TEST_STIMULI.copy()
    random.shuffle(shuffled)
    
    results = []
    
    for stimulus_num in shuffled:
        image_path = f"./stimuli/{stimulus_num}.png"
        if not os.path.exists(image_path):
            print(f"Warning: Image {image_path} not found!")
            continue
        
        base64_image = encode_image(image_path)
        is_old = is_training_stimulus(stimulus_num)
        correct_category = get_category(stimulus_num)
        
        print(f"\nTesting Stimulus {stimulus_num}...")
        
        # Add user message with image to conversation history
        user_message = {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Is this card new or old? Then classify it as A or B, and provide a confidence rating (1, 2, or 3). Format your response as: 'new' or 'old', then 'A' or 'B', then '1', '2', or '3' (e.g., 'old A 3' or 'new B 2')."
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_image}"
                    }
                }
            ]
        }
        conversation_history.append(user_message)
        
        # Get response from LLM using the same conversation history
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=conversation_history,
            max_tokens=50
        )
        
        response_text = response.choices[0].message.content.strip()
        print(f"Response: {response_text}")
        
        # Add assistant response to conversation history
        conversation_history.append({"role": "assistant", "content": response_text})
        
        # Parse response
        parts = response_text.split()
        new_old = None
        classification = None
        confidence = None
        
        for part in parts:
            part_lower = part.lower()
            if part_lower in ["new", "old"]:
                new_old = part_lower
            elif part_lower in ["a", "b"]:
                classification = part_lower.upper()
            elif part_lower in ["1", "2", "3"]:
                confidence = part_lower
        
        # Fallback parsing if format is different
        if not new_old:
            if "new" in response_text.lower():
                new_old = "new"
            else:
                new_old = "old"
        
        if not classification:
            if "A" in response_text.upper() or " a " in response_text.lower():
                classification = "A"
            elif "B" in response_text.upper() or " b " in response_text.lower():
                classification = "B"
            else:
                classification = "UNKNOWN"
        
        if not confidence:
            if "1" in response_text:
                confidence = "1"
            elif "3" in response_text:
                confidence = "3"
            elif "2" in response_text:
                confidence = "2"
            else:
                confidence = "UNKNOWN"
        
        results.append({
            "stimulus": stimulus_num,
            "new_old": new_old,
            "classification": classification,
            "confidence": confidence,
            "correct_category": correct_category,
            "is_actually_old": is_old,
            "raw_response": response_text
        })
        
        print(f"Parsed: new/old={new_old}, classification={classification}, confidence={confidence}")
    
    # Export to CSV
    with open("classification_results.csv", "w", newline="") as csvfile:
        fieldnames = ["stimulus", "new_old", "classification", "confidence", "correct_category", "is_actually_old", "raw_response"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\nTesting complete! Results exported to classification_results.csv")
    return results


if __name__ == "__main__":
    # Run STEP 1
    training_results, conversation_history = step1_training()
    
    # Run STEP 2 (continuing the same conversation)
    test_results = step2_testing(conversation_history)
    
    print("\n" + "=" * 60)
    print("Experiment complete!")
    print("=" * 60)
