"""
LLM experiment runner for the 5-4 category learning task.
"""

import json
import os
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from category_structures import CategorySpace, Item


@dataclass
class Response:
    """Stores LLM response to a categorization query."""
    item: Item
    category: str  # 'A' or 'B'
    confidence: int  # 0-100
    rationale: Optional[str] = None  # Only for rationale condition
    raw_response: str = ""  # Full raw response from LLM


class LLMExperiment:
    """Runs categorization experiments with LLMs."""
    
    CONTEXT_SHIELDING = (
        "You are a participant in a categorization study on alien artifacts. "
        "Learn the categories only from the examples shown. Do not use outside knowledge."
    )
    
    NO_RATIONALE_INSTRUCTIONS = (
        "Respond with just 'A' or 'B' and give a confidence interval for your answer (0-100)."
    )
    
    RATIONALE_INSTRUCTIONS = (
        "In one short line, list the 2-3 most diagnostic features you considered (no step-by-step). "
        "Then, answer 'A' or 'B' and give a confidence interval for your answer (0-100)."
    )
    
    def __init__(self, model_name: str = "gpt-4", api_key: Optional[str] = None):
        """
        Initialize experiment.
        
        Args:
            model_name: Name of the LLM to use (e.g., 'gpt-4', 'gpt-3.5-turbo', 'claude-3-opus')
            api_key: API key for the LLM service (if None, will try to get from environment)
        """
        self.model_name = model_name
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        self.category_space = CategorySpace()
        
        # Initialize API client based on model name
        self._init_client()
    
    def _init_client(self):
        """Initialize the appropriate API client."""
        try:
            if 'gpt' in self.model_name.lower() or 'claude' not in self.model_name.lower():
                from openai import OpenAI
                self.client_type = 'openai'
                self.client = OpenAI(api_key=self.api_key) if self.api_key else None
            elif 'claude' in self.model_name.lower():
                import anthropic
                self.client_type = 'anthropic'
                self.client = anthropic.Anthropic(api_key=self.api_key) if self.api_key else None
            else:
                # Default to OpenAI
                from openai import OpenAI
                self.client_type = 'openai'
                self.client = OpenAI(api_key=self.api_key) if self.api_key else None
        except ImportError:
            print(f"Warning: API library not installed. Using mock mode.")
            self.client_type = 'mock'
            self.client = None
    
    def _call_llm(self, prompt: str) -> str:
        """Call the LLM with the given prompt."""
        if self.client_type == 'mock':
            # Mock response for testing
            return "A, confidence: 75"
        
        try:
            if self.client_type == 'openai' and self.client:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7
                )
                return response.choices[0].message.content
            elif self.client_type == 'anthropic' and self.client:
                response = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.content[0].text
            else:
                # Fallback to mock
                return "A, confidence: 75"
        except Exception as e:
            print(f"Error calling LLM: {e}")
            return "ERROR"
    
    def _parse_response(self, response_text: str, requires_rationale: bool = False) -> Tuple[str, int, Optional[str]]:
        """Parse LLM response to extract category, confidence, and optionally rationale."""
        category = None
        confidence = None
        rationale = None
        
        response_lower = response_text.lower()
        
        # Extract category
        if ' a' in response_lower or response_lower.startswith('a') or 'category a' in response_lower:
            category = 'A'
        elif ' b' in response_lower or response_lower.startswith('b') or 'category b' in response_lower:
            category = 'B'
        
        # Extract confidence
        import re
        conf_matches = re.findall(r'confidence[:\s]*(\d+)', response_lower)
        if not conf_matches:
            conf_matches = re.findall(r'(\d+)\s*(?:%|percent|out of 100)', response_lower)
        if not conf_matches:
            # Look for standalone numbers that might be confidence
            numbers = re.findall(r'\b(\d+)\b', response_lower)
            for num in numbers:
                num_val = int(num)
                if 0 <= num_val <= 100:
                    confidence = num_val
                    break
        else:
            confidence = int(conf_matches[0])
        
        # Extract rationale if required
        if requires_rationale:
            # Try to extract the first line or sentence before category/confidence
            lines = response_text.split('\n')
            if lines:
                rationale_line = lines[0].strip()
                # Remove category/confidence mentions
                rationale_line = re.sub(r'\b[AB]\b', '', rationale_line, count=1)
                rationale_line = re.sub(r'confidence[:\s]*\d+', '', rationale_line, flags=re.IGNORECASE)
                rationale = rationale_line.strip() if rationale_line.strip() else None
        
        # Defaults
        if category is None:
            category = 'A'  # Default guess
        if confidence is None:
            confidence = 50  # Default confidence
        
        return category, confidence, rationale
    
    def _build_prompt(self, test_item: Item, with_rationale: bool = False) -> str:
        """Build the prompt for a test item."""
        prompt_parts = [
            self.CONTEXT_SHIELDING,
            "",
            "Training examples:",
            self.category_space.get_training_prompt_text(),
            "",
            f"Test item: {test_item.to_string(self.category_space.feature_names)}",
            "",
            "Which category does this test item belong to?"
        ]
        
        if with_rationale:
            prompt_parts.append(self.RATIONALE_INSTRUCTIONS)
        else:
            prompt_parts.append(self.NO_RATIONALE_INSTRUCTIONS)
        
        return "\n".join(prompt_parts)
    
    def run_trial(self, test_item: Item, with_rationale: bool = False) -> Response:
        """Run a single categorization trial."""
        prompt = self._build_prompt(test_item, with_rationale)
        raw_response = self._call_llm(prompt)
        category, confidence, rationale = self._parse_response(raw_response, with_rationale)
        
        return Response(
            item=test_item,
            category=category,
            confidence=confidence,
            rationale=rationale,
            raw_response=raw_response
        )
    
    def run_experiment(
        self,
        test_items: List[Item],
        with_rationale: bool = False,
        max_items: Optional[int] = None
    ) -> List[Response]:
        """Run experiment on a list of test items."""
        if max_items:
            test_items = test_items[:max_items]
        
        responses = []
        for i, item in enumerate(test_items, 1):
            print(f"Processing item {i}/{len(test_items)}: {item}")
            response = self.run_trial(item, with_rationale)
            responses.append(response)
        
        return responses
    
    def save_results(self, responses: List[Response], filename: str):
        """Save experiment results to JSON file."""
        results = {
            'model': self.model_name,
            'responses': [
                {
                    'item': list(r.item.features),
                    'category': r.category,
                    'confidence': r.confidence,
                    'rationale': r.rationale,
                    'raw_response': r.raw_response
                }
                for r in responses
            ]
        }
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved to {filename}")

