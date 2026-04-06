"""
huggingface_review.py - Generate reviews using Hugging Face Inference API
Free alternative to Gemini API
"""

import os
import requests
import time
import re
from typing import Tuple, Optional

# Load .env if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from config import (
    HF_API_URL,
    HF_PRIMARY_MODEL,
    HF_FALLBACK_MODELS,
    HF_MAX_RETRIES,
    HF_RETRY_DELAY,
    HF_RATE_LIMIT_DELAY,
)


# Model fallback chain
MODEL_CHAIN = [HF_PRIMARY_MODEL] + HF_FALLBACK_MODELS


def build_prompt(
    book_name: str,
    sentiment: str,
    rating: int,
    recommendation: str,
    max_words: int = 100,
) -> str:
    """Build optimized prompt for HF API"""
    
    recommendation_map = {
        "Yes": "Recommend it enthusiastically",
        "No": "Explain why it is not recommended",
        "Maybe": "Present a balanced view with caveats",
    }
    
    rec_instruction = recommendation_map.get(recommendation, "Have mixed feelings")
    
    prompt = f"""Task: Write a book review.

Book Title: {book_name}
Rating: {rating} out of 5 stars
Sentiment: {sentiment}
Recommendation: {recommendation}

Instructions:
- Write approximately {max_words} words
- Be {sentiment.lower()} in tone
- {rec_instruction}
- Write naturally without mentioning ratings explicitly
- No headings, no markdown formatting
- Single paragraph or two short paragraphs

Review:"""
    
    return prompt


def clean_output(text: str) -> str:
    """Clean the API response"""
    # Remove markdown
    text = re.sub(r"^\s*#+\s.*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    
    # Remove common prefixes
    text = re.sub(r"^(Book\s+)?Review:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^Here('s| is)\s+(a|the)\s+review.*?:\s*", "", text, flags=re.IGNORECASE)
    
    # Clean whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    text = text.strip()
    
    # Capitalize first letter
    if text:
        text = text[0].upper() + text[1:]
    
    return text


def is_error_type(error_str: str, error_type: str) -> bool:
    """Check if error matches type"""
    error_indicators = {
        "quota": ["429", "quota", "RESOURCE_EXHAUSTED", "rate limit", "too many requests"],
        "auth": ["API_KEY_INVALID", "invalid api key", "UNAUTHENTICATED", "401"],
        "loading": ["503", "loading", "currently loading", "Model.*is currently loading"],
        "safety": ["SAFETY", "blocked for safety"],
    }
    
    indicators = error_indicators.get(error_type, [])
    error_lower = error_str.lower()
    
    return any(ind.lower() in error_lower for ind in indicators)


def call_model(
    api_key: str,
    model_name: str,
    prompt: str,
    max_retries: int = HF_MAX_RETRIES,
) -> Tuple[str, Optional[str]]:
    """
    Call a single HF model with retry logic
    
    Returns:
        (review_text, error_or_None)
    """
    
    url = f"{HF_API_URL}{model_name}"
    headers = {"Authorization": f"Bearer {api_key}"}
    
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": 250,
            "temperature": 0.8,
            "top_p": 0.9,
            "do_sample": True,
            "return_full_text": False,
        },
    }
    
    for attempt in range(1, max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=30)
            
            # Success
            if response.status_code == 200:
                result = response.json()
                
                # Handle different response formats
                if isinstance(result, list) and len(result) > 0:
                    text = result[0].get("generated_text", "")
                elif isinstance(result, dict):
                    text = result.get("generated_text", "")
                else:
                    return "", f"Unexpected response format: {result}"
                
                cleaned = clean_output(text)
                if cleaned:
                    return cleaned, None
                else:
                    return "", "Model returned empty response"
            
            # Handle errors
            error_text = response.text
            
            # Model loading (503)
            if response.status_code == 503 or is_error_type(error_text, "loading"):
                if attempt < max_retries:
                    wait_time = HF_RETRY_DELAY
                    print(f"Model loading, waiting {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    return "", "MODEL_LOADING"
            
            # Rate limit (429)
            if response.status_code == 429 or is_error_type(error_text, "quota"):
                return "", "QUOTA_EXCEEDED"
            
            # Auth error (401)
            if response.status_code == 401 or is_error_type(error_text, "auth"):
                return "", "AUTH_ERROR"
            
            # Safety block
            if is_error_type(error_text, "safety"):
                return "", "SAFETY_ERROR"
            
            # Other errors
            return "", f"API error {response.status_code}: {error_text[:200]}"
        
        except requests.exceptions.Timeout:
            if attempt < max_retries:
                time.sleep(HF_RETRY_DELAY)
                continue
            return "", "Request timeout"
        
        except Exception as e:
            if attempt < max_retries:
                time.sleep(HF_RETRY_DELAY)
                continue
            return "", f"Unexpected error: {str(e)}"
    
    return "", f"Failed after {max_retries} attempts"


def hf_generate(
    book_name: str,
    sentiment: str = "Positive",
    rating: int = 5,
    recommendation: str = "Yes",
    max_words: int = 100,
    api_key: str = "",
    use_fallback: bool = True,
) -> Tuple[str, Optional[str]]:
    """
    Generate review using Hugging Face Inference API
    
    Args:
        book_name: Book title
        sentiment: Positive, Neutral, or Negative
        rating: 1-5
        recommendation: Yes, No, or Maybe
        max_words: Target word count
        api_key: HF API token (or set HF_API_TOKEN env var)
        use_fallback: Try fallback models on error
    
    Returns:
        (review_text, error_message)
        Success: (text, None)
        Failure: ("", error_description)
    """
    
    # Get API key
    key = (api_key or "").strip() or os.environ.get("HF_API_TOKEN", "").strip()
    if not key:
        return "", (
            "Hugging Face API token not provided.\n"
            "Set HF_API_TOKEN environment variable or pass api_key parameter.\n"
            "Get free token at: https://huggingface.co/settings/tokens"
        )
    
    # Build prompt
    prompt = build_prompt(book_name, sentiment, rating, recommendation, max_words)
    
    # Model chain
    models = MODEL_CHAIN if use_fallback else [HF_PRIMARY_MODEL]
    
    # Try each model
    last_error = "Unknown error"
    tried_models = []
    
    for model_name in models:
        tried_models.append(model_name)
        print(f"Trying model: {model_name}")
        
        review, error = call_model(key, model_name, prompt)
        
        # Success
        if error is None:
            return review, None
        
        # Auth error - stop immediately
        if error == "AUTH_ERROR":
            return "", (
                "Invalid Hugging Face API token.\n"
                "Check your token at: https://huggingface.co/settings/tokens"
            )
        
        # Safety error - stop immediately
        if error == "SAFETY_ERROR":
            return "", (
                "Request blocked for safety reasons.\n"
                "Try changing the book title or being less specific."
            )
        
        # Quota/rate limit - try next model
        if error in ["QUOTA_EXCEEDED", "MODEL_LOADING"]:
            last_error = error
            if use_fallback:
                continue
            else:
                break
        
        # Other error - stop
        return "", error
    
    # All models failed
    if last_error == "QUOTA_EXCEEDED":
        return "", (
            f"Rate limit exceeded for all models: {', '.join(tried_models)}\n\n"
            "This usually means you have hit the free tier limit.\n"
            "Solutions:\n"
            "1. Wait 1 hour and try again\n"
            "2. Upgrade to HF PRO ($9/month) for 20x more quota\n"
            "3. Use the local transformer model instead\n"
            "4. Get a new API token from a different HF account"
        )
    elif last_error == "MODEL_LOADING":
        return "", (
            f"Models are loading: {', '.join(tried_models)}\n"
            "Wait 20-30 seconds and try again."
        )
    else:
        return "", f"All models failed: {last_error}"


if __name__ == "__main__":
    print("=" * 70)
    print("  HUGGING FACE API REVIEW GENERATOR - Test")
    print("=" * 70)
    
    api_key = os.environ.get("HF_API_TOKEN", "")
    if not api_key:
        print("\nError: HF_API_TOKEN not set")
        print("Set it with: export HF_API_TOKEN=your_token_here")
        print("Get token at: https://huggingface.co/settings/tokens")
        exit(1)
    
    # Test cases
    test_cases = [
        {
            "book_name": "Atomic Habits",
            "sentiment": "Positive",
            "rating": 5,
            "recommendation": "Yes",
            "max_words": 80,
        },
        {
            "book_name": "The Great Gatsby",
            "sentiment": "Neutral",
            "rating": 3,
            "recommendation": "Maybe",
            "max_words": 80,
        },
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest {i}:")
        print(f"Book: {test['book_name']}")
        print(f"Generating...")
        
        review, error = hf_generate(**test, api_key=api_key)
        
        if error:
            print(f"Error: {error}")
        else:
            print(f"\nReview ({len(review.split())} words):")
            print(review)
        
        print("-" * 70)