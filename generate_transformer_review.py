"""
generate_transformer_review.py - Generate reviews using fine-tuned transformer
"""

import os
import torch
from transformers import GPT2Tokenizer, GPT2LMHeadModel
import re

from config import (
    TRANSFORMER_MODEL_DIR,
    GENERATION_TEMPERATURE,
    GENERATION_TOP_K,
    GENERATION_TOP_P,
    GENERATION_REPETITION_PENALTY,
    GENERATION_MAX_NEW_TOKENS,
)

# Global variables for model caching
_model = None
_tokenizer = None
_device = None


def load_model():
    """Load the fine-tuned model and tokenizer"""
    global _model, _tokenizer, _device
    
    if _model is not None:
        return _model, _tokenizer, _device
    
    if not os.path.exists(TRANSFORMER_MODEL_DIR):
        raise FileNotFoundError(
            f"Transformer model not found at {TRANSFORMER_MODEL_DIR}\n"
            "Run train_transformer.py first to train the model."
        )
    
    print(f"Loading transformer model from {TRANSFORMER_MODEL_DIR}")
    
    # Determine device
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load tokenizer and model
    _tokenizer = GPT2Tokenizer.from_pretrained(TRANSFORMER_MODEL_DIR)
    _model = GPT2LMHeadModel.from_pretrained(TRANSFORMER_MODEL_DIR)
    _model.to(_device)
    _model.eval()
    
    print(f"Model loaded on {_device}")
    print(f"Vocabulary size: {len(_tokenizer)}")
    
    return _model, _tokenizer, _device


def build_prompt(book_name, sentiment, rating, recommendation):
    """Build the input prompt for generation"""
    prompt = f"""<|startoftext|>
BOOK: {book_name}
RATING: {rating}/5
SENTIMENT: {sentiment}
RECOMMEND: {recommendation}

REVIEW:"""
    return prompt


def clean_generated_text(text):
    """Clean and format the generated review"""
    # Remove prompt
    if "REVIEW:" in text:
        text = text.split("REVIEW:", 1)[1]
    
    # Remove end token
    text = text.replace("<|endoftext|>", "")
    
    # Remove any remaining special tokens
    text = re.sub(r"<\|[^|]+\|>", "", text)
    
    # Clean whitespace
    text = re.sub(r"\s+", " ", text).strip()
    
    # Ensure first letter is capitalized
    if text:
        text = text[0].upper() + text[1:]
    
    # Fix spacing after punctuation
    text = re.sub(r"([.!?])([A-Z])", r"\1 \2", text)
    
    return text


def generate(
    book_name,
    sentiment="Positive",
    rating=5,
    recommendation="Yes",
    max_words=100,
    temperature=None,
    top_k=None,
    top_p=None,
    repetition_penalty=None,
):
    """
    Generate a book review using the fine-tuned transformer model
    
    Args:
        book_name: Name of the book
        sentiment: Positive, Neutral, or Negative
        rating: 1-5
        recommendation: Yes, No, or Maybe
        max_words: Target word count
        temperature: Sampling temperature (default from config)
        top_k: Top-k sampling (default from config)
        top_p: Nucleus sampling (default from config)
        repetition_penalty: Penalty for repetition (default from config)
    
    Returns:
        Generated review text
    """
    # Load model
    model, tokenizer, device = load_model()
    
    # Use defaults if not specified
    if temperature is None:
        temperature = GENERATION_TEMPERATURE
    if top_k is None:
        top_k = GENERATION_TOP_K
    if top_p is None:
        top_p = GENERATION_TOP_P
    if repetition_penalty is None:
        repetition_penalty = GENERATION_REPETITION_PENALTY
    
    # Build prompt
    prompt = build_prompt(book_name, sentiment, rating, recommendation)
    
    # Tokenize
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    # Calculate max tokens (approximate words * 1.5 for tokens)
    max_new_tokens = min(int(max_words * 1.5), GENERATION_MAX_NEW_TOKENS)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            no_repeat_ngram_size=3,
        )
    
    # Decode
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # Clean
    review = clean_generated_text(generated_text)
    
    return review


def generate_batch(prompts, **kwargs):
    """Generate reviews for multiple prompts in batch"""
    reviews = []
    for prompt_data in prompts:
        review = generate(**prompt_data, **kwargs)
        reviews.append(review)
    return reviews


if __name__ == "__main__":
    print("=" * 70)
    print("  TRANSFORMER REVIEW GENERATOR - Test")
    print("=" * 70)
    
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
        {
            "book_name": "Twilight",
            "sentiment": "Negative",
            "rating": 2,
            "recommendation": "No",
            "max_words": 80,
        },
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\nTest {i}:")
        print(f"Book: {test['book_name']}")
        print(f"Sentiment: {test['sentiment']} | Rating: {test['rating']}/5")
        print(f"Recommendation: {test['recommendation']}")
        print("\nGenerating review...")
        
        review = generate(**test)
        
        print(f"\nGenerated Review ({len(review.split())} words):")
        print(review)
        print("-" * 70)
    
    print("\n" + "=" * 70)
    print("Testing complete!")