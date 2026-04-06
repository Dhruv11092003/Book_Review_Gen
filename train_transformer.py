"""
train_transformer.py - Fine-tune DistilGPT-2 for Book Review Generation
"""

import os
import pickle
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    
    get_linear_schedule_with_warmup,
    TrainingArguments,
    Trainer,
)
from torch.optim import AdamW
from datasets import Dataset as HFDataset
from tqdm import tqdm
import numpy as np

from config import (
    CLEANED_CSV,
    TRANSFORMER_MODEL_DIR,
    TRANSFORMER_MODEL_NAME,
    MAX_SEQ_LENGTH_TRANSFORMER,
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_LEARNING_RATE,
    TRANSFORMER_EPOCHS,
    TRANSFORMER_WARMUP_STEPS,
)


def load_and_prepare_data(csv_path):
    """Load review data and format for transformer training"""
    print(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    
    formatted_texts = []
    for idx, row in df.iterrows():
        # Format: <|startoftext|>METADATA\nREVIEW: text<|endoftext|>
        text = f"""<|startoftext|>
BOOK: {row.get('item_name', 'Unknown Book')}
RATING: {row.get('rating', 5)}/5
SENTIMENT: {row.get('sentiment', 'Positive')}
RECOMMEND: {row.get('recommendation', 'Yes')}

REVIEW: {row.get('cleaned_review', row.get('review', ''))}
<|endoftext|>"""
        formatted_texts.append(text)
    
    print(f"Prepared {len(formatted_texts)} training examples")
    return formatted_texts


class ReviewDataset(Dataset):
    """Custom dataset for review training"""
    
    def __init__(self, texts, tokenizer, max_length=256):
        self.tokenizer = tokenizer
        self.texts = texts
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize
        encodings = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        
        # For language modeling, labels = input_ids
        item = {
            "input_ids": encodings["input_ids"].squeeze(),
            "attention_mask": encodings["attention_mask"].squeeze(),
            "labels": encodings["input_ids"].squeeze(),
        }
        
        return item


def train_transformer():
    """Main training function"""
    
    print("=" * 70)
    print("  TRANSFORMER TRAINING - Book Review Generator")
    print("=" * 70)
    
    # Create model directory
    os.makedirs(TRANSFORMER_MODEL_DIR, exist_ok=True)
    
    # Load data
    texts = load_and_prepare_data(CLEANED_CSV)
    
    # Initialize tokenizer and model
    print(f"\nLoading {TRANSFORMER_MODEL_NAME} model and tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained(TRANSFORMER_MODEL_NAME)
    
    # Add special tokens
    special_tokens = {
        "pad_token": "<|pad|>",
        "bos_token": "<|startoftext|>",
        "eos_token": "<|endoftext|>",
    }
    tokenizer.add_special_tokens(special_tokens)
    
    model = GPT2LMHeadModel.from_pretrained(TRANSFORMER_MODEL_NAME)
    model.resize_token_embeddings(len(tokenizer))
    
    # Create dataset
    print("\nCreating dataset...")
    dataset = ReviewDataset(texts, tokenizer, MAX_SEQ_LENGTH_TRANSFORMER)
    
    # Convert to Hugging Face dataset for Trainer
    data_dict = {
        "input_ids": [dataset[i]["input_ids"] for i in range(len(dataset))],
        "attention_mask": [dataset[i]["attention_mask"] for i in range(len(dataset))],
        "labels": [dataset[i]["labels"] for i in range(len(dataset))],
    }
    hf_dataset = HFDataset.from_dict(data_dict)
    
    # Split into train/validation
    split_dataset = hf_dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    
    print(f"Train size: {len(train_dataset)}")
    print(f"Eval size: {len(eval_dataset)}")
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=TRANSFORMER_MODEL_DIR,
        num_train_epochs=TRANSFORMER_EPOCHS,
        per_device_train_batch_size=TRANSFORMER_BATCH_SIZE,
        per_device_eval_batch_size=TRANSFORMER_BATCH_SIZE,
        warmup_steps=TRANSFORMER_WARMUP_STEPS,
        learning_rate=TRANSFORMER_LEARNING_RATE,
        weight_decay=0.01,
        logging_steps=50,
        eval_steps=200,
        save_steps=400,
        eval_strategy="steps",
        save_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        push_to_hub=False,
        report_to="none",
        gradient_accumulation_steps=2,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=2,
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
    )
    
    # Train
    print("\nStarting training...")
    print(f"Epochs: {TRANSFORMER_EPOCHS}")
    print(f"Batch size: {TRANSFORMER_BATCH_SIZE}")
    print(f"Learning rate: {TRANSFORMER_LEARNING_RATE}")
    print(f"Warmup steps: {TRANSFORMER_WARMUP_STEPS}")
    
    trainer.train()
    
    # Save model and tokenizer
    print("\nSaving model...")
    model.save_pretrained(TRANSFORMER_MODEL_DIR)
    tokenizer.save_pretrained(TRANSFORMER_MODEL_DIR)
    
    print(f"\nModel saved to {TRANSFORMER_MODEL_DIR}")
    print("=" * 70)
    print("Training complete!")
    print("\nNext step: Run generate_transformer_review.py to test")
    print("=" * 70)


if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    
    # Check for GPU
    if torch.cuda.is_available():
        print(f"GPU detected: {torch.cuda.get_device_name(0)}")
        print(f"Using GPU acceleration")
    else:
        print("No GPU detected - training on CPU")
        print("Expected training time: 30-60 minutes")
    
    train_transformer()