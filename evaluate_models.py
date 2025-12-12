# -*- coding: utf-8 -*-
"""
Model Performance Evaluation Script
Evaluates pre-trained and fine-tuned BERT models using Hugging Face Evaluate
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import Dataset
from sklearn.model_selection import train_test_split
import evaluate
import re

accuracy_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Using device: {device}")
else:
    print("CUDA not available, using CPU")
    print(f"Using device: {device}")

file_path = './spam.csv'
df = pd.read_csv(file_path, encoding='latin-1')[['v1', 'v2']]
df.columns = ["label", "text"]

def clean_text(text):
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text

df["cleaned_text"] = df["text"].apply(clean_text)
df = df[df["cleaned_text"].str.strip() != ""]
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['cleaned_text'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)

checkpoint = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, padding=False, max_length=128)

test_ds = Dataset.from_dict({"text": test_texts, "labels": test_labels})
test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

def evaluate_model(model, tokenizer, test_texts, test_labels, model_name):
    model.eval()
    model.to(device)
    predictions = []
    
    batch_size = 32 if torch.cuda.is_available() else 8
    
    for i in range(0, len(test_texts), batch_size):
        batch_texts = test_texts[i:i+batch_size]
        tokens = tokenizer(
            batch_texts, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=128
        ).to(device)
        
        with torch.no_grad():
            outputs = model(**tokens)
            logits = outputs.logits
            batch_preds = torch.argmax(logits, dim=1).cpu().numpy()
            predictions.extend(batch_preds)
    
    predictions = np.array(predictions)
    true_labels = np.array(test_labels)
    
    accuracy = accuracy_metric.compute(predictions=predictions, references=true_labels)["accuracy"]
    f1 = f1_metric.compute(predictions=predictions, references=true_labels, average="binary")["f1"]
    
    print(f"\n{'='*60}")
    print(f"{model_name} Evaluation Results:")
    print(f"{'='*60}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"F1 Score: {f1:.4f} ({f1*100:.2f}%)")
    print(f"{'='*60}\n")
    
    return {"model_name": model_name, "accuracy": accuracy, "f1": f1}

print("Loading pre-trained model (bert-base-uncased)...")
pretrained_model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=2,
    id2label={0: "ham", 1: "spam"},
    label2id={"ham": 0, "spam": 1},
)
pretrained_model.to(device)
pretrained_model.eval()
print(f"Pre-trained model loaded on {device}")

pretrained_results = evaluate_model(
    pretrained_model, tokenizer, test_texts, test_labels, 
    "Pre-trained BERT-base-uncased"
)

print("Loading fine-tuned model...")
trained_model_path = "./training_result/bert_spam_clsweights/checkpoint-837"
trained_model = AutoModelForSequenceClassification.from_pretrained(
    trained_model_path
)
trained_model.to(device)
trained_model.eval()
print(f"Fine-tuned model loaded on {device}")

trained_results = evaluate_model(
    trained_model, tokenizer, test_texts, test_labels, 
    "Fine-tuned BERT"
)

print("\n" + "="*60)
print("Model Performance Comparison:")
print("="*60)
print(f"{'Metric':<20} {'Pre-trained':<20} {'Fine-tuned':<20} {'Improvement':<15}")
print("-"*75)
accuracy_improvement = (trained_results["accuracy"] - pretrained_results["accuracy"]) * 100
f1_improvement = (trained_results["f1"] - pretrained_results["f1"]) * 100
print(f"{'Accuracy':<20} {pretrained_results['accuracy']:.4f} ({pretrained_results['accuracy']*100:.2f}%) {'':<5} {trained_results['accuracy']:.4f} ({trained_results['accuracy']*100:.2f}%) {'':<5} {accuracy_improvement:+.2f}%")
print(f"{'F1 Score':<20} {pretrained_results['f1']:.4f} ({pretrained_results['f1']*100:.2f}%) {'':<5} {trained_results['f1']:.4f} ({trained_results['f1']*100:.2f}%) {'':<5} {f1_improvement:+.2f}%")
print("="*60)

