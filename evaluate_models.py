# -*- coding: utf-8 -*-
"""
Model Performance Evaluation Script
Compares fine-tuned BERT and RoBERTa models using Hugging Face Evaluate
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import evaluate
import re
import matplotlib.pyplot as plt
from math import pi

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

# We'll use separate tokenizers for each model
bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")

def evaluate_model(model, tokenizer, test_texts, test_labels, model_name):
    """Evaluate a model on test dataset and return metrics and predictions"""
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
    precision = evaluate.load("precision").compute(predictions=predictions, references=true_labels, average="binary")["precision"]
    recall = evaluate.load("recall").compute(predictions=predictions, references=true_labels, average="binary")["recall"]
    
    print(f"\n{'='*60}")
    print(f"{model_name} Evaluation Results:")
    print(f"{'='*60}")
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1 Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"{'='*60}\n")
    
    return {
        "model_name": model_name, 
        "accuracy": accuracy, 
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": predictions  # Return predictions for confusion matrix
    }

print("\n" + "="*60)
print("Model Comparison: BERT vs RoBERTa")
print("="*60)

# Load fine-tuned BERT model
print("\nLoading fine-tuned BERT model...")
bert_model_path = "./training_result/bert_spam_clsweights/checkpoint-837"
try:
    bert_model = AutoModelForSequenceClassification.from_pretrained(bert_model_path)
    bert_model.to(device)
    bert_model.eval()
    print(f"BERT model loaded from {device}")
except Exception as e:
    print(f"Error loading BERT model: {e}")
    print("Please run train-bert.py first to train the BERT model.")
    exit(1)

# Load fine-tuned RoBERTa model
print("\nLoading fine-tuned RoBERTa model...")
roberta_model_path = "./training_result/roberta_spam_clsweights"
# Find the best checkpoint (usually the last one)
if os.path.exists(roberta_model_path):
    checkpoints = [d for d in os.listdir(roberta_model_path) if d.startswith('checkpoint-')]
    if checkpoints:
        # Get the checkpoint with the highest number
        latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('-')[1]))
        roberta_model_path = os.path.join(roberta_model_path, latest_checkpoint)
        print(f"Using checkpoint: {latest_checkpoint}")
    else:
        print("No checkpoints found. Please run train-roberta.py first.")
        exit(1)
else:
    print("RoBERTa model directory not found. Please run train-roberta.py first.")
    exit(1)

try:
    roberta_model = AutoModelForSequenceClassification.from_pretrained(roberta_model_path)
    roberta_model.to(device)
    roberta_model.eval()
    print(f"RoBERTa model loaded on {device}")
except Exception as e:
    print(f"Error loading RoBERTa model: {e}")
    print("Please run train-roberta.py first to train the RoBERTa model.")
    exit(1)

# Evaluate both models
bert_results = evaluate_model(
    bert_model, bert_tokenizer, test_texts, test_labels, 
    "Fine-tuned BERT-base-uncased"
)

roberta_results = evaluate_model(
    roberta_model, roberta_tokenizer, test_texts, test_labels, 
    "Fine-tuned RoBERTa-base"
)

# Comparison table
print("\n" + "="*80)
print("Model Performance Comparison")
print("="*80)
print(f"{'Metric':<15} {'BERT':<25} {'RoBERTa':<25} {'Difference':<15}")
print("-"*80)

metrics_to_compare = ['accuracy', 'precision', 'recall', 'f1']
for metric in metrics_to_compare:
    bert_val = bert_results[metric]
    roberta_val = roberta_results[metric]
    diff = (roberta_val - bert_val) * 100
    diff_str = f"{diff:+.2f}%"
    
    print(f"{metric.capitalize():<15} "
          f"{bert_val:.4f} ({bert_val*100:.2f}%){'':<10} "
          f"{roberta_val:.4f} ({roberta_val*100:.2f}%){'':<10} "
          f"{diff_str:<15}")

print("="*80)

# Determine winner
print("\n" + "="*80)
print("Summary")
print("="*80)
if roberta_results['f1'] > bert_results['f1']:
    winner = "RoBERTa"
    improvement = ((roberta_results['f1'] - bert_results['f1']) / bert_results['f1']) * 100
else:
    winner = "BERT"
    improvement = ((bert_results['f1'] - roberta_results['f1']) / roberta_results['f1']) * 100

print(f"Best Model (by F1 Score): {winner}")
print(f"F1 Score Improvement: {abs(improvement):.2f}%")
print("="*80)

# ============================================================================
# Generate Comparison Charts
# ============================================================================

print("\n" + "="*80)
print("Generating Comparison Charts")
print("="*80)

# 1. Performance Metrics Comparison Chart (Bar Chart + Radar Chart)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Model Performance Comparison: BERT vs RoBERTa', fontsize=16, fontweight='bold')

# Bar chart for metrics comparison
ax1 = axes[0]
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
bert_values = [bert_results['accuracy'], bert_results['precision'], 
               bert_results['recall'], bert_results['f1']]
roberta_values = [roberta_results['accuracy'], roberta_results['precision'], 
                  roberta_results['recall'], roberta_results['f1']]

x = np.arange(len(metrics))
width = 0.35

bars1 = ax1.bar(x - width/2, bert_values, width, label='BERT', 
                color='#4A90E2', alpha=0.8, edgecolor='black', linewidth=1.5)
bars2 = ax1.bar(x + width/2, roberta_values, width, label='RoBERTa', 
                color='#E24A4A', alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

ax1.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
ax1.set_title('Performance Metrics Comparison', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(metrics)
ax1.legend(fontsize=11, loc='upper left')
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim([0, 1.1])

# Radar chart for comprehensive performance view
ax2 = plt.subplot(122, projection='polar')
categories = metrics
N = len(categories)
angles = [n / float(N) * 2 * pi for n in range(N)]
angles += angles[:1]  # Close the circle

bert_radar = bert_values + bert_values[:1]
roberta_radar = roberta_values + roberta_values[:1]

ax2.plot(angles, bert_radar, 'o-', linewidth=2.5, label='BERT', color='#4A90E2', markersize=8)
ax2.fill(angles, bert_radar, alpha=0.25, color='#4A90E2')
ax2.plot(angles, roberta_radar, 'o-', linewidth=2.5, label='RoBERTa', color='#E24A4A', markersize=8)
ax2.fill(angles, roberta_radar, alpha=0.25, color='#E24A4A')

ax2.set_xticks(angles[:-1])
ax2.set_xticklabels(categories, fontsize=10)
ax2.set_ylim([0, 1])
ax2.set_title('Performance Radar Chart', fontsize=14, fontweight='bold', pad=20)
ax2.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("Performance comparison chart saved to: model_comparison.png")
plt.close()

# 2. Confusion Matrix Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Confusion Matrix Comparison', fontsize=16, fontweight='bold')

# BERT confusion matrix
bert_cm = confusion_matrix(test_labels, bert_results['predictions'], labels=[0, 1])
disp1 = ConfusionMatrixDisplay(confusion_matrix=bert_cm, display_labels=["HAM", "SPAM"])
disp1.plot(ax=axes[0], values_format='d', cmap='Blues')
axes[0].set_title('BERT Confusion Matrix', fontsize=14, fontweight='bold')

# RoBERTa confusion matrix
roberta_cm = confusion_matrix(test_labels, roberta_results['predictions'], labels=[0, 1])
disp2 = ConfusionMatrixDisplay(confusion_matrix=roberta_cm, display_labels=["HAM", "SPAM"])
disp2.plot(ax=axes[1], values_format='d', cmap='Oranges')
axes[1].set_title('RoBERTa Confusion Matrix', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.savefig('confusion_matrix_comparison.png', dpi=300, bbox_inches='tight')
print("Confusion matrix comparison saved to: confusion_matrix_comparison.png")
plt.close()

# 3. Metrics Improvement Bar Chart
fig, ax = plt.subplots(figsize=(10, 6))
fig.suptitle('Performance Improvement: RoBERTa vs BERT', fontsize=16, fontweight='bold')

improvements = []
for metric in metrics_to_compare:
    diff = (roberta_results[metric] - bert_results[metric]) * 100
    improvements.append(diff)

colors = ['#2ECC71' if x > 0 else '#E74C3C' for x in improvements]
bars = ax.bar(metrics, improvements, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels
for i, (bar, val) in enumerate(zip(bars, improvements)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:+.2f}%',
            ha='center', va='bottom' if val > 0 else 'top', 
            fontsize=10, fontweight='bold')

ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
ax.set_title('RoBERTa Performance Improvement Over BERT', fontsize=14, fontweight='bold')
ax.grid(axis='y', alpha=0.3, linestyle='--')
plt.tight_layout()
plt.savefig('performance_improvement.png', dpi=300, bbox_inches='tight')
print("Performance improvement chart saved to: performance_improvement.png")
plt.close()

print("\n" + "="*80)
print("All comparison charts generated successfully!")
print("="*80)

