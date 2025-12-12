# -*- coding: utf-8 -*-
"""
RoBERTa Model Training Script for Spam Detection
Fine-tune RoBERTa-base on spam detection dataset with class weights
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import re
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report

from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, TrainingArguments, Trainer
)

from datasets import Dataset
import evaluate

# Print versions
import transformers
import datasets
print("transformers:", transformers.__version__)
print("datasets:", datasets.__version__)
print("evaluate:", evaluate.__version__)
print("torch:", torch.__version__)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ============================================================================
# Data Loading and Preprocessing
# ============================================================================

print("\n" + "="*60)
print("Loading Dataset")
print("="*60)

file_path = './spam.csv'
try:
    df = pd.read_csv(file_path, encoding='latin-1')
    print("File read successfully. First 5 rows:")
    print(df.head())
except FileNotFoundError:
    print(f"Error: path '{file_path}' not found, please check the path")
    exit(1)
except Exception as e:
    print(f"Error in reading file: {e}")
    exit(1)

# Select relevant columns and rename
df = pd.read_csv(file_path, encoding='latin-1')[['v1', 'v2']]
df.columns = ["label", "text"]
print(f"\nDataset shape: {df.shape}")
print(df.head())

# Clean text: remove extra spaces and tabs
print("\n" + "="*60)
print("Preprocessing Data")
print("="*60)

def clean_text(text):
    """Clean text by removing extra whitespace"""
    text = str(text).strip()
    text = re.sub(r"\s+", " ", text)
    return text

df["cleaned_text"] = df["text"].apply(clean_text)
df = df[df["cleaned_text"].str.strip() != ""]
print(f"After cleaning: {df.shape}")

# Label encoding
print("\n" + "="*60)
print("Label Encoding")
print("="*60)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
print("Label distribution:")
print(df['label'].value_counts())

# Split dataset
print("\n" + "="*60)
print("Splitting Dataset")
print("="*60)
train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['cleaned_text'].tolist(),
    df['label'].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=df['label']
)
print(f"Training samples: {len(train_texts)}")
print(f"Test samples: {len(test_texts)}")

# ============================================================================
# Handle Class Imbalance
# ============================================================================

print("\n" + "="*60)
print("Computing Class Weights")
print("="*60)

classes = np.array([0, 1])
class_weights_np = compute_class_weight(
    class_weight='balanced',
    classes=classes,
    y=np.array(train_labels)
)

class_weights = torch.tensor(class_weights_np, dtype=torch.float).to(device)
print("Class Weights:", class_weights_np)

# ============================================================================
# Prepare HuggingFace Dataset
# ============================================================================

print("\n" + "="*60)
print("Preparing HuggingFace Dataset")
print("="*60)

checkpoint = "roberta-base"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)

def tokenize_fn(batch):
    """Tokenize text batch"""
    return tokenizer(batch["text"], truncation=True, padding=False, max_length=128)

train_ds = Dataset.from_dict({"text": train_texts, "labels": train_labels})
test_ds = Dataset.from_dict({"text": test_texts, "labels": test_labels})

train_ds = train_ds.map(tokenize_fn, batched=True, remove_columns=["text"])
test_ds = test_ds.map(tokenize_fn, batched=True, remove_columns=["text"])

train_ds.set_format(type="torch")
test_ds.set_format(type="torch")

print("Dataset prepared successfully")

# ============================================================================
# Load Model
# ============================================================================

print("\n" + "="*60)
print("Loading Model")
print("="*60)

model = AutoModelForSequenceClassification.from_pretrained(
    checkpoint,
    num_labels=2,
    id2label={0: "ham", 1: "spam"},
    label2id={"ham": 0, "spam": 1},
)
print(f"Model loaded: {checkpoint}")

# ============================================================================
# Custom Weighted Trainer
# ============================================================================

class WeightedTrainer(Trainer):
    """Custom trainer with weighted loss for class imbalance"""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss = F.cross_entropy(logits, labels, weight=class_weights)
        return (loss, outputs) if return_outputs else loss

# ============================================================================
# Training Configuration
# ============================================================================

print("\n" + "="*60)
print("Setting Up Training Configuration")
print("="*60)

data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

training_args = TrainingArguments(
    output_dir="./training_result/roberta_spam_clsweights",
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,
    logging_steps=50,
    report_to="none",
    seed=42,
)

# Metrics
accuracy = evaluate.load("accuracy")
precision = evaluate.load("precision")
recall = evaluate.load("recall")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    """Compute evaluation metrics"""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    return {
        "accuracy": accuracy.compute(predictions=preds, references=labels)["accuracy"],
        "precision": precision.compute(predictions=preds, references=labels, average="binary")["precision"],
        "recall": recall.compute(predictions=preds, references=labels, average="binary")["recall"],
        "f1": f1.compute(predictions=preds, references=labels, average="binary")["f1"],
    }

# ============================================================================
# Training
# ============================================================================

print("\n" + "="*60)
print("Evaluating Pre-trained Model (Before Fine-tuning)")
print("="*60)

# Create a temporary trainer to evaluate pre-trained model
temp_trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
)

# Evaluate pre-trained model before fine-tuning
pretrained_metrics = temp_trainer.evaluate()
pretrained_results = {
    "accuracy": pretrained_metrics.get("eval_accuracy", 0),
    "precision": pretrained_metrics.get("eval_precision", 0),
    "recall": pretrained_metrics.get("eval_recall", 0),
    "f1": pretrained_metrics.get("eval_f1", 0)
}
print("Pre-trained Model Metrics:")
for key, value in pretrained_results.items():
    if isinstance(value, float):
        print(f"  {key}: {value:.4f}")

print("\n" + "="*60)
print("Starting Training")
print("="*60)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)

trainer.train()

# ============================================================================
# Evaluation
# ============================================================================

print("\n" + "="*60)
print("Final Evaluation")
print("="*60)

metrics = trainer.evaluate()
print("\nFinal Evaluation Metrics:")
for key, value in metrics.items():
    if isinstance(value, float):
        print(f"  {key}: {value:.4f}")

# ============================================================================
# Confusion Matrix
# ============================================================================

print("\n" + "="*60)
print("Generating Confusion Matrix")
print("="*60)

pred_output = trainer.predict(test_ds)
y_pred = np.argmax(pred_output.predictions, axis=1)
y_true = np.array(test_labels)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

# Create and save confusion matrix
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["ham", "spam"])
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, values_format='d', cmap='Oranges')
ax.set_title("Confusion Matrix (RoBERTa + class weights)", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('training_confusion_matrix_roberta.png', dpi=300, bbox_inches='tight')
print("Confusion matrix saved to: training_confusion_matrix_roberta.png")
plt.close()

# Classification Report
print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=["ham", "spam"]))

# ============================================================================
# Training Before/After Comparison
# ============================================================================

print("\n" + "="*60)
print("Generating Training Before/After Comparison")
print("="*60)

# Get fine-tuned model metrics
fine_tuned_results = {
    "accuracy": metrics.get("eval_accuracy", 0),
    "precision": metrics.get("eval_precision", 0),
    "recall": metrics.get("eval_recall", 0),
    "f1": metrics.get("eval_f1", 0)
}

# Create comparison chart
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('RoBERTa Training Performance: Before vs After Fine-tuning', fontsize=16, fontweight='bold')

# Bar chart comparison
ax1 = axes[0]
metrics_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
pretrained_vals = [pretrained_results['accuracy'], pretrained_results['precision'],
                   pretrained_results['recall'], pretrained_results['f1']]
fine_tuned_vals = [fine_tuned_results['accuracy'], fine_tuned_results['precision'],
                   fine_tuned_results['recall'], fine_tuned_results['f1']]

x = np.arange(len(metrics_names))
width = 0.35

bars1 = ax1.bar(x - width/2, pretrained_vals, width, label='Pre-trained', 
                color='#95A5A6', alpha=0.8, edgecolor='black', linewidth=1.5)
bars2 = ax1.bar(x + width/2, fine_tuned_vals, width, label='Fine-tuned', 
                color='#E67E22', alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

ax1.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
ax1.set_title('Performance Metrics: Before vs After Training', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(metrics_names)
ax1.legend(fontsize=11, loc='upper left')
ax1.grid(axis='y', alpha=0.3, linestyle='--')
ax1.set_ylim([0, 1.1])

# Improvement percentage chart
ax2 = axes[1]
improvements = []
improvement_labels = []  # Store labels for display
for i, metric in enumerate(['accuracy', 'precision', 'recall', 'f1']):
    if pretrained_results[metric] > 0:
        # Calculate percentage improvement when pretrained > 0
        improvement = ((fine_tuned_results[metric] - pretrained_results[metric]) / pretrained_results[metric]) * 100
        improvements.append(improvement)
        improvement_labels.append(f'{improvement:+.2f}%')
    else:
        # When pretrained = 0, show absolute improvement as percentage of max (1.0)
        absolute_improvement = fine_tuned_results[metric] - pretrained_results[metric]
        improvement = absolute_improvement * 100  # Convert to percentage of max score
        improvements.append(improvement)
        improvement_labels.append(f'+{improvement:.2f}%' if improvement > 0 else f'{improvement:.2f}%')

colors = ['#2ECC71' if x > 0 else '#E74C3C' for x in improvements]
bars = ax2.bar(metrics_names, improvements, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)

# Add value labels
for bar, val, label in zip(bars, improvements, improvement_labels):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height,
            label,
            ha='center', va='bottom' if val > 0 else 'top', 
            fontsize=10, fontweight='bold')

ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax2.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax2.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
ax2.set_title('Performance Improvement After Fine-tuning', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('roberta_training_comparison.png', dpi=300, bbox_inches='tight')
print("Training comparison chart saved to: roberta_training_comparison.png")
plt.close()

print("\nTraining Performance Improvement Summary:")
for i, metric in enumerate(['accuracy', 'precision', 'recall', 'f1']):
    if pretrained_results[metric] > 0:
        improvement = ((fine_tuned_results[metric] - pretrained_results[metric]) / pretrained_results[metric]) * 100
        print(f"  {metric.capitalize()}: {improvement:+.2f}% improvement (relative)")
    else:
        absolute_improvement = fine_tuned_results[metric] - pretrained_results[metric]
        improvement = absolute_improvement * 100
        print(f"  {metric.capitalize()}: +{improvement:.2f}% improvement (absolute, from {pretrained_results[metric]:.4f} to {fine_tuned_results[metric]:.4f})")

print("="*60)
print("Training completed successfully!")
print("="*60)

