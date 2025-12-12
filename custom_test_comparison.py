# -*- coding: utf-8 -*-
"""
Custom Test Sample Comparison Script
Test and compare fine-tuned BERT and fine-tuned RoBERTa models using custom test samples
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Model paths
TRAINED_BERT_PATH = "./training_result/bert_spam_clsweights/checkpoint-837"
TRAINED_ROBERTA_PATH = "./training_result/roberta_spam_clsweights"

# Load tokenizers
bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")

# Load models
print("Loading fine-tuned BERT model...")
trained_bert = AutoModelForSequenceClassification.from_pretrained(
    TRAINED_BERT_PATH
).to(device)
trained_bert.eval()

print("Loading fine-tuned RoBERTa model...")
# Find the latest RoBERTa checkpoint
if os.path.exists(TRAINED_ROBERTA_PATH):
    checkpoints = [d for d in os.listdir(TRAINED_ROBERTA_PATH) if d.startswith('checkpoint-')]
    if checkpoints:
        latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('-')[1]))
        roberta_model_path = os.path.join(TRAINED_ROBERTA_PATH, latest_checkpoint)
        print(f"Using RoBERTa checkpoint: {latest_checkpoint}")
    else:
        print("No RoBERTa checkpoints found. Please run train-roberta.py first.")
        roberta_model_path = None
else:
    print("RoBERTa model directory not found. Please run train-roberta.py first.")
    roberta_model_path = None

if roberta_model_path:
    trained_roberta = AutoModelForSequenceClassification.from_pretrained(
        roberta_model_path
    ).to(device)
    trained_roberta.eval()
    roberta_available = True
else:
    trained_roberta = None
    roberta_available = False
    print("Warning: RoBERTa model not available. Continuing with BERT models only.")

# Custom test samples (with ground truth labels)
custom_test_samples = [
    {"text": "Get your job done", "label": "ham"},
    {"text": "Get over $1000 prize by visiting ham.prize.com", "label": "spam"},
    {"text": "Check your place at $doordash.com", "label": "spam"},
    {"text": "Free entry in 2 a wkly comp to win FA Cup final tkts", "label": "spam"},
    {"text": "Hi, how are you doing today?", "label": "ham"},
    {"text": "URGENT! You have won a 1 week FREE membership!", "label": "spam"},
    {"text": "Congratulations! You've been selected for a special offer.", "label": "spam"},
    {"text": "Meeting scheduled for tomorrow at 3pm", "label": "ham"},
    {"text": "Click here to claim your prize now!!!", "label": "spam"},
    {"text": "Thanks for your email, I'll get back to you soon.", "label": "ham"},
    {"text": "WINNER!! You have won $5000 cash prize!", "label": "spam"},
    {"text": "Can we reschedule our meeting to next week?", "label": "ham"},
    {"text": "Limited time offer! Buy now and save 50%!", "label": "spam"},
    {"text": "I'll send you the report by end of day.", "label": "ham"},
    {"text": "Act now! Limited stock available!", "label": "spam"},
]

def predict_with_model(model, tokenizer, text):
    """Make prediction using the model and tokenizer"""
    tokens = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**tokens)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)[0]
        spam_prob = probs[1].item()
        ham_prob = probs[0].item()
        prediction = "spam" if spam_prob > 0.5 else "ham"
    
    return prediction, spam_prob, ham_prob

# Make predictions for each sample
results = []
for sample in custom_test_samples:
    text = sample["text"]
    true_label = sample["label"]
    
    # Fine-tuned BERT prediction
    bert_trained_pred, bert_trained_spam_prob, bert_trained_ham_prob = predict_with_model(
        trained_bert, bert_tokenizer, text
    )
    
    # Fine-tuned RoBERTa prediction
    if roberta_available:
        roberta_pred, roberta_spam_prob, roberta_ham_prob = predict_with_model(
            trained_roberta, roberta_tokenizer, text
        )
    else:
        roberta_pred = "N/A"
        roberta_spam_prob = 0.0
        roberta_ham_prob = 0.0
    
    # Check if prediction is correct
    bert_trained_correct = "✓" if bert_trained_pred == true_label else "✗"
    roberta_correct = "✓" if roberta_available and roberta_pred == true_label else ("✗" if roberta_available else "N/A")
    
    result = {
        "Text": text[:50] + "..." if len(text) > 50 else text,
        "True Label": true_label.upper(),
        "Fine-tuned BERT": bert_trained_pred.upper(),
        "Fine-tuned BERT Prob": f"{bert_trained_spam_prob:.4f}",
        "Fine-tuned BERT Correct": bert_trained_correct,
    }
    
    if roberta_available:
        result["Fine-tuned RoBERTa"] = roberta_pred.upper()
        result["Fine-tuned RoBERTa Prob"] = f"{roberta_spam_prob:.4f}"
        result["Fine-tuned RoBERTa Correct"] = roberta_correct
    
    results.append(result)

# Create DataFrame
df_results = pd.DataFrame(results)

# Print table
print("\n" + "="*120)
print("Custom Test Sample Comparison Results")
print("="*120)
print(df_results.to_string(index=False))
print("="*120)

# Calculate accuracy
bert_trained_correct_count = sum(1 for r in results if r["Fine-tuned BERT Correct"] == "✓")
roberta_correct_count = sum(1 for r in results if r.get("Fine-tuned RoBERTa Correct") == "✓") if roberta_available else 0
total_samples = len(results)

bert_trained_accuracy = bert_trained_correct_count / total_samples
roberta_accuracy = roberta_correct_count / total_samples if roberta_available else 0

print(f"\nAccuracy Statistics:")
print(f"Fine-tuned BERT: {bert_trained_correct_count}/{total_samples} = {bert_trained_accuracy:.2%}")
if roberta_available:
    print(f"Fine-tuned RoBERTa: {roberta_correct_count}/{total_samples} = {roberta_accuracy:.2%}")
    print(f"RoBERTa vs BERT: {(roberta_accuracy - bert_trained_accuracy):.2%}")

# Save to CSV
df_results.to_csv("custom_test_comparison.csv", index=False, encoding='utf-8-sig')
print(f"\nResults saved to: custom_test_comparison.csv")

# Prepare data for confusion matrices
true_labels = [0 if r["True Label"] == "HAM" else 1 for r in results]
bert_trained_preds = [0 if r["Fine-tuned BERT"] == "HAM" else 1 for r in results]
roberta_preds = [0 if r.get("Fine-tuned RoBERTa") == "HAM" else 1 for r in results] if roberta_available else None

# Create visualization charts
if roberta_available:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Custom Test Sample Model Comparison: Fine-tuned BERT vs Fine-tuned RoBERTa', 
                 fontsize=16, fontweight='bold')
else:
    fig, axes = plt.subplots(1, 1, figsize=(8, 6))
    fig.suptitle('Custom Test Sample: Fine-tuned BERT Only', 
                 fontsize=16, fontweight='bold')
    axes = [[axes]]

# 1. Confusion Matrix for Fine-tuned BERT
ax1 = axes[0, 0] if roberta_available else axes[0][0]
cm_bert_trained = confusion_matrix(true_labels, bert_trained_preds, labels=[0, 1])
disp_bert_trained = ConfusionMatrixDisplay(confusion_matrix=cm_bert_trained, display_labels=["HAM", "SPAM"])
disp_bert_trained.plot(ax=ax1, values_format='d', cmap='Blues')
ax1.set_title('Fine-tuned BERT Confusion Matrix', fontsize=14, fontweight='bold')

# 2. Confusion Matrix for Fine-tuned RoBERTa (if available)
if roberta_available:
    ax2 = axes[0, 1]
    cm_roberta = confusion_matrix(true_labels, roberta_preds, labels=[0, 1])
    disp_roberta = ConfusionMatrixDisplay(confusion_matrix=cm_roberta, display_labels=["HAM", "SPAM"])
    disp_roberta.plot(ax=ax2, values_format='d', cmap='Oranges')
    ax2.set_title('Fine-tuned RoBERTa Confusion Matrix', fontsize=14, fontweight='bold')

# 3. SPAM probability comparison for each sample
ax3 = axes[1, 0] if roberta_available else None
if roberta_available:
    sample_indices = range(len(results))
    bert_trained_probs = [float(r["Fine-tuned BERT Prob"]) for r in results]
    roberta_probs = [float(r.get("Fine-tuned RoBERTa Prob", 0)) for r in results]
    true_labels_for_plot = [1 if r["True Label"] == "SPAM" else 0 for r in results]
    
    x = np.arange(len(sample_indices))
    width = 0.35
    ax3.bar(x - width/2, bert_trained_probs, width, label='Fine-tuned BERT', 
            color='#4ECDC4', alpha=0.7, edgecolor='black')
    ax3.bar(x + width/2, roberta_probs, width, label='Fine-tuned RoBERTa', 
            color='#FFA500', alpha=0.7, edgecolor='black')
    
    ax3.scatter(x, true_labels_for_plot, color='gold', s=100, zorder=5, 
               label='True Label', marker='*', edgecolors='black', linewidths=1)
    ax3.set_xlabel('Test Sample Index', fontsize=12)
    ax3.set_ylabel('SPAM Probability', fontsize=12)
    ax3.set_title('SPAM Probability Prediction Comparison by Sample', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels([f'Sample {i+1}' for i in range(len(sample_indices))], rotation=45, ha='right')
    ax3.legend(fontsize=10)
    ax3.grid(axis='y', alpha=0.3, linestyle='--')
    ax3.set_ylim([-0.1, 1.1])

# 4. Accuracy comparison bar chart
if roberta_available:
    ax4 = axes[1, 1]
    models = ['Fine-tuned\nBERT', 'Fine-tuned\nRoBERTa']
    accuracies = [bert_trained_accuracy * 100, roberta_accuracy * 100]
    colors_bar = ['#4ECDC4', '#FFA500']
    bars = ax4.bar(models, accuracies, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax4.set_title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
    ax4.set_ylim([0, 110])
    ax4.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig('custom_test_comparison.png', dpi=300, bbox_inches='tight')
print(f"Visualization charts saved to: custom_test_comparison.png")
plt.show()

print("\n" + "="*120)
print("Analysis completed!")
print("="*120)

