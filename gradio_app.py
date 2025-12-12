# -*- coding: utf-8 -*-
"""
Gradio UI for Spam Detection
Supports selection between BERT and RoBERTa models
"""

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForSequenceClassification

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    print(f"CUDA available: {torch.cuda.get_device_name(0)}")
    print(f"Using device: {device}")
else:
    print("CUDA not available, using CPU")
    print(f"Using device: {device}")

# Model paths
BERT_MODEL_PATH = "./training_result/bert_spam_clsweights/checkpoint-837"
ROBERTA_MODEL_PATH = "./training_result/roberta_spam_clsweights"

# Global model variables
bert_model = None
roberta_model = None
bert_tokenizer = None
roberta_tokenizer = None

def find_latest_checkpoint(model_dir):
    """Find the latest checkpoint in the model directory"""
    import os
    if os.path.exists(model_dir):
        checkpoints = [d for d in os.listdir(model_dir) if d.startswith('checkpoint-')]
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=lambda x: int(x.split('-')[1]))
            return os.path.join(model_dir, latest_checkpoint)
    return None

def load_models():
    """Load BERT and RoBERTa models"""
    global bert_model, roberta_model, bert_tokenizer, roberta_tokenizer
    
    # Load BERT tokenizer
    if bert_tokenizer is None:
        print("Loading BERT tokenizer...")
        bert_tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
        print("BERT tokenizer loaded")
    
    # Load RoBERTa tokenizer
    if roberta_tokenizer is None:
        print("Loading RoBERTa tokenizer...")
        roberta_tokenizer = AutoTokenizer.from_pretrained("roberta-base")
        print("RoBERTa tokenizer loaded")
    
    # Load BERT model
    if bert_model is None:
        print("Loading fine-tuned BERT model...")
        try:
            bert_model = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_PATH)
            bert_model.to(device)
            bert_model.eval()
            print("BERT model loaded")
        except Exception as e:
            print(f"Failed to load BERT model: {e}")
            print("Please run train-bert.py first to train the BERT model.")
            bert_model = None
    
    # Load RoBERTa model
    if roberta_model is None:
        print("Loading fine-tuned RoBERTa model...")
        try:
            roberta_checkpoint = find_latest_checkpoint(ROBERTA_MODEL_PATH)
            if roberta_checkpoint:
                roberta_model = AutoModelForSequenceClassification.from_pretrained(roberta_checkpoint)
                roberta_model.to(device)
                roberta_model.eval()
                print(f"RoBERTa model loaded from {roberta_checkpoint}")
            else:
                print("RoBERTa checkpoint not found. Please run train-roberta.py first.")
                roberta_model = None
        except Exception as e:
            print(f"Failed to load RoBERTa model: {e}")
            print("Please run train-roberta.py first to train the RoBERTa model.")
            roberta_model = None

def predict_spam(text, model_type):
    """Predict spam using selected model(s)"""
    if not text or not text.strip():
        return "Please enter message content", {"HAM": 0.0, "SPAM": 0.0}
    
    try:
        if model_type == "Compare BERT & RoBERTa":
            # Compare both models
            if bert_model is None or roberta_model is None:
                missing = []
                if bert_model is None:
                    missing.append("BERT")
                if roberta_model is None:
                    missing.append("RoBERTa")
                return f"Models not loaded: {', '.join(missing)}. Please train the models first.", {"HAM": 0.0, "SPAM": 0.0}
            
            # Tokenize with both tokenizers
            bert_tokens = bert_tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                padding=True, 
                max_length=128
            ).to(device)
            
            roberta_tokens = roberta_tokenizer(
                text, 
                return_tensors="pt", 
                truncation=True, 
                padding=True, 
                max_length=128
            ).to(device)
            
            with torch.no_grad():
                bert_outputs = bert_model(**bert_tokens)
                roberta_outputs = roberta_model(**roberta_tokens)
                
                bert_probs = torch.softmax(bert_outputs.logits, dim=1)[0]
                roberta_probs = torch.softmax(roberta_outputs.logits, dim=1)[0]
                
                bert_ham = bert_probs[0].item()
                bert_spam = bert_probs[1].item()
                roberta_ham = roberta_probs[0].item()
                roberta_spam = roberta_probs[1].item()
                
                bert_result = "SPAM" if bert_spam > 0.5 else "HAM"
                roberta_result = "SPAM" if roberta_spam > 0.5 else "HAM"
                
                result = f"BERT: {bert_result} (SPAM: {bert_spam*100:.2f}%)\n"
                result += f"RoBERTa: {roberta_result} (SPAM: {roberta_spam*100:.2f}%)"
                
                if bert_result == roberta_result:
                    result += f"\n\nBoth models agree: {bert_result}"
                else:
                    result += f"\n\nModels disagree: BERT={bert_result}, RoBERTa={roberta_result}"
                
                prob_dict = {
                    "BERT": {
                        "HAM": f"{bert_ham:.4f} ({bert_ham*100:.2f}%)",
                        "SPAM": f"{bert_spam:.4f} ({bert_spam*100:.2f}%)"
                    },
                    "RoBERTa": {
                        "HAM": f"{roberta_ham:.4f} ({roberta_ham*100:.2f}%)",
                        "SPAM": f"{roberta_spam:.4f} ({roberta_spam*100:.2f}%)"
                    }
                }
                
                return result, prob_dict
        
        else:
            # Single model prediction
            if model_type == "BERT":
                model = bert_model
                tokenizer = bert_tokenizer
                model_name = "BERT"
            elif model_type == "RoBERTa":
                model = roberta_model
                tokenizer = roberta_tokenizer
                model_name = "RoBERTa"
            else:
                return "Invalid model selection", {"HAM": 0.0, "SPAM": 0.0}
            
            if model is None:
                return f"{model_name} model not loaded. Please train the model first.", {"HAM": 0.0, "SPAM": 0.0}
            
            if tokenizer is None:
                return f"{model_name} tokenizer not loaded.", {"HAM": 0.0, "SPAM": 0.0}
            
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
                
                ham_prob = probs[0].item()
                spam_prob = probs[1].item()
                
                if spam_prob > 0.5:
                    result = f"SPAM (using {model_name} model)"
                else:
                    result = f"HAM (using {model_name} model)"
                
                prob_dict = {
                    "HAM": f"{ham_prob:.4f} ({ham_prob*100:.2f}%)",
                    "SPAM": f"{spam_prob:.4f} ({spam_prob*100:.2f}%)"
                }
                
                return result, prob_dict
            
    except Exception as e:
        return f"Prediction error: {str(e)}", {"HAM": 0.0, "SPAM": 0.0}

# Load models
load_models()

with gr.Blocks(title="Spam Detection System") as demo:
    gr.Markdown(
        """
        # Spam Detection System
        
        Detect spam messages using BERT and RoBERTa models
        
        - **BERT**: Fine-tuned BERT-base-uncased model
        - **RoBERTa**: Fine-tuned RoBERTa-base model
        - **Compare**: Compare predictions from both models simultaneously
        """
    )
    
    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                label="Message Content",
                placeholder="Enter message to detect...",
                lines=5,
                value="Get over $1000 prize by visiting ham.prize.com"
            )
            
            model_selector = gr.Radio(
                choices=["BERT", "RoBERTa", "Compare BERT & RoBERTa"],
                value="BERT",
                label="Select Model",
                info="Choose model(s) for prediction"
            )
            
            predict_btn = gr.Button("Detect", variant="primary", size="lg")
        
        with gr.Column():
            result_output = gr.Textbox(
                label="Detection Result",
                lines=6,
                interactive=False
            )
            
            prob_output = gr.JSON(
                label="Probability Distribution"
            )
    
    gr.Markdown("### Example Messages")
    examples = gr.Examples(
        examples=[
            ["Get your job done"],
            ["Get over $1000 prize by visiting ham.prize.com"],
            ["Check your place at $doordash.com"],
            ["Free entry in 2 a wkly comp to win FA Cup final tkts"],
            ["Hi, how are you doing today?"],
            ["URGENT! You have won a 1 week FREE membership!"],
        ],
        inputs=text_input
    )
    
    predict_btn.click(
        fn=predict_spam,
        inputs=[text_input, model_selector],
        outputs=[result_output, prob_output]
    )
    
    text_input.submit(
        fn=predict_spam,
        inputs=[text_input, model_selector],
        outputs=[result_output, prob_output]
    )

if __name__ == "__main__":
    print("Starting Gradio application...")
    demo.launch(share=False, server_name="0.0.0.0", server_port=7860, theme=gr.themes.Soft())

