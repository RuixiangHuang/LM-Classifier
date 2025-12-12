# -*- coding: utf-8 -*-
"""
Gradio UI for Spam Detection
Supports selection between pre-trained and fine-tuned BERT models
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

PRETRAINED_MODEL = "bert-base-uncased"
TRAINED_MODEL_PATH = "./training_result/bert_spam_clsweights/checkpoint-837"

pretrained_model = None
trained_model = None
tokenizer = None

def load_models():
    global pretrained_model, trained_model, tokenizer
    
    if tokenizer is None:
        tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)
    
    if pretrained_model is None:
        print("Loading pre-trained model...")
        pretrained_model = AutoModelForSequenceClassification.from_pretrained(
            PRETRAINED_MODEL,
            num_labels=2,
            id2label={0: "ham", 1: "spam"},
            label2id={"ham": 0, "spam": 1},
        ).to(device)
        pretrained_model.eval()
        print("Pre-trained model loaded")
    
    if trained_model is None:
        print("Loading fine-tuned model...")
        try:
            trained_model = AutoModelForSequenceClassification.from_pretrained(
                TRAINED_MODEL_PATH
            ).to(device)
            trained_model.eval()
            print("Fine-tuned model loaded")
        except Exception as e:
            print(f"Failed to load fine-tuned model: {e}")
            trained_model = pretrained_model
    
    return tokenizer

def predict_spam(text, model_type):
    if not text or not text.strip():
        return "Please enter message content", {"HAM": 0.0, "SPAM": 0.0}
    
    try:
        tokens = tokenizer(
            text, 
            return_tensors="pt", 
            truncation=True, 
            padding=True, 
            max_length=128
        ).to(device)
        
        if model_type == "Both Models":
            if pretrained_model is None or trained_model is None:
                return "Models not loaded, please wait...", {"HAM": 0.0, "SPAM": 0.0}
            
            with torch.no_grad():
                pretrained_outputs = pretrained_model(**tokens)
                trained_outputs = trained_model(**tokens)
                
                pretrained_probs = torch.softmax(pretrained_outputs.logits, dim=1)[0]
                trained_probs = torch.softmax(trained_outputs.logits, dim=1)[0]
                
                pretrained_ham = pretrained_probs[0].item()
                pretrained_spam = pretrained_probs[1].item()
                trained_ham = trained_probs[0].item()
                trained_spam = trained_probs[1].item()
                
                pretrained_result = "SPAM" if pretrained_spam > 0.5 else "HAM"
                trained_result = "SPAM" if trained_spam > 0.5 else "HAM"
                
                result = f"Pre-trained Model: {pretrained_result} (SPAM: {pretrained_spam*100:.2f}%)\n"
                result += f"Fine-tuned Model: {trained_result} (SPAM: {trained_spam*100:.2f}%)"
                
                if pretrained_result == trained_result:
                    result += f"\n\nBoth models agree: {pretrained_result}"
                else:
                    result += f"\n\nModels disagree: Pre-trained={pretrained_result}, Fine-tuned={trained_result}"
                
                prob_dict = {
                    "Pre-trained Model": {
                        "HAM": f"{pretrained_ham:.4f} ({pretrained_ham*100:.2f}%)",
                        "SPAM": f"{pretrained_spam:.4f} ({pretrained_spam*100:.2f}%)"
                    },
                    "Fine-tuned Model": {
                        "HAM": f"{trained_ham:.4f} ({trained_ham*100:.2f}%)",
                        "SPAM": f"{trained_spam:.4f} ({trained_spam*100:.2f}%)"
                    }
                }
                
                return result, prob_dict
        
        else:
            if model_type == "Pre-trained BERT":
                model = pretrained_model
                model_name = "Pre-trained"
            else:
                model = trained_model
                model_name = "Fine-tuned"
            
            if model is None:
                return "Model not loaded, please wait...", {"HAM": 0.0, "SPAM": 0.0}
            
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

tokenizer = load_models()

with gr.Blocks(title="Spam Detection System") as demo:
    gr.Markdown(
        """
        # Spam Detection System
        
        Detect spam messages using BERT models
        
        - **Pre-trained Model**: bert-base-uncased (not fine-tuned for spam detection)
        - **Fine-tuned Model**: BERT model fine-tuned on spam detection dataset
        - **Both Models**: Compare predictions from both models simultaneously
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
                choices=["Pre-trained BERT", "Fine-tuned BERT", "Both Models"],
                value="Fine-tuned BERT",
                label="Select Model",
                info="Choose BERT model(s) for prediction"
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

