# Spam Detection using BERT

A spam detection system using BERT (Bidirectional Encoder Representations from Transformers) for text classification. This project fine-tunes BERT-base-uncased on a spam detection dataset and provides a web interface for real-time predictions.

## Project Overview

This project implements:
- **Fine-tuning BERT** for spam detection with class weight balancing
- **Model comparison** between pre-trained and fine-tuned BERT models
- **Custom test sample evaluation** with visualization
- **Web UI** using Gradio for interactive spam detection

## Requirements

- Python 3.8+
- CUDA-capable GPU (optional, but recommended for training)
- Linux environment

## Installation and Setup

### Step 1: Create Virtual Environment

Create a Python virtual environment to isolate project dependencies:

```bash
# Create virtual environment
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate
```

### Step 2: Install Dependencies

Install all required packages from `requirements.txt`:

```bash
# Upgrade pip (recommended)
pip install --upgrade pip

# Install dependencies
pip install -r requirements.txt
```

This will install:
- PyTorch and Transformers
- Hugging Face datasets and evaluate
- Gradio for web UI
- Other ML and data processing libraries

### Step 3: Train the Model

Train the BERT model on the spam detection dataset:

```bash
python train-bert.py
```

**What this does:**
- Loads and preprocesses the `spam.csv` dataset
- Fine-tunes BERT-base-uncased with class weights to handle imbalanced data
- Saves the trained model to `./training_result/bert_spam_clsweights/`
- Generates a confusion matrix saved as `training_confusion_matrix.png`
- Displays training metrics and classification report

**Training time:** Approximately 10-30 minutes depending on your hardware (GPU recommended).

**Note:** The script will automatically download the pre-trained BERT model from Hugging Face on first run.

### Step 4: Compare Model Performance

Evaluate and compare the performance of pre-trained and fine-tuned BERT models:

```bash
python evaluate_models.py
```

**What this does:**
- Evaluates both pre-trained and fine-tuned BERT models on the test dataset
- Compares Accuracy and F1 Score metrics
- Displays performance improvement statistics

**Optional:** Run custom test sample comparison:

```bash
python custom_test_comparison.py
```

This generates:
- `custom_test_comparison.csv` - Detailed comparison results
- `custom_test_comparison.png` - Visualization with confusion matrices and probability comparisons

### Step 5: Run the Web Interface

Launch the Gradio web application:

```bash
python gradio_app.py
```

**Access the application:**
- **Local access:** http://localhost:7860
- **Network access:** http://0.0.0.0:7860 (accessible from other devices on the same network)

**Features:**
- Select between pre-trained or fine-tuned BERT models
- Compare predictions from both models simultaneously
- View probability distributions for predictions
- Test with example messages or your own text

## Project Structure

```
LM-Homework/
├── train-bert.py              # Model training script
├── evaluate_models.py          # Model performance evaluation
├── custom_test_comparison.py   # Custom test sample comparison
├── gradio_app.py              # Web UI application
├── spam.csv                    # Dataset (spam detection dataset)
├── requirements.txt            # Python dependencies
├── .gitignore                  # Git ignore rules
└── README.md                   # This file
```

## Output Files

After running the scripts, the following files will be generated:

- `training_result/` - Directory containing trained model checkpoints
- `training_confusion_matrix.png` - Confusion matrix from training evaluation
- `custom_test_comparison.csv` - Custom test results (if run)
- `custom_test_comparison.png` - Custom test visualizations (if run)

## Usage Examples

### Training
```bash
source venv/bin/activate
python train-bert.py
```

### Evaluation
```bash
python evaluate_models.py
```

### Web Interface
```bash
python gradio_app.py
# Then open http://localhost:7860 in your browser
```

## Model Information

- **Base Model:** bert-base-uncased
- **Task:** Binary text classification (Spam/Ham)
- **Training Epochs:** 3
- **Learning Rate:** 2e-5
- **Batch Size:** 16
- **Class Weights:** Balanced (to handle imbalanced dataset)

## Troubleshooting

### CUDA/GPU Issues
If you encounter CUDA-related errors:
- Ensure PyTorch is installed with CUDA support: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
- Check GPU availability: `python -c "import torch; print(torch.cuda.is_available())"`

### Model Download Issues
If model download fails:
- Check internet connection
- The model will be cached in `~/.cache/huggingface/` after first download

### Port Already in Use
If port 7860 is already in use:
- Modify `server_port` in `gradio_app.py` (line 218)
- Or kill the process using the port: `lsof -ti:7860 | xargs kill`

## License

This project is for educational purposes.

## References

- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [BERT Paper](https://arxiv.org/abs/1810.04805)
- [Gradio Documentation](https://gradio.app/docs/)

