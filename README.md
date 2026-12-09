
# Attention Visualizer for Machine Translation

An English-to-French Neural Machine Translation system using a
Bidirectional LSTM Encoder-Decoder architecture with Bahdanau
Attention. It visualizes attention weights through an interactive
heatmap.

## Features

- English-to-French translation
- Bidirectional LSTM Encoder
- LSTM Decoder
- Bahdanau Additive Attention
- Interactive Plotly Attention Heatmap
- Gradio Web Interface
- FastAPI Backend

## Model Architecture

- Dataset: OPUS Books (English-French)
- Framework: PyTorch
- Encoder: 2-layer Bidirectional LSTM
- Decoder: LSTM
- Attention: Bahdanau Attention
- Embedding Dimension: 256
- Hidden Dimension: 256
- Training Epochs: 10
- Optimizer: Adam

## Project Structure

```text
Attention_Visualizer/
|
|-- models/
|   |-- best_attention_model.pth
|
|-- results/
|   |-- training_history.json
|
|-- data/
|
|-- model.py
|-- inference.py
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python app.py
```

Open the Gradio URL displayed in the terminal.

Enter an English sentence and click Translate & Visualize
to view the French output and attention heatmap.

## Attention Visualization

The Plotly heatmap displays the attention weights between
English input tokens and generated French output tokens.

## Technologies Used

- Python
- PyTorch
- NumPy
- Gradio
- Plotly
- FastAPI
- Hugging Face Datasets

## Dataset

Helsinki-NLP/opus_books (en-fr)

## Project Status

Experimental academic project. Translation quality is limited
by the current training configuration and can be improved
with additional training and model tuning.

## Author

Machine Learning Project
