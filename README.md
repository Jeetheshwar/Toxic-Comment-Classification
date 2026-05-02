# Toxic Comment Checker

A Streamlit web application for detecting toxic comments using the pre-trained Toxic-BERT model.

## Features

- Real-time toxicity analysis
- Multi-label classification (6 categories)
- Interactive gauge visualizations
- GPU acceleration support
- User-friendly web interface
- Dark theme with modern UI

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/TCC.git
cd TCC
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Model Architecture

Uses the pre-trained `unitary/toxic-bert` model from HuggingFace:
- Base: BERT (Bidirectional Encoder Representations from Transformers)
- Fine-tuned for toxicity classification
- 6 output classifications:
  - Toxic
  - Severe Toxic
  - Obscene
  - Threat
  - Insult
  - Identity Hate

## Running the Application

Launch the Streamlit app:
```bash
streamlit run app.py
```

The application will open in your default web browser.

## Files

- `app.py`: Streamlit web application
- `requirements.txt`: Project dependencies

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Streamlit 1.32+
- Transformers 4.36+
- CUDA-capable GPU (optional)
- 4GB+ RAM

## License

MIT License