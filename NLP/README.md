# COVID-19 Sentiment Analysis

## Project Overview
This project analyzes COVID-19 tweets and classifies their sentiment into three categories:
- Positive
- Negative
- Neutral

## Models Used
- LSTM (Long Short-Term Memory)
- BERT-Tiny (Transformer-based model)

## Technologies
- Python
- TensorFlow
- PyTorch
- Transformers
- NLTK
- Streamlit
- Scikit-learn

## Results

| Model | Accuracy |
|-------|----------|
| LSTM | 82.14% |
| BERT-Tiny | 82.40% |

## Project Structure
- app.py - Streamlit application
- clean.py - Text preprocessing
- Sentiment.ipynb - Model training and evaluation
- saved_models/ - Trained models
- results/ - Evaluation results
- requirements.txt - Required libraries

## Installation

```bash
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
streamlit run app.py
```

## Conclusion
BERT-Tiny achieved slightly higher accuracy than LSTM in sentiment classification.
