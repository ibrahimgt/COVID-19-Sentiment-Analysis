from pathlib import Path
import os,pickle,json
os.environ['USE_TF']='0'
import streamlit as st
import pandas as pd
root=Path(__file__).parent/'saved_models'
st.set_page_config(page_title='Tweet sentiment')
st.title('Tweet sentiment')
st.caption('COVID-19 tweets  /  LSTM + BERT-Tiny')
text=st.text_area('Enter an English tweet')
choice=st.selectbox('Model',['LSTM','BERT-Tiny'])
@st.cache_resource
def load(name):
    if name=='LSTM':
        import tensorflow as tf
        return tf.keras.models.load_model(root/'lstm_model.keras',compile=False),pickle.loads((root/'keras_tokenizer.pkl').read_bytes())
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    path=root/'bert_sentiment_model'
    return AutoModelForSequenceClassification.from_pretrained(path).eval(),AutoTokenizer.from_pretrained(path)
if st.button('Predict',type='primary'):
    if not text.strip():
        st.warning('Enter a tweet first.')
        st.stop()
    if not (root/('lstm_model.keras' if choice=='LSTM' else 'bert_sentiment_model/config.json')).exists():
        st.info('Run the notebook training cells for this model first.')
        st.stop()
    model,tok=load(choice)
    encoder=pickle.loads((root/'label_encoder.pkl').read_bytes())
    if choice=='LSTM':
        from clean import clean
        from tensorflow.keras.preprocessing.sequence import pad_sequences
        tokens=clean(text)
        if not tokens:
            st.warning('Please add some words with sentiment.')
            st.stop()
        x=pad_sequences(tok.texts_to_sequences([tokens]),**json.loads((root/'sequence_config.json').read_text()))
        p=model(x,training=False).numpy()[0]
    else:
        import torch
        with torch.no_grad():
            p=model(**tok(text,truncation=True,max_length=128,return_tensors='pt')).logits.softmax(-1)[0].numpy()
    a,b=st.columns(2)
    a.metric('Sentiment',encoder.classes_[p.argmax()])
    b.metric('Confidence',f'{max(p):.1%}')
    for label,value in zip(encoder.classes_,p):
        st.progress(float(value),text=f'{label}  {value:.2%}')
