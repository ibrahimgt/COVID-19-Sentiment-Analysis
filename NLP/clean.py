import re, html, emoji, contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from functools import lru_cache

skip=set(stopwords.words('english'))-{'no','not','nor','never'}
lemma=WordNetLemmatizer()

@lru_cache(maxsize=100000)
def base(word):
    return lemma.lemmatize(word)

def clean(text):
    text=html.unescape(text.lower()).replace('’',"'")
    text=re.sub(r'https?://\S+|www\.\S+|<[^>]*>|@\w+', ' ',text)
    text=contractions.fix(emoji.replace_emoji(text,replace=' ')).lower()
    words=re.findall('[a-z]+',text.replace('#',''))
    return ' '.join(base(w) for w in words if w not in skip)
