# LSTM + BERT-Tiny
الموديلين متدربين. فكي الضغط وافتحي التيرمينال في فولدر المشروع. استخدمي Python 3.12 في بيئة جديدة وشغلي الأوامر دي بالترتيب.

~~~bash
python -m pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python -m streamlit run app.py
~~~

اكتبي تغريدة بالإنجليزي واختاري الموديل واضغطي Predict. النسب دي ثقة الموديل وممكن يغلط. للتجربة جربي I am not happy with the food shortage.

لإعادة التدريب بس، نزلي Corona_NLP_train.csv من رابط Kaggle في أول النوتبوك وحطيه جنبها وشغلي jupyter notebook. اعملي نسخة قبل التدريب لأن الملفات هتتكتب من جديد. الأرقام والصور في آخر النوتبوك تخص التشغيل الأصلي. النسختين بيستخدموا نفس نموذج BERT-Tiny المتدرب ونفس بيانات الاختبار عشان نقارن التغيير في الشبكة المتكررة. مفيش Simple RNN لأنه اختياري.
