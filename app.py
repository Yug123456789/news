import streamlit as st
import pandas as pd
import pickle

st.title('Text Classification')

#loading model
dbfile = open('LogisticRegression.pickle', 'rb')
model = pickle.load(dbfile)

#take data, convert to dataframe and predict
data = st.text_area("Enter news for classification")
if st.button("Submit"):
    d = {'news':[data]}
    df = pd.DataFrame(d)
    result = model.predict(df['news'])[0]
    st.dataframe(df)
    st.write(result)
   