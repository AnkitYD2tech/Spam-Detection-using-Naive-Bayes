#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

import streamlit as st


# In[2]:


df=pd.read_csv("spam.csv",encoding='latin1')


# In[3]:


df.drop_duplicates(inplace=True)


# In[4]:


df['v1']=df['v1'].replace(['ham','spam'],['not spam','spam'])


# In[5]:


df=df.drop(['Unnamed: 2','Unnamed: 3','Unnamed: 4'],axis=1)


# In[6]:


df


# In[7]:


x=df['v2']
y=df['v1']


# In[8]:


#train test split
(x_train,x_test,y_train,y_test)=train_test_split(y,x,test_size=0.2)


# In[9]:


cv=CountVectorizer(stop_words='english')


# In[10]:


features=cv.fit_transform(y_train)


# In[11]:


#creating model
model=MultinomialNB()
model.fit(features,x_train)


# In[12]:


#Test model


# In[13]:


features_test=cv.transform(y_test)


# In[14]:


print(model.score(features_test,x_test))


# In[15]:


message=cv.transform([""]).toarray()


# In[16]:


result=model.predict(message)


# In[17]:


print(result)


# In[18]:


from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
import joblib

# Example training
vectorizer = TfidfVectorizer()
model = MultinomialNB()

# Combine preprocessing and model
pipeline = make_pipeline(vectorizer, model)

# Train the pipeline
pipeline.fit(x_train, y_train)

# Save the whole pipeline
joblib.dump(pipeline, "spamdetection++.pkl")


# In[ ]:





# In[ ]:





# In[ ]:




