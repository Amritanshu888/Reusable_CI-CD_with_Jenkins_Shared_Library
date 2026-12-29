#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
get_ipython().run_line_magic('matplotlib', 'inline')

import warnings
warnings.filterwarnings('ignore')


# In[27]:


df  = pd.read_csv("../artifacts/raw/data.csv")


# In[3]:


df.head()


# In[6]:


df["Efficiency_Status"].value_counts()


# In[7]:


df.columns


# In[9]:


df.info()


# ### DATA PROCESSING

# In[28]:


df["Timestamp"] = pd.to_datetime(df["Timestamp"] , errors='coerce')


# In[29]:


categorical_cols = ['Operation_Mode','Efficiency_Status']
for col in categorical_cols:
    df[col] = df[col].astype('category')


# ### EDA

# In[17]:


numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()


# In[21]:


for col in numeric_cols:
    plt.figure(figsize=(5,5))
    sns.histplot(df[col] , kde=True , bins=30)
    plt.title(f"Histogram for {col} ")
    plt.xlabel(col)
    plt.ylabel("Frequency")

    plt.show()


# In[22]:


sns.pairplot(df[numeric_cols])
plt.suptitle('Pair Plot for Numeric features' , y=1.02)
plt.show()


# In[23]:


plt.figure(figsize=(5,5))
sns.countplot(x='Efficiency_Status' , data=df , palette='viridis')
plt.title("Efficiemmcy status countplot")
plt.show()


# In[ ]:





# ### FE

# 

# In[31]:


df.head()


# In[30]:


df["Year"] = df["Timestamp"].dt.year
df["Month"] = df["Timestamp"].dt.month
df["Day"] = df["Timestamp"].dt.day

df["Hour"] = df["Timestamp"].dt.hour


# In[32]:


df.drop(columns=["Timestamp","Machine_ID"] , inplace=True)


# In[33]:


df.shape


# In[35]:


from sklearn.preprocessing import LabelEncoder


# In[ ]:


label_encoder = LabelEncoder()
df["Efficiency_Target"] = label_encoder.fit_transform(df["Efficiency_Status"])


# In[47]:


label_encoder = LabelEncoder()
df["Operation_Mode"] = label_encoder.fit_transform(df["Operation_Mode"])


# In[38]:


df["Efficiency_Status"].value_counts()


# In[ ]:





# In[39]:


df["Efficiency_Target"].value_counts()


# In[40]:


df.columns


# In[52]:


features = [
    'Operation_Mode', 'Temperature_C', 'Vibration_Hz',
       'Power_Consumption_kW', 'Network_Latency_ms', 'Packet_Loss_%',
       'Quality_Control_Defect_Rate_%', 'Production_Speed_units_per_hr',
       'Predictive_Maintenance_Score', 'Error_Rate_%','Year', 'Month', 'Day', 'Hour'
]


# In[53]:


X = df[features]


# In[54]:


y = df["Efficiency_Target"]


# In[55]:


from sklearn.preprocessing import StandardScaler


# In[57]:


scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# In[58]:


from sklearn.model_selection import train_test_split


# In[59]:


X_train , X_test , y_train , y_test = train_test_split(X_scaled,y, test_size=0.2 , random_state=42 , stratify=y)


# In[60]:


from sklearn.linear_model import LogisticRegression


# In[62]:


clf = LogisticRegression(random_state=42,max_iter=1000)
clf.fit(X_train,y_train)


# In[63]:


y_pred = clf.predict(X_test)


# In[66]:


from sklearn.metrics import accuracy_score , classification_report


# In[65]:


accuracy_score(y_test,y_pred)


# In[68]:


print(classification_report(y_test,y_pred))


# In[69]:


### Permutation imprtance


# In[70]:


from sklearn.inspection import permutation_importance


# In[71]:


result = permutation_importance(clf , X_test , y_test , n_repeats=10 , random_state=42 , n_jobs=-1)


# In[73]:


importance_df = pd.DataFrame({
    'Feature' : features,
    'Importances' : result.importances_mean
})


# In[75]:


importance_df.sort_values(by='Importances', ascending=False)


# In[ ]:




