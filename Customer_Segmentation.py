

import pandas as pd

df=pd.read_csv("Mall_Customers.csv")
df.head(5)

df.info()

df.describe()

df.rename(columns={'Annual Income (k$)':'Annual_Income','Spending Score (1-100)':'Spending_Score'},inplace=True)
df

df.isnull().sum()

df.duplicated()

df['Gender']=df['Gender'].map({'Male':0,"Female":1})
df

x=df[['Age','Annual_Income','Spending_Score']]

from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
x_scaled=sc.fit_transform(x)

x_scaled[:5]

from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

wscc=[]

for k in range(1,11):
  km=KMeans(n_clusters=k,random_state=42)
  km.fit(x_scaled)
  wscc.append(km.inertia_)