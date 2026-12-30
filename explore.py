import pandas as pd
df = pd.read_csv('data/raw/diabetic_data.csv')
print(df.shape)
print(df.head())
print(df.columns.tolist())
print(df.info())
print(df.describe())
print(df['readmitted'].value_counts())

female = df[df["gender"] == "Female"]
print(len(female))

old = df[df['age'] == '[70-80)']
print(len(old))