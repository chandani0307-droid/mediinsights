import pandas as pd
df = pd.read_csv('data/raw/diabetic_data.csv')

print((df == '?').sum())

df = df.replace('?', pd.NA)
print(df.isna().sum())

df = df.drop(columns=['weight', 'payer_code', 'medical_specialty'])
print(df.shape)

df['readmitted_30'] = (df['readmitted'] == '<30').astype(int)
print(df['readmitted_30'].value_counts())

print(df.dtypes)

print(df.duplicated().sum())
df = df.drop_duplicates()

df.to_csv('data/clean/clean_data.csv', index=False)
print("Clean data saved")