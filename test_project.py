import os
import pandas as pd

print('MediInsight AI - final checks')
print('-----------------------------')

data_path = 'data/clean/clean_data.csv'
print('Check 1 - data file:', os.path.exists(data_path))

df = pd.read_csv(data_path)
print('Check 2 - total rows:', len(df),
'(expected 101766)')
ok = df[~df['discharge_disposition_id'].isin([11,13,14,19,20,21])].copy()
rate = round(ok['readmitted_30'].mean()*100,2)

print('Check 3 - eligible patients:', len(ok), '(expected 99343)')
print('Check 4 - readmission rate %:', rate, '(expected 11.39)')

print('Check 5 - model file:', os.path.exists('risk_model.pkl'))

key_columns = ['age', 'gender', 'readmitted_30']
missing = df[key_columns].isna().sum().sum()
print('Check 6 - missing in key columns:', missing, '(expected 0)')

if len(df) == 101766 and len(ok) == 99343 and rate == 11.39:
    print('RESULT: PASS - project is ready to present')
else:
    print('RESULT: FAIL - check the numbers above')