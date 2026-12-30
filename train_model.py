import pickle
import sys
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

FILE = sys.argv[1] if len(sys.argv) > 1 else "data/clean/clean_data.csv"

df = pd.read_csv(FILE)

print("Rows loaded:", len(df))

ok = df[~df['discharge_disposition_id'].isin(
    [11, 13, 14, 19, 20, 21])].copy()
print('Eligible patients:', len(ok))
print('Readmission rate %:', round(ok['readmitted_30'].mean() * 100, 2))

ok['age_num'] = ok['age'].str.extract(r'\[(\d+)-').astype(float) + 5

def diagnosis_group(code):
    try:
        value = float(code)
    except (TypeError, ValueError):
        return 'Other'
    if 250 <= value < 251:
        return 'Diabetes'
    if 390 <= value <= 459:
        return 'Circulatory'
    if 460 <= value <= 519:
        return 'Respiratory'
    if 520 <= value <= 579:
        return 'Digestive'
    if 580 <= value <= 629:
        return 'Genitourinary'
    if 710 <= value <= 739:
        return 'Musculoskeletal'
    if 800 <= value <= 999:
        return 'Injury'
    return 'Other'

ok['diagnosis_group'] = ok['diag_1'].apply(diagnosis_group)

numeric = ['age_num', 'time_in_hospital', 'num_lab_procedures',
           'num_procedures', 'num_medications',
           'number_outpatient', 'number_emergency',
           'number_inpatient', 'number_diagnoses',
           'admission_type_id']
category = ['gender', 'insulin', 'change', 'diabetesMed',
            'A1Cresult', 'discharge_disposition_id',
            'admission_source_id', 'diagnosis_group',
            'race', 'max_glu_serum']

for col in category:
    ok[col] = ok[col].fillna('Unknown').astype(str)

X = pd.get_dummies(ok[numeric + category],
                   columns=category, drop_first=True)

y = ok['readmitted_30']
print('Feature columns:', X.shape[1])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print('Train rows:', len(X_train), 'Test rows:', len(X_test))

model = HistGradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)

probability = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, probability)
print('ROC-AUC:', round(auc, 2))
print('Random guessing is 0.50. Higher is better.')

importance = permutation_importance(
    model, X_test, y_test, n_repeats=3,
    random_state=42, scoring='roc_auc')
scores = pd.Series(importance.importances_mean,
                   index=X.columns)
print(scores.sort_values(ascending=False).head(5).round(3))

with open('risk_model.pkl', 'wb') as file:
    pickle.dump({'model': model,
                 'columns': list(X.columns)}, file)
print('Model saved: risk_model.pkl')