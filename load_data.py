import getpass
import mysql.connector
import pandas as pd

df = pd.read_csv('data/clean/clean_data.csv')
print('Clean rows:', len(df))

def diagnosis_group(code):
    if pd.isna(code):
        return 'Other'
    code = str(code)
    if code.startswith('250'):
        return 'Diabetes'
    try:
        number = float(code)
    except ValueError:
        return "Other"
    if 390 <= number <= 459:
        return "Circulatory"
    if 460 <= number <= 519:
        return "Respiratory"
    if 520 <= number <= 579:
        return "Digestive"
    if 580 <= number <= 629:
        return "Genitourinary"
    if 710 <= number <= 739:
        return "Musculoskeletal"
    if 800 <= number <= 999:
        return "Injury"
    return "Other"

def clean_rows(frame, cols):
    rows = []
    for row in frame[cols].itertuples(index=False, name=None):
        rows.append(tuple(None if pd.isna(v) else v for v in row))
    return rows

df['diagnosis_group'] = df['diag_1'].apply(diagnosis_group)

password = getpass.getpass('MySQL root password:')
conn = mysql.connector.connect(
    host='localhost',
    user='root',
    password=password,
    database='mediinsight'
)
cursor = conn.cursor()
print('Connected to MySQL.')
df = df.where(pd.notna(df), None)

patients = df.drop_duplicates("patient_nbr")
patient_rows = clean_rows(patients, ["patient_nbr", "race", "gender"])
cursor.executemany(
    "INSERT IGNORE INTO patients (patient_id, race, gender) VALUES (%s, %s, %s)",
    patient_rows,
)
print("Patients loaded:", len(patient_rows))

enc_cols = [
        'encounter_id', 'patient_nbr', 'age', 'admission_type_id',
        'discharge_disposition_id', 'admission_source_id', 'time_in_hospital',
        'number_outpatient', 'number_emergency', 'number_inpatient',
        'number_diagnoses', 'readmitted', 'readmitted_30'
]
cursor.executemany(
        '''INSERT IGNORE INTO encounters
           (encounter_id, patient_id, age_group, admission_type_id,
           discharge_disposition_id, admission_source_id, time_in_hospital,
           number_outpatient, number_emergency, number_inpatient,
           number_diagnoses, readmitted, readmitted_30d)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)''',
        clean_rows(df, enc_cols)
)
print('Encounters loaded:', len(df))

cursor.executemany(
    '''INSERT IGNORE INTO diagnoses
       (encounter_id, diag_1, diag_2, diag_3, diagnosis_group)
       VALUES (%s, %s, %s, %s, %s)''',
    clean_rows(df, ['encounter_id', 'diag_1', 'diag_2', 'diag_3', 'diagnosis_group'])
)
print("Diagnoses loaded:", len(df))

cursor.executemany(
        '''INSERT IGNORE INTO medications
           (encounter_id, num_medications, diabetes_med, medication_change, insulin)
           VALUES (%s, %s, %s, %s, %s)''',
        clean_rows(df, ['encounter_id', 'num_medications', 'diabetesMed', 'change', 'insulin'])
)
print('Medications loaded:', len(df))

cursor.executemany(
        '''INSERT IGNORE INTO labs
           (encounter_id, num_lab_procedures, num_procedures, max_glu_serum, a1c_result)
           VALUES (%s, %s, %s, %s, %s)''',
        clean_rows(df, ['encounter_id', 'num_lab_procedures', 'num_procedures',
                       'max_glu_serum', 'A1Cresult'])
)
print('Labs loaded:', len(df))

conn.commit()

for table in ['patients', 'encounters', 'diagnoses', 'medications', 'labs']:
    cursor.execute(f'SELECT COUNT(*) FROM {table}')
    print(table, 'count in MySQL:', cursor.fetchone()[0])

cursor.close()
conn.close()
print('Data load complete.')