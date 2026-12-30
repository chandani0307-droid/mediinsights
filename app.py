import streamlit as st
import pandas as pd
import plotly.express as px
import pickle
import sqlite3

with open("risk_model.pkl","rb") as file:
    saved = pickle.load(file)

model = saved["model"]
columns = saved["columns"]

st.set_page_config(page_title = 'MediInsight AI', layout ='wide')

st.title('MediInsight AI')
st.write('Hospital Readmission and Operation Analytics')

@st.cache_data
def load_data():
    return pd.read_csv('data/clean/clean_data.csv')

df = load_data()

col1, col2, col3, col4 = st.columns(4)
col1.metric('Encounters' , '101,766')
col2.metric('Patients', '71,518')
col3.metric('30_Day Readmission', '11.39%')
col4.metric('Average Stay', '4.4 days')

st.write('Rows loaded:', len(df))
st.dataframe (df.head(10))

page = st.sidebar.radio('Pages', [
    'Overview', 'Analysis', 'High-Risk Patients',
    'AI Risk Checker', 'AI Insights', 'Ask AI', 'About'
])
st.write('You selected:', page)

ok = df[~df['discharge_disposition_id'].isin([11,13,14,19,20,21])]

st.subheader('Overview Graphs')

left, right = st.columns(2)
with left:
    st.write('Readmission rate by age group')
    age_data = (ok.groupby('age')['readmitted_30'].mean() * 100).reset_index()
    age_data.columns = ['Age group', 'Readmission rate (%)']
    fig = px.bar(age_data, x='Age group', y='Readmission rate (%)',
                 color='Readmission rate (%)', color_continuous_scale='Blues')
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.write('Readmission rate by prior admissions')
    prior = ok.copy()
    prior['prior_group'] = pd.cut(prior['number_inpatient'],
                                  bins=[-1, 0, 1, 2, 100],
                                  labels=['0', '1', '2', '3+'])
    prior_data = (prior.groupby('prior_group', observed=True)['readmitted_30']
                  .mean() * 100).reset_index()
    prior_data.columns = ['Prior admissions', 'Readmission rate (%)']
    fig = px.line(prior_data, x='Prior admissions',
                  y='Readmission rate (%)', markers=True)
    fig.update_traces(line_color='#d62728', line_width=3)
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.write('Encounters by gender')
    gender_data = df['gender'].value_counts().reset_index()
    gender_data.columns = ['Gender', 'Encounters']
    fig = px.pie(gender_data, names='Gender', values='Encounters', hole=0.45)
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.write('Hospital stay distribution (days)')
    fig = px.histogram(df, x='time_in_hospital', nbins=14,
                       color_discrete_sequence=['#2ca02c'])
    fig.update_layout(xaxis_title='Days in hospital', yaxis_title='Encounters')
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.write('Readmission rate by race')
    race_data = (ok.groupby('race')['readmitted_30'].mean() * 100).reset_index()
    race_data.columns = ['Race', 'Readmission rate (%)']
    race_data = race_data.sort_values('Readmission rate (%)')
    fig = px.bar(race_data, x='Readmission rate (%)', y='Race',
                 orientation='h', color='Readmission rate (%)',
                 color_continuous_scale='Oranges')
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.write('Encounters by number of medications')
    med_data = df['num_medications'].value_counts().sort_index().reset_index()
    med_data.columns = ['Medications', 'Encounters']
    fig = px.area(med_data, x='Medications', y='Encounters')
    st.plotly_chart(fig, use_container_width=True)

st.info('Insight: Patients admitted 3 or more times before have the '
        'highest readmission risk (26.40%). Focus on them first.')

st.subheader('Analysis Graphs')

age_choice = st.sidebar.selectbox(
    'Age Group', ['All'] + sorted(df['age'].unique().tolist()))

gender_choice = st.sidebar.selectbox(
    'Gender',['All', 'Female', 'Male'])
view = ok.copy()
if age_choice != 'All':
    view = view[view['age'] == age_choice]
if gender_choice != 'All':
    view = view[view['gender'] == gender_choice]
st.write('Patients in this view:', len(view))

st.write('1) Prior emergency visits and risk')
em = view.copy()
em['em_group'] = pd.cut(em['number_emergency'], bins=[-1,0,2,100],labels=['0', '1-2', '3+'])
em_data = (em.groupby('em_group', observed=True)['readmitted_30'].mean() * 100).reset_index()
em_data.columns = ['Prior emergency visits', 'Readmission rate(%)']
fig = px.bar(em_data, x = 'Prior emergency visits', y = 'Readmission rate(%)',  color='Prior emergency visits', text_auto='.1f')
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.write('2) Insulin dose change and risk')
    ins_data = (view.groupby('insulin')['readmitted_30']
               .mean() * 100).reset_index()
    ins_data.columns = ['Insulin', 'Readmission rate (%)']
    ins_data = ins_data.sort_values('Readmission rate (%)')
    fig = px.bar(ins_data, x='Readmission rate (%)', y='Insulin',
                 orientation='h', color='Insulin')
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.write('3) A1C testing coverage')
    a1c_missing = view['A1Cresult'].isna() | (view['A1Cresult'] == 'Unknown')
    a1c_data = a1c_missing.map({True: 'Test not done',
                                False: 'Test done'}).value_counts()
    a1c_data = a1c_data.reset_index()
    a1c_data.columns = ['A1C status', 'Encounters']
    fig = px.pie(a1c_data, names='A1C status', values='Encounters',
                 hole=0.45, color_discrete_sequence=['#d62728', '#2ca02c'])
    st.plotly_chart(fig, use_container_width=True)

st.write('4) Diagnosis Group Size and Risk')
def diagnosis_group(code):
    try:
        n = float(code)
    except (TypeError, ValueError):
        return 'Other'
    if 390 <= n <= 459:
        return 'Circulatory'
    if 460 <= n <= 519:
        return 'Respiratory'
    if 520 <= n <= 579:
        return 'Digestive'
    if 580 <= n <= 629:
        return 'Genitourinary'
    if 710 <= n <= 739:
        return 'Musculoskeletal'
    if 800 <= n <= 999:
        return 'Injury'
    if 250 <= n < 251:
        return 'Diabetes'
    return 'Other'

diag = view.copy()
diag['diagnosis_group'] = diag['diag_1'].apply(diagnosis_group)
diag_data = diag.groupby('diagnosis_group').agg(encounters=('readmitted_30', 'count'),
    rate=('readmitted_30', 'mean')).reset_index()
diag_data['rate'] = diag_data['rate']*100
fig = px.treemap(diag_data,
path =['diagnosis_group'],values='encounters',
        color='rate', color_continuous_scale='RdYlGn_r',
                 labels={'rate': 'Readmission rate (%)'})
st.plotly_chart(fig, use_container_width=True)

st.write('5) Medications vs Hospital Stay')
bubble = view.groupby('num_medications').agg(
    encounters=('readmitted_30', 'count'),
    avg_stay=('time_in_hospital', 'mean'),
    rate=('readmitted_30', 'mean')).reset_index()
bubble['rate'] = bubble['rate'] * 100
bubble = bubble[bubble['encounters'] >= 200]
fig = px.scatter(bubble, x='num_medications', y='avg_stay',
                 size='encounters', color='rate',
                 labels={'num_medications': 'Number of medications',
                         'avg_stay': 'Average stay (days)',
                         'rate': 'Readmission rate (%)'})
st.plotly_chart(fig, use_container_width=True)

st.write('6) Age group x prior emergency visits')
heat = (em.groupby(['age', 'em_group'], observed=True)['readmitted_30']
        .mean() * 100).reset_index()
heat = heat.pivot(index='age', columns='em_group', values='readmitted_30')
fig = px.imshow(heat, text_auto='.0f', color_continuous_scale='Reds',
                labels=dict(x='Prior emergency visits', y='Age group',
                            color='Readmission rate (%)'))
st.plotly_chart(fig, use_container_width=True)

st.write('7) Stay days: readmitted vs not readmitted')
box_data = view.copy()
box_data['outcome'] = box_data['readmitted_30'].map(
    {1: 'Readmitted in 30 days', 0: 'Not readmitted'})
sample = box_data.sample(min(8000, len(box_data)), random_state=42)
fig = px.box(sample, x='outcome', y='time_in_hospital', color='outcome')
fig.update_layout(yaxis_title='Days in hospital', xaxis_title='')
st.plotly_chart(fig, use_container_width=True)

st.write('8) Patient risk segments')
seg = view.copy()
seg['segment'] = pd.cut(seg['number_inpatient'] + seg['number_emergency'],
                        bins=[-1, 0, 2, 100],
                        labels=['Low risk', 'Medium risk', 'High risk'])
seg_data = seg['segment'].value_counts().reindex(
    ['Low risk', 'Medium risk', 'High risk']).reset_index()
seg_data.columns = ['Risk segment', 'Encounters']
fig = px.funnel(seg_data, x='Encounters', y='Risk segment')
st.plotly_chart(fig, use_container_width=True)

st.info('Insight: High-risk patients are only 9,528, but 23.84% return '
        'in 30 days. Follow up this small group first.')
st.subheader('High-Risk Patients - Follow-up List')
st.write('Rule:prior inpatient + emergency visits together are 2 or more.')
high = ok[(ok['number_inpatient'] + ok['number_emergency'])>=2].copy()
high['risk_score'] = high['number_inpatient'] + high['number_emergency']
high = high.sort_values('risk_score', ascending=False)
c1,c2,c3 = st.columns(3)

c1.metric('High-risk patient found',f'{len(high):,}')

c2.metric('Their readmission rate', f"{high['readmitted_30'].mean() * 100:.2f}%")

c3.metric('All eligible patients rate', f"{ok['readmitted_30'].mean() * 100:.2f}%")

show = high[['patient_nbr','age','gender','time_in_hospital','number_inpatient','number_emergency','num_medications','risk_score']].head(20).copy()

show['patient_nbr'] = show['patient_nbr'].astype(str).str[:3] + '***'
st.dataframe(show)

st.download_button('Download follow-up list(CSV)', high.to_csv(index=False), file_name='high_risk_followup.csv')
st.info('The hospital care team will call patients on this list'
'on Day 2, Day 7 and Day 30 after discharge.')


st.subheader('Hospital CSV Upload')
st.write('Upload your hospital discharge file in the fixed template format.')
TEMPLATE_COLUMNS = ['patient_nbr', 'age', 'gender', 'time_in_hospital',
                    'number_inpatient', 'number_emergency',
                    'num_medications', 'discharge_disposition_id',
                    'readmitted_30']

def check_upload(up):
    missing =[c for c in TEMPLATE_COLUMNS if c not in up.columns]
    if missing: 
        return missing, up.iloc[0:0], up
    bad = (up[TEMPLATE_COLUMNS].isna().any(axis=1)
           | ~up['readmitted_30'].isin([0, 1])
           | (up['number_inpatient'] < 0)
           | (up['number_emergency'] < 0)
           | (up['time_in_hospital'] <= 0))
    return [], up[~bad], up[bad]

uploaded = st.file_uploader('Upload hospital CSV file', type=['csv'])

if uploaded is not None:
    up = pd.read_csv(uploaded)
    st.write('Rows in your file:', len(up))
    st.dataframe(up.head(10))

    missing, good, bad_rows = check_upload(up)

    if missing:
        st.error('Missing columns: ' + ', '.join(missing))
        st.write('Please use the fixed template columns:')
        st.write(TEMPLATE_COLUMNS)
    else:
        st.success(f'Good rows accepted: {len(good)}')
        if len(bad_rows) > 0:
            st.warning(f'Bad rows rejected: {len(bad_rows)}')
            st.dataframe(bad_rows)

        up_ok = good[~good['discharge_disposition_id'].isin([11,13,14,19,20,21])]

        up_high = up_ok[(up_ok['number_inpatient'] + up_ok['number_emergency'])>=2]

        c1, c2, c3 = st.columns(3)
        c1.metric('Eligible patients', f'{len(up_ok):,}')
        if len(up_ok) > 0:
            c2.metric('30-day readmission rate',
                      f"{up_ok['readmitted_30'].mean() * 100:.2f}%")
        c3.metric('High-risk patients', f'{len(up_high):,}')

def make_row(patient):
    row = pd.DataFrame([patient])
    row = pd.get_dummies(row, columns = [ "gender", "insulin", "change", "diabetesMed", "A1Cresult",
        "discharge_disposition_id", "admission_source_id",
        "diagnosis_group", "race", "max_glu_serum"])
    return row.reindex(columns=columns,fill_value=0)

def predict_risk(patient):
    probability = model.predict_proba(make_row(patient))[0][1]
    percent = round(probability *100,1)
    if percent < 10:
        band = "Low"
    elif percent < 20:
        band = "Medium"
    else:
        band = "High"
    return percent, band

st.subheader("AI Risk Checker")
st.write("Fill patient details. The model gives a risk probability.")
st.caption("Model ROC-AUC 0.67 (Lecture 15). Follow-up prioritisation "
           "tool only, not a clinical decision maker.")

age_group = st.selectbox("Age group",
                         ["[20-30)", "[30-40)", "[40-50)", "[50-60)",
                          "[60-70)", "[70-80)", "[80-90)", "[90-100)"],
                         index=5)

gender = st.selectbox("Gender", ["Female", "Male"])

stay = st.slider("Days in hospital",1,14,4)
medications = st.slider("Number of medications",1,40,16)
prior_inpatient = st.number_input("Prior inpatient visits (last year)",
                                  0, 10, 0)
prior_emergency = st.number_input("Prior emergency visits (last year)",
                                  0, 10, 0)
prior_outpatient = st.number_input("Prior outpatient visits (last year)",
                                   0, 10, 0)

diagnoses = st.slider("Number of diagnoses", 1,16,7)

admission = st.selectbox('Admission type',["Emergency", "Urgent", "Elective"])

insulin = st.selectbox("Insulin", ["No", "Steady", "Up", "Down"])

discharge = st.selectbox("Discharge to",
                         ["Home", "Rehab facility",
                          "Nursing facility", "Another hospital"])
diagnosis = st.selectbox("Main diagnosis group",
                         ["Circulatory", "Respiratory", "Diabetes",
                          "Digestive", "Genitourinary",
                          "Musculoskeletal", "Injury", "Other"])

if st.button("Check Risk"):
    admission_id = {"Emergency":1, "Urgent":2, "Elective":3}[admission]
    discharge_id = {"Home":1, "Rehab facility":22, "Nursing facility":3,"Another hospital":2}[discharge]

    patient = {
        "age_num": int(age_group[1:3]) + 5,
        "time_in_hospital": stay,
        "num_lab_procedures": 43,
        "num_procedures": 1,
        "num_medications": medications,
        "number_outpatient": prior_outpatient,
        "number_emergency": prior_emergency,
        "number_inpatient": prior_inpatient,
        "number_diagnoses": diagnoses,
        "admission_type_id": admission_id,
        "gender": gender,
        "insulin": insulin,
        "change": "No",
        "diabetesMed": "Yes",
        "A1Cresult": "Unknown",
        "discharge_disposition_id": str(discharge_id),
        "admission_source_id": "7",
        "diagnosis_group": diagnosis,
        "race": "Caucasian",
        "max_glu_serum": "Unknown",
    }
    percent, band = predict_risk(patient)
    st.metric("30-day readmission risk", f"{percent}%", band + " risk")
    if band == "High":
        st.error("High risk. Call this patient first: Day 2, 7 and 30.")
    elif band == "Medium":
        st.warning("Medium risk. Keep this patient in follow-up list.")
    else:
        st.success("Low risk. Normal discharge advice is enough.")

    st.caption("This score helps follow-up priority only."
               "It does not decide treatment.")

def make_insights(df):
    ok = df[~df["discharge_disposition_id"].isin([11,13,14,19,20,21])]

    def rate(part):
        return round(part["readmitted_30"].mean()*100,2)

    prior3 = ok[ok['number_inpatient']>=3]
    rehab = ok[ok["discharge_disposition_id"] == 22]
    home = ok[ok["discharge_disposition_id"] == 1]
    emergency = ok[ok["admission_type_id"] == 1]
    a1c_missing = int((df["A1Cresult"].isna()
                       | (df["A1Cresult"] == "Unknown")).sum())
    total_visits = ok["number_inpatient"] + ok["number_emergency"]
    high_tier = ok[total_visits >= 3]
    low_tier = ok[total_visits == 0]
    young = ok[ok["age"] == "[20-30)"]
    insulin_down = ok[ok["insulin"] == "Down"]

    return [
        f"Overall 30-day readmission is {rate(ok)}% "
        f"({len(ok):,} eligible patients).",
        f"Patients with 3 or more prior inpatient visits return "
        f"{rate(prior3)}% of the time ({len(prior3):,} patients). "
        f"Past visits are the strongest signal.",
        f"Rehab discharge patients return {rate(rehab)}%, "
        f"but home discharge patients return only {rate(home)}%.",
        f"Emergency admission patients return {rate(emergency)}%.",
        f"A1C result is missing for {a1c_missing:,} encounters. "
        f"Missing test data is a data quality problem.",
        f"High risk tier (3+ past visits) returns {rate(high_tier)}%, "
        f"low risk tier (0 past visits) returns {rate(low_tier)}%.",
        f"Age group 20-30 returns {rate(young)}%, "
        f"the highest of all age groups.",
        f"Insulin dose decreased (Down) patients return "
        f"{rate(insulin_down)}%. Watch medicine changes at discharge.",
    ]

st.subheader("AI Insights")
st.write("These insights are calculated live from the data.")
for line in make_insights(df):
    st.info(line)

QUESTIONS = {
    'What is the overall readmission rate?': """
        SELECT COUNT(*) AS eligible_patients,
               SUM(readmitted_30) AS returned_in_30_days,
               ROUND(AVG(readmitted_30) * 100, 2) AS rate_percent
        FROM encounters
        WHERE discharge_disposition_id NOT IN (11,13,14,19,20,21)""",
    'Which discharge place has the highest risk?': """
        SELECT CASE discharge_disposition_id WHEN 1 THEN 'Home'
               WHEN 3 THEN 'Nursing facility'
               WHEN 22 THEN 'Rehab facility' END AS discharge_to,
               COUNT(*) AS patients,
               ROUND(AVG(readmitted_30) * 100, 2) AS rate_percent
        FROM encounters WHERE discharge_disposition_id IN (1, 3, 22)
        GROUP BY discharge_to ORDER BY rate_percent DESC""",
    'How do prior inpatient visits affect risk?': """
        SELECT CASE WHEN number_inpatient = 0 THEN '0'
               WHEN number_inpatient <= 2 THEN '1-2'
               ELSE '3+' END AS prior_visits,
               COUNT(*) AS patients,
               ROUND(AVG(readmitted_30) * 100, 2) AS rate_percent
        FROM encounters
        WHERE discharge_disposition_id NOT IN (11,13,14,19,20,21)
        GROUP BY prior_visits ORDER BY rate_percent""",
    'Emergency or elective: who returns more?': """
        SELECT CASE admission_type_id WHEN 1 THEN 'Emergency'
               WHEN 2 THEN 'Urgent' WHEN 3 THEN 'Elective'
               END AS admission_type, COUNT(*) AS patients,
               ROUND(AVG(readmitted_30) * 100, 2) AS rate_percent
        FROM encounters WHERE admission_type_id IN (1, 2, 3)
          AND discharge_disposition_id NOT IN (11,13,14,19,20,21)
        GROUP BY admission_type ORDER BY rate_percent DESC""",
    'How many A1C results are missing?': """
        SELECT COUNT(*) AS a1c_missing FROM encounters
        WHERE A1Cresult IS NULL OR A1Cresult = 'Unknown'""",
}

BLOCKED = ['DROP', 'DELETE', 'UPDATE', 'INSERT', 'ALTER', 'CREATE']

def is_safe(sql):
    cleaned = sql.strip().upper()
    if not cleaned.startswith('SELECT'):
        return False
    return not any(word in cleaned for word in BLOCKED)

def run_sql(sql):
    conn = sqlite3.connect(':memory:')
    df.to_sql('encounters', conn, index = False)
    result = pd.read_sql_query(sql, conn)
    conn.close()
    return result

def show_result(sql):
    st.code(sql.strip(), language='sql')
    if not is_safe(sql):
        st.error('Blocked. Only SELECT queries are allowed.')
        return
    try:
        result = run_sql(sql)
    except Exception:
        st.error('That SQL did not run. Check it and try again')
    st.dataframe(result)
    if len(result) > 1:  # group answer, so draw a simple chart
        fig = px.bar(result, x=result.columns[0],
                     y=result.columns[-1], text_auto=True)
        st.plotly_chart(fig, use_container_width=True)

st.subheader('Ask AI')
st.write('Pick a question in English. We show the SQL, then the answer.')
question = st.selectbox('Your question', list(QUESTIONS.keys()))
if st.button('Ask'):
    show_result(QUESTIONS[question])
st.write('Try your own SQL. Only SELECT will run.')
custom_sql = st.text_area('Your SQL',
                          'SELECT COUNT(*) AS total FROM encounters')
if st.button('Run my SQL'):
    show_result(custom_sql)
st.caption('Preset questions today. A live LLM that writes SQL from '
           'any English question is the next step, not built yet.')