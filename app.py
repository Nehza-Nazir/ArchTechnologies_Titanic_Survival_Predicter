"""
Task 1: Titanic Survival Classification - Streamlit App
Arch Technologies | Data Science Internship Month 1
"""
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib; matplotlib.use('Agg')
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Titanic Survival Classifier",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #0a0e1a; }
    .stApp { background-color: #0a0e1a; color: #e0e6f0; }
    h1, h2, h3 { color: #54a0ff !important; }
    .metric-card {
        background: linear-gradient(135deg, #1e3a5f, #0d2137);
        border: 1px solid #2e86de;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin: 8px 0;
    }
    .metric-val { font-size: 2em; font-weight: bold; color: #54a0ff; }
    .metric-label { color: #8899aa; font-size: 0.9em; margin-top: 4px; }
    .stButton > button {
        background: linear-gradient(135deg, #1e3a5f, #2e86de);
        color: white; border: none; border-radius: 8px;
        padding: 10px 25px; font-size: 1em; font-weight: bold;
        width: 100%; cursor: pointer;
    }
    .prediction-box {
        background: linear-gradient(135deg, #1a3a1a, #0d2a0d);
        border: 2px solid #00b894;
        border-radius: 12px; padding: 24px; text-align: center;
    }
    .prediction-death {
        background: linear-gradient(135deg, #3a1a1a, #2a0d0d);
        border: 2px solid #d63031;
        border-radius: 12px; padding: 24px; text-align: center;
    }
    .section-header {
        background: linear-gradient(90deg, #1e3a5f, transparent);
        padding: 10px 20px; border-left: 4px solid #2e86de;
        border-radius: 4px; margin: 20px 0 10px;
    }
    div[data-testid="stSidebar"] { background-color: #0d1f33; }
    .stSelectbox label, .stSlider label, .stRadio label { color: #c0d0e0 !important; }
</style>
""", unsafe_allow_html=True)

PALETTE = ['#1e3a5f','#2e86de','#54a0ff','#a29bfe','#fd79a8','#6c5ce7']

# ── Data Loader ──────────────────────────────────────────────────────────────
@st.cache_data
def load_and_process():
    df = pd.read_csv('Titanic_dataset.csv')
    d = df.copy()
    d['Deck'] = d['Cabin'].apply(lambda x: str(x)[0] if pd.notnull(x) else 'Unknown')
    d = d.drop(columns=['Cabin','Name','Ticket','PassengerId'])
    age_fill = d.groupby(['Pclass','Sex'])['Age'].transform('median')
    d['Age'] = d['Age'].fillna(age_fill).fillna(d['Age'].median())
    d['Fare'] = d['Fare'].fillna(d['Fare'].median())
    d['Embarked'] = d['Embarked'].fillna(d['Embarked'].mode()[0])
    d['FamilySize'] = d['SibSp'] + d['Parch'] + 1
    d['IsAlone'] = (d['FamilySize'] == 1).astype(int)
    d['FarePerPerson'] = (d['Fare'] / d['FamilySize']).round(2)
    d['AgeGroup'] = pd.cut(d['Age'], bins=[0,12,18,35,60,100], labels=['Child','Teen','Adult','Middle','Senior'])
    le = LabelEncoder()
    for col in ['Sex','Embarked','Deck','AgeGroup']:
        d[col] = le.fit_transform(d[col].astype(str))
    return df, d

@st.cache_resource
def train_models(d):
    FEATURES = ['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked','FamilySize','IsAlone','AgeGroup']
    X = d[FEATURES].values.astype(float)
    y = d['Survived'].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    Xtr,Xte,ytr,yte = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=500),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42)
    }
    results = {}
    for nm, mdl in models.items():
        mdl.fit(Xtr, ytr)
        yp = mdl.predict(Xte)
        results[nm] = {'model':mdl,'accuracy':accuracy_score(yte,yp),
                       'cv':cross_val_score(mdl,Xs,y,cv=5).mean(),'pred':yp,'y_test':yte,'X_test':Xte}
    return results, scaler, FEATURES

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("##  Titanic Classifier")
    st.markdown("---")
    st.markdown("**Navigation**")
    page = st.radio("", [" Overview", " EDA & Visualizations", " Model Training", " Predict Survival"])
    st.markdown("---")
    st.markdown("**Dataset Info**")
    st.info("418 passengers · 12 features · Binary classification")
   

# ── Load data ──────────────────────────────────────────────────────────────
df, d = load_and_process()

# ── PAGES ──────────────────────────────────────────────────────────────────
page_key = page.split(" ", 1)[1]

if page_key == "Overview":
    st.markdown("#  Titanic Survival Classification")
    st.markdown("#### Predicting passenger survival using machine learning")
    st.markdown("---")

    c1,c2,c3,c4 = st.columns(4)
    total = len(df); survived = df['Survived'].sum(); notsurvived = total-survived
    for col, val, lbl in zip([c1,c2,c3,c4],
                              [total, survived, notsurvived, f"{survived/total*100:.1f}%"],
                              ["Total Passengers","Survived","Not Survived","Survival Rate"]):
        col.markdown(f"""<div class='metric-card'><div class='metric-val'>{val}</div>
        <div class='metric-label'>{lbl}</div></div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("###  Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)
    st.markdown("###  Dataset Statistics")
    st.dataframe(df.describe(), use_container_width=True)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Missing Values Analysis**")
        null_df = pd.DataFrame({'Column':df.columns,'Missing':df.isnull().sum(),
                                'Missing %':(df.isnull().sum()/len(df)*100).round(2)})
        st.dataframe(null_df[null_df['Missing']>0], use_container_width=True)
    with col2:
        st.markdown("**Cleaned Dataset Shape**")
        st.dataframe(d.head(5), use_container_width=True)

elif page_key == "EDA & Visualizations":
    st.markdown("#  Exploratory Data Analysis")
    st.markdown("---")

    # Survival distribution
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7,4))
        fig.patch.set_facecolor('#0d1f33')
        ax.set_facecolor('#0d1f33')
        cnt = d['Survived'].value_counts()
        bars = ax.bar(['Not Survived','Survived'], cnt.values, color=[PALETTE[0],PALETTE[2]], width=0.5, edgecolor='white')
        for b,v in zip(bars,cnt.values):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+2, f'{v}', ha='center', color='white', fontsize=12, fontweight='bold')
        ax.set_title("Survival Count", color='white', fontweight='bold')
        ax.tick_params(colors='white'); ax.spines['bottom'].set_color('#2e86de')
        for spine in ['top','right','left']: ax.spines[spine].set_visible(False)
        ax.yaxis.label.set_color('white'); ax.set_ylabel("Count", color='white')
        st.pyplot(fig); plt.close()
    with col2:
        fig, ax = plt.subplots(figsize=(7,4))
        fig.patch.set_facecolor('#0d1f33')
        cnt = d['Survived'].value_counts()
        ax.pie(cnt.values, labels=['Not Survived','Survived'], colors=[PALETTE[0],PALETTE[2]],
               autopct='%1.1f%%', startangle=90, textprops={'color':'white','fontsize':12})
        ax.set_title("Survival Rate", color='white', fontweight='bold')
        st.pyplot(fig); plt.close()

    st.markdown("---")

    # Gender & Class
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        gen = df.groupby(['Sex','Survived']).size().unstack(fill_value=0)
        gen.index=['Female','Male']; gen.columns=['Not Survived','Survived']
        gen.plot(kind='bar', ax=ax, color=[PALETTE[0],PALETTE[2]], edgecolor='white', width=0.6)
        ax.set_title("Survival by Gender", color='white', fontweight='bold')
        ax.tick_params(colors='white', axis='both'); ax.set_xlabel(""); ax.set_ylabel("Count", color='white')
        ax.legend(facecolor='#0d1f33', labelcolor='white')
        for spine in ['top','right']: ax.spines[spine].set_visible(False)
        for spine in ['bottom','left']: ax.spines[spine].set_color('#2e86de')
        st.pyplot(fig); plt.close()
    with col2:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        pcl = df.groupby(['Pclass','Survived']).size().unstack(fill_value=0)
        pcl.columns=['Not Survived','Survived']; pcl.index=['1st Class','2nd Class','3rd Class']
        pcl.plot(kind='bar', ax=ax, color=[PALETTE[0],PALETTE[2]], edgecolor='white', width=0.6)
        ax.set_title("Survival by Class", color='white', fontweight='bold')
        ax.tick_params(colors='white'); ax.set_xlabel(""); ax.set_ylabel("Count", color='white')
        ax.legend(facecolor='#0d1f33', labelcolor='white')
        for spine in ['top','right']: ax.spines[spine].set_visible(False)
        st.pyplot(fig); plt.close()

    st.markdown("---")

    # Age + Fare histograms
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        for s,lbl,c in zip([0,1],['Not Survived','Survived'],[PALETTE[0],PALETTE[2]]):
            ax.hist(d[d['Survived']==s]['Age'], bins=20, alpha=0.75, color=c, label=lbl, edgecolor='white')
        ax.set_title("Age Distribution", color='white', fontweight='bold')
        ax.set_xlabel("Age", color='white'); ax.set_ylabel("Count", color='white')
        ax.tick_params(colors='white'); ax.legend(facecolor='#0d1f33', labelcolor='white')
        st.pyplot(fig); plt.close()
    with col2:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        for s,lbl,c in zip([0,1],['Not Survived','Survived'],[PALETTE[0],PALETTE[2]]):
            ax.hist(d[d['Survived']==s]['Fare'].clip(0,200), bins=20, alpha=0.75, color=c, label=lbl, edgecolor='white')
        ax.set_title("Fare Distribution (capped 200)", color='white', fontweight='bold')
        ax.set_xlabel("Fare ($)", color='white'); ax.set_ylabel("Count", color='white')
        ax.tick_params(colors='white'); ax.legend(facecolor='#0d1f33', labelcolor='white')
        st.pyplot(fig); plt.close()

    st.markdown("---")

    # Correlation heatmap
    st.markdown("###  Correlation Heatmap")
    VIZ = ['Survived','Pclass','Sex','Age','SibSp','Parch','Fare','FamilySize','IsAlone']
    fig, ax = plt.subplots(figsize=(10,7)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
    corr = d[VIZ].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax,
                linewidths=0.5, annot_kws={'size':10,'color':'white'})
    ax.set_title("Feature Correlation Matrix", color='white', fontweight='bold')
    ax.tick_params(colors='white')
    st.pyplot(fig, use_container_width=True); plt.close()

    st.markdown("---")

    # Family size
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        fam = d.groupby('FamilySize')['Survived'].mean()
        ax.bar(fam.index, fam.values, color=PALETTE[1], edgecolor='white', width=0.7)
        ax.axhline(d['Survived'].mean(), color='red', linestyle='--', linewidth=1.5, label=f'Mean')
        ax.set_title("Survival Rate by Family Size", color='white', fontweight='bold')
        ax.set_xlabel("Family Size", color='white'); ax.set_ylabel("Rate", color='white')
        ax.tick_params(colors='white'); ax.legend(facecolor='#0d1f33', labelcolor='white')
        st.pyplot(fig); plt.close()
    with col2:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        emb_map = {'C':'Cherbourg','Q':'Queenstown','S':'Southampton'}
        emb = df.groupby('Embarked')['Survived'].value_counts(normalize=True).unstack(fill_value=0)
        emb.index = [emb_map.get(i,i) for i in emb.index]; emb.columns=['Not Survived','Survived']
        emb.plot(kind='bar', ax=ax, color=[PALETTE[0],PALETTE[2]], edgecolor='white', width=0.6)
        ax.set_title("Survival by Embarkation", color='white', fontweight='bold')
        ax.tick_params(colors='white'); ax.set_xlabel(""); ax.set_ylabel("Proportion", color='white')
        ax.legend(facecolor='#0d1f33', labelcolor='white')
        st.pyplot(fig); plt.close()

elif page_key == "Model Training":
    st.markdown("#  Model Training & Evaluation")
    st.markdown("---")

    with st.spinner("Training models..."):
        results, scaler, FEATURES = train_models(d)

    best = max(results, key=lambda k: results[k]['accuracy'])

    # Metrics
    cols = st.columns(3)
    for col, (nm, res) in zip(cols, results.items()):
        col.markdown(f"""<div class='metric-card'>
        <div style='color:#a0b4c8;font-size:0.85em;margin-bottom:8px'>{nm}</div>
        <div class='metric-val'>{res['accuracy']*100:.1f}%</div>
        <div class='metric-label'>Test Accuracy</div>
        <div style='color:#54a0ff;margin-top:8px'>CV: {res['cv']*100:.1f}%</div>
        </div>""", unsafe_allow_html=True)

    st.markdown(f"###  Best Model: **{best}** (Accuracy: {results[best]['accuracy']*100:.2f}%)")
    st.markdown("---")

    # Comparison bar chart
    col1, col2 = st.columns(2)
    with col1:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        nms=list(results.keys()); accs=[results[n]['accuracy'] for n in nms]; cvs=[results[n]['cv'] for n in nms]
        x=np.arange(len(nms)); w=0.35
        ax.bar(x-w/2, accs, w, label='Test Accuracy', color=PALETTE[1], edgecolor='white')
        ax.bar(x+w/2, cvs, w, label='CV Score', color=PALETTE[3], edgecolor='white')
        ax.set_xticks(x); ax.set_xticklabels(nms, rotation=15, ha='right', color='white')
        ax.set_ylim(0, 1.1); ax.legend(facecolor='#0d1f33', labelcolor='white')
        ax.set_title("Accuracy Comparison", color='white', fontweight='bold')
        ax.tick_params(colors='white')
        for i,(a,c) in enumerate(zip(accs,cvs)):
            ax.text(i-w/2, a+0.01, f'{a:.3f}', ha='center', color='white', fontsize=9)
            ax.text(i+w/2, c+0.01, f'{c:.3f}', ha='center', color='white', fontsize=9)
        st.pyplot(fig); plt.close()
    with col2:
        fig, ax = plt.subplots(figsize=(7,4)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
        cm = confusion_matrix(results[best]['y_test'], results[best]['pred'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, linewidths=2, linecolor='#0d1f33',
                    xticklabels=['Not Survived','Survived'], yticklabels=['Not Survived','Survived'],
                    annot_kws={'size':14,'weight':'bold'})
        ax.set_title(f"Confusion Matrix — {best}", color='white', fontweight='bold')
        ax.set_ylabel("Actual", color='white'); ax.set_xlabel("Predicted", color='white')
        ax.tick_params(colors='white')
        st.pyplot(fig); plt.close()

    # ROC curves
    st.markdown("###  ROC Curves")
    fig, ax = plt.subplots(figsize=(10,5)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
    for i,(nm,res) in enumerate(results.items()):
        prob = res['model'].predict_proba(res['X_test'])[:,1]
        fpr,tpr,_ = roc_curve(res['y_test'], prob)
        ax.plot(fpr, tpr, color=PALETTE[i], lw=2.5, label=f'{nm} (AUC={auc(fpr,tpr):.3f})')
    ax.plot([0,1],[0,1],'w--',lw=1,alpha=0.5)
    ax.set_xlabel("FPR", color='white'); ax.set_ylabel("TPR", color='white')
    ax.set_title("ROC Curves", color='white', fontweight='bold')
    ax.legend(facecolor='#0d1f33', labelcolor='white'); ax.grid(True,alpha=0.2)
    ax.tick_params(colors='white')
    st.pyplot(fig, use_container_width=True); plt.close()

    # Feature importance
    st.markdown("###  Feature Importance")
    fi_model = results.get('Random Forest') or results.get('Gradient Boosting')
    fi_name = 'Random Forest' if 'Random Forest' in results else 'Gradient Boosting'
    fi = pd.DataFrame({'Feature':FEATURES,'Importance':results[fi_name]['model'].feature_importances_}).sort_values('Importance')
    fig, ax = plt.subplots(figsize=(10,5)); fig.patch.set_facecolor('#0d1f33'); ax.set_facecolor('#0d1f33')
    colors = [PALETTE[1] if v > fi['Importance'].median() else PALETTE[3] for v in fi['Importance']]
    ax.barh(fi['Feature'], fi['Importance'], color=colors, edgecolor='white', height=0.65)
    ax.set_title(f"Feature Importance — {fi_name}", color='white', fontweight='bold')
    ax.set_xlabel("Importance", color='white'); ax.tick_params(colors='white')
    st.pyplot(fig, use_container_width=True); plt.close()

    # Classification report
    st.markdown("###  Classification Report")
    report = classification_report(results[best]['y_test'], results[best]['pred'],
                                   target_names=['Not Survived','Survived'], output_dict=True)
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

elif page_key == "Predict Survival":
    st.markdown("#  Predict Your Survival")
    st.markdown("Enter passenger details to predict survival probability")
    st.markdown("---")

    results, scaler, FEATURES = train_models(d)
    best = max(results, key=lambda k: results[k]['accuracy'])
    model = results[best]['model']

    col1, col2, col3 = st.columns(3)
    with col1:
        pclass = st.selectbox("Passenger Class", [1, 2, 3], format_func=lambda x: f"{x}st Class" if x==1 else f"{x}nd Class" if x==2 else "3rd Class")
        sex = st.selectbox("Gender", ["male", "female"])
        age = st.slider("Age", 1, 80, 28)
    with col2:
        sibsp = st.slider("Siblings/Spouse aboard", 0, 8, 0)
        parch = st.slider("Parents/Children aboard", 0, 6, 0)
        fare = st.slider("Fare paid ($)", 0, 520, 32)
    with col3:
        embarked = st.selectbox("Port of Embarkation", ["S (Southampton)", "C (Cherbourg)", "Q (Queenstown)"])
        st.markdown("")
        st.markdown("")

    embarked_val = {"S (Southampton)": 2, "C (Cherbourg)": 0, "Q (Queenstown)": 1}[embarked]
    sex_val = 1 if sex == "male" else 0
    family_size = sibsp + parch + 1
    is_alone = int(family_size == 1)
    age_group = 0 if age<=12 else 1 if age<=18 else 2 if age<=35 else 3 if age<=60 else 4

    if st.button(" Predict Survival"):
        inp = np.array([[pclass, sex_val, age, sibsp, parch, fare,
                         embarked_val, family_size, is_alone, age_group]])
        inp_s = scaler.transform(inp)
        pred = model.predict(inp_s)[0]
        prob = model.predict_proba(inp_s)[0]

        st.markdown("---")
        st.markdown("###  Prediction Result")

        if pred == 1:
            st.markdown(f"""<div class='prediction-box'>
            <h2 style='color:#00b894'> SURVIVED</h2>
            <p style='font-size:1.2em;color:#e0e0e0'>This passenger would likely have <strong>survived</strong> the Titanic disaster.</p>
            <div style='font-size:1.5em;color:#00b894;margin-top:12px'>
                Survival Probability: <strong>{prob[1]*100:.1f}%</strong>
            </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""<div class='prediction-death'>
            <h2 style='color:#d63031'> DID NOT SURVIVE</h2>
            <p style='font-size:1.2em;color:#e0e0e0'>This passenger would likely <strong>not have survived</strong> the Titanic disaster.</p>
            <div style='font-size:1.5em;color:#d63031;margin-top:12px'>
                Survival Probability: <strong>{prob[1]*100:.1f}%</strong>
            </div>
            </div>""", unsafe_allow_html=True)

        st.markdown("")
        c1,c2 = st.columns(2)
        c1.metric("Survival Probability", f"{prob[1]*100:.1f}%")
        c2.metric("Model Used", best)

        st.markdown("**Passenger Summary**")
        summary = {"Class": f"{pclass}{'st' if pclass==1 else 'nd' if pclass==2 else 'rd'}", "Gender": sex.capitalize(),
                   "Age": age, "Fare": f"${fare}", "Family Size": family_size, "Alone": "Yes" if is_alone else "No"}
        st.dataframe(pd.DataFrame([summary]), use_container_width=True)

# ── Footer ──
st.markdown("---")

