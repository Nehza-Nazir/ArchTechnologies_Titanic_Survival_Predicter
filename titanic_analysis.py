"""Task 1: Titanic Survival Classification - Arch Technologies Internship"""
import pandas as pd
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
import warnings, json, pickle
warnings.filterwarnings('ignore')

PALETTE = ['#1e3a5f','#2e86de','#54a0ff','#a29bfe','#fd79a8','#6c5ce7']
sns.set_style("whitegrid")
plt.rcParams.update({'font.family':'sans-serif','figure.facecolor':'white','axes.facecolor':'#f8f9fa'})
OUT = "/home/claude/report_assets"

# ── 1. LOAD & EXPLORE ──
df = pd.read_csv('/mnt/user-data/uploads/Titanic_dataset.csv')
print("="*55); print("TASK 1: TITANIC SURVIVAL CLASSIFICATION"); print("="*55)
print(f"\nShape: {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nBasic Stats:\n{df.describe()}")
print(f"\nMissing Values:\n{df.isnull().sum()}")

# ── 2. MISSING VIZ ──
fig, ax = plt.subplots(figsize=(12,4))
im = ax.imshow(df.isnull().T, aspect='auto', cmap='Blues_r')
ax.set_yticks(range(len(df.columns))); ax.set_yticklabels(df.columns, fontsize=10)
ax.set_xlabel("Passenger Index", fontsize=11)
ax.set_title("Missing Values Heatmap - Titanic Dataset", fontsize=14, fontweight='bold')
plt.colorbar(im, ax=ax); plt.tight_layout()
plt.savefig(f"{OUT}/t1_missing.png", dpi=150, bbox_inches='tight'); plt.close()
print("\nSaved: missing heatmap")

# ── 3. CLEANING & PREPROCESSING ──
d = df.copy()
d['Deck'] = d['Cabin'].apply(lambda x: str(x)[0] if pd.notnull(x) else 'Unknown')
d = d.drop(columns=['Cabin','Name','Ticket','PassengerId'])

# Fill Age: median by Pclass+Sex group, then global median
age_fill = d.groupby(['Pclass','Sex'])['Age'].transform('median')
d['Age'] = d['Age'].fillna(age_fill).fillna(d['Age'].median())

# Fill Fare with median, Embarked with mode
d['Fare'] = d['Fare'].fillna(d['Fare'].median())
d['Embarked'] = d['Embarked'].fillna(d['Embarked'].mode()[0])

# Feature engineering
d['FamilySize'] = d['SibSp'] + d['Parch'] + 1
d['IsAlone'] = (d['FamilySize'] == 1).astype(int)
d['FarePerPerson'] = (d['Fare'] / d['FamilySize']).round(2)
d['AgeGroup'] = pd.cut(d['Age'], bins=[0,12,18,35,60,100], labels=['Child','Teen','Adult','Middle','Senior'])

# Encode categoricals
le = LabelEncoder()
for col in ['Sex','Embarked','Deck','AgeGroup']:
    d[col] = le.fit_transform(d[col].astype(str))

print(f"\nNulls after cleaning:\n{d.isnull().sum()}")
print(f"\nCleaned shape: {d.shape}")
print(f"New features: FamilySize, IsAlone, FarePerPerson, AgeGroup, Deck")

# ── 4. EDA VISUALIZATIONS ──

# A) Survival count + pie
fig, axes = plt.subplots(1,2,figsize=(13,5))
fig.suptitle("Titanic Survival Overview", fontsize=15, fontweight='bold')
cnt = d['Survived'].value_counts()
bars = axes[0].bar(['Not Survived','Survived'], cnt.values, color=[PALETTE[0],PALETTE[1]], width=0.5, edgecolor='white', linewidth=1.5)
for b,v in zip(bars,cnt.values):
    axes[0].text(b.get_x()+b.get_width()/2, b.get_height()+3, f'{v}\n({v/len(d)*100:.1f}%)', ha='center', fontsize=12)
axes[0].set_title("Survival Count", fontsize=13, fontweight='bold'); axes[0].set_ylabel("Count")
axes[0].set_ylim(0, cnt.max()*1.3)
axes[1].pie(cnt.values, labels=['Not Survived','Survived'], colors=[PALETTE[0],PALETTE[1]],
            autopct='%1.1f%%', startangle=90, explode=(0.05,0.05), textprops={'fontsize':12})
axes[1].set_title("Survival Distribution", fontsize=13, fontweight='bold')
plt.tight_layout(); plt.savefig(f"{OUT}/t1_survival.png", dpi=150, bbox_inches='tight'); plt.close()

# B) Survival by Gender & Class
fig, axes = plt.subplots(1,2,figsize=(13,5))
fig.suptitle("Survival by Gender & Passenger Class", fontsize=15, fontweight='bold')
gen = df.groupby(['Sex','Survived']).size().unstack(fill_value=0)
gen.index=['Female','Male']; gen.columns=['Not Survived','Survived']
gen.plot(kind='bar', ax=axes[0], color=[PALETTE[0],PALETTE[2]], edgecolor='white', width=0.6)
axes[0].set_title("By Gender", fontsize=13, fontweight='bold')
axes[0].tick_params(axis='x',rotation=0); axes[0].set_xlabel("Gender"); axes[0].set_ylabel("Count")
for container in axes[0].containers:
    axes[0].bar_label(container, fontsize=9)
pcl = df.groupby(['Pclass','Survived']).size().unstack(fill_value=0)
pcl.columns=['Not Survived','Survived']; pcl.index=['1st Class','2nd Class','3rd Class']
pcl.plot(kind='bar', ax=axes[1], color=[PALETTE[0],PALETTE[2]], edgecolor='white', width=0.6)
axes[1].set_title("By Passenger Class", fontsize=13, fontweight='bold')
axes[1].tick_params(axis='x',rotation=0); axes[1].set_xlabel("Class"); axes[1].set_ylabel("Count")
for container in axes[1].containers:
    axes[1].bar_label(container, fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/t1_gender_class.png", dpi=150, bbox_inches='tight'); plt.close()

# C) Age + Fare distribution
fig, axes = plt.subplots(1,2,figsize=(13,5))
fig.suptitle("Age & Fare Distribution by Survival", fontsize=15, fontweight='bold')
for s,lbl,c in zip([0,1],['Not Survived','Survived'],[PALETTE[0],PALETTE[2]]):
    axes[0].hist(d[d['Survived']==s]['Age'], bins=25, alpha=0.75, color=c, label=lbl, edgecolor='white')
    axes[1].hist(d[d['Survived']==s]['Fare'].clip(0,200), bins=25, alpha=0.75, color=c, label=lbl, edgecolor='white')
axes[0].set_title("Age Distribution", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Age"); axes[0].set_ylabel("Count"); axes[0].legend()
axes[1].set_title("Fare Distribution (capped at 200)", fontsize=13, fontweight='bold')
axes[1].set_xlabel("Fare ($)"); axes[1].set_ylabel("Count"); axes[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/t1_age_fare.png", dpi=150, bbox_inches='tight'); plt.close()

# D) Correlation heatmap
VIZ_COLS = ['Survived','Pclass','Sex','Age','SibSp','Parch','Fare','Embarked','FamilySize','IsAlone']
fig, ax = plt.subplots(figsize=(11,8))
corr = d[VIZ_COLS].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            ax=ax, linewidths=0.5, cbar_kws={"shrink":0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout(); plt.savefig(f"{OUT}/t1_heatmap.png", dpi=150, bbox_inches='tight'); plt.close()

# E) Family size survival rate + boxplot Fare by Class
fig, axes = plt.subplots(1,2,figsize=(13,5))
fig.suptitle("Family Size & Fare Analysis", fontsize=15, fontweight='bold')
fam = d.groupby('FamilySize')['Survived'].mean()
axes[0].bar(fam.index, fam.values, color=PALETTE[1], edgecolor='white', width=0.7)
axes[0].axhline(d['Survived'].mean(), color='red', linestyle='--', linewidth=1.5, alpha=0.8, label=f'Mean ({d["Survived"].mean():.2f})')
axes[0].set_title("Survival Rate by Family Size", fontsize=13, fontweight='bold')
axes[0].set_xlabel("Family Size"); axes[0].set_ylabel("Survival Rate"); axes[0].legend()
for i,(sz,rate) in enumerate(fam.items()):
    axes[0].text(sz, rate+0.01, f'{rate:.2f}', ha='center', fontsize=9)
df.boxplot(column='Fare', by='Pclass', ax=axes[1], patch_artist=True,
           boxprops=dict(facecolor=PALETTE[2], alpha=0.7),
           medianprops=dict(color='red', linewidth=2))
axes[1].set_title("Fare Distribution by Class", fontsize=13, fontweight='bold')
axes[1].set_xlabel("Passenger Class"); axes[1].set_ylabel("Fare ($)")
plt.suptitle(""); axes[1].set_xticklabels(['1st Class','2nd Class','3rd Class'])
plt.tight_layout(); plt.savefig(f"{OUT}/t1_family_fare.png", dpi=150, bbox_inches='tight'); plt.close()

# F) Embarkation + Age Group survival
fig, axes = plt.subplots(1,2,figsize=(13,5))
fig.suptitle("Embarkation & Age Group Analysis", fontsize=15, fontweight='bold')
emb = df.groupby('Embarked')['Survived'].value_counts(normalize=True).unstack(fill_value=0)
emb.index = [{'C':'Cherbourg','Q':'Queenstown','S':'Southampton'}.get(i,i) for i in emb.index]
emb.columns=['Not Survived','Survived']
emb.plot(kind='bar', ax=axes[0], color=[PALETTE[0],PALETTE[2]], edgecolor='white', width=0.6)
axes[0].set_title("Survival Rate by Embarkation", fontsize=13, fontweight='bold')
axes[0].tick_params(axis='x',rotation=15); axes[0].set_ylabel("Proportion")
ag = d.groupby('AgeGroup')['Survived'].mean().sort_values(ascending=False)
axes[1].bar(range(len(ag)), ag.values, color=PALETTE[3], edgecolor='white', width=0.6)
axes[1].set_xticks(range(len(ag))); axes[1].set_xticklabels(ag.index, rotation=15)
axes[1].set_title("Survival Rate by Age Group", fontsize=13, fontweight='bold')
axes[1].set_ylabel("Survival Rate")
axes[1].axhline(d['Survived'].mean(), color='red', linestyle='--', alpha=0.7, label='Overall Mean')
axes[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/t1_emb_age.png", dpi=150, bbox_inches='tight'); plt.close()
print("All 6 charts saved!")

# ── 5. MODEL TRAINING ──
FEATURES = ['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked','FamilySize','IsAlone','AgeGroup']
X = d[FEATURES].values.astype(float)
y = d['Survived'].values
scaler = StandardScaler()
Xs = scaler.fit_transform(X)
Xtr,Xte,ytr,yte = train_test_split(Xs, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=500),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, min_samples_split=5),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42)
}
results = {}
for nm, mdl in models.items():
    mdl.fit(Xtr, ytr)
    yp = mdl.predict(Xte)
    acc = accuracy_score(yte, yp)
    cv = cross_val_score(mdl, Xs, y, cv=5).mean()
    results[nm] = {'model':mdl,'accuracy':acc,'cv':cv,'pred':yp}
    print(f"{nm}: Test Acc={acc:.4f}  5-Fold CV={cv:.4f}")

best = max(results, key=lambda k: results[k]['accuracy'])
print(f"\nBest Model: {best}")
print(f"\nClassification Report:\n{classification_report(yte, results[best]['pred'])}")

# ── 6. EVALUATION CHARTS ──
# G) Accuracy comparison + Confusion matrix
fig, axes = plt.subplots(1,2,figsize=(13,5))
fig.suptitle("Model Performance Evaluation", fontsize=15, fontweight='bold')
nms=list(results.keys()); accs=[results[n]['accuracy'] for n in nms]; cvs=[results[n]['cv'] for n in nms]
x=np.arange(len(nms)); w=0.35
b1=axes[0].bar(x-w/2, accs, w, label='Test Accuracy', color=PALETTE[1], edgecolor='white')
b2=axes[0].bar(x+w/2, cvs, w, label='CV Score (5-fold)', color=PALETTE[3], edgecolor='white')
axes[0].set_xticks(x); axes[0].set_xticklabels(nms, rotation=12, ha='right')
axes[0].set_ylim(0,1.1); axes[0].legend(); axes[0].set_title("Accuracy Comparison")
axes[0].set_ylabel("Score")
for i,(a,c) in enumerate(zip(accs,cvs)):
    axes[0].text(i-w/2, a+0.01, f'{a:.3f}', ha='center', fontsize=9, fontweight='bold')
    axes[0].text(i+w/2, c+0.01, f'{c:.3f}', ha='center', fontsize=9, fontweight='bold')
cm = confusion_matrix(yte, results[best]['pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1], linewidths=2, linecolor='white',
            xticklabels=['Not Survived','Survived'], yticklabels=['Not Survived','Survived'],
            cbar_kws={'shrink':0.8}, annot_kws={'size':14,'weight':'bold'})
axes[1].set_title(f"Confusion Matrix — {best}", fontsize=12, fontweight='bold')
axes[1].set_ylabel("Actual"); axes[1].set_xlabel("Predicted")
plt.tight_layout(); plt.savefig(f"{OUT}/t1_eval.png", dpi=150, bbox_inches='tight'); plt.close()

# H) ROC Curves
fig, ax = plt.subplots(figsize=(8,6))
for i,(nm,res) in enumerate(results.items()):
    prob = res['model'].predict_proba(Xte)[:,1]
    fpr,tpr,_ = roc_curve(yte, prob)
    ax.plot(fpr, tpr, color=PALETTE[i], lw=2.5, label=f'{nm} (AUC = {auc(fpr,tpr):.3f})')
ax.plot([0,1],[0,1],'k--',lw=1,alpha=0.5,label='Random Classifier')
ax.set_xlabel("False Positive Rate", fontsize=12); ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves — All Models", fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=11); ax.grid(True,alpha=0.3)
ax.fill_between([0,1],[0,1], alpha=0.05, color='gray')
plt.tight_layout(); plt.savefig(f"{OUT}/t1_roc.png", dpi=150, bbox_inches='tight'); plt.close()

# I) Feature Importance (use RF or GB)
best_tree = results.get('Random Forest') or results.get('Gradient Boosting')
best_tree_name = 'Random Forest' if 'Random Forest' in results else 'Gradient Boosting'
fi = pd.DataFrame({'Feature':FEATURES,'Importance':results[best_tree_name]['model'].feature_importances_}).sort_values('Importance')
fig, ax = plt.subplots(figsize=(9,6))
colors = [PALETTE[1] if v > fi['Importance'].median() else PALETTE[4] for v in fi['Importance']]
bars = ax.barh(fi['Feature'], fi['Importance'], color=colors, edgecolor='white', height=0.65)
ax.set_title(f"Feature Importance — {best_tree_name}", fontsize=14, fontweight='bold')
ax.set_xlabel("Importance Score", fontsize=12)
ax.axvline(fi['Importance'].median(), color='red', linestyle='--', alpha=0.6, label='Median')
ax.legend()
for bar, val in zip(bars, fi['Importance']):
    ax.text(val+0.001, bar.get_y()+bar.get_height()/2, f'{val:.3f}', va='center', fontsize=9)
plt.tight_layout(); plt.savefig(f"{OUT}/t1_fi.png", dpi=150, bbox_inches='tight'); plt.close()

print("All evaluation charts saved!")

# ── 7. SAVE ARTIFACTS ──
d.to_csv(f"{OUT}/t1_processed.csv", index=False)
with open(f"{OUT}/t1_model.pkl","wb") as f:
    pickle.dump({'model':results[best]['model'],'scaler':scaler,'features':FEATURES,'best_name':best}, f)
with open(f"{OUT}/t1_results.json","w") as f:
    json.dump({'best':best,'acc':results[best]['accuracy'],'cv':results[best]['cv'],
               'all':{k:{'acc':v['accuracy'],'cv':v['cv']} for k,v in results.items()}}, f, indent=2)

print(f"\n{'='*55}")
print(f"✅ TASK 1 COMPLETE!")
print(f"Best Model: {best}")
print(f"Test Accuracy: {results[best]['accuracy']:.4f}")
print(f"CV Score (5-fold): {results[best]['cv']:.4f}")
print(f"{'='*55}")
