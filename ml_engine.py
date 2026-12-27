"""Training, data cleaning, and reproducible evaluation for HelpSeek ML."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent
FEATURES = ['Age','Gender','family_history','benefits','care_options','anonymity','leave']
OPTIONS = {
 'Gender':['Male','Female','Other / Prefer not to say'],
 'family_history':['Yes','No'], 'benefits':['Yes','No',"Don't know"],
 'care_options':['Yes','No','Not sure'], 'anonymity':['Yes','No',"Don't know"],
 'leave':['Very easy','Somewhat easy',"Don't know",'Somewhat difficult','Very difficult']
}
QUESTIONS = {
 'Age':'Age', 'Gender':'Gender (optional category)',
 'family_history':'Family history of mental health conditions?',
 'benefits':'Does your workplace provide mental health benefits?',
 'care_options':'Are mental health care options available?',
 'anonymity':'Is mental health treatment information kept anonymous?',
 'leave':'How easy is taking mental-health-related leave?'
}

def normalize_gender(value):
    s=str(value).strip().lower()
    if s in {'male','m','man','make','mal','maile','male-ish','cis male','male (cis)','msle'}:return 'Male'
    if s in {'female','f','woman','cis female','female (cis)','femake'}:return 'Female'
    return 'Other / Prefer not to say'

def load_data():
    df=pd.read_csv(ROOT/'survey.csv')
    df['Age']=pd.to_numeric(df['Age'],errors='coerce')
    df.loc[~df['Age'].between(18,100),'Age']=np.nan
    df['Gender']=df['Gender'].apply(normalize_gender)
    df['work_interfere']=df['work_interfere'].fillna("Don't know")
    df['treatment']=df['treatment'].astype(str).str.strip().str.lower()
    df=df[df['treatment'].isin(['yes','no'])].copy()
    df['treatment']=df['treatment'].map({'no':0,'yes':1})
    return df

def build_model():
    numeric=Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())])
    categorical=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))])
    preprocess=ColumnTransformer([('numeric',numeric,['Age']),('categorical',categorical,[f for f in FEATURES if f!='Age'])])
    return Pipeline([('preprocess',preprocess),('classifier',LogisticRegression(max_iter=1000))])

def train():
    df=load_data(); X=df[FEATURES]; y=df['treatment']
    xtr,xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=build_model();model.fit(xtr,ytr);pred=model.predict(xte)
    metrics={'sample_count':len(df),'train_count':len(xtr),'test_count':len(xte),'positive_rate':round(float(y.mean()),4),
      'accuracy':round(float(accuracy_score(yte,pred)),4),'precision':round(float(precision_score(yte,pred,zero_division=0)),4),
      'recall':round(float(recall_score(yte,pred,zero_division=0)),4),'f1':round(float(f1_score(yte,pred,zero_division=0)),4),
      'confusion_matrix':confusion_matrix(yte,pred,labels=[0,1]).tolist(),
      'classification_report':classification_report(yte,pred,zero_division=0),
      'class_distribution':{'No':int((y==0).sum()),'Yes':int((y==1).sum())},
      'age_distribution':{str(k):int(v) for k,v in df['Age'].dropna().pipe(lambda s:pd.cut(s,[17,25,35,45,60,101],labels=['18–25','26–35','36–45','46–60','61+'])).value_counts(sort=False).items()},
      'algorithm':'Logistic Regression (work_interfere removed to avoid leakage)',
      'target':'Self-reported mental-health treatment (Yes/No)',
      'split':'Stratified 80/20 holdout; random_state=42'}
    imp=permutation_importance(model,xte,yte,n_repeats=20,random_state=42,scoring='accuracy')
    metrics['importance']=sorted([[QUESTIONS[f],round(float(v)*100,1)] for f,v in zip(FEATURES,imp.importances_mean)],key=lambda r:-r[1])
    metrics['fairness']=[]
    groups={'Gender':xte['Gender'],'Age':pd.cut(xte['Age'],[17,30,40,101],labels=['18–30','31–40','41+'])}
    for kind,col in groups.items():
        for g in col.dropna().unique():
            mask=(col==g).to_numpy()
            metrics['fairness'].append({'group':f'{kind}: {g}','n':int(mask.sum()),
                'accuracy':round(float(accuracy_score(yte[mask],pred[mask]))*100,1),
                'recall':round(float(recall_score(yte[mask],pred[mask],zero_division=0))*100,1)})
    metrics['insights']={QUESTIONS[f]:[[str(k),round(float(v.mean())*100,1),int(v.size)] for k,v in df.groupby(f)['treatment']] for f in ['family_history','benefits','care_options','anonymity','leave']}
    # Save the holdout-trained model. Do not refit on test data.
    joblib.dump(model,ROOT/'model.joblib')
    (ROOT/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print('Training completed. Holdout accuracy:',metrics['accuracy'])
    print(metrics['classification_report'])
    print('Saved model.joblib and metrics.json')
    return metrics

if __name__=='__main__':train()
