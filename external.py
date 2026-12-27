"""External validation: train on the 2014 survey, test on the 2016 survey. Writes external.json."""
import json
import pandas as pd
from sklearn.model_selection import cross_val_score
from ml_engine import *

COLUMNS={'What is your age?':'Age','What is your gender?':'Gender',
 'Do you have a family history of mental illness?':'family_history',
 'Does your employer provide mental health benefits as part of healthcare coverage?':'benefits',
 'Do you know the options for mental health care available under your employer-provided coverage?':'care_options',
 'Is your anonymity protected if you choose to take advantage of mental health or substance abuse treatment resources provided by your employer?':'anonymity',
 'If a mental health issue prompted you to request a medical leave from work, asking for that leave would be:':'leave',
 'Have you ever sought treatment for a mental health issue from a mental health professional?':'treatment'}

def load_2016():
    df=pd.read_csv(ROOT/'survey2016.csv')[list(COLUMNS)].rename(columns=COLUMNS)
    df=df.dropna(subset=['benefits']).copy()  # employer questions were not asked of self-employed people
    df['Age']=df['Age'].where(df['Age'].between(18,100))
    df['Gender']=df['Gender'].apply(normalize_gender)
    df=df.replace({"I don't know":"Don't know",'I am not sure':'Not sure','Not eligible for coverage / N/A':'No'})
    return df

def run():
    old,new=load_data(),load_2016()
    model=build_model().fit(old[FEATURES],old['treatment'])
    y=new['treatment']
    out={'rows':len(new),'accuracy':round(float((model.predict(new[FEATURES])==y).mean())*100,1),
        'baseline':round(float(max(y.mean(),1-y.mean()))*100,1),
        'within_2016':round(float(cross_val_score(build_model(),new[FEATURES],y,cv=10).mean())*100,1)}
    (ROOT/'external.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    return out

if __name__=='__main__':print(run())
