"""10-fold CV comparison of models, with and without work_interfere. Writes experiments.json."""
import json
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import cross_validate
from ml_engine import *

def run():
    df=load_data(); y=df['treatment']
    cv=StratifiedKFold(n_splits=10,shuffle=True,random_state=1)
    models={'Baseline (majority)':DummyClassifier(),'Logistic Regression':LogisticRegression(max_iter=1000),
        'KNN':KNeighborsClassifier(5),'Random Forest':RandomForestClassifier(n_estimators=120,random_state=42),
        'Naive Bayes':GaussianNB(),'Stacking':StackingClassifier(estimators=[('knn',KNeighborsClassifier(5)),('rf',RandomForestClassifier(n_estimators=120,random_state=42)),('nb',GaussianNB())],final_estimator=LogisticRegression(max_iter=1000))}
    out={}
    for mode,features in (('with',FEATURES+['work_interfere']),('without',FEATURES)):
        out[mode]=[]
        for name,clf in models.items():
            model=build_model()
            model.set_params(classifier=clf)
            prep=model.named_steps['preprocess']
            prep.transformers=[(n,t,[c for c in features if (c=='Age')==(n=='numeric')]) for n,t,cols in prep.transformers]
            s=cross_validate(model,df[features],y,cv=cv,scoring=['accuracy','f1'])
            out[mode].append({'name':name,'accuracy':round(float(s['test_accuracy'].mean())*100,1),
                'std':round(float(s['test_accuracy'].std())*100,1),'f1':round(float(s['test_f1'].mean())*100,1)})
    (ROOT/'experiments.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    return out

if __name__=='__main__':run();print('Saved experiments.json')
