"""Flask web application: educational ML demo, not a diagnostic tool."""
import os
import json
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify
from ml_engine import FEATURES, OPTIONS, QUESTIONS

ROOT=Path(__file__).resolve().parent
app=Flask(__name__)
app.config['MAX_CONTENT_LENGTH']=16*1024
app.config['SECRET_KEY']=os.environ.get('SECRET_KEY','local-development-only-change-in-production')

# Load the model lazily to keep startup and error messages clear.
def get_model():
    if not (ROOT/'model.joblib').exists():
        raise RuntimeError('Model not found. Run: python ml_engine.py')
    return joblib.load(ROOT/'model.joblib')

def validate(values):
    errors={}
    try:
        age=int(values.get('Age',''))
        if not 18<=age<=100:errors['Age']='Enter an age from 18 to 100.'
    except (ValueError,TypeError):
        errors['Age']='Enter a valid whole-number age.';age=None
    cleaned={'Age':age}
    for key,choices in OPTIONS.items():
        value=values.get(key,'')
        if value not in choices:errors[key]='Choose an available option.'
        cleaned[key]=value
    return cleaned,errors

@app.get('/')
def home():
    return render_template('index.html',questions=QUESTIONS,options=OPTIONS)

@app.post('/predict')
def predict():
    data,errors=validate(request.form)
    if errors:return render_template('index.html',questions=QUESTIONS,options=OPTIONS,errors=errors,previous=data),400
    try:
        model=get_model()
        prob=float(model.predict_proba(pd.DataFrame([data],columns=FEATURES))[0][list(model.classes_).index(1)])
        changes=what_if(model,data)
    except Exception:
        app.logger.exception('Prediction failed')
        return render_template('index.html',questions=QUESTIONS,options=OPTIONS,error='Prediction unavailable. Please retrain the model using the setup guide.',previous=data),503
    return render_template('index.html',questions=QUESTIONS,options=OPTIONS,previous=data,result={'percent':round(prob*100,1),'probability':prob,'changes':changes})

@app.get('/analytics')
def analytics():
    path=ROOT/'metrics.json'
    if not path.exists():return render_template('analytics.html',metrics=None)
    return render_template('analytics.html',metrics=json.loads(path.read_text(encoding='utf-8')))

@app.get('/research')
def research():
    path=ROOT/'metrics.json'
    metrics=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    return render_template('research.html',metrics=metrics)

@app.get('/api/model-info')
def model_info():
    path=ROOT/'metrics.json'
    if not path.exists(): return jsonify(error='Evaluation metrics unavailable'),503
    m=json.loads(path.read_text(encoding='utf-8'))
    return jsonify(target=m['target'],algorithm=m['algorithm'],metrics={k:m[k] for k in ('accuracy','precision','recall','f1')},sample_count=m['sample_count'],limitations=['Historical workplace survey','Non-diagnostic','Not validated for clinical use'])

@app.get('/lab')
def lab():
    path=ROOT/'experiments.json'
    return render_template('lab.html',data=json.loads(path.read_text(encoding='utf-8')) if path.exists() else None)

def what_if(model,data):
    """Change one answer at a time and report how far the model score moves."""
    rows=[(key,choice) for key,choices in OPTIONS.items() if key!='Gender' for choice in choices if choice!=data[key]]
    frame=pd.DataFrame([{**data,k:v} for k,v in rows],columns=FEATURES)
    scores=model.predict_proba(frame)[:,list(model.classes_).index(1)]
    base=model.predict_proba(pd.DataFrame([data],columns=FEATURES))[0][list(model.classes_).index(1)]
    best={}
    for (key,choice),score in zip(rows,scores):
        delta=round(float(score-base)*100,1)
        if key not in best or abs(delta)>abs(best[key]['delta']):best[key]={'question':QUESTIONS[key],'choice':choice,'delta':delta}
    return sorted(best.values(),key=lambda r:-abs(r['delta']))[:4]

@app.get('/insights')
def insights():
    load=lambda name:json.loads((ROOT/name).read_text(encoding='utf-8'))
    return render_template('insights.html',m=load('metrics.json'),e=load('external.json'))

@app.get('/selfcheck')
def selfcheck():return render_template('selfcheck.html')

@app.get('/about')
def about():return render_template('about.html')

@app.get('/guide')
def guide():return render_template('guide.html')

@app.get('/health')
def health():return jsonify(status='ok',model_ready=(ROOT/'model.joblib').exists())

@app.errorhandler(413)
def too_large(_):return 'Request too large',413

if __name__=='__main__':app.run(debug=os.environ.get('FLASK_DEBUG')=='1')
