import pandas as pd, numpy as np, pickle, difflib
import warnings; warnings.filterwarnings('ignore')

svc = pickle.load(open('models/svc.pkl','rb'))
df = pd.read_csv('datasets/Training.csv')
X = df.drop('prognosis', axis=1)
y = df['prognosis']
ds = {d: set(X.columns[X[y==d].sum()>0].tolist()) for d in y.unique()}
cols = list(X.columns)

def pred(syms):
    v = pd.DataFrame([np.zeros(len(cols))], columns=cols)
    m = set()
    for s in syms:
        s = s.strip().lower().replace(' ','_').replace('-','_')
        if s in cols:
            v.at[0, s] = 1; m.add(s)
        else:
            close = difflib.get_close_matches(s, cols, n=1, cutoff=0.78)
            if close:
                v.at[0, close[0]] = 1; m.add(close[0])
    if not m:
        return 'Unknown'
    p = svc.predict(v)[0]
    best = max(ds.keys(), key=lambda d: len(m & ds[d]))
    if len(m & ds[best]) > len(m & ds.get(p, set())):
        p = best
    return p

print('headache, neck_pain, cough       :', pred(['headache','neck_pain','cough']))
print('itching, skin_rash, nodal        :', pred(['itching','skin_rash','nodal_skin_eruptions']))
print('vomiting, headache, weakness, alt:', pred(['vomiting','headache','weakness_of_one_body_side','altered_sensorium']))
print('cough, high_fever, breathlessness:', pred(['cough','high_fever','breathlessness']))
print('fatigue, weight_loss, cough      :', pred(['fatigue','weight_loss','cough']))
