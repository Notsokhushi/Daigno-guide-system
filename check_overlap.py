import pandas as pd
import warnings; warnings.filterwarnings('ignore')

df = pd.read_csv('datasets/Training.csv')
X = df.drop('prognosis', axis=1)
y = df['prognosis']
ds = {d: set(X.columns[X[y==d].sum()>0].tolist()) for d in y.unique()}

matched = {'headache', 'neck_pain', 'cough'}
scores = {d: (len(matched & ds[d]), len(matched & ds[d]) / len(ds[d]), sorted(ds[d])) for d in ds}
top = sorted(scores.items(), key=lambda x: -x[1][1])[:10]
for d, (cnt, ratio, syms) in top:
    print(f'overlap={cnt} ratio={ratio:.3f}  {d}')
    print(f'  disease symptoms: {syms}')
