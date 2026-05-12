import pandas as pd
import pickle
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv('datasets/Training.csv')
X = df.drop('prognosis', axis=1)
y = df['prognosis']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

svc = SVC(kernel='linear')
svc.fit(X_train, y_train)

acc = accuracy_score(y_test, svc.predict(X_test))
print(f'Accuracy: {acc:.4f}')

pickle.dump(svc, open('models/svc.pkl', 'wb'))
print('Model saved successfully.')
