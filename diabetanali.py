import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)

df = pd.read_csv("diabetes.csv")
print("-"*40)
print(df.head())
print("-"*40)
print(df.describe())
print("-"*40)
df.columns = df.columns.str.strip()
sutünlar = ["Glucose","BloodPressure","SkinThickness","Insulin","BMI"]

from sklearn.model_selection import train_test_split
X = df.drop(columns=["Outcome"])
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 0)

for col in sutünlar:
    median_value = X_train[X_train[col]!=0][col].median()
    X_train[col]=X_train[col].replace(0,median_value)
    X_test[col]=X_test[col].replace(0,median_value)
from sklearn.preprocessing import StandardScaler
std = StandardScaler()
X_train = std.fit_transform(X_train)
X_test = std.transform(X_test)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

svr_params = {"kernel":['linear','rbf', 'sigmoid'],
              "gamma":['scale', 'auto'],
              "C":[1,3,10,100]}
Log_params= {}
Randomforest_params = {"criterion":["gini", "entropy", "log_loss"],
                       "max_depth":[1,10,100,5],
                       "min_samples_split":[1,2,3,10,4],
                       "max_features":["sqrt", "log2", "None"],
                       "min_samples_leaf":[1,3,10,100]}

decisiontree_params = {"criterion":["gini", "entropy", "log_loss"],
                       "max_depth":[1,10,100,5],
                       "min_samples_split":[1,2,3,10,4],
                       "max_features":["sqrt", "log2", "None"],
                       "min_samples_leaf":[1,3,10,100]}


kod = [("svr",SVC(),svr_params),
       ("Lojistik regresyon",LogisticRegression(),Log_params),
       ("Decision tree",DecisionTreeClassifier(),decisiontree_params),
       ("Random forest",RandomForestClassifier(),Randomforest_params)]
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

for name,model,params in kod:
    grid = GridSearchCV(estimator=model,param_grid=params,n_jobs=-1,cv=5)
    grid.fit(X_train,y_train)
    pred = grid.predict(X_test)
    print("-"*40)
    print(f"{name} için sonuclar")
    print(f"{accuracy_score(y_test, pred)}")
    print(classification_report(y_test,pred))
    print(confusion_matrix(y_test,pred))
    print(grid.best_params_)


