# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Data Loading and Preprocessing

2. Read the dataset (spam.csv), detect file encoding, and handle missing values.
Extract features (v2) as message text and labels (v1) as spam/ham.
Data Splitting

3. Split the dataset into training and testing sets using train_test_split (e.g., 80% training, 20% testing).
Feature Extraction

4. Convert text data into numerical features using CountVectorizer.
Fit on the training data and transform both training and test sets.
Model Training and Evaluation

5. Train the Support Vector Machine (SVC) model on the training data.
Predict on the test data and evaluate performance using accuracy score, confusion matrix, and classification report.

## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: Jayapriya P
RegisterNumber: 212225040144 
*/
```
```
import chardet
file='spam.csv'
with open(file,'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))
result

import pandas as pd
data=pd.read_csv("spam.csv",encoding='Windows-1252')
data.head()

data.isnull().sum()

data.info()

X=data["v2"].values
y=data["v1"].values

from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
X_train

from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer()
X_train=cv.fit_transform(X_train)
X_test=cv.transform(X_test)
X_train

X_test

from sklearn.svm import SVC
svc=SVC()
svc.fit(X_train,y_train)
y_pred=svc.predict(X_test)
y_pred

from sklearn import metrics
accuracy=metrics.accuracy_score(y_test,y_pred)
print("Name:Jayapriya P")
print("Reg No:212225040144")
accuracy

from sklearn.metrics import confusion_matrix
conf_matrix = confusion_matrix(y_test, y_pred)
conf_matrix

class_report=metrics.classification_report(y_test,y_pred)
print(class_report)
```

## Output:

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)
![alt text](image-3.png)
![alt text](image-4.png)
![alt text](image-5.png)
![alt text](image-6.png)
![alt text](image-9.png)
![alt text](image-7.png)
![alt text](image-8.png)

## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
