import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.base import BaseEstimator, TransformerMixin

class ZeroToMissing(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns
        
    def fit(self, X, y=None):
        return self
        
    def transform(self, X):
        X_copy = X.copy()
        X_copy[self.columns] = X_copy[self.columns].replace(0, np.nan)
        return X_copy

def main():
    df = pd.read_csv('../dataset.csv')
    
    X = df.drop(columns=['Outcome'])
    y = df['Outcome']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    
    zero_to_missing_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
    
    print("Plain Baseline Model: ")
    
    baseline_model = LogisticRegression(max_iter=1000)
    baseline_model.fit(X_train, y_train)
    y_pred_base = baseline_model.predict(X_test)
    
    print("Baseline Accuracy:", accuracy_score(y_test, y_pred_base))
    print("Baseline Classification Report:\n", classification_report(y_test, y_pred_base))
    
    print("\nPreprocessing Pipeline Model: ")
    
    pipeline = Pipeline(steps=[
        ('zero_to_nan', ZeroToMissing(columns=zero_to_missing_cols)),
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(max_iter=1000))
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred_pipe = pipeline.predict(X_test)
    
    print("Pipeline Accuracy:", accuracy_score(y_test, y_pred_pipe))
    print("Pipeline Classification Report:\n", classification_report(y_test, y_pred_pipe))

if __name__ == "__main__":
    main()
