import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(data_path,target_col,random_state=42,test_size=0.2):
    df=pd.read_csv(data_path)
    df.columns=df.columns.str.strip()
    X=df.drop(columns=[target_col])
    y=df[target_col]

    X_train,X_test,y_train,y_test=train_test_split(
        X,y,random_state=random_state,test_size=test_size
    )

    return X_train,X_test,y_train,y_test


