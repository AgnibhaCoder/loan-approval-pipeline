from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

def train_model(preprocessor,X_train,y_train):
    model=RandomForestClassifier(
        n_estimators=7,
        criterion="entropy",
        random_state=7
    )
   

    pipeline=Pipeline([
        ("preprocessor",preprocessor),
        ("model",model)
    ])

    pipeline.fit(X_train,y_train)

    return pipeline



