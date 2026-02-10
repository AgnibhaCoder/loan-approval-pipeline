from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer

def preprocess(X):
    num_col=X.select_dtypes(include="number").columns
    cat_col=X.select_dtypes(include="object").columns

    numerical=Pipeline([
        ("imputer",SimpleImputer(strategy="median")),
        ("scalar",StandardScaler())
    ])

    categorical=Pipeline([
        ("imputer",SimpleImputer(strategy="most_frequent")),
        ("encoder",OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor=ColumnTransformer([
        ("num",numerical,num_col),
        ("cat",categorical,cat_col)
    ])

    return preprocessor

