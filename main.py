from src.data_loader import load_data
from src.preprocessing import preprocess
from src.train import train_model
from src.evaluate import evaluate_model
import argparse

def parse_args():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data_path",type=str,required=True)
    parser.add_argument("--target_col",type=str,required=True)
    return parser.parse_args()

def main():
    args=parse_args()
    X_train,X_test,y_train,y_test=load_data(
        args.data_path,args.target_col
    )

    preprocessor=preprocess(X_train)

    model=train_model(preprocessor,X_train,y_train)

    evaluate_model(model,X_test,y_test)

if __name__=="__main__":
    main()

