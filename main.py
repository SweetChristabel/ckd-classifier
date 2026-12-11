import pandas as pd
from prepare_data import prepare_data
from evaluation import run_evaluation, run_final_evaluation


def prepare_data(): #Save python import data to csv, split train and test data
    data_info = prepare_data()

    print(f"Data prepared and saved to {data_info['train_path']} and {data_info['test_path']}.")
    print(f"Train shape: {data_info['train_shape']}, Test shape: {data_info['test_shape']}")

def load_prepared_data():

    traindata = pd.read_csv("data/processed/chronic_kidney_disease_train.csv")
    testdata = pd.read_csv("data/processed/chronic_kidney_disease_test.csv")

    X_train = traindata.drop(columns=["class"])
    X_test = testdata.drop(columns=["class"])
    y_train = traindata["class"]
    y_test = testdata["class"]

    return X_train, X_test, y_train, y_test



def preprocess_data():
    pass

def inspect_data():
    pass









def main():

    #prepare_data()     # RUN JUST ONCE to prepare and save the data in your system.
    X_train, X_test, y_train, y_test = load_prepared_data()



    #run_evaluation(X_train, y_train, export_results=False)  # Uncomment to run model evaluation and save results

    
    final_results = run_final_evaluation(
        X_train,
        y_train,
        X_test,
        y_test,
        model_name="svm",
        best_params={
            "classifier__C": 1,
            "classifier__kernel": "poly",
            "classifier__gamma": "scale"
        }
    )

    print(final_results["metrics"])

if __name__ == "__main__":
    main()