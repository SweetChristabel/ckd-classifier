import pandas as pd
from config import DATA_DIR
from prepare_data import prepare_data
from preprocessing import build_preprocessor
from data_inspection import inspect_dataframe
from evaluation import run_evaluation, run_final_evaluation


def save_prepared_data(): #Save python import data to csv, split train and test data
    data_info = prepare_data()

    print(f"Data prepared and saved to {data_info['train_path']} and {data_info['test_path']}.")
    print(f"Train shape: {data_info['train_shape']}, Test shape: {data_info['test_shape']}")

def load_prepared_data():

    traindata = pd.read_csv(DATA_DIR / "processed/chronic_kidney_disease_train.csv")
    testdata = pd.read_csv(DATA_DIR / "processed/chronic_kidney_disease_test.csv")

    X_train = traindata.drop(columns=["class"])
    X_test = testdata.drop(columns=["class"])
    y_train = traindata["class"]
    y_test = testdata["class"]

    return X_train, X_test, y_train, y_test

def inspect_raw_data(X_train, y_train):

    raw_data = pd.concat([X_train, y_train], axis=1)

    inspect_dataframe(
        raw_data,
        name="raw_data",
        inspect_suspicious=True,
        inspect_categories=True
    )

def preprocess_data(X_train):

    preprocessor = build_preprocessor()

    processed_array = preprocessor.fit_transform(X_train)

    feature_names = preprocessor.get_feature_names_out()

    processed_data = pd.DataFrame(
        processed_array,
        columns=feature_names,
        index=X_train.index
    )

    return processed_data

def inspect_processed_data(X_train_processed, y_train):

    processed_data = pd.concat(
        [X_train_processed, y_train],
        axis=1
    )

    inspect_dataframe(
        processed_data,
        name="processed_data"
    )




def main():

    # RUN JUST ONCE to prepare and save the data in your system.
    #save_prepared_data()   
     
    # Load prepared data
    X_train, X_test, y_train, y_test = load_prepared_data()

    # Inspect raw training data
    #inspect_raw_data(X_train, y_train)

    # Preprocess training data independently of model training
    #X_train_processed = preprocess_data(X_train)

    # Inspect processed training data
    #inspect_processed_data(X_train_processed, y_train)


    # Model evaluation
    #run_evaluation(X_train, y_train, export_results=True)  # Uncomment to run model evaluation and save results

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