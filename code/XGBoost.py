""" 
Title: Network Intrusion Detection System (NIDS) using Machine Learning
Author: Cory Burns
Status: Senior
Education: Towson University
Date: October 21, 2025
"""

import matplotlib.pyplot as mpl
import pandas as pd
import numpy as np
import time as t
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split as tts
from xgboost import XGBClassifier as xgb

base_path = Path.cwd()
dataset_name = "WSN-DS.csv"
label_map = {
    'Normal': 0,
    'Blackhole': 1,
    'Grayhole': 2,
    'Flooding': 3,
    'TDMA': 4
}

# Converts numeric labels back to strings for human readability
# n is the number corresponding to k
# k is the key ('Normal', 'Blackhole', etc)
back_to_string = {n: k for k, n in label_map.items()}

def load_dataset(path):
    df = pd.read_csv(path)
    return df



def model_training(df_path):
    # Separation of features to ensure input data doesn't include the actual label
    # X contains the actual features in the dataset
    # mapped_y contains the label of those features (Attack_Type column in dataset)
    X = df_path.drop(columns=['Attack_Type'])
    mapped_y = df_path['Attack_Type'].map(label_map)
    
    
    # 80-20 split amongst training and testing data
    # X_train has the features of the 80% that the model WILL see
    # X_test has the features of the 20% that the model HAS NOT seen yet
    # y_train is the labels of the X_train 80% (model knows about these)
    # y_test has the label of the X_test 20% (model does not know about these and uses this variable to check accuracy)
    X_train, X_test, y_train, y_test = tts(X, mapped_y, test_size=0.2, random_state=42, stratify=mapped_y)
    
    # Model training
    model = xgb()
    model.fit(X_train, y_train)
    
    return model, X_test, y_test

def model_predictions(model, X_test, y_test):
    # Model's predictions are here based on the X_test
    # X_test is the test AFTER the training has been complete
    # The model has no idea about this data, only the training data
    y_pred_numbers = model.predict(X_test)
    y_pred_probability = model.predict_proba(X_test)
    confidence = np.max(y_pred_probability, axis=1)
    y_pred_string = [back_to_string[int(i)] for i in y_pred_numbers]
    y_test_string = [back_to_string[int(i)] for i in y_test]
    
    # Will try to do the for loop and if interrupted, the try-finally will execute the plot regardless of the user quitting early or not
    # This ensures that if the user just wants the plot, then interrupting won't prevent the confusion matrix from opening.
    try:
        for idx, (predictions, actual_label, model_conf) in list(enumerate(zip(y_pred_string, y_test_string, confidence), start=1))[:5]:
            print(f"Prediction {idx}: {predictions}\n"
                f"Actual Label: {actual_label}\n"
                f"Confidence in prediction: {(model_conf * 100):.2f}%\n")
        
            t.sleep(1)
    except KeyboardInterrupt:
        print("Interrupted the program.")
    finally:
        matrix = confusion_matrix(y_test_string, 
                                  y_pred_string, 
                                  labels=['Normal', 'Blackhole', 'Grayhole', 'Flooding', 'TDMA']
        )
        print("Confusion Matrix (rows = true, columns = predicted): ")
        print(pd.DataFrame(matrix, index=['Normal', 'Blackhole', 'Grayhole', 'Flooding', 'TDMA'], columns=['Normal', 'Blackhole', 'Grayhole', 'Flooding', 'TDMA']))
        
    # Returning this so that the predictions are ALWAYS accessible no matter the method that wants to use them
    return y_pred_string

def main():
    # Loading the dataset (1)
    df = None
    for file in base_path.rglob(dataset_name):
        if file.is_file and file.name == dataset_name:
            print(f"Found {file.name}!")
            df = load_dataset(file)
        else:
            print("File could not be found!")
            exit()
    
    # Train the model (2)
    model, X_test, y_test = model_training(df)
    
    # Predictions (3)
    y_pred = model_predictions(model, X_test, y_test)
    
    # Total counts of ENTIRE dataset (4)
    print("\nTotal counts within dataset: ")
    print(df['Attack_Type'].value_counts())
    
    
    
if __name__ == "__main__":
    main()