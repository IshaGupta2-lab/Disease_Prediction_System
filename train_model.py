import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib


# Load dataset

data = pd.read_csv(
    "dataset/disease_dataset.csv"
)


X = data.drop("disease",axis=1)

y = data["disease"]



# split data

X_train,X_test,y_train,y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# Model

model = RandomForestClassifier()

model.fit(
    X_train,
    y_train
)



accuracy = model.score(
    X_test,
    y_test
)


print(
    "Model Accuracy:",
    accuracy
)



# save model

joblib.dump(
    model,
    "disease_model.pkl"
)


print("Model saved successfully")