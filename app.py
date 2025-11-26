import joblib

# Load model and encoders
log_model, label_sex, label_emb = joblib.load("model.pkl")

def predict_survival():
    print("\n===== TITANIC SURVIVAL PREDICTION APP =====\n")

    Pclass = int(input("Enter Passenger Class (1/2/3): "))
    Sex = input("Enter Sex (male/female): ").lower()
    Age = float(input("Enter Age: "))
    Fare = float(input("Enter Fare Paid: "))
    SibSp = int(input("Enter Number of Siblings/Spouses Aboard: "))
    Parch = int(input("Enter Number of Parents/Children Aboard: "))
    Embarked = input("Enter Embarked Port (S/C/Q): ").upper()

    # Encode user inputs
    Sex_encoded = label_sex.transform([Sex])[0]
    Embarked_encoded = label_emb.transform([Embarked])[0]

    # Create input array
    features = [[Pclass, Sex_encoded, Age, Fare, SibSp, Parch, Embarked_encoded]]

    # Predict
    prediction = log_model.predict(features)[0]

    if prediction == 1:
        print("\n✔ The passenger **SURVIVED** (Prediction)\n")
    else:
        print("\n✘ The passenger **DID NOT SURVIVE** (Prediction)\n")

    print("===========================================\n")

if __name__ == "__main__":
    predict_survival()
