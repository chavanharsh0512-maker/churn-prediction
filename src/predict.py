import pickle
import pandas as pd
# 1. Create your input DataFrame from user inputs (as you already do)
X_input = pd.DataFrame([inputs])

# 2. Add the missing customerID column (the model expects it to exist)
# We use a dummy value because the model doesn't actually 'learn' from the ID
X_input['customerID'] = '0000-AAAA'

# 3. IMPORTANT: Ensure the column order matches the training data
# This handles the 'customerID' and any other ordering issues
if hasattr(model, 'feature_names_in_'):
    X_input = X_input[model.feature_names_in_]

# 4. Now run the prediction
churn_prediction = model.predict(X_input)[0]

def load_model():
    with open("model/best_model.pkl", "rb") as f:
        model = pickle.load(f)

    with open("model/scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("model/encoder_columns.pkl", "rb") as f:
        encoder_columns = pickle.load(f)

    return model, scaler, encoder_columns


def prepare_input(user_data, scaler, encoder_columns):

    df = pd.DataFrame([user_data])

    df_encoded = pd.get_dummies(df)

    for col in encoder_columns:
        if col not in df_encoded:
            df_encoded[col] = 0

    df_encoded = df_encoded[encoder_columns]

    df_scaled = scaler.transform(df_encoded)

    return df_scaled