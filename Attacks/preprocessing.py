import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

def preprocess(df):
    print('unique values of person_gender: ', df['person_gender'].unique())
    print('unique values of person_education: ', df['person_education'].unique())
    print('unique values of person_home_ownership: ', df['person_home_ownership'].unique())
    print('unique values of loan_intent: ', df['loan_intent'].unique())
    print('unique values of previous_loan_defaults_on_file: ', df['previous_loan_defaults_on_file'].unique())
    print('unique values of person_education: ', df['person_education'].unique())

    df['person_gender'] = df['person_gender'].map({'male': 0, 'female': 1})
    df['person_home_ownership'] = df['person_home_ownership'].map({'RENT': 0, 'OWN': 1, 'MORTGAGE': 2, 'OTHER': 3})
    df['loan_intent'] = df['loan_intent'].map(
        {'PERSONAL': 0, 'EDUCATION': 1, 'MEDICAL': 2, 'VENTURE': 3, 'HOMEIMPROVEMENT': 4, 'DEBTCONSOLIDATION': 5})
    df['previous_loan_defaults_on_file'] = df['previous_loan_defaults_on_file'].map({'No': 0, 'Yes': 1})
    df['person_education'] = df['person_education'].map(
        {'High School': 0, 'Associate': 1, 'Bachelor': 2, 'Master': 3, 'Doctorate': 4})

    data_array = df.to_numpy()
    scaler = StandardScaler()
    data_array[:, :-1] = scaler.fit_transform(data_array[:, :-1])

    print(f"this is a imbalanced dataset with :")
    labels = data_array[:, -1]
    unique, counts = np.unique(labels, return_counts=True)
    for label, count in zip(unique, counts):
        print(f"Label {label}: {count} instances")
    print(f"doing resampling..")
    X = data_array[:, :-1]
    y = data_array[:, -1]

    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y)
    data_array = np.hstack((X_resampled, y_resampled.reshape(-1, 1)))
    unique, counts = np.unique(data_array[:, -1], return_counts=True)
    for label, count in zip(unique, counts):
        print(f"Label {label}: {count} instances")

    return data_array