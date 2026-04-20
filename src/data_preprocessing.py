import pandas as pd

def preprocess_data(file_path):
    # Load dataset
    df = pd.read_csv(file_path)

    # Clean column names
    df.columns = df.columns.str.strip().str.lower()

    # Drop unnecessary columns
    df.drop(columns=['loan_id'], inplace=True, errors='ignore')

    # Handle missing values (numeric)
    df.fillna(df.median(numeric_only=True), inplace=True)

    # Clean string columns 
    df['education'] = df['education'].astype(str).str.strip().str.lower()
    df['self_employed'] = df['self_employed'].astype(str).str.strip().str.lower()
    df['loan_status'] = df['loan_status'].astype(str).str.strip().str.lower()

    # Encode categorical columns
    df['education'] = df['education'].map({
        'graduate': 1,
        'not graduate': 0
    })

    df['self_employed'] = df['self_employed'].map({
        'yes': 1,
        'no': 0
    })

    df['loan_status'] = df['loan_status'].map({
        'approved': 1,
        'rejected': 0
    })

    # Combine asset columns
    df['total_assets'] = (
        df['residential_assets_value'] +
        df['commercial_assets_value'] +
        df['luxury_assets_value'] +
        df['bank_asset_value']
    )

    # Drop old asset columns
    df.drop(columns=[
        'residential_assets_value',
        'commercial_assets_value',
        'luxury_assets_value',
        'bank_asset_value'
    ], inplace=True)

    # Drop rows where encoding failed
    df.dropna(inplace=True)

    # Debug prints (keep for now)
    print("Final shape:", df.shape)
    print("Loan status values:", df['loan_status'].unique())

    return df