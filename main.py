import os
from src.data_preprocessing import preprocess_data
from src.eda import run_eda
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.database import save_to_mysql

def main():
    file_path = "data/raw/loan-data.csv"

    # Step 1: Preprocess
    df = preprocess_data(file_path)

    # Step 2: Save processed dataset
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv("data/processed/processed_data.csv", index=False)

    # Run EDA HERE
    run_eda("data/processed/processed_data.csv")

    # Step 4: Save to SQL
    save_to_mysql(df)

    # Step 5: Train model
    model, X_test, y_test, features = train_model(df)

    # Step 6: Evaluate
    evaluate_model(model, X_test, y_test, features)

    print("Pipeline completed successfully")

if __name__ == "__main__":
    main()