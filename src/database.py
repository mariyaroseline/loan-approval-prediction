from sqlalchemy import create_engine

def save_to_mysql(df):
    engine = create_engine("mysql+pymysql://root:password@localhost/loan_db")

    df.to_sql("processed_data", con=engine, if_exists='replace', index=False)

    print("Data saved to MySQL")