

from pathlib import Path


def main():

    import pandas as pd
    import numpy as np
    import seaborn as sns
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import r2_score
    from xgboost import XGBRegressor
    from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor

    # Load data
    df = pd.read_csv('train.csv')
    df.sample(4)





    # Drop unneeded 'day' column immediately from the main training set
    if 'day' in df.columns:
        df.drop('day', axis=1, inplace=True)

    # Impute by local geohash mode
    df['RoadType'] = df['RoadType'].fillna(
        df.groupby('geohash')['RoadType']
          .transform(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    )

    # Impute by lanes and vehicles fallback
    df['RoadType'] = df['RoadType'].fillna(
        df.groupby(['NumberofLanes', 'LargeVehicles'])['RoadType']
          .transform(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    )


    df['RoadType'] = df['RoadType'].fillna(df['RoadType'].mode()[0])

    # 1. Impute using identical Location & Weather context
    df['Temperature'] = df['Temperature'].fillna(
        df.groupby(['geohash', 'Weather'])['Temperature'].transform('median')
    )

    # 2. Fallback to same location
    df['Temperature'] = df['Temperature'].fillna(
        df.groupby('geohash')['Temperature'].transform('median')
    )

    # 3. impute by global weather conditional median
    df['Temperature'] = df['Temperature'].fillna(
        df.groupby('Weather')['Temperature'].transform('median')
    )

    # 4. Global median baseline
    df['Temperature'] = df['Temperature'].fillna(df['Temperature'].median())

    df['Weather'] = df['Weather'].fillna(
        df.groupby('geohash')['Weather']
          .transform(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    )

    # Drop records where weather remains unresolvable
    df = df.dropna(subset=['Weather'])

    df[['hour', 'minute']] = df['timestamp'].str.split(':', expand=True)
    df['hour'] = df['hour'].astype(int)
    df['minute'] = df['minute'].astype(int)
    df['time_in_hours'] = df['hour'] + df['minute']/60

    # Drop structural time variables and indexing columns
    df.drop(columns=['timestamp', 'hour', 'minute'], errors='ignore', inplace=True)
    if 'Index' in df.columns:
        df.drop(columns=['Index'], inplace=True)

    df.head()

    cat_cols = ['geohash', 'RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
    le_dict = {}

    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le

    X = df.drop('demand', axis=1)
    y = df['demand']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # XGBoost Regressor
    xgb_model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)
    xgb_model.fit(X_train, y_train)

    # Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)

    # Extra Trees Regressor
    et_model = ExtraTreesRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    et_model.fit(X_train, y_train)

    importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': rf_model.feature_importances_
    }).sort_values('Importance', ascending=False)


if __name__ == "__main__":
    main()
