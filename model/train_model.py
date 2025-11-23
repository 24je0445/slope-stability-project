import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Config: File paths
DATA_PATH = 'data/slope_stability_dataset.csv'
MODEL_OUTPUT_PATH = 'model/rock_stability_model.pkl'


def train_rock_stability_model():
    """
    Trains a Random Forest Regressor to predict slope Factor of Safety (FoS).
    Focus: capturing non-linear relationships in rock mass parameters.
    """
    # 1. Data Ingestion
    try:
        df = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATA_PATH}")
        return

    # Clean whitespace in column headers (common issue in geotechnical CSVs)
    df.columns = df.columns.str.strip()

    # 2. Feature Selection
    # Selecting core geotechnical parameters based on Mohr-Coulomb failure criterion
    try:
        features = ['Unit Weight (kN/m³)', 'Cohesion (kPa)', 
                   'Internal Friction Angle (°)', 'Slope Angle (°)', 
                   'Slope Height (m)']
        target = 'Factor of Safety (FS)'
        
        X = df[features]
        y = df[target]
    except KeyError as e:
        print(f"Column mismatch error: {e}. Check CSV headers.")
        return

    # 3. Split & Train
    # 80/20 split standard for this dataset size
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Using Random Forest as it handles outliers better than Linear Regression for rock data
    print("Initializing Random Forest training...")
    model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
    model.fit(X_train, y_train)

    # 4. Validation
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"Training Complete. R² Score: {r2:.4f} (Accuracy metric)")

    # 5. Serialization
    joblib.dump(model, MODEL_OUTPUT_PATH)
    print(f"Model serialized to {MODEL_OUTPUT_PATH}")

if __name__ == "__main__":
    train_rock_stability_model()
