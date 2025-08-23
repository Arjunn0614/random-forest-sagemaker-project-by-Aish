import argparse
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR'))
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=10)
    
    args = parser.parse_args()
    
    # Load data
    train_path = os.path.join(args.train, 'training_data.csv')
    df = pd.read_csv(train_path)
    
    # Prepare features
    feature_columns = ['zone', 'time_of_day', 'weather', 'day_type', 'customer_age', 'previous_orders']
    categorical_columns = ['zone', 'time_of_day', 'weather', 'day_type']
    
    label_encoders = {}
    X = df[feature_columns].copy()
    
    for col in categorical_columns:
        label_encoders[col] = LabelEncoder()
        X[col] = label_encoders[col].fit_transform(X[col])
    
    label_encoders['target'] = LabelEncoder()
    y = label_encoders['target'].fit_transform(df['ordered_item'])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {accuracy:.4f}')
    
    # Save model
    model_data = {
        'model': model,
        'label_encoders': label_encoders,
        'feature_columns': feature_columns
    }
    
    model_path = os.path.join(args.model_dir, 'model.pkl')
    joblib.dump(model_data, model_path)
    print(f'Model saved to {model_path}')