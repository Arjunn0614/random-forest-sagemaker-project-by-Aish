#!/usr/bin/env python3
import argparse
import os
import pandas as pd
import numpy as np
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def model_fn(model_dir):
    """Load model for inference"""
    model_path = os.path.join(model_dir, 'model.pkl')
    model_data = joblib.load(model_path)
    return model_data

def input_fn(request_body, request_content_type):
    """Parse input data for inference"""
    if request_content_type == 'application/json':
        input_data = json.loads(request_body)
        return pd.DataFrame([input_data])
    elif request_content_type == 'text/csv':
        return pd.read_csv(pd.compat.StringIO(request_body), header=None)
    else:
        raise ValueError(f"Unsupported content type: {request_content_type}")

def predict_fn(input_data, model):
    """Generate predictions"""
    label_encoders = model['label_encoders']
    rf_model = model['model']
    feature_columns = model['feature_columns']
    
    X = input_data[feature_columns].copy()
    categorical_columns = ['zone', 'time_of_day', 'weather', 'day_type']
    
    for col in categorical_columns:
        if col in X.columns:
            X[col] = label_encoders[col].transform(X[col])
    
    predictions_encoded = rf_model.predict(X)
    predictions = label_encoders['target'].inverse_transform(predictions_encoded)
    
    proba = rf_model.predict_proba(X)
    classes = label_encoders['target'].classes_
    
    results = []
    for i in range(len(predictions)):
        result = {
            'prediction': predictions[i],
            'probabilities': {classes[j]: float(proba[i][j]) for j in range(len(classes))}
        }
        results.append(result)
    
    return results

def output_fn(prediction, content_type):
    """Format output"""
    if content_type == 'application/json':
        return json.dumps(prediction)
    raise ValueError(f"Unsupported content type: {content_type}")

def train():
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=10)
    parser.add_argument('--min-samples-split', type=int, default=2)
    parser.add_argument('--min-samples-leaf', type=int, default=1)
    parser.add_argument('--test-size', type=float, default=0.2)
    
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN', '/opt/ml/input/data/train'))
    parser.add_argument('--output-data-dir', type=str, default=os.environ.get('SM_OUTPUT_DATA_DIR', '/opt/ml/output'))
    
    args = parser.parse_args()
    
    print("Loading training data...")
    train_files = [os.path.join(args.train, f) for f in os.listdir(args.train) if f.endswith('.csv')]
    
    if not train_files:
        raise ValueError("No CSV files found in training directory")
    
    df = pd.concat([pd.read_csv(f) for f in train_files], ignore_index=True)
    print(f"Loaded {len(df)} records from {len(train_files)} file(s)")
    
    feature_columns = ['zone', 'time_of_day', 'weather', 'day_type', 'customer_age', 'previous_orders']
    categorical_columns = ['zone', 'time_of_day', 'weather', 'day_type']
    
    label_encoders = {}
    X = df[feature_columns].copy()
    
    for col in categorical_columns:
        label_encoders[col] = LabelEncoder()
        X[col] = label_encoders[col].fit_transform(X[col])
    
    label_encoders['target'] = LabelEncoder()
    y = label_encoders['target'].fit_transform(df['ordered_item'])
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    
    print(f"Training Random Forest with {args.n_estimators} estimators...")
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}")
    
    feature_importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print("\nFeature Importance:")
    print(feature_importance)
    
    metrics = {
        'accuracy': float(accuracy),
        'n_estimators': args.n_estimators,
        'max_depth': args.max_depth,
        'test_size': args.test_size,
        'n_samples': len(df),
        'feature_importance': feature_importance.to_dict()
    }
    
    metrics_path = os.path.join(args.output_data_dir, 'metrics.json')
    os.makedirs(args.output_data_dir, exist_ok=True)
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")
    
    model_data = {
        'model': model,
        'label_encoders': label_encoders,
        'feature_columns': feature_columns
    }
    
    model_path = os.path.join(args.model_dir, 'model.pkl')
    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model_data, model_path)
    print(f"Model saved to {model_path}")
    
    print("\nTraining complete!")
    return accuracy

if __name__ == '__main__':
    train()