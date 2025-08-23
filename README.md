# Random Forest Classifier for Item Prediction

A machine learning model that predicts ordered items based on customer and contextual features using Random Forest classification.

## Features

- **Multi-feature prediction** based on zone, time of day, weather, day type, customer age, and previous orders
- **Categorical encoding** for text-based features
- **Model persistence** with joblib serialization
- **Comprehensive metrics** including accuracy, feature importance, and confusion matrix
- **Inference API** with JSON and CSV input support
- **AWS SageMaker compatible** training script

## Requirements

```
pandas
numpy
scikit-learn
joblib
```

## Usage

### Training

```bash
python train.py --n-estimators 100 --max-depth 10 --test-size 0.2
```

#### Training Parameters

- `--n-estimators`: Number of trees in the forest (default: 100)
- `--max-depth`: Maximum depth of trees (default: 10)
- `--min-samples-split`: Minimum samples required to split node (default: 2)
- `--min-samples-leaf`: Minimum samples required at leaf node (default: 1)
- `--test-size`: Proportion of data for testing (default: 0.2)
- `--model-dir`: Directory to save the trained model
- `--train`: Directory containing training CSV files
- `--output-data-dir`: Directory for output metrics

### Data Format

Training data should be CSV files with the following columns:

- `zone`: Geographic zone
- `time_of_day`: Time period (morning, afternoon, evening, etc.)
- `weather`: Weather conditions
- `day_type`: Type of day (weekday, weekend, holiday)
- `customer_age`: Customer age
- `previous_orders`: Number of previous orders
- `ordered_item`: Target variable (item ordered)

### Model Output

The training script generates:

1. **model.pkl**: Serialized model with encoders and feature columns
2. **metrics.json**: Training metrics including accuracy and feature importance

### Inference

The model supports inference through the included functions:

```python
# Load model
model = model_fn(model_dir)

# Prepare input
input_data = input_fn(request_body, 'application/json')

# Generate predictions
predictions = predict_fn(input_data, model)

# Format output
output = output_fn(predictions, 'application/json')
```

## Model Architecture

- **Algorithm**: Random Forest Classifier
- **Features**: 6 input features (4 categorical, 2 numerical)
- **Preprocessing**: Label encoding for categorical variables
- **Output**: Predicted item with probability distributions

## Performance

The model reports:
- Test accuracy
- Feature importance rankings
- Per-class metrics via classification report