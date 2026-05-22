# Explainable AI for Trading Systems

This module provides tools to interpret model decisions, which is crucial for building trust in trading systems.

## Overview

The explainability module includes:

1. **SHAP (SHapley Additive exPlanations)**: Explains the output of any machine learning model using game theory principles.
2. **LIME (Local Interpretable Model-agnostic Explanations)**: Explains individual predictions by approximating the model locally.
3. **Feature Importance**: Provides global feature importance based on model coefficients or permutation importance.
4. **Partial Dependence Plots (PDP)**: Shows the marginal effect of features on the predicted outcome.
5. **Individual Conditional Expectation (ICE)**: Shows how predictions change for individual instances when a feature varies.

## Usage

### Explaining a Model

```python
from ml_strategy.operations.explainability.explainability_manager import ExplainabilityManager

# Create explainability manager
explainer = ExplainabilityManager(
    model=my_model,
    feature_names=feature_names,
    class_names=class_names,
    output_dir='explanations'
)

# Fit explainers
explainer.fit_explainers(X_train)

# Generate model explanation
model_explanation = explainer.explain_model(X_train, y_train)

# Generate report
report = explainer.generate_explanation_report(model_explanation, is_prediction=False)
print(report)
```

### Explaining a Prediction

```python
# Explain a single prediction
instance = X_test.iloc[0:1]
prediction_explanation = explainer.explain_prediction(instance)

# Generate report
report = explainer.generate_explanation_report(prediction_explanation, is_prediction=True)
print(report)

# Visualize explanation
explainer.visualize_prediction_explanation(
    prediction_explanation, 
    explainer_type='shap', 
    plot_type='waterfall'
)
```

### Command-Line Interface

You can also use the command-line interface to generate explanations:

```bash
python manage.py explain_model --model-id=my_model_id --dataset-id=my_dataset_id --output-dir=explanations
```

To explain a specific prediction:

```bash
python manage.py explain_model --model-id=my_model_id --dataset-id=my_dataset_id --prediction-id=0 --output-dir=explanations
```

### API Endpoints

The module provides API endpoints for generating explanations:

- `POST /api/explain-prediction/`: Explains a model prediction
- `GET /api/model-explanation/{model_id}/`: Gets a pre-generated model explanation

## Integration with Training Pipeline

The explainability tools are integrated with the training pipeline. To generate explanations during training, set the `generate_explanations` parameter to `True` in the training configuration:

```python
trainer_config = {
    "generate_explanations": True,
    "explanation_dir": "explanations"
}

trainer = ModelTrainer(
    model=model,
    dataset=dataset,
    config=trainer_config
)

metrics = trainer.train()
```

## Benefits for Trading Systems

1. **Regulatory Compliance**: Helps meet regulatory requirements for model transparency.
2. **Trust Building**: Builds trust with users by explaining why specific trading decisions are made.
3. **Model Debugging**: Identifies potential biases or issues in the model.
4. **Strategy Refinement**: Provides insights for refining trading strategies.
5. **Risk Management**: Helps understand model behavior in different market conditions.