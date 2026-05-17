# Model 3 Categorical Risk-Factor Calculator

This Streamlit app deploys the Model 3 12-item categorical risk-factor prediction model for postoperative complications after cervical spine surgery.

## Files

- `app.py`: Streamlit web app
- `model3_extratrees_12item.joblib.gz`: trained ExtraTrees model
- `model3_metadata.json`: model metadata and variable definitions
- `sample_input_model3.csv`: batch prediction template
- `requirements.txt`: Python dependencies

## Deployment on Streamlit Cloud

1. Create a public GitHub repository.
2. Upload all files in this folder to the repository root directory.
3. Open Streamlit Cloud and deploy from GitHub.
4. Use `app.py` as the main file path.

## Model summary

- Model: ExtraTrees
- Features: 12 binary categorical risk indicators
- Validation AUC: 0.784
- Threshold: 0.505
