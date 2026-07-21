# Mental Health Risk Prediction App

An end-to-end machine learning project and Streamlit application developed to estimate mental health risk using demographic, occupational, and lifestyle-related information.

The project includes data preprocessing, feature selection, machine learning pipelines, model evaluation, and an interactive prediction interface.

> **Disclaimer:** This project was developed for educational and portfolio purposes. It is not a medical diagnosis tool and must not replace professional medical advice.

## Project Overview

The project was developed using a dataset containing:

- **292,365 records**
- **17 original columns**
- Demographic, occupational, behavioral, and mental-health-related variables

The application estimates a probability score and displays the result in one of three presentation-oriented risk bands:

- Low risk
- Moderate risk
- High risk

The displayed risk bands are application-level categories and should not be interpreted as clinical thresholds.

## Main Features

- Data cleaning and standardization
- Missing-value handling
- Feature engineering
- Statistical and model-based feature selection
- One-hot encoding for categorical variables
- Scikit-learn Pipeline architecture
- Classification model training and evaluation
- Saved model bundle for reproducible inference
- Interactive Streamlit prediction interface
- Turkish-language user inputs

## Application Inputs

The Streamlit interface uses information such as:

- Gender
- Occupation
- Self-employment status
- Family mental health history
- Time spent indoors
- Mood swings
- Increasing stress
- Changes in habits
- Coping difficulties
- Work or study interest
- Social weakness
- Access to care options

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- Matplotlib
- Seaborn
- Jupyter Notebook

## Repository Structure

```text
mental-health-risk-prediction-app/
├── app.py
├── mental_health_model_training.ipynb
├── best_model_bundle.joblib
├── Mental Health Dataset.csv
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/betul-bostan/mental-health-risk-prediction-app.git
cd mental-health-risk-prediction-app
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Application

Run the Streamlit application:

```bash
streamlit run app.py
```

The application will open in your web browser.

## Machine Learning Workflow

1. Load and inspect the dataset
2. Standardize text and missing values
3. Remove non-informative fields
4. Transform numerical and categorical features
5. Apply hybrid feature-selection methods
6. Create a machine learning pipeline
7. Train and evaluate classification models
8. Save the selected model and metadata as a reusable bundle
9. Use the saved bundle in the Streamlit application

## Notes

- The application currently uses a fixed country value in the background.
- The model bundle contains the trained model, feature list, and stored threshold information.
- The low, moderate, and high bands are used only to make the output easier to present.
- Model results may reflect limitations or biases in the original dataset.

## Future Improvements

- Add formal model-performance metrics to the README
- Add screenshots of the Streamlit application
- Deploy the application online
- Add automated tests
- Add model explainability with SHAP or feature importance
- Move the raw dataset to an external data source
- Improve accessibility and input validation

## Author

**Betül Bostan**

- [GitHub](https://github.com/betul-bostan)
- [LinkedIn](https://www.linkedin.com/in/bet%C3%BCl-bostan-2105942b2/)
