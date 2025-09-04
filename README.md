# Obesity Analysis Project

This project analyzes a dataset containing information about obesity levels and various lifestyle factors. The analysis includes exploratory data analysis, statistical analysis, and machine learning modeling to predict obesity levels.

## Project Structure

```
.
├── README.md
├── requirements.txt
├── obesity_analysis.py
├── Updated_Obesity_Dataset.csv
├── analysis_results.txt (generated)
└── visualizations/
    ├── age_distribution.png
    ├── bmi_distribution.png
    ├── obesity_levels.png
    ├── obesity_by_gender.png
    ├── correlation_matrix.png
    └── feature_importance.png
```

## Dataset Description

The dataset includes the following features:
- Age: Age of the individual
- Gender: Gender of the individual
- Height: Height in meters
- Weight: Weight in kilograms
- CALC: Consumption of alcohol
- FAVC: Frequent consumption of high caloric food
- FCVC: Frequency of consumption of vegetables
- NCP: Number of main meals
- SCC: Calories consumption monitoring
- SMOKE: Smoking habits
- CH2O: Water consumption
- FAF: Physical activity frequency
- TUE: Time using technology devices
- CAEC: Consumption of food between meals
- MTRANS: Transportation used
- NObeyesdad: Obesity level (target variable)

## Setup and Installation

1. Clone this repository
2. Create a virtual environment (recommended):
   ```
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install required packages:
   ```
   pip install -r requirements.txt
   ```

## Running the Analysis

To run the analysis:
```
python obesity_analysis.py
```

This will:
1. Load and preprocess the data
2. Generate visualizations
3. Train a Random Forest model
4. Save analysis results and visualizations

## Results

The analysis results will be saved in `analysis_results.txt`, and visualizations will be saved in PNG format. The analysis includes:
- Basic statistical analysis
- Distribution of various features
- Correlation analysis
- Machine learning model performance
- Feature importance analysis

## Machine Learning Model

The project uses a Random Forest Classifier to predict obesity levels based on the given features. The model's performance metrics and feature importance are included in the analysis results. 