# Obesity Level Analysis and Prediction
## CSE422 Lab Project Report

### Table of Contents
1. Introduction
2. Dataset Description
3. Dataset Pre-processing
4. Dataset Splitting
5. Model Training & Testing
6. Model Selection/Comparison Analysis
7. Conclusion

### 1. Introduction
This project aims to analyze and predict obesity levels in individuals based on various lifestyle and physical factors. The motivation behind this project is to help identify key factors contributing to obesity and develop a reliable prediction model that can assist healthcare professionals in early intervention and personalized health recommendations.

The rising prevalence of obesity worldwide makes this analysis particularly relevant, as understanding the relationships between various lifestyle factors and obesity can help in developing targeted intervention strategies.

### 2. Dataset Description

#### Features Overview
- Total features: 16 (15 input features + 1 target variable)
- Number of data points: 2113
- Problem type: Classification (predicting obesity levels)
- Target variable: NObeyesdad (7 classes of obesity levels)

#### Feature Types
Quantitative Features:
- Age: Numeric (years)
- Height: Numeric (meters)
- Weight: Numeric (kilograms)
- FCVC: Numeric (frequency of vegetable consumption)
- NCP: Numeric (number of main meals)
- CH2O: Numeric (water consumption)
- FAF: Numeric (physical activity frequency)
- TUE: Numeric (time using technology devices)

Categorical Features:
- Gender: Binary (Male/Female)
- CALC: Categorical (alcohol consumption)
- FAVC: Binary (frequent consumption of high-caloric food)
- SCC: Binary (calories consumption monitoring)
- SMOKE: Binary (smoking habits)
- family_history_with_overweight: Binary
- CAEC: Categorical (food consumption between meals)
- MTRANS: Categorical (transportation used)

#### Correlation Analysis
The correlation heatmap (correlation_matrix.png) reveals several important relationships:
- Strong positive correlation between Weight and BMI
- Moderate positive correlation between Height and Weight
- Weak to moderate correlations between lifestyle factors and obesity levels

#### Class Distribution Analysis
The class distribution analysis (class_distribution.png) shows that:
- The dataset is slightly imbalanced
- Normal Weight and Overweight Level I are the most common classes
- Obesity Type II and III have fewer instances

### 3. Dataset Pre-processing

#### Faults and Solutions

1. Missing Values
   - Problem: Found missing values in Gender, CH2O columns
   - Solution: Removed rows with missing values due to small percentage (<1% of data)
   - Justification: Minimal impact on dataset size and better than imputation for this case

2. Categorical Values
   - Problem: Non-numeric categorical variables
   - Solution: Applied Label Encoding
   - Justification: Ordinal nature of some categories (e.g., frequency levels)

3. Feature Scaling
   - Problem: Different scales of numeric features
   - Solution: Applied StandardScaler to numeric features
   - Justification: Necessary for distance-based algorithms and neural networks

### 4. Dataset Splitting
- Method: Stratified Split (to maintain class distribution)
- Split ratio: 70% training, 30% testing
- Justification: Stratified splitting ensures representative class distribution in both sets

### 5. Model Training & Testing

Applied the following models:
1. K-Nearest Neighbors (KNN)
   - n_neighbors=5
   - Suitable for multi-class classification

2. Decision Tree
   - Default parameters with random_state=42
   - Good for capturing non-linear relationships

3. Logistic Regression
   - Multi-class classification (one-vs-rest)
   - max_iter=1000 for convergence

4. Naive Bayes
   - Gaussian Naive Bayes
   - Good baseline for classification tasks

5. Neural Network
   - Architecture: (100, 50) hidden layers
   - ReLU activation, Adam optimizer
   - max_iter=1000

### 6. Model Selection/Comparison Analysis

#### Accuracy Comparison
[Reference model_accuracy_comparison.png]
- Neural Network achieved highest accuracy
- KNN and Decision Tree showed competitive performance
- Logistic Regression performed moderately well

#### Precision-Recall Analysis
[Reference precision_recall_comparison.png]
- Neural Network showed best balance between precision and recall
- Decision Tree showed good precision but lower recall
- Naive Bayes had balanced but lower overall performance

#### Confusion Matrices
Individual confusion matrices for each model show:
- Neural Network: Best overall class prediction
- KNN: Good performance on majority classes
- Decision Tree: Some misclassification between adjacent obesity levels

### 7. Conclusion

#### Key Findings
1. The Neural Network model performed best overall, suggesting complex non-linear relationships in the data
2. Weight, BMI, and physical activity are the most influential features
3. The dataset shows some class imbalance, but models handled it well with stratification

#### Challenges Faced
1. Handling categorical variables appropriately
2. Balancing model complexity with performance
3. Dealing with slight class imbalance

#### Future Improvements
1. Feature engineering to create more informative features
2. Hyperparameter tuning for better model performance
3. Collecting more data for underrepresented classes 