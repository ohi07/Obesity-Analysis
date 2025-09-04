import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                           precision_recall_curve, roc_curve, auc,
                           precision_score, recall_score, accuracy_score)
import warnings
import os
warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Create visualizations directory if it doesn't exist
if not os.path.exists('visualizations'):
    os.makedirs('visualizations')

# Create a function to save plots
def save_plot(name):
    plt.savefig(f'visualizations/{name}.png', dpi=300, bbox_inches='tight')
    plt.close()

# 1. Data Loading and Initial Exploration
print("Loading and exploring the dataset...")
df = pd.read_csv('Updated_Obesity_Dataset.csv')

# Basic dataset information
print("\nDataset Overview:")
print(df.info())
print("\nBasic Statistics:")
print(df.describe())

# 2. Data Preprocessing and Fault Detection
print("\nChecking for missing values:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# Handle missing values
df = df.dropna()
print("\nShape after handling missing values:", df.shape)

# Encode categorical variables
le = LabelEncoder()
categorical_columns = ['Gender', 'CALC', 'FAVC', 'SCC', 'SMOKE', 
                      'family_history_with_overweight', 'CAEC', 'MTRANS', 'NObeyesdad']
for col in categorical_columns:
    df[col] = le.fit_transform(df[col])

# 3. Exploratory Data Analysis

# Feature types analysis
numeric_features = df.select_dtypes(include=[np.number]).columns
categorical_features = df.select_dtypes(exclude=[np.number]).columns

print("\nFeature Types:")
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))

# Correlation matrix
plt.figure(figsize=(12, 10))
correlation = df[numeric_features].corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', center=0)
plt.title('Correlation Matrix')
save_plot('correlation_matrix')

# Class distribution (Imbalance check)
plt.figure(figsize=(12, 6))
class_dist = df['NObeyesdad'].value_counts()
sns.barplot(x=class_dist.index, y=class_dist.values)
plt.title('Class Distribution (Imbalance Check)')
plt.xticks(rotation=45)
save_plot('class_distribution')

# Additional EDA plots
# Age distribution
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Age', bins=30)
plt.title('Age Distribution')
save_plot('age_distribution')

# BMI calculation and distribution
df['BMI'] = df['Weight'] / (df['Height'] ** 2)
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='BMI', bins=30)
plt.title('BMI Distribution')
save_plot('bmi_distribution')

# Gender distribution across obesity levels
plt.figure(figsize=(12, 6))
sns.countplot(data=df, x='NObeyesdad', hue='Gender')
plt.xticks(rotation=45)
plt.title('Obesity Levels by Gender')
save_plot('obesity_by_gender')

# 4. Feature Scaling
scaler = StandardScaler()
features_to_scale = ['Age', 'Height', 'Weight', 'FCVC', 'NCP', 'CH2O', 'FAF', 'TUE']
df[features_to_scale] = scaler.fit_transform(df[features_to_scale])

# 5. Dataset Splitting
X = df.drop(['NObeyesdad', 'BMI'], axis=1)
y = df['NObeyesdad']

# Using stratified split to handle class imbalance
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                    stratify=y, random_state=42)

# 6. Model Training and Evaluation
models = {
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Naive Bayes': GaussianNB(),
    'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), 
                                  max_iter=1000, random_state=42)
}

# Dictionary to store results
results = {
    'Accuracy': [],
    'Precision': [],
    'Recall': [],
    'Model': []
}

# Train and evaluate each model
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    
    # Store results
    results['Model'].append(name)
    results['Accuracy'].append(accuracy)
    results['Precision'].append(precision)
    results['Recall'].append(recall)
    
    # Print detailed classification report
    print(f"\n{name} Classification Report:")
    print(classification_report(y_test, y_pred))
    
    # Plot confusion matrix
    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    save_plot(f'confusion_matrix_{name.lower().replace(" ", "_")}')

# Plot model comparison
results_df = pd.DataFrame(results)

# Accuracy comparison
plt.figure(figsize=(12, 6))
sns.barplot(x='Model', y='Accuracy', data=results_df)
plt.title('Model Accuracy Comparison')
plt.xticks(rotation=45)
save_plot('model_accuracy_comparison')

# Precision-Recall comparison
plt.figure(figsize=(12, 6))
width = 0.35
x = np.arange(len(results_df['Model']))
plt.bar(x - width/2, results_df['Precision'], width, label='Precision')
plt.bar(x + width/2, results_df['Recall'], width, label='Recall')
plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Precision-Recall Comparison')
plt.xticks(x, results_df['Model'], rotation=45)
plt.legend()
plt.tight_layout()
save_plot('precision_recall_comparison')

# Save results to a text file
with open('analysis_results.txt', 'w') as f:
    f.write("Obesity Analysis Results\n")
    f.write("=======================\n\n")
    
    f.write("1. Dataset Overview\n")
    f.write("------------------\n")
    f.write(f"Total number of records: {len(df)}\n")
    f.write(f"Number of features: {len(df.columns)}\n")
    f.write(f"Number of numeric features: {len(numeric_features)}\n")
    f.write(f"Number of categorical features: {len(categorical_features)}\n\n")
    
    f.write("2. Missing Values\n")
    f.write("--------------\n")
    f.write(str(missing_values[missing_values > 0]))
    f.write("\n\n")
    
    f.write("3. Class Distribution\n")
    f.write("------------------\n")
    f.write(str(class_dist))
    f.write("\n\n")
    
    f.write("4. Model Performance\n")
    f.write("-----------------\n")
    f.write(str(results_df))
    f.write("\n\n")
    
    f.write("5. Detailed Model Reports\n")
    f.write("---------------------\n")
    for name, model in models.items():
        f.write(f"\n{name}:\n")
        y_pred = model.predict(X_test)
        f.write(classification_report(y_test, y_pred))
        f.write("\n") 