# Heart Disease Prediction using Machine Learning

A machine learning project that predicts whether a person has heart disease or not, based on health details like age, blood pressure, cholesterol, chest pain type and max heart rate.

## Problem Statement

Heart disease is one of the most common health problems. The goal of this project is to build a model that can look at a patient's health data and predict:

- `0` = No heart disease
- `1` = Heart disease

This is a **binary classification** problem.

## Dataset

- Source: Heart Failure Prediction Dataset (Kaggle)
- Rows: 918 patients
- Columns: 12 (11 input features and 1 target)
- Missing values: none, but Cholesterol and RestingBP had invalid zero values
- Duplicate rows: none

| Feature | Type | Description |
|---|---|---|
| Age | Numerical | Age of the patient |
| Sex | Categorical | M or F |
| ChestPainType | Categorical | ATA, NAP, ASY, TA |
| RestingBP | Numerical | Resting blood pressure |
| Cholesterol | Numerical | Serum cholesterol |
| FastingBS | Categorical | 1 if fasting blood sugar is above 120, else 0 |
| RestingECG | Categorical | Normal, ST, LVH |
| MaxHR | Numerical | Maximum heart rate achieved |
| ExerciseAngina | Categorical | Y or N |
| Oldpeak | Numerical | ST depression value |
| ST_Slope | Categorical | Up, Flat, Down |
| HeartDisease | Target | 0 or 1 |

## Tools and Libraries

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Jupyter Notebook

## Project Steps

### 1. Data Understanding
Checked the shape, data types, summary statistics, null values and duplicates using `head()`, `info()`, `shape`, `describe()`, `isnull()` and `duplicated()`.

### 2. Target Check
About 508 patients have heart disease (1) and about 410 do not (0). The data is fairly balanced, so no extra balancing was needed.

### 3. Data Cleaning
- Cholesterol had 172 rows with value 0 and RestingBP had 1 row with value 0. These values are not possible, so they are treated as missing.
- The zero values were replaced with the mean of the non-zero values (Cholesterol: 244.64, RestingBP: 132.54).

### 4. Exploratory Data Analysis (EDA)
- Histograms with KDE to check the distribution of Age, RestingBP, Cholesterol and MaxHR
- Count plots with `hue` to compare categorical columns with HeartDisease
- Box plot of Cholesterol vs HeartDisease
- Violin plot of Age vs HeartDisease
- Correlation heatmap for numerical columns

### 5. Key Insights
- Older patients are more likely to have heart disease (median age is about 57 for the disease group and about 51 for the no disease group).
- Oldpeak (0.40) and MaxHR (-0.40) have the strongest relation with HeartDisease.
- Age (0.28) and FastingBS (0.27) have a weak positive relation.
- Cholesterol (0.094) and RestingBP (0.12) have a very weak relation.
- No two features are highly correlated with each other.

### 6. Data Preprocessing
- **One hot encoding** with `pd.get_dummies(drop_first=True)` for text columns
- **Train test split** of 80 and 20, with `stratify=y` and `random_state=42` (734 train rows and 184 test rows)
- **Standard scaling** with `StandardScaler`. The scaler is fitted on train data only and then applied to test data, to avoid data leakage.

### 7. Model Building
Five models were trained on the same data and compared using Accuracy and F1 Score:

- Logistic Regression
- K Nearest Neighbors (KNN)
- Naive Bayes
- Decision Tree
- Support Vector Machine (RBF kernel)

## Results

| Model | Accuracy | F1 Score |
|---|---|---|
| Logistic Regression | 0.8913 | 0.9029 |
| KNN | 0.8913 | 0.9029 |
| Naive Bayes | 0.8750 | 0.8844 |
| SVM (RBF Kernel) | 0.8587 | 0.8750 |
| Decision Tree | 0.7228 | 0.7463 |

**Best models:** Logistic Regression and KNN, with about 89 percent accuracy and 0.90 F1 score.

The Decision Tree performed the worst, most likely because a single tree overfits the training data.

## How to Run

1. Clone the repository
   ```
   git clone https://github.com/Shitalpatidar/heart-disease-prediction.git
   ```
2. Install the libraries
   ```
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
   ```
3. Keep `heart.csv` in the same folder as the notebook
4. Open the notebook and run all cells
   ```
   jupyter notebook
   ```

## Future Improvements

- Add a confusion matrix, precision and recall for the best model
- Use cross validation and hyperparameter tuning with GridSearchCV
- Try ensemble models like Random Forest and XGBoost
- Fill missing values after the train test split, using the train data only
- Save the best model and build a simple web app for prediction

## Author

**Shital Patidar**

- LinkedIn: https://www.linkedin.com/in/shital-patidar-b99370271
- GitHub: https://github.com/Shitalpatidar
