# 🏦 Loan Status Prediction using Support Vector Machine (SVM)

A machine learning project that predicts whether a loan application will be **approved or rejected** based on applicant information, using a Support Vector Machine (SVM) classifier.

---

## 📌 Project Overview

Financial institutions receive thousands of loan applications and need an efficient, data-driven way to evaluate creditworthiness. This project builds a binary classification model that automates loan approval prediction based on applicant demographic and financial features.

| Property | Details |
|---|---|
| **Task** | Binary Classification (Loan Approved / Not Approved) |
| **Algorithm** | Support Vector Machine (SVM) with Linear Kernel |
| **Dataset Size** | 614 records × 13 features (480 after cleaning) |
| **Training Accuracy** | ~79.86% |
| **Testing Accuracy** | ~83.33% |
| **Model Persistence** | Saved via `pickle` |

---

## 📁 Project Structure

```
loan-status-prediction/
│
├── Project_6_Loan_Status_prediction.ipynb   # Main notebook
├── train.csv                                # Dataset (input)
├── loan_status_trained_model.sav            # Saved SVM model (generated)
└── README.md                                # Project documentation
```

---

## 📊 Dataset

The dataset (`train.csv`) contains historical loan application data with the following columns:

| Feature | Type | Description |
|---|---|---|
| `Loan_ID` | Categorical | Unique identifier (dropped before training) |
| `Gender` | Categorical | Male / Female |
| `Married` | Categorical | Yes / No |
| `Dependents` | Categorical | Number of dependents (0, 1, 2, 3+) |
| `Education` | Categorical | Graduate / Not Graduate |
| `Self_Employed` | Categorical | Yes / No |
| `ApplicantIncome` | Numerical | Monthly income of the applicant |
| `CoapplicantIncome` | Numerical | Monthly income of the co-applicant |
| `LoanAmount` | Numerical | Loan amount requested (in thousands) |
| `Loan_Amount_Term` | Numerical | Repayment term in months |
| `Credit_History` | Binary | Credit history meets guidelines (1) or not (0) |
| `Property_Area` | Categorical | Rural / Semiurban / Urban |
| `Loan_Status` | **Target** | Y (Approved) / N (Rejected) |

### Dataset Statistics

- **Raw records:** 614
- **Records after dropping nulls:** 480
- **Missing values (before cleaning):** Gender (13), Married (3), Dependents (15), Self_Employed (32), LoanAmount (22), Loan_Amount_Term (14), Credit_History (50)

---

## ⚙️ Methodology

### 1. Data Collection & Loading
The dataset is loaded from a CSV file into a Pandas DataFrame for inspection and preprocessing.

### 2. Exploratory Data Analysis (EDA)
- Checked dataset shape, data types, and statistical summaries
- Identified missing values per column
- Visualized loan approval rates segmented by **Education** and **Marital Status** using Seaborn countplots

### 3. Data Preprocessing

**Missing Value Handling:**
All rows containing null values were dropped, reducing the dataset from 614 to 480 records.

**Feature Engineering:**
- `Dependents` value `3+` was mapped to `4` to make the column fully numeric

**Label Encoding:**
All categorical features were encoded to numeric values:

| Column | Encoding |
|---|---|
| `Loan_Status` | Y → 1, N → 0 |
| `Gender` | Male → 1, Female → 0 |
| `Married` | Yes → 1, No → 0 |
| `Self_Employed` | Yes → 1, No → 0 |
| `Education` | Graduate → 1, Not Graduate → 0 |
| `Property_Area` | Rural → 0, Semiurban → 1, Urban → 2 |

### 4. Train-Test Split

```python
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.1, stratify=Y, random_state=2
)
```

| Split | Records |
|---|---|
| Full dataset | 480 |
| Training set | 432 |
| Test set | 48 |

- **10% test size** with **stratified sampling** to maintain class balance.

### 5. Model Training

A **Support Vector Machine** with a **linear kernel** was used:

```python
classifier = svm.SVC(kernel='linear')
classifier.fit(X_train, Y_train)
```

SVM finds the optimal hyperplane that best separates approved and rejected loan applications in the feature space.

### 6. Model Evaluation

| Dataset | Accuracy |
|---|---|
| Training Set | **79.86%** |
| Test Set | **83.33%** |

The model generalizes well — the slightly higher test accuracy indicates no overfitting on the training data.

### 7. Prediction System

A standalone prediction block allows inference on new applicant data:

```python
input_data = (1, 0, 1, 0, 0, 0, 9000, 990, 120, 180, 1)
# (Gender, Married, Dependents, Education, Self_Employed,
#  ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
#  Credit_History, Property_Area)

input_array = np.asarray(input_data).reshape(1, -1)
prediction = classifier.predict(input_array)

# Output: [1] → "The loan is approved"
```

### 8. Model Saving & Loading

The trained model is serialized using Python's `pickle` module:

```python
# Save
pickle.dump(classifier, open('loan_status_trained_model.sav', 'wb'))

# Load and reuse
loaded_model = pickle.load(open('loan_status_trained_model.sav', 'rb'))
```

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---|---|---|
| `pandas` | Latest | Data loading and manipulation |
| `numpy` | Latest | Array operations |
| `seaborn` | Latest | Data visualization |
| `scikit-learn` | Latest | SVM model, train-test split, accuracy scoring |
| `pickle` | Built-in | Model serialization |

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy seaborn scikit-learn
```

### Running the Project

1. Clone or download the repository
2. Place `train.csv` in the same directory as the notebook
3. Open `Project_6_Loan_Status_prediction.ipynb` in Jupyter Notebook or Google Colab
4. Run all cells sequentially

### Making Predictions

After training (or loading the saved model), provide applicant data in this order:

```python
input_data = (
    Gender,           # 1 = Male, 0 = Female
    Married,          # 1 = Yes, 0 = No
    Dependents,       # 0, 1, 2, 4 (4 represents 3+)
    Education,        # 1 = Graduate, 0 = Not Graduate
    Self_Employed,    # 1 = Yes, 0 = No
    ApplicantIncome,  # Monthly income (numeric)
    CoapplicantIncome,# Co-applicant income (numeric)
    LoanAmount,       # In thousands (numeric)
    Loan_Amount_Term, # In months (numeric)
    Credit_History,   # 1 = Good, 0 = Bad
    Property_Area     # 0 = Rural, 1 = Semiurban, 2 = Urban
)
```

---

## 📈 Results Summary

```
Training Accuracy : 79.86%
Testing Accuracy  : 83.33%
```

The linear SVM achieved **83.33% accuracy on unseen test data**, demonstrating strong generalization capability for this binary classification problem.

---

## 🔮 Potential Improvements

- **Handle missing values** with imputation (mean/mode) instead of dropping rows to retain more training data
- **Feature scaling** using `StandardScaler` or `MinMaxScaler`, which can improve SVM performance significantly
- **Hyperparameter tuning** with `GridSearchCV` to find the optimal `C` and `kernel` parameters
- **Try other kernels** such as RBF (Radial Basis Function) for potentially better non-linear separation
- **Cross-validation** (k-fold) for more robust accuracy estimation
- **Handle class imbalance** if present, using `class_weight='balanced'` in SVM
- **Feature importance analysis** using permutation importance or SHAP values

---

## 📝 Notes

- The `Loan_ID` column is dropped before training as it is a unique identifier with no predictive value
- A `FutureWarning` from pandas is triggered by the `.replace()` method — this can be resolved in future versions by using `.map()` or setting `pd.set_option('future.no_silent_downcasting', True)`
- The model warns about missing feature names during prediction on raw numpy arrays — this is expected behavior and does not affect prediction correctness

---

## 👤 Author

**Kaushal Sharma**
Project 6 — Machine Learning Series
