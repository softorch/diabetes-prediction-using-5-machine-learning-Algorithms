# Diabetes Prediction Using Machine Learning

## Overview

This project predicts the likelihood of diabetes in patients based on clinical symptoms. It covers the full machine learning pipeline: exploratory data analysis (EDA), data preprocessing, model training, comparison, and final prediction using the best-performing model.

The project was built using Python in Google Colab and leverages both classical machine learning algorithms and a deep learning model.

---

## Dataset

**File:** `diabetes.csv`

- **Source:** Early-stage diabetes risk prediction dataset
- **Records:** 520 patients
- **Features:** 17 columns — Age, Gender, and 15 symptom-based features
- **Target:** `class` — `Positive` or `Negative` for diabetes

### Features

| Feature | Type |
|---|---|
| Age | Numerical |
| Gender | Categorical |
| Polyuria | Categorical (Yes/No) |
| Polydipsia | Categorical (Yes/No) |
| Sudden weight loss | Categorical (Yes/No) |
| Weakness | Categorical (Yes/No) |
| Polyphagia | Categorical (Yes/No) |
| Genital thrush | Categorical (Yes/No) |
| Visual blurring | Categorical (Yes/No) |
| Itching | Categorical (Yes/No) |
| Irritability | Categorical (Yes/No) |
| Delayed healing | Categorical (Yes/No) |
| Partial paresis | Categorical (Yes/No) |
| Muscle stiffness | Categorical (Yes/No) |
| Alopecia | Categorical (Yes/No) |
| Obesity | Categorical (Yes/No) |

---

## Project Structure

```
├── diabetes.csv                        # Dataset
├── Dataprep_EDA for diabetes.ipynb     # Exploratory Data Analysis notebook
├── Diabetes_prediction.ipynb           # Model training and prediction notebook
└── README.md                           # Project documentation
```

---

## Notebooks

### 1. `Dataprep_EDA for diabetes.ipynb`
Performs exploratory data analysis using the `dataprep` library and `seaborn`. Key findings:
- More male respondents than female in the dataset
- Polyuria and Polydipsia are significantly associated with positive diabetes cases
- Most affected age range: 30–81 years
- Majority of patients do not have genital thrush; those who do are mostly aged 40–55

### 2. `Diabetes_prediction.ipynb`
Handles preprocessing, model training, comparison, and final predictions:
- Categorical features encoded using `LabelEncoder`
- Data split: 70% training, 15% validation, 15% test
- Five classical ML models trained and compared
- ANN model built with TensorFlow/Keras
- Final predictions exported using Random Forest

---

## Models & Results

| Model | Accuracy |
|---|---|
| **Random Forest** | **98.7%** |
| Decision Tree | 97.4% |
| Naive Bayes (GaussianNB) | 92.3% |
| ANN (TensorFlow/Keras) | 92.3% |
| K-Nearest Neighbors (k=5) | 89.7% |
| Support Vector Machine (SVM) | 66.7% |

**Final Model:** Random Forest — achieved ~99% accuracy on the test set.

### ANN Architecture
- Input: 16 features
- Hidden Layer 1: 64 neurons, ReLU activation
- Hidden Layer 2: 64 neurons, ReLU activation
- Output Layer: 1 neuron, Sigmoid activation
- Optimizer: Adam | Loss: Binary Crossentropy | Epochs: 90

---

## Technologies Used

- Python 3
- Google Colab
- pandas, NumPy
- seaborn, matplotlib
- scikit-learn
- TensorFlow / Keras
- dataprep

---

## How to Run

1. Clone this repository:
   ```bash
   git clone https://github.com/YOUR_USERNAME/diabetes-prediction.git
   cd diabetes-prediction
   ```

2. Upload the notebooks to [Google Colab](https://colab.research.google.com/)

3. Upload `diabetes.csv` to your Google Drive and update the file path in the notebooks:
   ```python
   df = pd.read_csv('/content/drive/MyDrive/your-folder/diabetes.csv')
   ```

4. Run the EDA notebook first, then the prediction notebook.

---

## Results

Random Forest was selected as the final model due to its superior performance. Final test accuracy: **~99%**. Predictions are saved to a CSV file with patient Age and the predicted diabetes indicator.

---

## Author

**Chiemena**
