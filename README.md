# 🤖 ML AutoPilot – Machine Learning Automation

An interactive **Machine Learning Automation Web Application** built using Python and Streamlit to simplify the end-to-end machine learning workflow for customer churn prediction.

## 📌 Project Overview

ML AutoPilot provides a user-friendly interface to perform essential machine learning tasks without manually executing each step through separate scripts.

The application guides users through dataset exploration, cleaning, preprocessing, model training, optimization, evaluation, and result downloads.

## ✨ Features

- 📂 **Dataset Upload** – Upload CSV datasets and explore their structure.
- 📊 **Exploratory Data Analysis (EDA)** – Visualize distributions, customer churn patterns, and feature correlations.
- 🧹 **Data Cleaning** – Handle missing values and duplicate records.
- 🔄 **Data Preprocessing** – Encode categorical variables and scale numerical features.
- ✂️ **Train-Test Split** – Divide data into training and testing sets for model evaluation.
- 🧠 **Model Selection** – Train and evaluate multiple machine learning algorithms.
- ⚙️ **Model Optimization** – Perform hyperparameter tuning using GridSearchCV.
- 📈 **Performance Evaluation** – Analyze model accuracy, classification reports, and confusion matrices.
- 📥 **Results & Download** – Download processed datasets, predictions, trained models, and result summaries.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Application development and machine learning |
| Streamlit | Interactive web application interface |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning, preprocessing, evaluation, and optimization |

## 🤖 Machine Learning Algorithms

The application supports:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- K-Nearest Neighbors (KNN)

## 📂 Project Structure

```text
ML_Automation_Project/
│
├── .github/
├── app.py
├── requirements.txt
├── .gitignore
├── Churn_Modelling.csv
└── README.md
```

## 🚀 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/ML-AutoPilot.git
```

### 2. Navigate to the Project Directory

```bash
cd ML-AutoPilot
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📊 Dataset

The project uses the Bank Customer Churn dataset to analyze customer behavior and predict whether a customer is likely to leave the bank.

**Target Variable:** `Exited`

- `0` – Customer stays
- `1` – Customer exits

## 🎯 Project Objective

To simplify the machine learning workflow by integrating data analysis, preprocessing, model training, optimization, and evaluation into a single interactive application.

## 👩‍💻 Author

**Vaishnavi**

B.Tech Computer Science Engineering Graduate

## ⭐ Acknowledgements

This project was developed as an academic machine learning automation project using Python and open-source machine learning libraries.
