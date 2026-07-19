# 💳 Intelligent Credit Card Fraud Detection Using Explainable AI

An intelligent machine learning application designed to detect fraudulent credit card transactions with high accuracy. The project compares multiple machine learning models to identify the best-performing classifier and incorporates **Explainable AI (XAI)** techniques using **SHAP** and **LIME** to provide transparent and interpretable predictions. An interactive **Streamlit** dashboard enables users to visualize data, compare model performance, and perform real-time fraud detection.

---

## 📌 Features

- 🔍 Detect fraudulent credit card transactions using machine learning
- 🤖 Train and compare multiple classification models
- 📊 Evaluate models using comprehensive performance metrics
- 📈 Visualize transaction data through interactive dashboards
- 🧠 Explain model predictions using **SHAP** and **LIME**
- ⚡ Perform real-time fraud prediction
- 🎯 Display feature importance and model insights
- 💻 Interactive Streamlit web application

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- XGBoost

### Explainable AI (XAI)
- SHAP
- LIME

### Data Processing
- Pandas
- NumPy

### Visualization
- Matplotlib
- Plotly

### Web Framework
- Streamlit

---

## 📂 Project Structure

```text
Credit-Card-Fraud-Detection/
│── app.py
│── models/
│── notebooks/
│── data/
│── assets/
│── requirements.txt
│── README.md
```

---

## ⚙️ Workflow

1. Load and preprocess the credit card transaction dataset.
2. Perform exploratory data analysis (EDA).
3. Train multiple machine learning models.
4. Compare model performance using evaluation metrics.
5. Select the best-performing model.
6. Generate prediction explanations using SHAP and LIME.
7. Deploy the model through an interactive Streamlit dashboard.
8. Perform real-time fraud prediction and visualize results.

---

## 📊 Models Compared

- Decision Tree (CART)
- Random Forest
- XGBoost
- Artificial Neural Network (ANN)

---

## 📈 Model Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- PR-AUC Score
- Confusion Matrix
- Classification Report

---

## 🔍 Explainable AI

The project integrates **SHAP** and **LIME** to improve model transparency by:

- Explaining individual fraud predictions
- Identifying the most influential transaction features
- Visualizing feature importance
- Helping users understand why a transaction is classified as fraudulent or legitimate

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Credit-Card-Fraud-Detection.git
```

Navigate to the project directory:

```bash
cd Credit-Card-Fraud-Detection
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app.py
```

---

## 📊 Dashboard Features

The Streamlit dashboard includes:

- Dataset Overview
- Exploratory Data Analysis (EDA)
- Model Performance Comparison
- Confusion Matrix Visualization
- ROC & Precision-Recall Curves
- SHAP Feature Importance
- LIME Local Explanations
- Real-Time Fraud Prediction

---

## 🎯 Learning Outcomes

This project provided hands-on experience in:

- Machine Learning model development and evaluation
- Fraud detection on highly imbalanced datasets
- Feature engineering and data preprocessing
- Explainable AI using SHAP and LIME
- Model comparison and performance analysis
- Interactive dashboard development with Streamlit
- Building an end-to-end AI-powered fraud detection system

---

## 🚀 Future Enhancements

- Deep learning-based fraud detection
- Real-time transaction monitoring
- Automated model retraining
- Cloud deployment
- API integration for live fraud detection
- Advanced anomaly detection techniques

---

## 🤝 Contributing

Contributions are welcome! Feel free to fork the repository, open issues, or submit pull requests.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👩‍💻 Author

**Aswini Ambati**

If you found this project useful, consider giving it a ⭐ on GitHub!
