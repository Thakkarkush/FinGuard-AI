# FinGuard AI
### Smart Business Financial Health, Risk Detection & Decision Support System

FinGuard AI is a machine learning-based business financial analysis and decision support application developed using Python and Streamlit. It helps businesses understand their financial performance, identify unusual transactions, analyze customer behavior, predict future revenue, and generate data-driven business recommendations.

The application allows users to upload their own sales or transaction datasets and automatically performs data processing, financial analysis, machine learning, and visualization.

---

## 1. Project Overview

Businesses generate large amounts of financial and transactional data. However, analyzing this data manually can be time-consuming and may make it difficult to identify financial risks, customer trends, and future revenue opportunities.

FinGuard AI addresses this problem by providing an integrated platform for:

- Financial performance monitoring.
- Sales and revenue analysis.
- Unusual transaction detection.
- Customer segmentation and intelligence.
- Revenue forecasting.
- Machine learning model evaluation.
- Data-driven business recommendations.

**Project Type:** College PBL / Internship Project  
**Technical Level:** Intermediate – Machine Learning Focused  
**Domain:** Business, Finance and Accounting  
**Development Duration:** 1 Month  
**Team Size:** 2–3 Members

---

## 2. Key Features

### 2.1 Dashboard
- Displays important financial KPIs.
- Provides an overview of business performance.
- Visualizes revenue, sales, and profit trends.
- Helps users understand overall financial health.

### 2.2 Dataset Analysis
- Supports CSV and Excel dataset uploads.
- Automatically identifies relevant dataset columns.
- Performs data cleaning and preprocessing.
- Displays dataset structure and statistical summaries.
- Provides graphical analysis of business data.

### 2.3 Anomaly Detection
- Uses the Isolation Forest machine learning algorithm.
- Identifies unusual financial transactions.
- Highlights potentially suspicious sales records.
- Helps businesses investigate unexpected transaction patterns.

### 2.4 Customer Intelligence
- Analyzes customer purchasing behavior.
- Calculates Recency, Frequency, and Monetary (RFM) metrics.
- Applies K-Means clustering for customer segmentation.
- Identifies valuable and inactive customer groups.

### 2.5 Revenue Prediction
- Uses historical revenue data to forecast future revenue.
- Supports daily and monthly forecasting where sufficient data is available.
- Uses machine learning-based forecasting techniques.
- Visualizes historical and predicted revenue trends.

### 2.6 Model Evaluation
- Evaluates machine learning model performance.
- Displays relevant evaluation metrics.
- Helps understand prediction accuracy and model effectiveness.

### 2.7 Business Recommendations
- Generates recommendations based on analyzed business data.
- Highlights important financial trends.
- Identifies potential business improvement opportunities.
- Supports data-driven decision-making.

---

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Web application interface |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Scikit-learn | Machine learning algorithms |
| Plotly | Interactive charts and visualizations |
| Seaborn | Statistical data visualization |
| Matplotlib | Data visualization |
| OpenPyXL | Excel file processing |
| PyArrow | Efficient data handling |

---

## 4. Machine Learning Algorithms

FinGuard AI uses the following machine learning techniques:

| Algorithm | Application |
|---|---|
| Isolation Forest | Financial anomaly detection |
| K-Means Clustering | Customer segmentation |
| Random Forest Regressor | Revenue prediction |

Additional techniques include:

- Feature engineering.
- Data preprocessing.
- RFM analysis.
- Statistical analysis.
- Model evaluation using MAE, MSE and R² where applicable.

---

## 5. Project Structure

```text
FinGuard_AI/
│
├── app.py
│
├── data/
│
├── src/
│   ├── __init__.py
│   ├── data_cleaning.py
│   ├── data_loader.py
│   ├── financial_metrics.py
│   ├── anomaly_detection.py
│   ├── customer_intelligence.py
│   └── revenue_prediction.py
│
├── .venv/
│
├── .gitignore
├── requirements.txt
└── README.md
```

**Note:** The `.venv` directory is your local Python virtual environment and should not be uploaded to GitHub.

---

## 6. Installation and Setup

### Prerequisites

- Python 3.10 or newer.
- Visual Studio Code or another Python IDE.
- Git (optional).

### Step 1: Clone the Repository

```bash
git clone https://github.com/Thakkarkush/FinGuard-AI.git
```

### Step 2: Navigate to the Project

```bash
cd FinGuard-AI
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
python -m streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

---

## 7. How to Use

1. Start the FinGuard AI application.
2. Upload a CSV or Excel business transaction dataset.
3. Review the dataset and detected column mappings.
4. Complete the data cleaning and preprocessing process.
5. Explore the financial dashboard and dataset analysis.
6. Run anomaly detection to identify unusual transactions.
7. Analyze customer purchasing behavior and segments.
8. Generate future revenue predictions.
9. Review model evaluation results.
10. Explore business recommendations based on the uploaded data.

---

## 8. Dataset Requirements

FinGuard AI is designed to work with user-uploaded business transaction datasets.

Useful dataset columns may include:

- Invoice Date
- Customer ID
- Invoice Number
- Product Name
- Quantity
- Unit Price
- Total Amount
- Profit

The application attempts to identify relevant columns automatically. Actual analysis depends on the available dataset fields, data quality, and the requirements of individual modules.

**Supported formats:**
- CSV (`.csv`)
- Excel (`.xlsx`, `.xls` where supported by the installed dependencies)

---

## 9. Project Objectives

The main objectives of FinGuard AI are:

1. Develop an integrated financial analysis platform.
2. Apply machine learning to identify unusual financial transactions.
3. Understand customer behavior through RFM analysis and clustering.
4. Predict future revenue using historical business data.
5. Convert financial data into understandable business insights.
6. Support better business decisions through data analysis and machine learning.

---

## 10. Future Enhancements

Potential future improvements include:

- Integration with live accounting systems.
- Advanced financial risk prediction.
- Automated financial reporting.
- Expense and cash-flow forecasting.
- Multi-business and multi-branch analytics.
- Role-based access control.
- Cloud deployment.
- Advanced explainable AI capabilities.

---

## 11. Limitations

- Prediction quality depends on the quality and quantity of uploaded data.
- Anomaly detection identifies unusual patterns, not confirmed fraud.
- Customer segmentation depends on available customer transaction history.
- Revenue predictions are estimates and are not guaranteed future results.
- Business recommendations are analytical suggestions and should be reviewed before implementation.

---

## 12. Academic Information

**Project Name:** FinGuard AI – Smart Business Financial Health, Risk Detection & Decision Support System

**Project Category:** Machine Learning / Data Analytics

**Academic Purpose:** College Project-Based Learning (PBL) / Internship

**Department:** Computer Science and Engineering

**Academic Year:** 2026–2027

---

## 13. Author and Repository

**GitHub Repository:**  
https://github.com/Thakkarkush/FinGuard-AI

---

## 14. License

This project is developed for educational and academic purposes. Licensing and reuse permissions should follow the repository's selected license.

---

**FinGuard AI – Turning Business Data into Smarter Financial Decisions.**
