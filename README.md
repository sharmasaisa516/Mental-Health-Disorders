# 🧠 Mental Health Disorder Analysis — India

An interactive **Streamlit-based data analysis and machine-learning dashboard** designed to explore, analyze, and visualize mental-health-related data across India.

The project provides interactive visualizations, statistical summaries, data filtering, and a machine-learning prediction workflow to examine mental-health disorder patterns, age-wise and gender-wise distributions, and state-wise variations in the available dataset.

## 🌐 Live Application

<https://mental-health-disorders-erewzlvxkynvtjwpdpgjax.streamlit.app/>

**GitHub Repository:**  
https://github.com/sharmasaisa516/Mental-Health-Disorders

## 🚀 Features

- **Home Dashboard:** Overview of the project and dataset.
- **Disorder Analysis:** Explore different mental-health disorders using interactive charts.
- **Age & Gender Analysis:** Analyze data across age groups and gender categories.
- **State-wise Analysis:** Explore geographical distributions across Indian states.
- **Data Explorer:** View dataset records and explore individual columns.
- **Interactive Visualizations:** Dynamic charts created using Plotly.
- **Data Filtering:** Filter records by disorder and location.
- **CSV Download:** Download filtered dataset records for further analysis.
- **Dataset Summary:** View dataset previews and column information.
- **Machine Learning Model:** Includes trained model files and supporting preprocessing objects for the prediction workflow.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Pandas | Data processing and manipulation |
| NumPy | Numerical operations |
| Plotly | Interactive data visualization |
| Scikit-learn | Machine learning and preprocessing |
| Joblib / Pickle | Model and object serialization |

## 📁 Project Structure

```text
Mental-Health-Disorders/
│
├── app.py
├── train_model.py
├── FINAL_DATA.csv
├── requirements.txt
├── README.md
│
├── models/
│   ├── encoders.pkl
│   ├── model.pkl
│   └── scaler.pkl
│
└──
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/sharmasaisa516/Mental-Health-Disorders.git
```

### 2. Navigate to the Project Directory

```bash
cd Mental-Health-Disorders
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

### 5. Open the Dashboard

Open the following URL in your browser:

```text
http://localhost:8501
```

## 📊 Dataset Information

The project uses the following dataset:

`FINAL_DATA.csv`

The dataset is used for data exploration, statistical summaries, filtering, and interactive visualizations.

The dashboard helps users explore available mental-health-related records across different categories.

## 🤖 Machine Learning Model

The project includes a machine-learning model and supporting preprocessing files stored in the `models/` directory.

| File | Purpose |
|---|---|
| `model.pkl` | Saved trained machine-learning model |
| `encoders.pkl` | Saved encoding objects |
| `scaler.pkl` | Saved feature scaling object |

The `train_model.py` file contains the model training workflow.

These saved files support the prediction workflow in the application, where implemented.

## 🎯 Project Objectives

1. To explore mental-health-related data across India.
2. To analyze disorder patterns using data visualization techniques.
3. To examine age-wise and gender-wise distributions.
4. To explore state-wise variations in the available dataset.
5. To develop an interactive platform for data exploration.
6. To understand the practical application of machine-learning techniques.
7. To improve practical knowledge of Python, Pandas, Streamlit, and Plotly.

## 📌 Important Disclaimer

This project is developed strictly for **educational and data-analysis purposes**.

- It is not a medical diagnostic tool.
- It should not be used as a substitute for professional mental-health assessment or treatment.
- Dataset row counts do not necessarily represent unique patients or population prevalence.
- Findings should be interpreted according to the dataset's coverage, quality, and limitations.
- Machine-learning predictions should not be treated as medical advice.

## 👩‍💻 Author

**Saisa**

GitHub: [@sharmasaisa516](https://github.com/sharmasaisa516)

---

⭐ If you find this project useful, consider giving the repository a star!
