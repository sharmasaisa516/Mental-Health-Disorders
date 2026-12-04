# Mental Health Disorder Analysis — India

An interactive **Streamlit-based data analysis dashboard** designed to explore, visualize, and understand mental-health-related data across India.

The project provides interactive visualizations and filtering options to examine disorder patterns, age and gender distributions, and state-wise data.

## Features

- **Home Dashboard:** Overview of the project and dataset.
- **Disorder Analysis:** Explore different mental-health disorders using interactive charts.
- **Age & Gender Analysis:** Analyze data across age groups and gender categories.
- **State-wise Analysis:** Explore the geographical distribution of available mental-health data across Indian states.
- **Data Explorer:** View dataset records and explore individual columns.
- **Interactive Visualizations:** Dynamic charts created using Plotly.
- **Data Filtering:** Filter records by disorder and location.
- **CSV Download:** Download filtered dataset records for further analysis.
- **Dataset Summary:** View dataset previews and column information.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Streamlit | Interactive web application |
| Pandas | Data processing and manipulation |
| Plotly | Interactive data visualization |

## Project Structure

```text
Mental_Health_Disorder_Analysis/
│
├── app.py
├── cleaned_india_mental_disorder_data.csv
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone or Download the Project

Download the project files and extract them into a folder.

### 2. Open the Project Folder

Open a terminal or command prompt inside the project directory.

### 3. Install Dependencies

Run the following command:

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

Execute:

```bash
streamlit run app.py
```

### 5. Open the Dashboard

After running the command, Streamlit will display a local URL in the terminal.

Usually:

```text
http://localhost:8501
```

Open this URL in your web browser to access the dashboard.

## Dataset Information

The project uses the supplied CSV dataset:

`cleaned_india_mental_disorder_data.csv`

The dataset is used to explore mental-health-related information through filtering, statistical summaries, and interactive visualizations.

## Project Objectives

1. To explore mental-health-related data across India.
2. To analyze disorder patterns using data visualization.
3. To examine age-wise and gender-wise distributions.
4. To explore state-wise variations in the available dataset.
5. To provide an interactive platform for data exploration.
6. To make dataset insights easier to understand and interpret.

## Important Disclaimer

This project is developed strictly for **educational and data-analysis purposes**.

It is not a medical diagnostic tool and should not be used as a substitute for professional mental-health assessment or treatment.

Dataset row counts do not necessarily represent unique patients or population prevalence. The findings should be interpreted according to the dataset's coverage, quality, and limitations.

## Author

Developed as an educational project using Python, Streamlit, Pandas, and Plotly.