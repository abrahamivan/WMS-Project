# Warehouse Management System (WMS) Analytics Dashboard

## Overview
This project is an interactive Warehouse Management System (WMS) dashboard built with Python and Streamlit. Designed with a focus on supply chain optimization and data analytics, it provides a comprehensive view of inventory flow, bridging the gap between warehouse dispatch and retail sales performance. By leveraging historical sales data, the dashboard applies descriptive, diagnostic, and predictive analytics to help streamline industrial operations, improve transfer efficiency, and forecast future retail demand.

## Key Features
* **Descriptive Analytics:** Provides a high-level overview of historical supply chain performance. Includes key performance indicators (KPIs) for total retail sales, warehouse sales, and retail transfers. Features time-series trends and volume breakdowns by item type and supplier to track inventory movement.
* **Diagnostic Analytics:** Focuses on root cause analysis. Investigates the relationship between retail transfers and actual sales outputs to determine transfer efficiency. Includes correlation matrices and supplier-specific drill-downs to identify dead stock or overstocking issues.
* **Predictive Analytics:** Utilizes machine learning to forecast outcomes. A Random Forest Regression model is trained on historical data to predict expected retail sales based on planned retail transfers and warehouse sales, allowing for scenario simulation to prevent inventory imbalances.

## Technology Stack
* **Language:** Python 3
* **Framework:** Streamlit
* **Data Manipulation:** Pandas
* **Machine Learning:** Scikit-learn (RandomForestRegressor)
* **Data Visualization:** Plotly, Seaborn, Matplotlib
* **Development Environment:** Visual Studio Code

## Dataset Description
The application processes a dataset (`Warehouse_and_Retail_Sales.csv`) containing the following supply chain metrics:
* `YEAR` and `MONTH`: For time-series analysis.
* `SUPPLIER`: The origin of the inventory.
* `ITEM TYPE` and `ITEM CODE`: Categorization and identification of goods.
* `RETAIL SALES`: Volume sold at the retail level.
* `WAREHOUSE SALES`: Volume sold directly from the warehouse.
* `RETAIL TRANSFERS`: Volume moved from the warehouse to retail locations.

## Installation and Setup Instructions

**1. Clone the repository**
```bash
git clone [https://github.com/YourUsername/YourRepositoryName.git](https://github.com/YourUsername/YourRepositoryName.git)
cd YourRepositoryName
```

**2. Set up a virtual environment**
```bash
python -m venv venv
```
* On Windows: `venv\Scripts\activate`
* On macOS/Linux: `source venv/bin/activate`

**3. Install dependencies**
```bash
pip install streamlit pandas plotly scikit-learn seaborn matplotlib
```

**4. Add the dataset**
Ensure `Warehouse_and_Retail_Sales.csv` is placed in the root directory.

**5. Run the application**
```bash
streamlit run app.py
```
The dashboard will open locally at `http://localhost:8501`.
