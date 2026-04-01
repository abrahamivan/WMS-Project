import streamlit as st
import pandas as pd
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="WMS Analytics Dashboard", page_icon="📦", layout="wide")

# DATA LOADING & PREPROCESSING

@st.cache_data
def load_data():
    df = pd.read_csv('Warehouse_and_Retail_Sales.csv')
    
    df.dropna(subset=['RETAIL SALES', 'WAREHOUSE SALES', 'RETAIL TRANSFERS'], inplace=True)
    
    if 'SUPPLIER' in df.columns:
        df['SUPPLIER'] = df['SUPPLIER'].str.replace('AZKO', 'SUPERINDO', case=False)
    
    df['DATE'] = pd.to_datetime(df['YEAR'].astype(str) + '-' + df['MONTH'].astype(str) + '-01')
    
    df.sort_values('DATE', inplace=True)
    return df

df = load_data()

# SIDEBAR NAVIGATION & FILTERS

st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2830/2830312.png", width=100)
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Analytics Module:", [
    "📊 Descriptive (Overview)", 
    "🔍 Diagnostic (Deep Dive)", 
    "🤖 Predictive (Machine Learning)"
])

st.sidebar.markdown("---")
st.sidebar.header("Global Filters")

selected_year = st.sidebar.multiselect("Select Year", options=df['YEAR'].unique(), default=df['YEAR'].unique())
selected_item_type = st.sidebar.multiselect("Select Item Type", options=df['ITEM TYPE'].unique(), default=df['ITEM TYPE'].unique())

filtered_df = df[(df['YEAR'].isin(selected_year)) & (df['ITEM TYPE'].isin(selected_item_type))]

# PAGE 1: DESCRIPTIVE ANALYTICS
if page == "📊 Descriptive (Overview)":
    st.title("📊 Descriptive Analytics: Warehouse Overview")
    st.markdown("Ivan Abraham - 123190017")
    st.markdown("Analyze historical performance, key performance indicators, and overall supply chain flow.")
    
    st.subheader("Key Performance Indicators (KPIs)")
    col1, col2, col3, col4 = st.columns(4)
    
    total_retail = filtered_df['RETAIL SALES'].sum()
    total_warehouse = filtered_df['WAREHOUSE SALES'].sum()
    total_transfers = filtered_df['RETAIL TRANSFERS'].sum()
    total_items = filtered_df['ITEM CODE'].nunique()
    
    col1.metric("Total Retail Sales", f"{total_retail:,.0f} Units")
    col2.metric("Total Warehouse Sales", f"{total_warehouse:,.0f} Units")
    col3.metric("Total Retail Transfers", f"{total_transfers:,.0f} Units")
    col4.metric("Unique Items Tracked", f"{total_items:,}")
    
    st.markdown("---")
    
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Sales Volume Over Time")
        trend_data = filtered_df.groupby('DATE')[['RETAIL SALES', 'WAREHOUSE SALES']].sum().reset_index()
        fig_trend = px.line(trend_data, x='DATE', y=['RETAIL SALES', 'WAREHOUSE SALES'], 
                            labels={'value': 'Units Sold', 'variable': 'Sales Channel'})
        st.plotly_chart(fig_trend, use_container_width=True)
        
    with c2:
        st.subheader("Volume by Item Type")
        type_data = filtered_df.groupby('ITEM TYPE')[['RETAIL SALES', 'WAREHOUSE SALES']].sum().reset_index()
        fig_type = px.bar(type_data, x='ITEM TYPE', y=['RETAIL SALES', 'WAREHOUSE SALES'], barmode='group')
        st.plotly_chart(fig_type, use_container_width=True)

    st.subheader("Top 10 Suppliers by Total Volume")
    top_suppliers = filtered_df.groupby('SUPPLIER')[['RETAIL SALES', 'WAREHOUSE SALES', 'RETAIL TRANSFERS']].sum().reset_index()
    top_suppliers['TOTAL VOLUME'] = top_suppliers['RETAIL SALES'] + top_suppliers['WAREHOUSE SALES']
    top_suppliers = top_suppliers.sort_values('TOTAL VOLUME', ascending=False).head(10)
    st.dataframe(top_suppliers.style.format(precision=0), use_container_width=True)

# PAGE 2: DIAGNOSTIC ANALYTICS

elif page == "🔍 Diagnostic (Deep Dive)":
    st.title("🔍 Diagnostic Analytics: Root Cause Analysis")
    st.markdown("Investigate relationships between inventory transfers and actual retail sales output.")
    
    c1, c2 = st.columns([1, 1])
    
    with c1:
        st.subheader("Correlation Heatmap")
        st.markdown("How strongly are variables related? (1.0 = Perfect positive correlation)")
        corr_matrix = filtered_df[['RETAIL SALES', 'RETAIL TRANSFERS', 'WAREHOUSE SALES']].corr()
        
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax, linewidths=.5)
        st.pyplot(fig)
        
    with c2:
        st.subheader("Transfer Efficiency by Item Type")
        st.markdown("Items above the diagonal show strong sales relative to their transfers.")
        fig_scatter = px.scatter(filtered_df, x='RETAIL TRANSFERS', y='RETAIL SALES', 
                                 color='ITEM TYPE', opacity=0.6,
                                 hover_data=['SUPPLIER', 'ITEM DESCRIPTION'])
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    st.markdown("---")
    st.subheader("Supplier Drill-Down")
    selected_supplier = st.selectbox("Select a Supplier to diagnose their performance:", filtered_df['SUPPLIER'].dropna().unique())
    supplier_df = filtered_df[filtered_df['SUPPLIER'] == selected_supplier]
    
    fig_sup = px.histogram(supplier_df, x='MONTH', y=['RETAIL SALES', 'RETAIL TRANSFERS'], 
                           barmode='group', title=f"Monthly Performance for {selected_supplier}")
    st.plotly_chart(fig_sup, use_container_width=True)

# PAGE 3: PREDICTIVE ANALYTICS

elif page == "🤖 Predictive (Machine Learning)":
    st.title("🤖 Predictive Analytics: Retail Sales Forecasting")
    st.markdown("Using a **Random Forest Regressor** to predict expected Retail Sales based on upstream metrics (Warehouse Sales and Transfers).")
    
    ml_df = df[['WAREHOUSE SALES', 'RETAIL TRANSFERS', 'RETAIL SALES']].dropna()
    
    X = ml_df[['WAREHOUSE SALES', 'RETAIL TRANSFERS']]
    y = ml_df['RETAIL SALES']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    @st.cache_resource
    def train_rf_model(X_t, y_t):
        model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
        model.fit(X_t, y_t)
        return model

    model = train_rf_model(X_train, y_train)
    
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    st.subheader("Model Performance")
    col1, col2 = st.columns(2)
    col1.metric("R² Score (Accuracy)", f"{r2:.2f}", help="1.0 is a perfect prediction")
    col2.metric("Mean Absolute Error (MAE)", f"{mae:.2f} Units", help="Average error in sales prediction")
    
    st.markdown("---")
    
    st.subheader("Interactive Scenario Simulator")
    st.markdown("Adjust the expected warehouse movements to predict the resulting retail sales.")
    
    sim_col1, sim_col2 = st.columns(2)
    
    with sim_col1:
        sim_warehouse = st.number_input("Expected Warehouse Sales (Units)", 
                                        min_value=0.0, 
                                        value=float(df['WAREHOUSE SALES'].mean()), 
                                        step=10.0)
                                        
        sim_transfers = st.number_input("Planned Retail Transfers (Units)", 
                                        min_value=0.0, 
                                        value=float(df['RETAIL TRANSFERS'].mean()), 
                                        step=10.0)
                                        
    with sim_col2:
        st.write("")
        st.write("")
        if st.button("Predict Retail Sales", type="primary"):
            prediction = model.predict([[sim_warehouse, sim_transfers]])
            st.success(f"### Predicted Retail Sales: {prediction[0]:,.2f} Units")
            st.info("💡 Insight: Use this prediction to ensure retail locations are not overstocked or understocked based on warehouse dispatch data.")

    st.subheader("Driver Impact Analysis")
    importance_df = pd.DataFrame({
        'Feature': ['Warehouse Sales', 'Retail Transfers'], 
        'Importance': model.feature_importances_
    })
    fig_imp = px.bar(importance_df, x='Importance', y='Feature', orientation='h', 
                     title="Which metric drives Retail Sales the most?")
    st.plotly_chart(fig_imp, use_container_width=True)