import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_absolute_error

st.set_page_config(
    page_title="AI BI Assistant",
    page_icon="📊",
    layout="wide"
)

st.title("📊 AI Business Intelligence Assistant")
st.write("Upload business data, explore KPIs, visualize trends, generate recommendations, and run machine learning predictions.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.success("File uploaded successfully!")

    st.sidebar.header("Dashboard Filters")

    filtered_df = df.copy()

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

    for col in categorical_cols:
        selected_values = st.sidebar.multiselect(
            f"Filter by {col}",
            options=df[col].dropna().unique(),
            default=df[col].dropna().unique()
        )
        filtered_df = filtered_df[filtered_df[col].isin(selected_values)]

    st.subheader("1. Dataset Preview")
    st.dataframe(filtered_df.head())

    st.subheader("2. Key Metrics")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Rows", filtered_df.shape[0])

    with col2:
        st.metric("Columns", filtered_df.shape[1])

    with col3:
        st.metric("Missing Values", int(filtered_df.isnull().sum().sum()))

    with col4:
        if numeric_cols:
            st.metric("Numeric Columns", len(numeric_cols))
        else:
            st.metric("Numeric Columns", 0)

    st.subheader("3. Missing Values")
    st.dataframe(filtered_df.isnull().sum().reset_index().rename(
        columns={"index": "Column", 0: "Missing Values"}
    ))

    st.subheader("4. Data Visualization")

    if numeric_cols:
        selected_numeric = st.selectbox("Select numeric column", numeric_cols)

        fig, ax = plt.subplots()
        ax.hist(filtered_df[selected_numeric].dropna(), bins=20)
        ax.set_title(f"Distribution of {selected_numeric}")
        ax.set_xlabel(selected_numeric)
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

        st.write("### Statistics")
        st.dataframe(filtered_df[selected_numeric].describe())

    if categorical_cols:
        selected_category = st.selectbox("Select categorical column", categorical_cols)

        fig, ax = plt.subplots()
        filtered_df[selected_category].value_counts().head(10).plot(kind="bar", ax=ax)
        ax.set_title(f"Top Categories in {selected_category}")
        ax.set_xlabel(selected_category)
        ax.set_ylabel("Count")
        st.pyplot(fig)

    st.subheader("5. Correlation Analysis")

    if len(numeric_cols) >= 2:
        corr = filtered_df[numeric_cols].corr()

        fig, ax = plt.subplots()
        cax = ax.matshow(corr)
        fig.colorbar(cax)

        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=90)
        ax.set_yticklabels(corr.columns)

        st.pyplot(fig)
        st.dataframe(corr)
    else:
        st.info("Need at least two numeric columns for correlation analysis.")

    st.subheader("6. Business Recommendations")

    if st.button("Generate Business Recommendations"):
        recommendations = []

        if numeric_cols:
            highest_avg_col = filtered_df[numeric_cols].mean().sort_values(ascending=False).index[0]
            recommendations.append(
                f"Monitor **{highest_avg_col}** closely because it has the highest average numeric value."
            )

        if categorical_cols:
            first_cat = categorical_cols[0]
            top_segment = filtered_df[first_cat].value_counts().index[0]
            recommendations.append(
                f"The strongest segment in **{first_cat}** is **{top_segment}**. This may represent a key business group."
            )

        if filtered_df.isnull().sum().sum() > 0:
            recommendations.append(
                "Improve data quality by filling or removing missing values before advanced analysis."
            )
        else:
            recommendations.append(
                "The dataset has no missing values, which improves analysis reliability."
            )

        recommendations.append(
            "Use the dashboard to identify patterns, track KPIs, and support better business decisions."
        )

        for rec in recommendations:
            st.write(f"- {rec}")

    st.subheader("7. Machine Learning Prediction")

    target_col = st.selectbox("Select target column to predict", df.columns)

    if st.button("Train Prediction Model"):
        model_df = df.copy()

        for col in model_df.columns:
            if model_df[col].dtype == "object":
                encoder = LabelEncoder()
                model_df[col] = encoder.fit_transform(model_df[col].astype(str))

        X = model_df.drop(columns=[target_col])
        y = model_df[target_col]

        if X.shape[1] == 0:
            st.error("Not enough columns to train a model.")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

            if y.nunique() <= 10:
                model = RandomForestClassifier(random_state=42)
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)

                accuracy = accuracy_score(y_test, predictions)
                st.success("Classification model trained successfully!")
                st.metric("Model Accuracy", round(accuracy, 3))

            else:
                model = RandomForestRegressor(random_state=42)
                model.fit(X_train, y_train)
                predictions = model.predict(X_test)

                mae = mean_absolute_error(y_test, predictions)
                st.success("Regression model trained successfully!")
                st.metric("Mean Absolute Error", round(mae, 3))

            importance_df = pd.DataFrame({
                "Feature": X.columns,
                "Importance": model.feature_importances_
            }).sort_values(by="Importance", ascending=False)

            st.write("### Feature Importance")
            st.dataframe(importance_df)

            fig, ax = plt.subplots()
            importance_df.head(10).plot(
                x="Feature",
                y="Importance",
                kind="bar",
                ax=ax,
                legend=False
            )
            ax.set_title("Top 10 Important Features")
            st.pyplot(fig)

else:
    st.info("Please upload a CSV file to begin.")