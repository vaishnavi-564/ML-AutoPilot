import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import io
import hashlib

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Cache expensive dataset parsing and summary calculations across Streamlit reruns.
@st.cache_data(show_spinner=False)
def load_csv_cached(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))

@st.cache_data(show_spinner=False)
def cached_describe(data):
    return data.describe(include="all").T

@st.cache_data(show_spinner=False)
def cached_numeric_corr(data):
    return data.select_dtypes(include="number").corr()

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ML AutoPilot",
    page_icon="🤖",
    layout="wide"
)

# ==================================================
# THEME MODE
# ==================================================

# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown("""
<style>
[data-testid="collapsedControl"] {display:none !important;}
[data-testid="stHeader"] {background:#f5f7ff !important;}
[data-testid="stHeader"] button {display:none !important;}

.stApp {
    background:linear-gradient(135deg,#f5f7ff,#eef2ff);
    color:#1e293b;
}

.block-container {
    padding-top:2rem;
    padding-bottom:2rem;
}

[data-testid="stSidebar"] {
    background:linear-gradient(180deg,#172554,#312e81,#4338ca);
}

[data-testid="stSidebar"] * {color:white !important;}

h1 {color:#312e81 !important;font-weight:800 !important;}
h2,h3 {color:#4338ca !important;}

.banner {
    background:linear-gradient(100deg,#4338ca,#7c3aed,#2563eb);
    padding:25px;
    border-radius:15px;
    color:white;
    margin-bottom:25px;
    box-shadow:0 5px 15px rgba(79,70,229,0.15);
}

.banner h2 {color:white !important;}
.banner p {color:#e0e7ff;font-size:16px;}

[data-testid="stFileUploader"] {
    background:white;
    border:2px dashed #818cf8;
    border-radius:15px;
    padding:15px;
}

[data-testid="stMetric"] {
    background:white;
    padding:20px;
    border-radius:15px;
    border-left:5px solid #6366f1;
    box-shadow:0 4px 12px rgba(99,102,241,0.08);
}

[data-testid="stMetricLabel"] {color:#64748b !important;}
[data-testid="stMetricValue"] {color:#4338ca !important;}

/* Keep all Streamlit action and submit button labels clearly visible */
.stButton > button,
.stFormSubmitButton > button,
[data-testid="stDownloadButton"] > button,
button[kind="primary"],
button[kind="secondary"] {
    background:linear-gradient(90deg,#4f46e5,#7c3aed) !important;
    color:#ffffff !important;
    border-radius:10px !important;
    border:1px solid #4f46e5 !important;
    font-weight:700 !important;
    padding:10px 20px !important;
    opacity:1 !important;
    visibility:visible !important;
}

.stButton > button p,
.stFormSubmitButton > button p,
[data-testid="stDownloadButton"] > button p,
button[kind="primary"] *,
button[kind="secondary"] * {
    color:#ffffff !important;
    opacity:1 !important;
    visibility:visible !important;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
[data-testid="stDownloadButton"] > button:hover {
    background:linear-gradient(90deg,#4338ca,#6d28d9) !important;
    color:#ffffff !important;
    border-color:#4338ca !important;
}

.workflow-step {
    background:rgba(255,255,255,0.10);
    border-left:4px solid #818cf8;
    padding:12px;
    margin:8px 0;
    border-radius:8px;
    font-size:14px;
}

.sidebar-tip {
    background:linear-gradient(135deg,#4f46e5,#7c3aed);
    padding:15px;
    border-radius:12px;
    margin-top:20px;
}

.stTabs [data-baseweb="tab-list"] {gap:15px;}

.stTabs [data-baseweb="tab"] {
    background:white;
    border-radius:8px;
    padding:10px 18px;
    color:#4338ca;
}

[data-testid="stDataFrame"] {
    border:1px solid #dbeafe;
    border-radius:10px;
}

.footer {
    color:#64748b;
    font-size:12px;
    text-align:center;
    padding:20px;
}
</style>
""", unsafe_allow_html=True)
# ==================================================
# DARK MODE TOGGLE - TOP RIGHT
# ==================================================

col1, col2 = st.columns([8, 2])

with col2:
    dark_mode = st.toggle(
        "🌙 Dark Mode",
        value=False,
        key="dark_mode_toggle"
    )

if dark_mode:
    st.markdown("""
    <style>
    /* Dark mode header background */
    [data-testid="stHeader"] {
        background: #0f172a !important;
    }

    /* Dark mode main toolbar */
    [data-testid="stToolbar"] {
        background: #0f172a !important;
    }
    .stApp {background:linear-gradient(135deg,#0f172a,#111827,#1e1b4b) !important;color:#e5e7eb !important;}
    [data-testid="stMain"] *, .main * {color:#e5e7eb;}
    h1,h2,h3,h4 {color:#c4b5fd !important;}
    p,li,label,.stMarkdown {color:#e5e7eb;}
    [data-testid="stMetric"] {background:#1e293b !important;border-left-color:#8b5cf6 !important;box-shadow:0 4px 12px rgba(0,0,0,.25) !important;}
    [data-testid="stMetricLabel"] {color:#cbd5e1 !important;}
    [data-testid="stMetricValue"] {color:#c4b5fd !important;}
    [data-testid="stFileUploader"] {background:#1e293b !important;border-color:#8b5cf6 !important;}
    [data-testid="stDataFrame"] {background:#1e293b !important;border-color:#475569 !important;}
    [data-baseweb="tab"] {background:#1e293b !important;color:#c4b5fd !important;}
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, textarea {background:#1e293b !important;color:#f8fafc !important;}
    [data-testid="stAlert"] {background:#1e293b !important;}
    .footer {color:#94a3b8 !important;}
    </style>
    """, unsafe_allow_html=True)

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.markdown("""
<h1 style="color:#a5b4fc !important;">🤖 ML AutoPilot</h1>
<p style="color:#c7d2fe;">Automate • Explore • Predict</p>
""", unsafe_allow_html=True)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "<h3 style='color:#c4b5fd !important;'>Project Workflow</h3>",
    unsafe_allow_html=True
)

steps = [
    "📂 1. Upload Dataset",
    "📊 2. Exploratory Data Analysis",
    "🧹 3. Data Cleaning",
    "⚙️ 4. Preprocessing",
    "✂️ 5. Train-Test Split",
    "🤖 6. Model Selection",
    "🚀 7. Model Optimization",
    "🏆 8. Results & Download"
]

section_links = [
    ("📂 1. Upload Dataset", "upload-dataset"),
    ("📊 2. Exploratory Data Analysis", "eda"),
    ("🧹 3. Data Cleaning", "data-cleaning"),
    ("⚙️ 4. Preprocessing", "preprocessing"),
    ("✂️ 5. Train-Test Split", "train-test-split"),
    ("🤖 6. Model Selection", "model-selection"),
    ("🚀 7. Model Optimization", "model-optimization"),
    ("🏆 8. Results & Download", "results-download")
]

for label, anchor in section_links:
    st.sidebar.markdown(
        f'<a href="#{anchor}" style="display:block;text-decoration:none;color:white;'
        f'background:rgba(255,255,255,0.10);border-left:4px solid #818cf8;'
        f'padding:12px;margin:8px 0;border-radius:8px;font-size:14px;">{label}</a>',
        unsafe_allow_html=True
    )

st.sidebar.markdown("---")

st.sidebar.markdown("""
<div class="sidebar-tip">
<h4 style="color:#fde68a !important;">💡 Smart Tip</h4>
<p style="color:white;">Prepare your data before training a model!</p>
</div>
""", unsafe_allow_html=True)

# ==================================================
# MAIN BANNER
# ==================================================

st.markdown("""
<div class="banner">
<h2>🚀 From Data to Prediction in Just a Few Clicks!</h2>
<p>Upload your dataset and let's build the best model together.</p>
</div>
""", unsafe_allow_html=True)
st.title("📊 Machine Learning Automation")

st.subheader("Build, Train and Optimize your ML Model with Ease!")

st.markdown("---")

# ==================================================
# DATASET UPLOAD
# ==================================================

st.markdown("<div id='upload-dataset'></div>", unsafe_allow_html=True)
st.header("📂 Upload Your Dataset")

st.write("Choose a CSV file to get started")

uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"],
    label_visibility="collapsed"
)

# ==================================================
# DATA OVERVIEW
# ==================================================

if uploaded_file is not None:

    try:

        df = load_csv_cached(uploaded_file.getvalue())
        dataset_signature = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
        
        if st.session_state.get("ml_dataset_signature") != dataset_signature:
            state_keys = [
                "ml_X_train", "ml_X_test", "ml_y_train", "ml_y_test",
                "ml_target_column", "ml_split_ready",
                "ml_trained_model", "ml_model_name", "ml_model_accuracy",
                "ml_model_predictions",
                "ml_optimized_model", "ml_optimized_model_name",
                "ml_optimized_accuracy", "ml_optimized_predictions",
                "ml_optimization_best_params", "ml_optimization_cv_score"
            ]

            for key in state_keys:
                st.session_state.pop(key, None)

            st.session_state["ml_dataset_signature"] = dataset_signature


 

        st.markdown("### 📋 Data Overview")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Rows", f"{df.shape[0]:,}")

        with col2:
            st.metric("Total Columns", df.shape[1])

        with col3:
            st.metric("Missing Values", int(df.isnull().sum().sum()))

        tab1, tab2, tab3 = st.tabs([
            "📄 Dataset Preview",
            "📊 Statistics",
            "❗ Missing Values"
        ])

        with tab1:
            st.dataframe(df.head(10), use_container_width=True)

        with tab2:
            st.dataframe(cached_describe(df), use_container_width=True)

        with tab3:

            missing_data = pd.DataFrame({
                "Column": df.columns,
                "Missing Values": df.isnull().sum().values,
                "Missing Percentage": (df.isnull().mean().values * 100).round(2)
            })

            st.dataframe(missing_data, use_container_width=True)

            if df.isnull().sum().sum() == 0:
                st.success("🎉 No missing values found!")
            else:
                st.warning("⚠️ Missing values detected!")

        # ==================================================
        # DATA CLEANING
        # ==================================================

        st.markdown("---")
        st.markdown("<div id='data-cleaning'></div>", unsafe_allow_html=True)
        st.header("🧹 Data Cleaning")

        cleaned_df = df.copy()

        duplicate_count = cleaned_df.duplicated().sum()

        st.metric("Duplicate Rows Found", int(duplicate_count))

        remove_duplicates = st.checkbox(
            "Remove duplicate rows",
            value=True
        )

        if remove_duplicates:
            cleaned_df = cleaned_df.drop_duplicates()

        st.subheader("Handle Missing Values")

        missing_strategy = st.selectbox(
            "Choose missing value handling method",
            [
                "Keep missing values",
                "Drop rows containing missing values",
                "Fill numerical values with mean",
                "Fill numerical values with median",
                "Fill all values with mode"
            ]
        )

        if missing_strategy == "Drop rows containing missing values":
            cleaned_df = cleaned_df.dropna()

        elif missing_strategy == "Fill numerical values with mean":

            for column in cleaned_df.select_dtypes(include="number").columns:
                cleaned_df[column] = cleaned_df[column].fillna(
                    cleaned_df[column].mean()
                )

        elif missing_strategy == "Fill numerical values with median":

            for column in cleaned_df.select_dtypes(include="number").columns:
                cleaned_df[column] = cleaned_df[column].fillna(
                    cleaned_df[column].median()
                )

        elif missing_strategy == "Fill all values with mode":

            for column in cleaned_df.columns:

                if cleaned_df[column].isnull().any():

                    mode_values = cleaned_df[column].mode()

                    if not mode_values.empty:
                        cleaned_df[column] = cleaned_df[column].fillna(
                            mode_values.iloc[0]
                        )
        if cleaned_df.empty:
            raise ValueError(
                "No rows remain after cleaning. Please change "
                "the missing-value handling options."
            )

        suggested_columns = []

        columns_to_remove = st.multiselect(
            "Select unwanted columns to remove",
            options=list(cleaned_df.columns),
            default=suggested_columns
        )

        if columns_to_remove:
            if len(columns_to_remove) >= len(cleaned_df.columns):
                st.warning("You must keep at least one column in the dataset.")
            else:
                cleaned_df = cleaned_df.drop(columns=columns_to_remove)
            
        cleaned_signature = hashlib.sha256(
            pd.util.hash_pandas_object(
                cleaned_df.astype(str),
                index=True
            ).values.tobytes()
            + str(list(cleaned_df.columns)).encode()
        ).hexdigest()

        if st.session_state.get("ml_cleaned_signature") != cleaned_signature:

            state_keys = [
                "ml_X_train", "ml_X_test", "ml_y_train", "ml_y_test",
                "ml_target_column", "ml_split_ready",
                "ml_trained_model", "ml_model_name", "ml_model_accuracy",
                "ml_model_predictions",
                "ml_optimized_model", "ml_optimized_model_name",
                "ml_optimized_accuracy", "ml_optimized_predictions",
                "ml_optimization_best_params", "ml_optimization_cv_score"
            ]

            for key in state_keys:
                st.session_state.pop(key, None)

            st.session_state["ml_cleaned_signature"] = cleaned_signature

        clean_col1, clean_col2, clean_col3 = st.columns(3)

        with clean_col1:
            st.metric("Rows After Cleaning", cleaned_df.shape[0])

        with clean_col2:
            st.metric("Columns After Cleaning", cleaned_df.shape[1])

        with clean_col3:
            st.metric("Remaining Missing Values", int(cleaned_df.isnull().sum().sum()))

        st.dataframe(cleaned_df.head(10), use_container_width=True)

        st.download_button(
            "📥 Download Cleaned Dataset",
            cleaned_df.to_csv(index=False).encode("utf-8"),
            "cleaned_online_shoppers_dataset.csv",
            "text/csv"
        )

        # ==================================================
        # EDA
        # ==================================================

        st.markdown("---")
        st.markdown("<div id='eda'></div>", unsafe_allow_html=True)
        st.header("📊 Exploratory Data Analysis")

        # Purchase Intention Distribution
        if "Revenue" in cleaned_df.columns:

            st.subheader("🛒 Purchase Intention Distribution")

            revenue_counts = cleaned_df["Revenue"].astype(str).value_counts()

            st.bar_chart(revenue_counts)

            st.caption(
                "Shows the number of visitors who completed a purchase "
                "and those who did not."
            )

        # Visitor Type Distribution
        if "VisitorType" in cleaned_df.columns:

            st.subheader("👥 Visitor Type Distribution")

            visitor_counts = cleaned_df["VisitorType"].value_counts()

            st.bar_chart(visitor_counts)

        # Purchase Behavior by Month
        if "Month" in cleaned_df.columns and "Revenue" in cleaned_df.columns:

            st.subheader("📅 Purchase Behavior by Month")

            month_purchase = pd.crosstab(
                cleaned_df["Month"],
                cleaned_df["Revenue"]
            )

            st.bar_chart(month_purchase)

        # Website Page Visits
        page_columns = [
            col for col in [
                "Administrative",
                "Informational",
                "ProductRelated"
            ]
            if col in cleaned_df.columns
        ]

        if page_columns:

            st.subheader("🧭 Website Page Visits")

            st.bar_chart(cleaned_df[page_columns].mean())

        # Time Spent on Website Sections
        time_columns = [
            col for col in [
                "Administrative_Duration",
                "Informational_Duration",
                "ProductRelated_Duration"
            ]
            if col in cleaned_df.columns
        ]

        if time_columns:

            st.subheader("⏱️ Average Time Spent on Website Sections")

            st.bar_chart(cleaned_df[time_columns].mean())

        # Numerical Feature Correlation
        st.subheader("🔥 Numerical Feature Correlation")

        numeric_df = cleaned_df.select_dtypes(include="number")

        if numeric_df.shape[1] >= 2:

            fig, ax = plt.subplots(figsize=(12, 7))

            sns.heatmap(
                cached_numeric_corr(numeric_df),
                annot=True,
                cmap="coolwarm",
                fmt=".2f",
                ax=ax
            )

            st.pyplot(fig)
            plt.close(fig)

        else:
            st.info(
                "At least two numerical columns are needed "
                "to display a correlation heatmap."
            )

        # ==================================================
        # DATA PREPROCESSING
        # ==================================================

        st.markdown("---")
        st.markdown("<div id='preprocessing'></div>", unsafe_allow_html=True)
        st.header("⚙️ Data Preprocessing")

        st.info(
            "The preprocessed dataset below is provided for exploration and download. "
            "During model training, preprocessing is independently fitted on training "
            "data to prevent data leakage."
        )

        st.write(
            "Convert categorical data into numerical format "
            "and scale numerical features for machine learning."
        )
        
        

        default_target = (
            "Revenue"
            if "Revenue" in cleaned_df.columns
            else cleaned_df.columns[0]
        )

        target_column = st.selectbox(
            "Select Target Column",
            cleaned_df.columns,
            index=list(cleaned_df.columns).index(default_target)
        )

        if st.session_state.get("ml_selected_target") != target_column:
            state_keys = [
                "ml_X_train", "ml_X_test", "ml_y_train", "ml_y_test",
                "ml_target_column", "ml_split_ready",
                "ml_trained_model", "ml_model_name", "ml_model_accuracy",
                "ml_model_predictions",
                "ml_optimized_model", "ml_optimized_model_name",
                "ml_optimized_accuracy", "ml_optimized_predictions",
                "ml_optimization_best_params", "ml_optimization_cv_score"
            ]

            for key in state_keys:
                st.session_state.pop(key, None)

            st.session_state["ml_selected_target"] = target_column

        preprocessing_df = cleaned_df.copy()

        # Separate target

        X = preprocessing_df.drop(columns=[target_column])
        y = preprocessing_df[target_column]

        st.subheader("1️⃣ Categorical Encoding")

        categorical_columns = X.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()

        st.write("Categorical columns detected:", categorical_columns)

        encoding_method = st.selectbox(
            "Choose Encoding Method",
            [
                "One-Hot Encoding",
                "Label Encoding"
            ]
        )

        if encoding_method == "One-Hot Encoding":

            X = pd.get_dummies(
                X,
                columns=categorical_columns,
                drop_first=True,
                dtype=int
            )

        else:

            encoder = LabelEncoder()

            for column in categorical_columns:
                X[column] = encoder.fit_transform(
                    X[column].astype(str)
                )

        st.success("Categorical encoding completed!")

        # NUMERICAL SCALING

        st.subheader("2️⃣ Numerical Feature Scaling")

        numerical_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        st.write("Numerical columns detected:", numerical_columns)

        scaling_method = st.selectbox(
            "Choose Scaling Method",
            [
                "No Scaling",
                "StandardScaler"
            ]
        )

        if scaling_method == "StandardScaler" and numerical_columns:

            scaler = StandardScaler()

            X[numerical_columns] = scaler.fit_transform(
                X[numerical_columns]
            )

            st.success("Numerical scaling completed!")

        # FINAL PREPROCESSED DATA

        preprocessed_df = X.copy()
        preprocessed_df[target_column] = y.values

        st.subheader("3️⃣ Preprocessed Dataset Preview")

        st.write("Input Features:", X.shape[1])
        st.write("Target Column:", target_column)

        st.dataframe(
            preprocessed_df.head(10),
            use_container_width=True
        )

        st.download_button(
            "📥 Download Preprocessed Dataset",
            preprocessed_df.to_csv(index=False).encode("utf-8"),
            "preprocessed_online_shoppers_dataset.csv",
            "text/csv"
        )

        st.success("🎉 Preprocessing completed!")

        # ==================================================
        # TRAIN-TEST SPLIT
        # ==================================================

        st.markdown("---")
        st.markdown("<div id='train-test-split'></div>", unsafe_allow_html=True)
        st.header("✂️ Train-Test Split")

        st.write(
            "Split your dataset into training data used to teach the model "
            "and testing data used to evaluate its performance."
        )

        st.info(
            "This split uses the cleaned dataset before encoding or scaling. "
            "In the model training stage, preprocessing will be fitted on "
            "the training data only to help prevent data leakage."
        )

        test_percentage = st.slider(
            "Testing Dataset Percentage",
            min_value=10,
            max_value=50,
            value=20,
            step=5
        )

        split_random_state = st.number_input(
            "Random State",
            min_value=0,
            max_value=10000,
            value=42,
            step=1
        )

        use_stratify = st.checkbox(
            "Use stratified splitting (recommended for classification)",
            value=True
        )
        
        current_split_settings = (
            test_percentage,
            int(split_random_state),
            use_stratify,
            target_column,
            st.session_state.get("ml_cleaned_signature")
        )

        if st.session_state.get("ml_previous_split_settings") != current_split_settings:

            st.session_state["ml_split_ready"] = False

            state_keys = [
                "ml_X_train", "ml_X_test",
                "ml_y_train", "ml_y_test",
                "ml_trained_model", "ml_model_name",
                "ml_model_accuracy", "ml_model_predictions",
                "ml_optimized_model", "ml_optimized_model_name",
                "ml_optimized_accuracy", "ml_optimized_predictions",
                "ml_optimization_best_params", "ml_optimization_cv_score"
            ]

            for key in state_keys:
                st.session_state.pop(key, None)

            st.session_state["ml_previous_split_settings"] = current_split_settings

        if st.button("🚀 Perform Train-Test Split"):

            # Clear previous split and model results before a new attempt.
            st.session_state["ml_split_ready"] = False

            state_keys = [
                "ml_X_train", "ml_X_test",
                "ml_y_train", "ml_y_test",
                "ml_trained_model", "ml_model_name",
                "ml_model_accuracy", "ml_model_predictions",
                "ml_optimized_model", "ml_optimized_model_name",
                "ml_optimized_accuracy", "ml_optimized_predictions",
                "ml_optimization_best_params", "ml_optimization_cv_score"
            ]

            for key in state_keys:
                st.session_state.pop(key, None)

            try:
                # Use the selected target from the preprocessing section.
                X_split = cleaned_df.drop(columns=[target_column])
                y_split = cleaned_df[target_column]
                if X_split.shape[1] == 0:
                    raise ValueError(
                        "The dataset must contain at least one input feature "
                        "besides the selected target column."
                    )
                if y_split.isnull().any():
                    raise ValueError(
                        f"Target column '{target_column}' contains missing values. "
                        "Please drop or fill those rows before splitting."
                    )

                if y_split.nunique() < 2:
                    raise ValueError(
                        "The selected target column must contain at least two classes."
                    )

                stratify_data = None

                if use_stratify and y_split.nunique() > 1:
                    class_counts = y_split.value_counts()

                    # Stratification requires at least two samples per class.
                    if class_counts.min() >= 2:
                        stratify_data = y_split
                    else:
                        st.warning(
                            "Stratified split skipped because one target class "
                            "has fewer than two records."
                        )
                # Validate test percentage
                if not 0 < test_percentage < 100:
                    raise ValueError(
                        "Test percentage must be between 1 and 99."
                    )
                X_train, X_test, y_train, y_test = train_test_split(
                    X_split,
                    y_split,
                    test_size=test_percentage / 100,
                    random_state=int(split_random_state),
                    stratify=stratify_data
                )

                # Save the split in Streamlit session state so it remains
                # available after clicking the model training button.
                st.session_state["ml_X_train"] = X_train
                st.session_state["ml_X_test"] = X_test
                st.session_state["ml_y_train"] = y_train
                st.session_state["ml_y_test"] = y_test
                st.session_state["ml_target_column"] = target_column
                st.session_state["ml_split_ready"] = True

                st.success("🎉 Train-Test Split completed successfully!")

                st.subheader("📋 Split Summary")

                split_col1, split_col2, split_col3, split_col4 = st.columns(4)

                with split_col1:
                    st.metric("Training Rows", X_train.shape[0])

                with split_col2:
                    st.metric("Testing Rows", X_test.shape[0])

                with split_col3:
                    st.metric("Input Features", X_train.shape[1])

                with split_col4:
                    st.metric("Target Column", target_column)

                st.write(
                    f"Training data: **{100 - test_percentage}%**  |  "
                    f"Testing data: **{test_percentage}%**"
                )

                st.subheader("🔍 Split Dataset Preview")

                train_tab, test_tab, train_target_tab, test_target_tab = st.tabs([
                    "X_train",
                    "X_test",
                    "y_train",
                    "y_test"
                ])

                with train_tab:
                    st.write("Training Features — Shape:", X_train.shape)
                    st.dataframe(X_train.head(10), use_container_width=True)

                with test_tab:
                    st.write("Testing Features — Shape:", X_test.shape)
                    st.dataframe(X_test.head(10), use_container_width=True)

                with train_target_tab:
                    st.write("Training Target — Shape:", y_train.shape)
                    st.dataframe(
                        y_train.head(10).to_frame(),
                        use_container_width=True
                    )

                with test_target_tab:
                    st.write("Testing Target — Shape:", y_test.shape)
                    st.dataframe(
                        y_test.head(10).to_frame(),
                        use_container_width=True
                    )

                st.subheader("📥 Download Split Datasets")

                download_col1, download_col2, download_col3, download_col4 = st.columns(4)

                with download_col1:
                    st.download_button(
                        "Download X_train",
                        X_train.to_csv(index=False).encode("utf-8"),
                        "X_train.csv",
                        "text/csv"
                    )

                with download_col2:
                    st.download_button(
                        "Download X_test",
                        X_test.to_csv(index=False).encode("utf-8"),
                        "X_test.csv",
                        "text/csv"
                    )

                with download_col3:
                    st.download_button(
                        "Download y_train",
                        y_train.to_csv(index=False).encode("utf-8"),
                        "y_train.csv",
                        "text/csv"
                    )

                with download_col4:
                    st.download_button(
                        "Download y_test",
                        y_test.to_csv(index=False).encode("utf-8"),
                        "y_test.csv",
                        "text/csv"
                    )

            except Exception as split_error:
                st.error(f"Train-Test Split Error: {split_error}")

        # ==================================================
        # MODEL SELECTION AND TRAINING
        # ==================================================

        st.markdown("---")
        st.markdown("<div id='model-selection'></div>", unsafe_allow_html=True)
        st.header("🤖 Model Selection & Training")

        st.write(
            "Choose a classification algorithm, train it using the training "
            "dataset, and evaluate its predictions on the test dataset."
        )

        st.info(
            "First complete Train-Test Split by clicking the button above. "
            "Models use a preprocessing pipeline that learns imputation, "
            "encoding and scaling from training data only."
        )

        model_choice = st.selectbox(
            "Choose Machine Learning Algorithm",
            [
                "Logistic Regression",
                "Decision Tree",
                "Random Forest",
                "K-Nearest Neighbors (KNN)"
            ]
        )
        
        
        if st.session_state.get("ml_previous_model_choice") != model_choice:

            state_keys = [
                "ml_trained_model",
                "ml_model_name",
                "ml_model_accuracy",
                "ml_model_predictions",
                "ml_optimized_model",
                "ml_optimized_model_name",
                "ml_optimized_accuracy",
                "ml_optimized_predictions",
                "ml_optimization_best_params",
                "ml_optimization_cv_score"
            ]

            for key in state_keys:
                st.session_state.pop(key, None)

            st.session_state["ml_previous_model_choice"] = model_choice

        if st.button("🎯 Train Selected Model", key="train_selected_model"):

            if not st.session_state.get("ml_split_ready", False):
                st.warning("Please perform Train-Test Split first.")
            else:
                try:
                    X_train_model = st.session_state["ml_X_train"].copy()
                    X_test_model = st.session_state["ml_X_test"].copy()
                    y_train_model = st.session_state["ml_y_train"].copy()
                    y_test_model = st.session_state["ml_y_test"].copy()

                    numeric_features = X_train_model.select_dtypes(
                        include=["number"]
                    ).columns.tolist()

                    categorical_features = X_train_model.select_dtypes(
                        include=["object", "category", "bool"]
                    ).columns.tolist()

                    numeric_pipeline = Pipeline(steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ])

                    categorical_pipeline = Pipeline(steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ])

                    transformers = []

                    if numeric_features:
                        transformers.append((
                            "numeric", numeric_pipeline, numeric_features
                        ))

                    if categorical_features:
                        transformers.append((
                            "categorical", categorical_pipeline, categorical_features
                        ))

                    
                    if not transformers:
                        raise ValueError(
                            "No supported input features found. "
                            "Please keep at least one numerical or categorical feature."
                        )
                    preprocessor = ColumnTransformer(
                        transformers=transformers,
                        remainder="drop"
                    )

                    if model_choice == "Logistic Regression":
                        classifier = LogisticRegression(max_iter=1000)
                    elif model_choice == "Decision Tree":
                        classifier = DecisionTreeClassifier(random_state=42)
                    elif model_choice == "Random Forest":
                        classifier = RandomForestClassifier(
                            n_estimators=50,
                            random_state=42
                        )
                    else:
                        classifier = KNeighborsClassifier(n_neighbors=5)

                    model_pipeline = Pipeline(steps=[
                        ("preprocessing", preprocessor),
                        ("classifier", classifier)
                    ])

                    with st.spinner("Training model... please wait"):
                        model_pipeline.fit(X_train_model, y_train_model)
                        predictions = model_pipeline.predict(X_test_model)

                    accuracy = accuracy_score(y_test_model, predictions)

                    st.session_state["ml_trained_model"] = model_pipeline
                    st.session_state["ml_model_name"] = model_choice
                    st.session_state["ml_model_accuracy"] = accuracy
                    st.session_state["ml_model_predictions"] = predictions

                    st.success(f"🎉 {model_choice} trained successfully!")

                    result_col1, result_col2 = st.columns(2)

                    with result_col1:
                        st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

                    with result_col2:
                        st.metric("Algorithm", model_choice)

                    st.subheader("📋 Classification Report")
                    report = classification_report(
                        y_test_model,
                        predictions,
                        zero_division=0,
                        output_dict=True
                    )
                    st.dataframe(
                        pd.DataFrame(report).transpose().round(3),
                        use_container_width=True
                    )

                    st.subheader("🧩 Confusion Matrix")
                    cm = confusion_matrix(y_test_model, predictions)
                    fig, ax = plt.subplots(figsize=(6, 4))
                    sns.heatmap(
                        cm,
                        annot=True,
                        fmt="d",
                        cmap="Purples",
                        ax=ax
                    )
                    ax.set_xlabel("Predicted Label")
                    ax.set_ylabel("Actual Label")
                    st.pyplot(fig)
                    plt.close(fig)

                    prediction_results = pd.DataFrame({
                        "Actual": y_test_model.reset_index(drop=True),
                        "Predicted": pd.Series(predictions)
                    })

                    st.subheader("🔎 Actual vs Predicted Results")
                    st.dataframe(
                        prediction_results.head(20),
                        use_container_width=True
                    )

                    st.download_button(
                        "📥 Download Prediction Results",
                        prediction_results.to_csv(index=False).encode("utf-8"),
                        "model_predictions.csv",
                        "text/csv"
                    )

                except Exception as model_error:
                    st.error(f"Model Training Error: {model_error}")

        # ==================================================
        # MODEL OPTIMIZATION USING GRID SEARCH CV
        # ==================================================

        st.markdown("---")
        st.markdown("<div id='model-optimization'></div>", unsafe_allow_html=True)
        st.header("🚀 Model Optimization")

        st.write(
            "Improve the selected model by testing parameter combinations "
            "with GridSearchCV and cross-validation on the training dataset."
        )

        st.info(
            "Complete Train-Test Split first. Optimization uses only training "
            "data during cross-validation and evaluates the final best model "
            "separately on the test data."
        )

        if st.button("⚙️ Optimize Selected Model", key="optimize_selected_model"):
            if not st.session_state.get("ml_split_ready", False):
                st.warning("Please perform Train-Test Split first.")
            else:
                try:
                    X_train_opt = st.session_state["ml_X_train"].copy()
                    X_test_opt = st.session_state["ml_X_test"].copy()
                    y_train_opt = st.session_state["ml_y_train"].copy()
                    y_test_opt = st.session_state["ml_y_test"].copy()

                    numeric_features_opt = X_train_opt.select_dtypes(
                        include=["number"]
                    ).columns.tolist()
                    categorical_features_opt = X_train_opt.select_dtypes(
                        include=["object", "category", "bool"]
                    ).columns.tolist()

                    numeric_pipeline_opt = Pipeline(steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler())
                    ])
                    categorical_pipeline_opt = Pipeline(steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore"))
                    ])

                    transformers_opt = []
                    if numeric_features_opt:
                        transformers_opt.append((
                            "numeric", numeric_pipeline_opt, numeric_features_opt
                        ))
                    if categorical_features_opt:
                        transformers_opt.append((
                            "categorical", categorical_pipeline_opt,
                            categorical_features_opt
                        ))

                    preprocessor_opt = ColumnTransformer(
                        transformers=transformers_opt,
                        remainder="drop"
                    )

                    # Use the algorithm selected in Model Selection.
                    selected_model_name = model_choice

                    if selected_model_name == "Logistic Regression":
                        classifier_opt = LogisticRegression(max_iter=1000)
                        param_grid_opt = {
                            "classifier__C": [0.1, 1.0],
                            "classifier__solver": ["lbfgs"]
                        }
                    elif selected_model_name == "Decision Tree":
                        classifier_opt = DecisionTreeClassifier(random_state=42)
                        param_grid_opt = {
                            "classifier__max_depth": [None, 10],
                            "classifier__min_samples_split": [2, 5]
                        }
                    elif selected_model_name == "Random Forest":
                        classifier_opt = RandomForestClassifier(random_state=42, n_jobs=-1)
                        param_grid_opt = {
                            "classifier__n_estimators": [50, 100],
                            "classifier__max_depth": [None, 10],
                            "classifier__min_samples_split": [2]
                        }
                    else:
                        classifier_opt = KNeighborsClassifier()

                        available_neighbors = [
                            n for n in [3, 5, 7]
                            if n <= len(X_train_opt)
                        ]

                        if not available_neighbors:
                            raise ValueError(
                                "Not enough training rows to optimize KNN. "
                                "Please use a larger dataset."
                            )

                        param_grid_opt = {
                            "classifier__n_neighbors": available_neighbors,
                            "classifier__weights": ["uniform", "distance"]
                        }

                    optimization_pipeline = Pipeline(steps=[
                        ("preprocessing", preprocessor_opt),
                        ("classifier", classifier_opt)
                    ])

                    cv_strategy = StratifiedKFold(
                        n_splits=2, shuffle=True, random_state=42
                    )
                    grid_search = GridSearchCV(
                        estimator=optimization_pipeline,
                        param_grid=param_grid_opt,
                        scoring="accuracy",
                        cv=cv_strategy,
                        n_jobs=-1,
                        verbose=0
                    )

                    with st.spinner(
                        "Testing parameter combinations with cross-validation..."
                    ):
                        grid_search.fit(X_train_opt, y_train_opt)
                        best_model = grid_search.best_estimator_
                        optimized_predictions = best_model.predict(X_test_opt)

                    optimized_accuracy = accuracy_score(
                        y_test_opt, optimized_predictions
                    )

                    st.session_state["ml_optimized_model"] = best_model
                    st.session_state["ml_optimized_model_name"] = selected_model_name
                    st.session_state["ml_optimized_accuracy"] = optimized_accuracy
                    st.session_state["ml_optimized_predictions"] = optimized_predictions
                    st.session_state["ml_optimization_best_params"] = grid_search.best_params_
                    st.session_state["ml_optimization_cv_score"] = grid_search.best_score_

                    st.success("🏆 Model optimization completed successfully!")

                    opt_col1, opt_col2, opt_col3 = st.columns(3)
                    with opt_col1:
                        st.metric("Best CV Accuracy", f"{grid_search.best_score_ * 100:.2f}%")
                    with opt_col2:
                        st.metric("Optimized Test Accuracy", f"{optimized_accuracy * 100:.2f}%")
                    with opt_col3:
                        st.metric("Optimized Algorithm", selected_model_name)

                    st.subheader("🔧 Best Parameters")
                    st.json(grid_search.best_params_)

                    st.subheader("📊 Cross-Validation Results")
                    cv_results = pd.DataFrame(grid_search.cv_results_)
                    useful_cv_columns = [
                        "params", "mean_test_score", "std_test_score", "rank_test_score"
                    ]
                    st.dataframe(
                        cv_results[useful_cv_columns].sort_values("rank_test_score").round(4),
                        use_container_width=True
                    )

                    st.subheader("📋 Optimized Classification Report")
                    optimized_report = classification_report(
                        y_test_opt,
                        optimized_predictions,
                        zero_division=0,
                        output_dict=True
                    )
                    st.dataframe(
                        pd.DataFrame(optimized_report).transpose().round(3),
                        use_container_width=True
                    )

                    st.subheader("🧩 Optimized Confusion Matrix")
                    optimized_cm = confusion_matrix(
                        y_test_opt, optimized_predictions
                    )
                    optimized_fig, optimized_ax = plt.subplots(figsize=(6, 4))
                    sns.heatmap(
                        optimized_cm,
                        annot=True,
                        fmt="d",
                        cmap="Purples",
                        ax=optimized_ax
                    )
                    optimized_ax.set_xlabel("Predicted Label")
                    optimized_ax.set_ylabel("Actual Label")
                    st.pyplot(optimized_fig)
                    plt.close(optimized_fig)

                    optimized_results = pd.DataFrame({
                        "Actual": y_test_opt.reset_index(drop=True),
                        "Optimized Predicted": pd.Series(optimized_predictions)
                    })
                    st.subheader("🔎 Optimized Actual vs Predicted")
                    st.dataframe(optimized_results.head(20), use_container_width=True)
                    st.download_button(
                        "📥 Download Optimized Predictions",
                        optimized_results.to_csv(index=False).encode("utf-8"),
                        "optimized_model_predictions.csv",
                        "text/csv",
                        key="download_optimized_predictions"
                    )

                except Exception as optimization_error:
                    st.error(f"Model Optimization Error: {optimization_error}")

        # ==================================================
        # RESULTS & DOWNLOAD - ENHANCED FINAL EVALUATION
        # ==================================================

        st.markdown("---")
        st.markdown("<div id='results-download'></div>", unsafe_allow_html=True)
        st.header("🏆 Results & Download")
        st.write(
            "Explore the final model's performance with evaluation metrics, "
            "a confusion matrix, prediction analysis, model comparison, and downloads."
        )

        trained_available = "ml_trained_model" in st.session_state
        optimized_available = "ml_optimized_model" in st.session_state

        if trained_available or optimized_available:
            result_rows = []
            if trained_available:
                result_rows.append({
                    "Model": st.session_state.get("ml_model_name", "Trained Model"),
                    "Accuracy (%)": round(st.session_state.get("ml_model_accuracy", 0) * 100, 2),
                    "Version": "Original"
                })
            if optimized_available:
                result_rows.append({
                    "Model": st.session_state.get("ml_optimized_model_name", "Optimized Model"),
                    "Accuracy (%)": round(st.session_state.get("ml_optimized_accuracy", 0) * 100, 2),
                    "Version": "Optimized"
                })

            comparison_df = pd.DataFrame(result_rows)
            st.subheader("📊 Model Performance Comparison")
            st.dataframe(comparison_df, use_container_width=True, hide_index=True)
            if len(comparison_df) > 1:
                st.bar_chart(comparison_df.set_index("Version")["Accuracy (%)"])

            if optimized_available:
                final_accuracy = st.session_state["ml_optimized_accuracy"]
                final_model_name = st.session_state["ml_optimized_model_name"]
                final_model = st.session_state["ml_optimized_model"]
                final_predictions = st.session_state["ml_optimized_predictions"]
                final_label = f"Optimized {final_model_name}"
            else:
                final_accuracy = st.session_state["ml_model_accuracy"]
                final_model_name = st.session_state["ml_model_name"]
                final_model = st.session_state["ml_trained_model"]
                final_predictions = st.session_state["ml_model_predictions"]
                final_label = final_model_name

            y_true = st.session_state["ml_y_test"].reset_index(drop=True)
            y_pred = pd.Series(final_predictions).reset_index(drop=True)
            

            precision_val = precision_score(y_true, y_pred, average="weighted", zero_division=0)
            recall_val = recall_score(y_true, y_pred, average="weighted", zero_division=0)
            f1_val = f1_score(y_true, y_pred, average="weighted", zero_division=0)

            st.subheader("🥇 Final Model Overview")
            metric1, metric2, metric3, metric4 = st.columns(4)
            metric1.metric("Final Model", final_label)
            metric2.metric("Accuracy", f"{final_accuracy * 100:.2f}%")
            metric3.metric("Weighted Precision", f"{precision_val * 100:.2f}%")
            metric4.metric("Weighted F1-Score", f"{f1_val * 100:.2f}%")
            st.caption(f"Weighted Recall: {recall_val * 100:.2f}% | Evaluated on the held-out test dataset.")

            st.subheader("🧩 Confusion Matrix")
            cm = confusion_matrix(y_true, y_pred)
            fig_cm, ax_cm = plt.subplots(figsize=(6, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", cbar=False, ax=ax_cm)
            ax_cm.set_xlabel("Predicted Label")
            ax_cm.set_ylabel("Actual Label")
            ax_cm.set_title("Actual vs Predicted Classes")
            st.pyplot(fig_cm)
            plt.close(fig_cm)

            st.subheader("📈 Prediction Analysis")
            prediction_analysis = pd.DataFrame({"Actual": y_true, "Predicted": y_pred})
            prediction_analysis["Correct Prediction"] = prediction_analysis["Actual"] == prediction_analysis["Predicted"]
            st.dataframe(prediction_analysis.head(25), use_container_width=True, hide_index=True)
            correct_count = int(prediction_analysis["Correct Prediction"].sum())
            incorrect_count = len(prediction_analysis) - correct_count
            c1, c2 = st.columns(2)
            c1.metric("Correct Predictions", correct_count)
            c2.metric("Incorrect Predictions", incorrect_count)

            st.subheader("📑 Classification Report")
            report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
            report_df = pd.DataFrame(report_dict).transpose().round(3)
            st.dataframe(report_df, use_container_width=True)

            final_predictions_df = prediction_analysis[["Actual", "Predicted"]].copy()
            st.download_button(
                "📥 Download Final Prediction Results (CSV)",
                final_predictions_df.to_csv(index=False).encode("utf-8"),
                "final_prediction_results.csv", "text/csv",
                key="download_final_prediction_results"
            )

            import pickle
            st.download_button(
                "📦 Download Final Trained Model (.pkl)",
                pickle.dumps(final_model),
                "ml_autopilot_final_model.pkl", "application/octet-stream",
                key="download_final_trained_model"
            )

            summary_text = (
                "ML AutoPilot - Final Model Summary\n"
                f"Dataset rows: {cleaned_df.shape[0]}\n"
                f"Dataset columns after cleaning: {cleaned_df.shape[1]}\n"
                f"Target column: {target_column}\n"
                f"Final model: {final_label}\n"
                f"Test accuracy: {final_accuracy * 100:.2f}%\n"
                f"Weighted precision: {precision_val * 100:.2f}%\n"
                f"Weighted recall: {recall_val * 100:.2f}%\n"
                f"Weighted F1-score: {f1_val * 100:.2f}%\n"
                f"Correct predictions: {correct_count}\n"
                f"Incorrect predictions: {incorrect_count}\n"
                f"Training rows: {st.session_state['ml_X_train'].shape[0]}\n"
                f"Testing rows: {st.session_state['ml_X_test'].shape[0]}\n"
            )
            if optimized_available:
                summary_text += (
                    f"Best optimization parameters: {st.session_state.get('ml_optimization_best_params', {})}\n"
                    f"Cross-validation accuracy: {st.session_state.get('ml_optimization_cv_score', 0) * 100:.2f}%\n"
                )

            st.subheader("📝 Final ML Summary")
            st.markdown(
                f"<div style='background:white;color:#111827;padding:18px;border-radius:12px;"
                f"border:1px solid #d1d5db;white-space:pre-wrap;font-family:monospace;'>{summary_text}</div>",
                unsafe_allow_html=True
            )
            st.download_button(
                "📄 Download Final ML Summary",
                summary_text, "ml_autopilot_summary.txt", "text/plain",
                key="download_final_ml_summary"
            )
        else:
            st.warning("Complete Train-Test Split and train or optimize a model first. Your final results will appear here.")

    except Exception as e:

        st.error(f"Error processing dataset: {e}")

else:

    st.warning("Please upload a CSV dataset to begin.")

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.markdown("""
<div class="footer">
🤖 ML AutoPilot | Machine Learning Automation Project
<br>
Built using Python, Streamlit and Scikit-learn
</div>
""", unsafe_allow_html=True)