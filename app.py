import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

st.set_page_config(
    page_title="Video Game Sales Predictor",
    page_icon="🎮",
    layout="wide"
)

# Sidebar Navigation 
page = st.sidebar.selectbox(
    "Navigation",
    ["📈 Predict Sales", "ℹ️ About"]
)

# File Paths
MODEL_PATH = "linear_regression_model_wyear.pkl"
DATA_PATH = "video games data.csv"

# Load files
# load the files once outside the page logic
try:
    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    st.error(f"Error: Missing required files.")
    st.error(f"Please make sure '{MODEL_PATH}' and '{DATA_PATH}' are in the same directory as this app.")
    st.stop() # Stop the app if files aren't found
except Exception as e:
    st.error(f"An unexpected error occurred loading files: {e}")
    st.stop()

# Pre-processing and Setup 
# (needed for both pages, so run it here)

# 1. Apply the same cleaning as the notebook
df_cleaned = df.dropna(subset=['Year', 'Publisher'])

# 2. Remove the same outliers (top 1%)
cutoff = df_cleaned['Global_Sales'].quantile(0.99)
df_filtered = df_cleaned[df_cleaned['Global_Sales'] < cutoff].copy()

# 3. Get Options for UI
platform_options = sorted(df_filtered['Platform'].unique())
genre_options = sorted(df_filtered['Genre'].unique())
min_year = int(df_filtered['Year'].min())
max_year = int(df_filtered['Year'].max())

# 4. Create the Label Encoders
# MUST fit them on the full list of options to ensure the mapping is identical to the one used in training.
le_platform = LabelEncoder().fit(platform_options)
le_genre = LabelEncoder().fit(genre_options)


# PAGE 1: PREDICT SALES 
if page == "📈 Predict Sales":
    st.title("🎮 Video Game Sales Predictor")
    st.write("Select game features in the sidebar to predict sales.")

    # User Inputs 
    st.sidebar.header("Select Game Features")

    selected_platform = st.sidebar.selectbox("Platform", platform_options)
    selected_genre = st.sidebar.selectbox("Genre", genre_options)

    selected_year = st.sidebar.slider(
        "Year of Release",
        min_value=min_year,
        max_value=max_year,
        value=max_year - 1  
    )

    # Prediction Button 
    if st.sidebar.button("Predict Sales", type="primary", use_container_width=True):

        # 1. Transform Inputs 
        platform_encoded = le_platform.transform([selected_platform])[0]
        genre_encoded = le_genre.transform([selected_genre])[0]

        # 2. Create Feature Array 
        # The order MUST be the same as the notebook:
        # ['Platform', 'Genre', 'Year']
        features = np.array([[
            platform_encoded,
            genre_encoded,
            selected_year
        ]])

        # 3. Make Prediction 
        prediction = model.predict(features)
        predicted_sales = prediction[0]

        # 4. Display Results 
        st.header("📈 Prediction Results")
        st.metric(
            label="Predicted Global Sales",
            value=f"{predicted_sales:.2f} Million Units",
            help=f"This is approximately {int(predicted_sales * 1_000_000):,} copies."
        )

        st.info(
            f"**Note:** This model was trained to predict sales for the 'average' 99% of games "
            f"(i.e., those selling less than {cutoff:.2f} million units). "
            "It cannot predict 'blockbuster hits' as those outliers were removed."
        )


# PAGE 2: ABOUT
elif page == "ℹ️ About":
    st.title("ℹ️ About This Application")
    st.markdown("""
        This application predicts video game sales using a **Linear Regression** model.
        
        ### How It Works
        The model was trained on the "Video Games Sales" dataset to find a relationship between a game's features and its global sales.
        
        **Features Used:**
        * **Platform:** The console the game was released on (e.g., `Wii`, `PS3`).
        * **Genre:** The game's genre (e.g., `Sports`, `Action`).
        * **Year:** The year the game was released.
        
        ### Important Model Detail: Outlier Removal
        To create a more stable and realistic model, the **top 1% of "blockbuster hits"** were removed from the training data.
        
        * Any game that sold more than **{cutoff:.2f} million units** was considered an outlier.
        * Because of this, the model is very good at predicting sales for the "normal" 99% of games, but it **cannot** predict a massive, multi-million unit hit.
    """.format(cutoff=cutoff))

# import streamlit as st
# import joblib
# import pandas as pd
# import numpy as np
# from sklearn.preprocessing import LabelEncoder

# # Page Configuration
# st.set_page_config(
#     page_title="Video Game Sales Predictor",
#     page_icon="🎮",
#     layout="wide"
# )

# # Define File Paths
# MODEL_PATH = "linear_regression_model.pkl"
# DATA_PATH = "video games data.csv"

# # Sidebar Navigation (like your example)
# page = st.sidebar.selectbox(
#     "Navigation",
#     ["📈 Predict Sales", "ℹ️ About"]
# )

# # Main Logic: Load files
# # We load the files once, outside the page logic
# try:
#     model = joblib.load(MODEL_PATH)
#     df = pd.read_csv(DATA_PATH)
# except FileNotFoundError:
#     st.error(f"Error: Missing required files.")
#     st.error(f"Please make sure '{MODEL_PATH}' and '{DATA_PATH}' are in the same directory as this app.")
#     st.stop() # Stop the app if files aren't found
# except Exception as e:
#     st.error(f"An unexpected error occurred loading files: {e}")
#     st.stop()

# # Pre-processing and Setup
# # (This code is needed for both pages, so we run it here)

# # 1. Apply the exact same cleaning as your notebook
# df_cleaned = df.dropna(subset=['Year', 'Publisher'])

# # 2. Remove the same outliers (top 1%)
# cutoff = df_cleaned['Global_Sales'].quantile(0.99)
# df_filtered = df_cleaned[df_cleaned['Global_Sales'] < cutoff].copy()

# # 3. Get Options for UI
# platform_options = sorted(df_filtered['Platform'].unique())
# genre_options = sorted(df_filtered['Genre'].unique())
# # We no longer need min_year and max_year
# # min_year = int(df_filtered['Year'].min())
# # max_year = int(df_filtered['Year'].max())

# # 4. Create the Label Encoders
# # We MUST fit them on the full list of options to ensure the
# # mapping is identical to the one used in training.
# le_platform = LabelEncoder().fit(platform_options)
# le_genre = LabelEncoder().fit(genre_options)


# #------------------------------
# # PAGE 1: PREDICT SALES
# #------------------------------
# if page == "📈 Predict Sales":
#     st.title("🎮 Video Game Sales Predictor")
#     st.write("Select game features in the sidebar to predict sales.")

#     # User Inputs (moved title to here)
#     st.sidebar.header("Select Game Features")

#     selected_platform = st.sidebar.selectbox("Platform", platform_options)
#     selected_genre = st.sidebar.selectbox("Genre", genre_options)

#     # REMOVED THE YEAR SLIDER
#     # selected_year = st.sidebar.slider(
#     #     "Year of Release",
#     #     max_value=max_year,
#     #     value=max_year - 1  # Default to a recent year
#     # )

#     # Prediction Button
#     if st.sidebar.button("Predict Sales", type="primary", use_container_width=True):

#         # 1. Transform Inputs
#         platform_encoded = le_platform.transform([selected_platform])[0]
#         genre_encoded = le_genre.transform([selected_genre])[0]

#         # 2. Create Feature Array
#         # The order MUST be the same as your notebook:
#         # UPDATED: Removed selected_year
#         features = np.array([[
#             platform_encoded,
#             genre_encoded
#             # selected_year
#         ]])

#         # 3. Make Prediction
#         prediction = model.predict(features)
#         predicted_sales = prediction[0]

#         # 4. Display Results
#         st.header("📈 Prediction Results")
#         st.metric(
#             label="Predicted Global Sales",
#             value=f"{predicted_sales:.2f} Million Units",
#             help=f"This is approximately {int(predicted_sales * 1_000_000):,} copies."
#         )

#         st.info(
#             f"**Note:** This model was trained to predict sales for the 'average' 99% of games "
#             f"(i.e., those selling less than {cutoff:.2f} million units). "
#             "It cannot predict 'blockbuster hits' as those outliers were removed."
#         )

# #-------------------------
# # PAGE 2: ABOUT
# #-------------------------
# elif page == "ℹ️ About":
#     st.title("ℹ️ About This Application")
#     st.markdown("""
#         This application predicts video game sales using a **Linear Regression** model.
        
#         ### How It Works
#         The model was trained on the "Video Games Sales" dataset to find a relationship between a game's features and its global sales.
        
#         **Features Used:**
#         * **Platform:** The console the game was released on (e.g., `Wii`, `PS3`).
#         * **Genre:** The game's genre (e.g., `Sports`, `Action`).
#         * **Year:** The year the game was released.  <REMOVED THIS LINE
        
#         ### Important Model Detail: Outlier Removal
#         To create a more stable and realistic model, the **top 1% of "blockbuster hits"** were removed from the training data.
        
#         * Any game that sold more than **{cutoff:.2f} million units** was considered an outlier.
#         * Because of this, the model is very good at predicting sales for the "normal" 99% of games, but it **cannot** predict a massive, multi-million unit hit.
#     """.format(cutoff=cutoff))

