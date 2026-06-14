"""
==============================================================================
 AUTOMATED WEB ANALYTICS SYSTEM FOR RENTAL HOUSING MARKET TRENDS
==============================================================================

 BCA (IT) Major Project | Amity University Online
 Author: Yashwant Dhanik (Enrolment No. A9922523004251)

 WHAT THIS FILE DOES
 --------------------
 This single script implements the *entire* analytical pipeline described
 in Chapter 3 (Research Objectives and Methodology) of the project report:

   1. DataGenerator  -> Programmatically creates a 1,000-row synthetic
                         rental dataset (7 variables) using NumPy/Pandas,
                         exactly as specified in the methodology table.

   2. AnalyticsEngine -> Runs Exploratory Data Analysis (EDA) and saves
                          4 PNG charts, then builds, trains and evaluates
                          Linear Regression and Random Forest models using
                          a Scikit-learn Pipeline (no data leakage).

   3. Streamlit Dashboard -> An interactive web UI at the bottom of the
                              file that lets a user enter property details
                              and get a live price prediction.

 HOW TO RUN
 ----------
 (a) Console / report mode (generates data + 4 charts + prints metrics):
        python app.py

 (b) Interactive dashboard mode:
        streamlit run app.py

 REQUIRED LIBRARIES
 -------------------
        pip install numpy pandas matplotlib seaborn scikit-learn streamlit
==============================================================================
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so charts can be saved to disk
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import streamlit as st


# ==============================================================================
# CLASS 1: DataGenerator
# ==============================================================================
class DataGenerator:
    """
    Generates the synthetic rental-housing dataset described in Chapter 3.

    The dataset has exactly 7 columns:
        Locality, Size_sqft, Distance_to_Metro_km, Furnished_Amenities,
        Floor_Number, Building_Age_years, Monthly_Rent

    Sampling technique (as per the methodology table):
        - Continuous variables (Size_sqft, Distance_to_Metro_km,
          Building_Age_years) -> Uniform Random Sampling
          (numpy.random.uniform)
        - Discrete variables (Furnished_Amenities, Floor_Number)
          -> Discrete Uniform Sampling (numpy.random.randint)
        - Locality (categorical) -> Stratified Random Sampling using a
          pre-defined probability vector (numpy.random.choice with `p=`)

    The target variable, Monthly_Rent, is a weighted (deterministic)
    combination of the 6 predictors plus Gaussian noise -- calibrated so
    that the dataset's overall R^2 (against the *true* generating
    coefficients) is approximately 0.82, exactly as stated in the report.
    """

    # 10 Delhi-NCR localities (categorical levels for the Locality column)
    LOCALITIES = [
        "Dwarka", "Rohini", "Noida Sector 62", "Gurugram Sector 49",
        "Saket", "Lajpat Nagar", "Mayur Vihar", "Greater Noida",
        "Vasant Vihar", "Hauz Khas",
    ]

    # Stratified-sampling weights -- each ~80-120 of 1,000 rows.
    # Larger, high-turnover mid-segment localities get a slightly higher
    # weight than smaller/premium pockets, as described in the methodology.
    LOCALITY_WEIGHTS = [
        0.120, 0.115, 0.110, 0.105, 0.100, 0.100, 0.095, 0.090, 0.085, 0.080,
    ]

    # Base-rent multiplier per locality. Premium South Delhi areas
    # (Vasant Vihar, Hauz Khas) command the highest rents; emerging
    # corridors (Greater Noida) the lowest, matching Section 1.5/1.6.4.
    LOCALITY_PREMIUM: Dict[str, float] = {
        "Vasant Vihar": 1.60,
        "Hauz Khas": 1.50,
        "Saket": 1.30,
        "Gurugram Sector 49": 1.25,
        "Noida Sector 62": 1.10,
        "Lajpat Nagar": 1.05,
        "Dwarka": 0.95,
        "Rohini": 0.90,
        "Mayur Vihar": 0.85,
        "Greater Noida": 0.75,
    }

    def __init__(
        self,
        n_samples: int = 1000,
        random_seed: int = 42,
        output_path: str = "rental_data.csv",
    ) -> None:
        """
        Parameters
        ----------
        n_samples : Number of synthetic listings to generate (N = 1000).
        random_seed : Fixed seed for full reproducibility (Section 3,
                       "numpy.random.seed(42)").
        output_path : Where the final CSV (rental_data.csv) is written.
        """
        self.n_samples = n_samples
        self.random_seed = random_seed
        self.output_path = output_path

        # Sanity check: locality weights must sum to 1.0 for np.random.choice
        if not np.isclose(sum(self.LOCALITY_WEIGHTS), 1.0):
            raise ValueError("LOCALITY_WEIGHTS must sum to 1.0")

    # ------------------------------------------------------------------ #
    # Private helper methods (one per "sampling technique" in Chapter 3) #
    # ------------------------------------------------------------------ #
    def _generate_locality(self) -> np.ndarray:
        """Stratified random sampling of the 10 locality categories."""
        return np.random.choice(
            self.LOCALITIES, size=self.n_samples, p=self.LOCALITY_WEIGHTS
        )

    def _generate_continuous_features(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Uniform random sampling for the three continuous predictors."""
        size_sqft = np.random.uniform(350, 2500, self.n_samples)
        distance_to_metro_km = np.random.uniform(0.1, 8.0, self.n_samples)
        building_age_years = np.random.uniform(0, 40, self.n_samples)
        return size_sqft, distance_to_metro_km, building_age_years

    def _generate_discrete_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """Discrete uniform sampling for the two integer predictors."""
        # randint's upper bound is EXCLUSIVE, so +1 to include the max value
        furnished_amenities = np.random.randint(0, 10 + 1, self.n_samples)
        floor_number = np.random.randint(0, 15 + 1, self.n_samples)
        return furnished_amenities, floor_number

    def _calculate_monthly_rent(
        self,
        locality: np.ndarray,
        size_sqft: np.ndarray,
        distance_to_metro_km: np.ndarray,
        furnished_amenities: np.ndarray,
        floor_number: np.ndarray,
        building_age_years: np.ndarray,
    ) -> np.ndarray:
        """
        Computes Monthly_Rent as a weighted combination of all 6 predictors
        plus Gaussian noise, as specified in Chapter 3 ("DATA COLLECTION
        METHOD").

        Each component below represents a *theoretically justified*
        relationship taken directly from the literature review / Section
        1.6.4 of the report:

            - Locality       -> multiplicative premium (biggest driver)
            - Distance-to-Metro -> exponential decay; ~15-25% rent premium
                                   for a property <1km from a metro vs one
                                   >5km away (Sharma & Chandolia, 2021)
            - Furnished Amenities -> each amenity adds a small % uplift
            - Floor Number    -> higher floors are marginally more valuable
            - Building Age    -> older buildings rent for proportionally
                                  less, capped at a 50% maximum discount
        """
        # --- 1. Base rent purely from property size -------------------- #
        base_rate_per_sqft = 28.0  # INR per sq.ft (illustrative base rate)
        base_rent = size_sqft * base_rate_per_sqft

        # --- 2. Locality premium (categorical -> multiplier) ------------ #
        locality_multiplier = np.array(
            [self.LOCALITY_PREMIUM[loc] for loc in locality]
        )

        # --- 3. Metro-proximity effect (exponential decay with distance) #
        #    Calibrated so that d=0.5km vs d=6km gives ~+18% (i.e. inside
        #    the 15-25% band reported in Section 1.6.4).
        metro_effect = np.exp(-0.03 * distance_to_metro_km)

        # --- 4. Furnished amenities effect (each amenity -> +2.5%) ------ #
        furnishing_effect = 1 + (furnished_amenities * 0.025)

        # --- 5. Floor-level effect (higher floor -> slightly more) ------ #
        floor_effect = 1 + (floor_number * 0.008)

        # --- 6. Building-age effect (older -> cheaper, max 50% discount) #
        age_effect = np.clip(1 - (building_age_years * 0.0125), 0.5, 1.0)

        # --- Combine all deterministic components ----------------------- #
        deterministic_rent = (
            base_rent
            * locality_multiplier
            * metro_effect
            * furnishing_effect
            * floor_effect
            * age_effect
        )

        # --- Add Gaussian noise, calibrated for overall R^2 ~ 0.82 ------- #
        noise_std = deterministic_rent.std() * 0.42
        noise = np.random.normal(loc=0.0, scale=noise_std, size=self.n_samples)

        monthly_rent = deterministic_rent + noise

        # A real-world rent cannot fall below a realistic minimum (e.g. a
        # tiny, old, far-from-metro unit). Clip to keep the data plausible.
        monthly_rent = np.clip(monthly_rent, 4000, None)

        return np.round(monthly_rent, 2)

    def _validate(self, df: pd.DataFrame) -> None:
        """
        Built-in validation checks (Chapter 3, "DATA COLLECTION
        INSTRUMENT"): verifies range conformance, category counts, and
        absence of missing values BEFORE the dataset is written to disk.
        """
        checks = {
            "Size_sqft in [350, 2500]": df["Size_sqft"].between(350, 2500).all(),
            "Distance_to_Metro_km in [0.1, 8.0]": df["Distance_to_Metro_km"]
            .between(0.1, 8.0)
            .all(),
            "Furnished_Amenities in [0, 10]": df["Furnished_Amenities"]
            .between(0, 10)
            .all(),
            "Floor_Number in [0, 15]": df["Floor_Number"].between(0, 15).all(),
            "Building_Age_years in [0, 40]": df["Building_Age_years"]
            .between(0, 40)
            .all(),
            "Locality has exactly 10 categories": df["Locality"].nunique() == 10,
            "No missing values": df.isnull().sum().sum() == 0,
            "Monthly_Rent is positive": (df["Monthly_Rent"] > 0).all(),
        }

        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f"Data validation failed for: {failed}")

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #
    def generate(self) -> pd.DataFrame:
        """
        Generates the full 1,000-row dataset, validates it, writes it to
        `self.output_path` (rental_data.csv) and returns it as a
        DataFrame.
        """
        # Fix the seed right before generation so the dataset is
        # byte-for-byte reproducible every time this method is called.
        np.random.seed(self.random_seed)

        locality = self._generate_locality()
        size_sqft, distance_to_metro_km, building_age_years = (
            self._generate_continuous_features()
        )
        furnished_amenities, floor_number = self._generate_discrete_features()

        monthly_rent = self._calculate_monthly_rent(
            locality,
            size_sqft,
            distance_to_metro_km,
            furnished_amenities,
            floor_number,
            building_age_years,
        )

        df = pd.DataFrame(
            {
                "Locality": locality,
                "Size_sqft": np.round(size_sqft, 2),
                "Distance_to_Metro_km": np.round(distance_to_metro_km, 2),
                "Furnished_Amenities": furnished_amenities,
                "Floor_Number": floor_number,
                "Building_Age_years": np.round(building_age_years, 2),
                "Monthly_Rent": monthly_rent,
            }
        )

        self._validate(df)
        df.to_csv(self.output_path, index=False)
        return df

    def load_or_generate(self) -> pd.DataFrame:
        """
        Returns the existing rental_data.csv if it is already on disk
        (so the Streamlit dashboard doesn't regenerate data on every
        re-run), otherwise generates a fresh dataset.
        """
        if os.path.exists(self.output_path):
            return pd.read_csv(self.output_path)
        return self.generate()


# ==============================================================================
# CLASS 2: AnalyticsEngine
# ==============================================================================
class AnalyticsEngine:
    """
    Takes the dataset produced by DataGenerator and is responsible for:
        1. Exploratory Data Analysis -> saves exactly 4 PNG charts.
        2. Preprocessing -> StandardScaler (numeric) + OneHotEncoder
           (categorical) combined via ColumnTransformer.
        3. Model training -> Linear Regression AND Random Forest
           Regression, each wrapped in its own Scikit-learn Pipeline.
        4. Model evaluation -> MAE, RMSE, R^2 for both models.
        5. Live prediction -> used by the Streamlit dashboard.
    """

    NUMERIC_FEATURES = [
        "Size_sqft",
        "Distance_to_Metro_km",
        "Furnished_Amenities",
        "Floor_Number",
        "Building_Age_years",
    ]
    CATEGORICAL_FEATURES = ["Locality"]
    TARGET = "Monthly_Rent"

    def __init__(self, df: pd.DataFrame, charts_dir: str = "charts") -> None:
        self.df = df
        self.charts_dir = charts_dir
        os.makedirs(self.charts_dir, exist_ok=True)

        # Will be populated by split_data() / train_*()
        self.X_train: pd.DataFrame | None = None
        self.X_test: pd.DataFrame | None = None
        self.y_train: pd.Series | None = None
        self.y_test: pd.Series | None = None

        self.models: Dict[str, Pipeline] = {}
        self.metrics: Dict[str, Dict[str, float]] = {}

        # Consistent, professional plotting style for every chart
        sns.set_theme(style="whitegrid", palette="muted")

    # ------------------------------------------------------------------ #
    # 1. Exploratory Data Analysis -- 4 required PNG charts               #
    # ------------------------------------------------------------------ #
    def _save_current_figure(self, filename: str) -> str:
        """Helper: tightens layout, saves the current Matplotlib figure
        to `charts_dir/filename`, closes it, and returns the full path."""
        path = os.path.join(self.charts_dir, filename)
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    def plot_rent_distribution(self) -> str:
        """Chart 1: Histogram (with KDE) of Monthly_Rent."""
        plt.figure(figsize=(9, 6))
        sns.histplot(self.df[self.TARGET], kde=True, bins=30, color="#2E86AB")
        plt.title("Distribution of Monthly Rent", fontsize=14, fontweight="bold")
        plt.xlabel("Monthly Rent (INR)")
        plt.ylabel("Number of Listings")
        return self._save_current_figure("01_rent_distribution.png")

    def plot_distance_vs_rent(self) -> str:
        """Chart 2: Scatter plot of Distance_to_Metro_km vs Monthly_Rent,
        coloured by Locality, to visually inspect the metro-proximity
        effect described in Section 1.6.4."""
        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            data=self.df,
            x="Distance_to_Metro_km",
            y=self.TARGET,
            hue="Locality",
            alpha=0.65,
            palette="tab10",
            s=35,
        )
        plt.title(
            "Distance to Nearest Metro Station vs Monthly Rent",
            fontsize=14,
            fontweight="bold",
        )
        plt.xlabel("Distance to Metro Station (km)")
        plt.ylabel("Monthly Rent (INR)")
        plt.legend(
            title="Locality", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8
        )
        return self._save_current_figure("02_distance_vs_rent.png")

    def plot_correlation_heatmap(self) -> str:
        """Chart 3: Correlation heatmap of all numeric variables +
        target, as required for the Random-Forest feature-importance
        discussion in Chapter 3 (Research Objective 3)."""
        plt.figure(figsize=(8, 6.5))
        corr_matrix = self.df[self.NUMERIC_FEATURES + [self.TARGET]].corr()
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            square=True,
            linewidths=0.5,
            cbar_kws={"label": "Correlation coefficient"},
        )
        plt.title(
            "Correlation Heatmap of Numeric Variables", fontsize=14, fontweight="bold"
        )
        return self._save_current_figure("03_correlation_heatmap.png")

    def plot_locality_boxplot(self) -> str:
        """Chart 4: Box plot of Monthly_Rent stratified by Locality,
        ordered by median rent (highest first)."""
        plt.figure(figsize=(12, 6.5))
        order = (
            self.df.groupby("Locality")[self.TARGET]
            .median()
            .sort_values(ascending=False)
            .index
        )
        sns.boxplot(data=self.df, x="Locality", y=self.TARGET, order=order)
        plt.title(
            "Monthly Rent Distribution by Locality", fontsize=14, fontweight="bold"
        )
        plt.xlabel("Locality")
        plt.ylabel("Monthly Rent (INR)")
        plt.xticks(rotation=40, ha="right")
        return self._save_current_figure("04_locality_boxplot.png")

    def run_eda(self) -> Dict[str, str]:
        """Runs all 4 EDA charts and returns a dict of {chart_name: filepath}."""
        return {
            "rent_distribution": self.plot_rent_distribution(),
            "distance_vs_rent": self.plot_distance_vs_rent(),
            "correlation_heatmap": self.plot_correlation_heatmap(),
            "locality_boxplot": self.plot_locality_boxplot(),
        }

    # ------------------------------------------------------------------ #
    # 2 & 3. Preprocessing + Model Training                                #
    # ------------------------------------------------------------------ #
    def _build_preprocessor(self) -> ColumnTransformer:
        """
        Builds the ColumnTransformer described in Chapter 3:
            - Numeric columns  -> StandardScaler
            - Categorical column (Locality) -> OneHotEncoder
        Wrapping this inside a Pipeline (below) guarantees that scaling
        statistics and one-hot categories are learned ONLY from the
        training set, then applied unchanged to the test set -- avoiding
        data leakage.
        """
        return ColumnTransformer(
            transformers=[
                ("numeric", StandardScaler(), self.NUMERIC_FEATURES),
                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    self.CATEGORICAL_FEATURES,
                ),
            ]
        )

    def split_data(self, test_size: float = 0.2, random_state: int = 42) -> None:
        """80/20 train-test split (800 / 200 rows), as per Table 3.1."""
        feature_columns = self.NUMERIC_FEATURES + self.CATEGORICAL_FEATURES
        X = self.df[feature_columns]
        y = self.df[self.TARGET]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

    def _evaluate_model(self, model_name: str, pipeline: Pipeline) -> Dict[str, float]:
        """Computes MAE, RMSE and R^2 on the held-out test set."""
        predictions = pipeline.predict(self.X_test)

        mae = mean_absolute_error(self.y_test, predictions)
        rmse = np.sqrt(mean_squared_error(self.y_test, predictions))
        r2 = r2_score(self.y_test, predictions)

        self.metrics[model_name] = {"MAE": mae, "RMSE": rmse, "R2": r2}
        return self.metrics[model_name]

    def train_linear_regression(self) -> Dict[str, float]:
        """Builds, trains and evaluates the Linear Regression pipeline."""
        pipeline = Pipeline(
            steps=[
                ("preprocessor", self._build_preprocessor()),
                ("regressor", LinearRegression()),
            ]
        )
        pipeline.fit(self.X_train, self.y_train)
        self.models["Linear Regression"] = pipeline
        return self._evaluate_model("Linear Regression", pipeline)

    def train_random_forest(
        self, n_estimators: int = 200, max_depth: int | None = None
    ) -> Dict[str, float]:
        """Builds, trains and evaluates the Random Forest pipeline."""
        pipeline = Pipeline(
            steps=[
                ("preprocessor", self._build_preprocessor()),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=n_estimators,
                        max_depth=max_depth,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipeline.fit(self.X_train, self.y_train)
        self.models["Random Forest"] = pipeline
        return self._evaluate_model("Random Forest", pipeline)

    def train_all_models(self) -> Dict[str, Dict[str, float]]:
        """Convenience method: splits data and trains BOTH models."""
        self.split_data()
        self.train_linear_regression()
        self.train_random_forest()
        return self.metrics

    # ------------------------------------------------------------------ #
    # 4. Reporting & feature importance                                    #
    # ------------------------------------------------------------------ #
    def get_feature_importance(self) -> pd.Series | None:
        """
        Extracts feature-importance scores from the trained Random Forest
        model. Required for Research Objective 3 (examining the metro
        proximity feature's relative importance ranking).
        """
        rf_pipeline = self.models.get("Random Forest")
        if rf_pipeline is None:
            return None

        # Recover the human-readable feature names AFTER one-hot encoding
        preprocessor = rf_pipeline.named_steps["preprocessor"]
        ohe: OneHotEncoder = preprocessor.named_transformers_["categorical"]
        categorical_names = list(ohe.get_feature_names_out(self.CATEGORICAL_FEATURES))
        all_feature_names = self.NUMERIC_FEATURES + categorical_names

        importances = rf_pipeline.named_steps["regressor"].feature_importances_
        return pd.Series(importances, index=all_feature_names).sort_values(
            ascending=False
        )

    def print_report(self) -> None:
        """Prints a clean, examiner-friendly summary of model performance
        to the console (used when running `python app.py`)."""
        print("\n" + "=" * 64)
        print("MODEL EVALUATION REPORT".center(64))
        print("=" * 64)

        for model_name, scores in self.metrics.items():
            print(f"\n{model_name}")
            print("-" * 40)
            print(f"  MAE  (Mean Absolute Error)      : Rs. {scores['MAE']:>10,.2f}")
            print(f"  RMSE (Root Mean Squared Error)   : Rs. {scores['RMSE']:>10,.2f}")
            print(f"  R^2  (Coefficient of Determination): {scores['R2']:>8.4f}")

        best_model = max(self.metrics, key=lambda name: self.metrics[name]["R2"])
        print("\n" + "-" * 64)
        print(f"BEST MODEL (highest R^2): {best_model}")
        print("-" * 64)

        importance = self.get_feature_importance()
        if importance is not None:
            print("\nRandom Forest -- Feature Importance Ranking:")
            for feature_name, score in importance.items():
                print(f"  {feature_name:<25s} : {score:.4f}")

        print("=" * 64 + "\n")

    # ------------------------------------------------------------------ #
    # 5. Live prediction (used by the Streamlit dashboard)                 #
    # ------------------------------------------------------------------ #
    def predict(self, model_name: str, input_df: pd.DataFrame) -> float:
        """
        Returns a single rent prediction from the named trained model
        for one row of input feature values.
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' has not been trained yet.")
        pipeline = self.models[model_name]
        prediction = pipeline.predict(input_df)
        return float(prediction[0])


# ==============================================================================
# CONSOLE / REPORT MODE
# ==============================================================================
def run_console_pipeline() -> Tuple[pd.DataFrame, AnalyticsEngine]:
    """
    End-to-end pipeline used when the script is run as:
        python app.py

    1. Generates rental_data.csv (1,000 rows, fresh each run).
    2. Saves the 4 required EDA charts into ./charts/
    3. Trains + evaluates both ML models and prints the comparison report.
    """
    print("Step 1/3: Generating synthetic dataset (N = 1000)...")
    generator = DataGenerator(n_samples=1000, random_seed=42, output_path="rental_data.csv")
    df = generator.generate()
    print(f"  -> Saved 'rental_data.csv'  | shape = {df.shape[0]} rows x {df.shape[1]} cols")
    print(df.head(3).to_string(index=False))

    print("\nStep 2/3: Running EDA and saving charts to ./charts/ ...")
    engine = AnalyticsEngine(df, charts_dir="charts")
    chart_paths = engine.run_eda()
    for chart_name, path in chart_paths.items():
        print(f"  -> {chart_name:<20s} : {path}")

    print("\nStep 3/3: Training & evaluating Linear Regression and Random Forest...")
    engine.train_all_models()
    engine.print_report()

    return df, engine


# ==============================================================================
# STREAMLIT DASHBOARD MODE
# ==============================================================================
@st.cache_resource(show_spinner="Generating dataset and training models...")
def _get_trained_engine() -> Tuple[pd.DataFrame, AnalyticsEngine]:
    """
    Cached so that data generation + model training (the expensive part)
    runs only ONCE per Streamlit session, not on every widget interaction.
    """
    generator = DataGenerator(n_samples=1000, random_seed=42, output_path="rental_data.csv")
    df = generator.load_or_generate()

    engine = AnalyticsEngine(df, charts_dir="charts")
    engine.run_eda()
    engine.train_all_models()
    return df, engine


def run_dashboard() -> None:
    """Builds and runs the Streamlit dashboard (used by `streamlit run app.py`)."""
    st.set_page_config(
        page_title="Rental Market Analytics", page_icon="\U0001F3E0", layout="wide"
    )

    st.title("\U0001F3E0 Automated Web Analytics System")
    st.subheader("Rental Housing Market Trends - Delhi NCR (Synthetic Data)")
    st.caption("BCA (IT) Major Project | Amity University Online")

    df, engine = _get_trained_engine()

    tab_overview, tab_eda, tab_models, tab_predict = st.tabs(
        ["Dataset Overview", "EDA Charts", "Model Comparison", "Price Predictor"]
    )

    # ------------------------------------------------------------ #
    # TAB 1: Dataset Overview                                       #
    # ------------------------------------------------------------ #
    with tab_overview:
        st.markdown("#### Sample of the Synthetic Dataset (rental_data.csv)")
        st.dataframe(df.head(20), use_container_width=True)

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Listings", f"{df.shape[0]:,}")
        col2.metric("Localities", df["Locality"].nunique())
        col3.metric("Avg. Monthly Rent", f"Rs. {df['Monthly_Rent'].mean():,.0f}")

        st.markdown("#### Summary Statistics")
        st.dataframe(df.describe().T, use_container_width=True)

    # ------------------------------------------------------------ #
    # TAB 2: EDA Charts                                             #
    # ------------------------------------------------------------ #
    with tab_eda:
        st.markdown("#### Exploratory Data Analysis (4 required charts)")
        col_a, col_b = st.columns(2)
        with col_a:
            st.image(os.path.join("charts", "01_rent_distribution.png"))
            st.image(os.path.join("charts", "03_correlation_heatmap.png"))
        with col_b:
            st.image(os.path.join("charts", "02_distance_vs_rent.png"))
            st.image(os.path.join("charts", "04_locality_boxplot.png"))

    # ------------------------------------------------------------ #
    # TAB 3: Model Comparison                                       #
    # ------------------------------------------------------------ #
    with tab_models:
        st.markdown("#### Linear Regression vs. Random Forest Regression")

        metrics_df = pd.DataFrame(engine.metrics).T
        metrics_df.index.name = "Model"
        st.dataframe(
            metrics_df.style.format(
                {"MAE": "Rs. {:,.2f}", "RMSE": "Rs. {:,.2f}", "R2": "{:.4f}"}
            ),
            use_container_width=True,
        )

        best_model = max(engine.metrics, key=lambda name: engine.metrics[name]["R2"])
        st.success(f"Best model based on R\u00b2 score: **{best_model}**")

        st.markdown("#### Random Forest - Feature Importance")
        importance = engine.get_feature_importance()
        st.bar_chart(importance)

    # ------------------------------------------------------------ #
    # TAB 4: Price Predictor                                        #
    # ------------------------------------------------------------ #
    with tab_predict:
        st.markdown("#### Enter Property Details")

        col1, col2, col3 = st.columns(3)
        with col1:
            locality = st.selectbox("Locality", sorted(df["Locality"].unique()))
            size_sqft = st.slider("Size (sq. ft.)", 350, 2500, 1000, step=10)
        with col2:
            distance_km = st.slider(
                "Distance to Nearest Metro (km)", 0.1, 8.0, 2.0, step=0.1
            )
            amenities = st.slider("Furnished Amenities (count)", 0, 10, 5)
        with col3:
            floor_number = st.slider("Floor Number", 0, 15, 2)
            building_age = st.slider("Building Age (years)", 0.0, 40.0, 5.0, step=0.5)

        input_row = pd.DataFrame(
            [
                {
                    "Size_sqft": size_sqft,
                    "Distance_to_Metro_km": distance_km,
                    "Furnished_Amenities": amenities,
                    "Floor_Number": floor_number,
                    "Building_Age_years": building_age,
                    "Locality": locality,
                }
            ]
        )

        if st.button("Predict Monthly Rent", type="primary"):
            predicted_rent = engine.predict("Random Forest", input_row)
            st.success(f"### Estimated Monthly Rent: Rs. {predicted_rent:,.2f}")
            st.caption("Prediction generated by the trained Random Forest model.")


# ==============================================================================
# ENTRY POINT
# ==============================================================================
def _running_inside_streamlit() -> bool:
    """
    Returns True only when this script is being executed via
    `streamlit run app.py`. Returns False for plain `python app.py`.
    """
    try:
        return st.runtime.exists()
    except Exception:
        return False


if __name__ == "__main__":
    if _running_inside_streamlit():
        run_dashboard()
    else:
        run_console_pipeline()
