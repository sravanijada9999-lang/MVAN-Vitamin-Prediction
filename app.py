import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from pathlib import Path

# ------------------------------------------------------------
# MVAN: Multi-Vitamin Attention Network
# Research prototype only. Not a medical diagnostic system.
# ------------------------------------------------------------

st.set_page_config(
    page_title="MVAN | Multi-Vitamin Prediction",
    page_icon="🧬",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_PATH = BASE_DIR / "MVAN_initial_checkpoint.pth"
PREPROCESSING_PATH = BASE_DIR / "MVAN_preprocessing.pkl"
DEVICE = torch.device("cpu")


# ------------------------- Model ----------------------------

class FeatureTokenizer(nn.Module):
    def __init__(self, num_features, d_model=64):
        super().__init__()
        self.value_projection = nn.Linear(1, d_model)
        self.feature_embedding = nn.Parameter(
            torch.randn(1, num_features, d_model) * 0.02
        )

    def forward(self, x):
        x = x.unsqueeze(-1)
        return self.value_projection(x) + self.feature_embedding


class AttentionBranch(nn.Module):
    def __init__(self, num_features, d_model=64):
        super().__init__()
        self.tokenizer = FeatureTokenizer(num_features, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.15,
            batch_first=True,
            activation="gelu"
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

    def forward(self, x):
        tokens = self.tokenizer(x)
        encoded = self.transformer(tokens)
        return encoded.mean(dim=1)


class MVAN(nn.Module):
    def __init__(
        self,
        num_features,
        demographic_indices,
        nutrition_indices,
        lifestyle_indices,
        d_model=64
    ):
        super().__init__()

        self.register_buffer(
            "demographic_indices",
            torch.as_tensor(demographic_indices, dtype=torch.long)
        )
        self.register_buffer(
            "nutrition_indices",
            torch.as_tensor(nutrition_indices, dtype=torch.long)
        )
        self.register_buffer(
            "lifestyle_indices",
            torch.as_tensor(lifestyle_indices, dtype=torch.long)
        )

        self.demographic_branch = AttentionBranch(
            len(demographic_indices), d_model
        )
        self.nutrition_branch = AttentionBranch(
            len(nutrition_indices), d_model
        )
        self.lifestyle_branch = AttentionBranch(
            len(lifestyle_indices), d_model
        )

        self.domain_embedding = nn.Parameter(
            torch.randn(1, 3, d_model) * 0.02
        )

        fusion_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=128,
            dropout=0.15,
            batch_first=True,
            activation="gelu"
        )
        self.cross_domain_fusion = nn.TransformerEncoder(
            fusion_layer,
            num_layers=2
        )

        self.shared_layer = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.2)
        )

        self.vitamin_d_head = nn.Linear(64, 1)
        self.vitamin_b12_head = nn.Linear(64, 1)
        self.folate_head = nn.Linear(64, 1)

    def forward(self, x):
        demographic = self.demographic_branch(
            x[:, self.demographic_indices]
        )
        nutrition = self.nutrition_branch(
            x[:, self.nutrition_indices]
        )
        lifestyle = self.lifestyle_branch(
            x[:, self.lifestyle_indices]
        )

        domain_tokens = torch.stack(
            [demographic, nutrition, lifestyle], dim=1
        )
        domain_tokens = domain_tokens + self.domain_embedding
        fused_tokens = self.cross_domain_fusion(domain_tokens)
        fused = fused_tokens.mean(dim=1)
        shared = self.shared_layer(fused)

        return (
            self.vitamin_d_head(shared),
            self.vitamin_b12_head(shared),
            self.folate_head(shared)
        )


# --------------------- Load artifacts -----------------------

@st.cache_resource
def load_artifacts():
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH.name}"
        )
    if not PREPROCESSING_PATH.exists():
        raise FileNotFoundError(
            f"Preprocessing file not found: {PREPROCESSING_PATH.name}"
        )

    prep = joblib.load(PREPROCESSING_PATH)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    demographic_indices = prep["demographic_indices"]
    nutrition_indices = prep["nutrition_indices"]
    lifestyle_indices = prep["lifestyle_indices"]

    model = MVAN(
        num_features=len(prep["processed_feature_names"]),
        demographic_indices=demographic_indices,
        nutrition_indices=nutrition_indices,
        lifestyle_indices=lifestyle_indices
    )

    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model, prep


try:
    model, prep = load_artifacts()
except Exception as exc:
    st.error("The MVAN model could not be loaded.")
    st.exception(exc)
    st.info(
        "Check that app.py, MVAN_initial_checkpoint.pth and "
        "MVAN_preprocessing.pkl are all in the GitHub repository root."
    )
    st.stop()


# --------------------- Input definitions --------------------

NUMERIC_LABELS = {
    "RIDAGEYR": ("Age", "years"),
    "BMXBMI": ("Body mass index (BMI)", "kg/m²"),
    "DR1TKCAL": ("Daily energy intake", "kcal"),
    "DR1TPROT": ("Daily protein intake", "g"),
    "DR1TVB12": ("Dietary vitamin B12 intake", "µg"),
    "DR1TVC": ("Dietary vitamin C intake", "mg"),
    "DR1TVD": ("Dietary vitamin D intake", "µg"),
    "DR1TVARA": ("Dietary vitamin A intake", "µg RAE"),
    "DR1TFDFE": ("Dietary folate intake", "µg DFE"),
    "Alcohol_Days_Per_Year": ("Alcohol drinking days per year", "days/year"),
    "ALQ130": ("Average drinks per drinking day", "drinks"),
    "Heavy_Drinking_Days_Per_Year": ("Heavy drinking days per year", "days/year"),
    "PAQ610": ("Vigorous work activity", "days/week"),
    "PAQ625": ("Moderate work activity", "days/week"),
    "PAQ640": ("Walking or cycling for transport", "days/week"),
    "PAQ655": ("Vigorous recreational activity", "days/week"),
    "PAQ670": ("Moderate recreational activity", "days/week"),
    "PAD645": ("Walking/cycling duration", "minutes"),
    "PAD680": ("Sedentary time", "minutes/day"),
}

BINARY_LABELS = {
    "Vigorous_Work": "Does vigorous work activity",
    "Moderate_Work": "Does moderate work activity",
    "Walking_Cycling_Transport": "Walks or cycles for transport",
    "Vigorous_Recreation": "Does vigorous recreational activity",
    "Moderate_Recreation": "Does moderate recreational activity",
    "Current_Smoker": "Currently smokes"
}

def get_numeric_default(feature):
    features = prep["numerical_features"]
    stats = prep["numerical_imputer"].statistics_
    value = float(stats[features.index(feature)])
    if not np.isfinite(value):
        return 0.0
    return value


def numeric_limits(feature):
    limits = {
        "RIDAGEYR": (0.0, 80.0, 1.0),
        "BMXBMI": (0.0, 100.0, 0.1),
        "DR1TKCAL": (0.0, 15000.0, 10.0),
        "DR1TPROT": (0.0, 1000.0, 1.0),
        "DR1TVB12": (0.0, 5000.0, 1.0),
        "DR1TVC": (0.0, 10000.0, 1.0),
        "DR1TVD": (0.0, 2000.0, 0.1),
        "DR1TVARA": (0.0, 20000.0, 1.0),
        "DR1TFDFE": (0.0, 20000.0, 1.0),
        "Alcohol_Days_Per_Year": (0.0, 365.0, 1.0),
        "ALQ130": (0.0, 50.0, 1.0),
        "Heavy_Drinking_Days_Per_Year": (0.0, 365.0, 1.0),
        "PAQ610": (0.0, 7.0, 1.0),
        "PAQ625": (0.0, 7.0, 1.0),
        "PAQ640": (0.0, 7.0, 1.0),
        "PAQ655": (0.0, 7.0, 1.0),
        "PAQ670": (0.0, 7.0, 1.0),
        "PAD645": (0.0, 840.0, 1.0),
        "PAD680": (0.0, 1440.0, 1.0),
    }
    return limits.get(feature, (0.0, 100000.0, 1.0))


def category_values(feature):
    cat_features = prep["categorical_features"]
    encoder = prep["encoder"]
    return list(encoder.categories_[cat_features.index(feature)])


def make_category_option(feature, value):
    if feature == "RIAGENDR":
        return {1: "Male", 1.0: "Male", 2: "Female", 2.0: "Female"}.get(value, str(value))
    if feature == "RIDRETH1":
        labels = {
            1: "Mexican American",
            2: "Other Hispanic",
            3: "Non-Hispanic White",
            4: "Non-Hispanic Black",
            5: "Other Race (including multiracial)"
        }
        try:
            return labels.get(int(float(value)), str(value))
        except Exception:
            return str(value)
    if feature == "Alcohol_History":
        labels = {
            "12_drinks_in_any_year": "Had at least 12 drinks in a year",
            "never_12_drinks_lifetime": "Never had 12 drinks in a lifetime",
            "12_drinks_lifetime_but_not_12_in_any_year": "Had 12 drinks in lifetime, but not in any year",
            "Unknown": "Unknown / not reported"
        }
        return labels.get(value, str(value))
    return str(value)


# --------------------------- UI -----------------------------

st.title("🧬 Multi-Vitamin Attention Network (MVAN)")
st.subheader("Research prototype for multi-output vitamin prediction")

st.markdown(
    "This research prototype uses demographic, nutritional and lifestyle "
    "information to estimate two experimental deficiency scores and one "
    "serum folate value."
)

st.warning(
    "**Important:** This is an experimental academic research model, not a "
    "medical diagnostic tool. Its outputs must not be used to diagnose, "
    "treat, or make health decisions. Please consult a qualified healthcare "
    "professional for medical testing and advice."
)

with st.expander("About the model and its evaluation"):
    st.write(
        "MVAN combines three attention branches—demographic, nutrition and "
        "lifestyle—and a cross-domain attention fusion module. It was trained "
        "using NHANES 2013–2014 data."
    )
    st.markdown("**Held-out test-set results from the current experiment:**")
    st.write("- Vitamin D: ROC-AUC 0.7677")
    st.write("- Vitamin B12: ROC-AUC 0.5480 (weak predictive performance)")
    st.write("- Folate regression: MAE 8.3481 ng/mL; R² 0.0689")
    st.caption(
        "These are research metrics on the held-out dataset, not evidence of "
        "clinical validity. The Vitamin B12 model performed close to chance."
    )

st.divider()
st.header("Enter participant information")
st.caption(
    "The default numeric values are training-set median values. Replace them "
    "with the participant's available information. Do not enter names, phone "
    "numbers, addresses or other identifying information."
)

raw = {}

# Demographics
st.subheader("1. Demographic information")
c1, c2, c3 = st.columns(3)

with c1:
    raw["RIDAGEYR"] = st.number_input(
        "Age (years)", min_value=0.0, max_value=80.0,
        value=float(np.clip(get_numeric_default("RIDAGEYR"), 0, 80)),
        step=1.0
    )

with c2:
    sex_values = category_values("RIAGENDR")
    sex_labels = [make_category_option("RIAGENDR", v) for v in sex_values]
    sex_default = prep["categorical_imputer"].statistics_[
        prep["categorical_features"].index("RIAGENDR")
    ]
    sex_index = next(
        (i for i, v in enumerate(sex_values) if v == sex_default), 0
    )
    sex_choice = st.selectbox("Sex category in source dataset", range(len(sex_values)),
                              format_func=lambda i: sex_labels[i],
                              index=sex_index)
    raw["RIAGENDR"] = sex_values[sex_choice]

with c3:
    race_values = category_values("RIDRETH1")
    race_labels = [make_category_option("RIDRETH1", v) for v in race_values]
    race_default = prep["categorical_imputer"].statistics_[
        prep["categorical_features"].index("RIDRETH1")
    ]
    race_index = next(
        (i for i, v in enumerate(race_values) if v == race_default), 0
    )
    race_choice = st.selectbox("Race/ethnicity category", range(len(race_values)),
                               format_func=lambda i: race_labels[i],
                               index=race_index)
    raw["RIDRETH1"] = race_values[race_choice]

# Nutrition
st.subheader("2. Nutritional information")
nutrition_inputs = [
    "BMXBMI", "DR1TKCAL", "DR1TPROT", "DR1TVB12",
    "DR1TVC", "DR1TVD", "DR1TVARA", "DR1TFDFE"
]
nutrition_cols = st.columns(2)
for i, feature in enumerate(nutrition_inputs):
    label, unit = NUMERIC_LABELS[feature]
    low, high, step = numeric_limits(feature)
    default = float(np.clip(get_numeric_default(feature), low, high))
    with nutrition_cols[i % 2]:
        raw[feature] = st.number_input(
            f"{label} ({unit})",
            min_value=low, max_value=high, value=default,
            step=step, key=f"input_{feature}"
        )

# Lifestyle
st.subheader("3. Lifestyle information")
alcohol_values = category_values("Alcohol_History")
alcohol_labels = [
    make_category_option("Alcohol_History", v) for v in alcohol_values
]
alcohol_default = prep["categorical_imputer"].statistics_[
    prep["categorical_features"].index("Alcohol_History")
]
alcohol_index = next(
    (i for i, v in enumerate(alcohol_values) if v == alcohol_default), 0
)
alcohol_choice = st.selectbox(
    "Alcohol history",
    range(len(alcohol_values)),
    format_func=lambda i: alcohol_labels[i],
    index=alcohol_index
)
raw["Alcohol_History"] = alcohol_values[alcohol_choice]

missing_col1, missing_col2 = st.columns(2)
with missing_col1:
    alcohol_missing = st.checkbox(
        "Alcohol frequency information is unavailable"
    )
with missing_col2:
    heavy_missing = st.checkbox(
        "Heavy drinking frequency information is unavailable"
    )

raw["Alcohol_Frequency_Missing"] = int(alcohol_missing)
raw["Heavy_Drinking_Days_Per_Year_Missing"] = int(heavy_missing)

lifestyle_numeric = [
    "Alcohol_Days_Per_Year", "ALQ130",
    "Heavy_Drinking_Days_Per_Year",
    "PAQ610", "PAQ625", "PAQ640", "PAQ655", "PAQ670",
    "PAD645", "PAD680"
]
life_cols = st.columns(2)
for i, feature in enumerate(lifestyle_numeric):
    label, unit = NUMERIC_LABELS[feature]
    low, high, step = numeric_limits(feature)
    default = float(np.clip(get_numeric_default(feature), low, high))
    with life_cols[i % 2]:
        if feature in ("Alcohol_Days_Per_Year", "ALQ130") and alcohol_missing:
            raw[feature] = np.nan
            st.text(f"{label}: marked as unavailable")
        elif feature == "Heavy_Drinking_Days_Per_Year" and heavy_missing:
            raw[feature] = np.nan
            st.text(f"{label}: marked as unavailable")
        else:
            raw[feature] = st.number_input(
                f"{label} ({unit})",
                min_value=low, max_value=high, value=default,
                step=step, key=f"input_{feature}"
            )

st.markdown("**Physical activity and smoking**")
binary_cols = st.columns(2)
for i, feature in enumerate(BINARY_LABELS):
    with binary_cols[i % 2]:
        raw[feature] = int(st.checkbox(BINARY_LABELS[feature], value=False))

# ------------------------- Prediction -----------------------

st.divider()
if st.button("Run MVAN prediction", type="primary", use_container_width=True):
    try:
        # Preserve the exact raw feature order used during training.
        raw_frame = pd.DataFrame(
            [[raw.get(col, np.nan) for col in prep["candidate_features"]]],
            columns=prep["candidate_features"]
        )

        numeric_frame = raw_frame[prep["numerical_features"]]
        categorical_frame = raw_frame[prep["categorical_features"]]

        numeric_imputed = prep["numerical_imputer"].transform(numeric_frame)
        numeric_scaled = prep["scaler"].transform(numeric_imputed)

        categorical_imputed = prep["categorical_imputer"].transform(
            categorical_frame
        )
        categorical_encoded = prep["encoder"].transform(categorical_imputed)

        if hasattr(categorical_encoded, "toarray"):
            categorical_encoded = categorical_encoded.toarray()

        model_input = np.concatenate(
            [numeric_scaled, categorical_encoded], axis=1
        ).astype(np.float32)

        if model_input.shape[1] != len(prep["processed_feature_names"]):
            raise ValueError(
                "The processed input feature count does not match the model."
            )

        input_tensor = torch.tensor(model_input, dtype=torch.float32).to(DEVICE)

        with torch.no_grad():
            vitamin_d_logit, vitamin_b12_logit, folate_scaled = model(input_tensor)
            vitamin_d_score = torch.sigmoid(vitamin_d_logit).item()
            vitamin_b12_score = torch.sigmoid(vitamin_b12_logit).item()
            folate_scaled_value = folate_scaled.cpu().numpy().reshape(-1, 1)
            folate_value = float(
                prep["folate_scaler"].inverse_transform(
                    folate_scaled_value
                )[0, 0]
            )

        st.success("Prediction calculation completed.")
        st.subheader("Experimental model outputs")

        r1, r2, r3 = st.columns(3)
        with r1:
            st.metric("Vitamin D model score", f"{vitamin_d_score * 100:.1f}%")
            st.caption(
                "Experimental model score only; 0.5 is the current research "
                "cut-off, not a clinical threshold."
            )
            st.write(
                "Above experimental cut-off"
                if vitamin_d_score >= 0.5
                else "Below experimental cut-off"
            )
        with r2:
            st.metric("Vitamin B12 model score", f"{vitamin_b12_score * 100:.1f}%")
            st.caption(
                "Low reliability: held-out test ROC-AUC was 0.548. "
                "Do not interpret this as a dependable deficiency estimate."
            )
            st.write(
                "Above experimental cut-off"
                if vitamin_b12_score >= 0.5
                else "Below experimental cut-off"
            )
        with r3:
            st.metric("Predicted serum folate", f"{folate_value:.2f} ng/mL")
            st.caption(
                "Experimental regression estimate; not a laboratory result "
                "or a diagnosis."
            )

        st.info(
            "These outputs are generated by an academic model trained on "
            "NHANES 2013–2014 data. Performance may not generalize to other "
            "populations. Confirm vitamin status only through appropriate "
            "laboratory testing and professional medical advice."
        )

    except Exception as exc:
        st.error("Prediction could not be completed. Please check the inputs and model files.")
        st.exception(exc)

st.divider()
st.caption(
    "MVAN — Multi-Vitamin Attention Network | M.Tech research prototype | "
    "No participant form data is intentionally stored by this application."
)
