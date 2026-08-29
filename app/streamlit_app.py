from pathlib import Path
import sys

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.incident_summary import generate_incident_summary


# =============================================================================
# PATHS
# =============================================================================

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
SCORED_DIR = DATA_DIR / "scored"
REPORT_DIR = PROJECT_ROOT / "report"

X_VAL_PATH = PROCESSED_DIR / "X_val.csv"
Y_VAL_BIN_PATH = PROCESSED_DIR / "y_val_bin.csv"

RISK_SCORED_PATH = (
    SCORED_DIR / "risk_scored_alerts.csv"
)

GLOBAL_SHAP_PATH = (
    REPORT_DIR / "shap_binary_global_importance.png"
)

MULTICLASS_WATERFALL_PATH = (
    REPORT_DIR / "shap_multiclass_waterfall_demo.png"
)

SHAP_DEMO_METADATA_PATH = (
    REPORT_DIR / "shap_demo_alert_metadata.csv"
)


# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="CipherMind SOC",
    page_icon="🛡️",
    layout="wide",
)


# =============================================================================
# DATA LOADING
# =============================================================================

@st.cache_data
def load_dashboard_data():
    """
    Load already-generated project outputs.

    No model inference.
    No risk-score calculation.
    No SHAP computation.
    """

    required_files = [
        X_VAL_PATH,
        Y_VAL_BIN_PATH,
        RISK_SCORED_PATH,
    ]

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Required dashboard files are missing:\n\n"
            + "\n".join(missing_files)
        )

    X_val = pd.read_csv(
        X_VAL_PATH
    )

    y_val_bin = pd.read_csv(
        Y_VAL_BIN_PATH
    ).squeeze()

    risk_df = pd.read_csv(
        RISK_SCORED_PATH
    )

    return X_val, y_val_bin, risk_df


@st.cache_data
def load_demo_metadata():
    """
    Load metadata identifying the single alert for which
    Phase 6 generated the multiclass waterfall explanation.
    """

    if not SHAP_DEMO_METADATA_PATH.exists():
        return None

    metadata = pd.read_csv(
        SHAP_DEMO_METADATA_PATH
    )

    if metadata.empty:
        return None

    return metadata.iloc[0]


X_val, y_val_bin, df = load_dashboard_data()
demo_metadata = load_demo_metadata()


# =============================================================================
# VALIDATION
# =============================================================================

required_risk_columns = {
    "row_index",
    "detection_confidence",
    "predicted_attack_type",
    "classifier_confidence",
    "reliability",
    "risk_score",
    "severity",
}

missing_risk_columns = (
    required_risk_columns
    - set(df.columns)
)

if missing_risk_columns:
    st.error(
        "risk_scored_alerts.csv is missing required columns: "
        f"{sorted(missing_risk_columns)}"
    )

    st.stop()


# =============================================================================
# SIDEBAR
# =============================================================================

st.sidebar.title("CipherMind")

st.sidebar.caption(
    "AI-Powered Threat Detection & Prioritization"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "Threat Queue",
    ],
)


# =============================================================================
# PAGE 1 — OVERVIEW
# =============================================================================

if page == "Overview":

    st.title(
        "CipherMind SOC Overview"
    )

    st.caption(
        "AI-powered intrusion detection and threat prioritization "
        "using validated UNSW-NB15 model outputs"
    )

    # -------------------------------------------------------------------------
    # Overall alert population
    # -------------------------------------------------------------------------
    #
    # X_val represents the complete validation population.
    #
    # risk_scored_alerts.csv contains only rows predicted as Attack
    # by the Phase 5 cascade.
    #
    # Therefore:
    #
    # total alerts     = len(X_val)
    # predicted attack = len(risk_scored_alerts)
    # predicted normal  = total - predicted attack
    #
    # No model inference is performed here.

    total_alerts = len(X_val)

    attack_count = len(df)

    normal_count = max(
        total_alerts - attack_count,
        0
    )

    attack_percentage = (
        attack_count / total_alerts
        if total_alerts > 0
        else 0
    )

    normal_percentage = (
        normal_count / total_alerts
        if total_alerts > 0
        else 0
    )

    # -------------------------------------------------------------------------
    # Severity counts
    # -------------------------------------------------------------------------

    critical_count = (
        df["severity"] == "Critical"
    ).sum()

    high_count = (
        df["severity"] == "High"
    ).sum()

    medium_count = (
        df["severity"] == "Medium"
    ).sum()

    low_count = (
        df["severity"] == "Low"
    ).sum()

    # -------------------------------------------------------------------------
    # Summary metrics
    # -------------------------------------------------------------------------

    st.subheader(
        "Alert Summary"
    )

    col1, col2, col3, col4, col5, col6, col7 = st.columns(7)

    with col1:
        st.metric(
            "Total Alerts",
            f"{total_alerts:,}",
        )

    with col2:
        st.metric(
            "Predicted Attack",
            f"{attack_count:,}",
        )

    with col3:
        st.metric(
            "Predicted Normal",
            f"{normal_count:,}",
        )

    with col4:
        st.metric(
            "Attack %",
            f"{attack_percentage:.1%}",
        )

    with col5:
        st.metric(
            "Critical",
            f"{critical_count:,}",
        )

    with col6:
        st.metric(
            "High",
            f"{high_count:,}",
        )

    with col7:
        st.metric(
            "Medium / Low",
            f"{medium_count + low_count:,}",
        )

    # -------------------------------------------------------------------------
    # Attack vs Normal chart
    # -------------------------------------------------------------------------

    st.subheader(
        "Predicted Traffic Distribution"
    )

    traffic_df = pd.DataFrame(
        {
            "Alerts": [
                attack_count,
                normal_count,
            ]
        },
        index=[
            "Attack",
            "Normal",
        ],
    )

    st.bar_chart(
        traffic_df,
        height=300,
    )

    # -------------------------------------------------------------------------
    # Severity distribution
    # -------------------------------------------------------------------------

    st.subheader(
        "Threat Severity Distribution"
    )

    severity_order = [
        "Critical",
        "High",
        "Medium",
        "Low",
    ]

    severity_counts = (
        df["severity"]
        .value_counts()
        .reindex(
            severity_order,
            fill_value=0,
        )
    )

    severity_chart_df = (
        severity_counts
        .rename("Alerts")
        .to_frame()
    )

    st.bar_chart(
        severity_chart_df,
        height=350,
    )

    # -------------------------------------------------------------------------
    # Attack-type distribution
    # -------------------------------------------------------------------------

    st.subheader(
        "Attack-Type Breakdown"
    )

    attack_type_counts = (
        df["predicted_attack_type"]
        .value_counts()
        .sort_values(
            ascending=False
        )
    )

    attack_type_chart_df = (
        attack_type_counts
        .rename("Alerts")
        .to_frame()
    )

    st.bar_chart(
        attack_type_chart_df,
        height=400,
    )

    # -------------------------------------------------------------------------
    # Global SHAP
    # -------------------------------------------------------------------------

    st.subheader(
        "Global Binary Detector Explanation"
    )

    st.caption(
        "Precomputed SHAP feature importance from Phase 6. "
        "No SHAP computation is performed in the dashboard."
    )

    if GLOBAL_SHAP_PATH.exists():

        st.image(
            str(GLOBAL_SHAP_PATH),
            use_container_width=True,
        )

    else:

        st.warning(
            "Global SHAP image not found:\n"
            f"{GLOBAL_SHAP_PATH}"
        )


# =============================================================================
# PAGE 2 — THREAT QUEUE
# =============================================================================

elif page == "Threat Queue":

    st.title(
        "Threat Queue"
    )

    st.caption(
        "Attack alerts ranked by engineered risk score"
    )

    # -------------------------------------------------------------------------
    # Sidebar filters
    # -------------------------------------------------------------------------

    st.sidebar.subheader(
        "Threat Filters"
    )

    severity_options = [
        "All",
        "Critical",
        "High",
        "Medium",
        "Low",
    ]

    selected_severity = st.sidebar.selectbox(
        "Severity",
        severity_options,
    )

    attack_types = sorted(
        df[
            "predicted_attack_type"
        ]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_attack_type = (
        st.sidebar.selectbox(
            "Attack Type",
            ["All"] + attack_types,
        )
    )

    selected_min_risk = st.sidebar.slider(
        "Minimum Risk Score",
        min_value=0.0,
        max_value=100.0,
        value=0.0,
        step=1.0,
    )

    # -------------------------------------------------------------------------
    # Apply filters
    # -------------------------------------------------------------------------

    filtered_df = df.copy()

    if selected_severity != "All":

        filtered_df = filtered_df[
            filtered_df["severity"]
            == selected_severity
        ]

    if selected_attack_type != "All":

        filtered_df = filtered_df[
            filtered_df["predicted_attack_type"]
            == selected_attack_type
        ]

    filtered_df = filtered_df[
        filtered_df["risk_score"]
        >= selected_min_risk
    ]

    # Highest-risk alerts first.
    filtered_df = (
        filtered_df
        .sort_values(
            "risk_score",
            ascending=False,
        )
    )

    # -------------------------------------------------------------------------
    # Queue summary
    # -------------------------------------------------------------------------

    st.write(
        f"Showing **{len(filtered_df):,}** "
        f"of **{len(df):,}** predicted Attack alerts."
    )

    # -------------------------------------------------------------------------
    # Threat table
    # -------------------------------------------------------------------------

    table_columns = [
        "row_index",
        "predicted_attack_type",
        "detection_confidence",
        "classifier_confidence",
        "reliability",
        "risk_score",
        "severity",
    ]

    display_df = filtered_df[
        table_columns
    ].copy()

    display_df = display_df.rename(
        columns={
            "row_index": "Alert ID",
            "predicted_attack_type": "Attack Type",
            "detection_confidence": "Detection Confidence",
            "classifier_confidence": "Classifier Confidence",
            "reliability": "Reliability",
            "risk_score": "Risk Score",
            "severity": "Severity",
        }
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        height=500,
        hide_index=True,
    )

    # -------------------------------------------------------------------------
    # Alert detail
    # -------------------------------------------------------------------------

    if filtered_df.empty:

        st.info(
            "No alerts match the selected filters."
        )

    else:

        st.subheader(
            "Alert Investigation"
        )

        selected_alert_id = st.selectbox(
            "Select an alert",
            filtered_df["row_index"].tolist(),
        )

        selected_alert = (
            filtered_df[
                filtered_df["row_index"]
                == selected_alert_id
            ]
            .iloc[0]
        )

        st.markdown(
            f"### Alert {selected_alert_id}"
        )

        # ---------------------------------------------------------------------
        # Core metrics
        # ---------------------------------------------------------------------

        col1, col2, col3, col4 = st.columns(4)

        with col1:

            st.metric(
                "Detection Confidence",
                f"{selected_alert['detection_confidence']:.2%}",
            )

        with col2:

            st.metric(
                "Classifier Confidence",
                f"{selected_alert['classifier_confidence']:.2%}",
            )

        with col3:

            st.metric(
                "Risk Score",
                f"{selected_alert['risk_score']:.2f}",
            )

        with col4:

            st.metric(
                "Severity",
                str(selected_alert["severity"]),
            )

        st.write(
            f"**Attack Type:** "
            f"{selected_alert['predicted_attack_type']}"
        )

        st.write(
            f"**Classifier Reliability:** "
            f"{selected_alert['reliability']:.2f}"
        )

        # ---------------------------------------------------------------------
        # SHAP explanation
        # ---------------------------------------------------------------------

        st.subheader(
            "Explainability"
        )

        demo_alert_matches = False

        if demo_metadata is not None:

            try:

                demo_alert_id = int(
                    demo_metadata["alert_id"]
                )

                demo_alert_matches = (
                    int(selected_alert_id)
                    == demo_alert_id
                )

            except (
                ValueError,
                TypeError,
            ):

                demo_alert_matches = False

        if (
            demo_alert_matches
            and MULTICLASS_WATERFALL_PATH.exists()
        ):

            st.caption(
                "Precomputed SHAP waterfall for this demo alert."
            )

            st.image(
                str(MULTICLASS_WATERFALL_PATH),
                use_container_width=True,
            )

        else:

            st.info(
                "A precomputed individual SHAP waterfall "
                "is not available for this alert. "
                "Phase 6 generated a waterfall only for "
                "the designated demo alert."
            )

        # ---------------------------------------------------------------------
        # Explicit SHAP / risk-score disclaimer
        # ---------------------------------------------------------------------

        st.warning(
            """
            **Explainability note**

            The SHAP explanation describes the feature contributions
            that drove the ML prediction.

            The risk score and severity tier are **not SHAP outputs**.
            They come from the manually engineered risk-scoring formula
            using detection confidence, attack severity, classifier
            confidence, and class reliability.

            SHAP explains the ML predictions that **feed** the risk
            formula; it does not explain the risk formula itself.
            """
        )
        # ---------------------------------------------------------------------
        # LLM INCIDENT INTELLIGENCE
        # ---------------------------------------------------------------------

        st.subheader(
            "AI Incident Intelligence"
        )

        st.caption(
            "LLM-generated interpretation of the validated ML alert."
        )

        if st.button(
            "Generate Incident Summary",
            key=f"incident_summary_{selected_alert_id}",
        ):

            alert_payload = {
                "alert_id": int(selected_alert_id),
                "predicted_attack_type": str(
                    selected_alert["predicted_attack_type"]
                ),
                "detection_confidence": float(
                    selected_alert["detection_confidence"]
                ),
                "classifier_confidence": float(
                    selected_alert["classifier_confidence"]
                ),
                "reliability": float(
                    selected_alert["reliability"]
                ),
                "risk_score": float(
                    selected_alert["risk_score"]
                ),
                "severity": str(
                    selected_alert["severity"]
                ),
            }

            with st.spinner(
                "Generating analyst intelligence..."
            ):

                try:

                    summary = generate_incident_summary(
                        alert_payload
                    )

                    st.markdown(summary)

                except Exception as exc:

                    st.error(
                        f"Unable to generate incident summary: {exc}"
                    )

                    st.caption(
                        "The ML detection and risk-scoring results remain "
                        "available even when the LLM is unavailable."
                    )
# =============================================================================
# FOOTER
# =============================================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "CipherMind • Phase 7 Prototype"
)

st.sidebar.caption(
    "UNSW-NB15 • XGBoost • SHAP • Streamlit"
)