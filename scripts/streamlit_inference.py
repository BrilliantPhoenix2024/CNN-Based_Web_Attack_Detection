"""Local Streamlit interface for the approved academic inference demonstration."""

import streamlit as st

from src.models.demo_examples import EXAMPLES
from src.models.inference import MAX_BYTES, Inference, InputError
from src.models.inference_registry import DEFAULT, ArtifactError, Registry

METRICS = {
    "accuracy": "Accuracy",
    "roc_auc": "ROC-AUC",
    "recall": "Recall",
    "fpr": "False-positive rate",
}


@st.cache_resource
def service():
    return Inference(Registry())


def clear_result():
    st.session_state.pop("outcome", None)


def set_example():
    st.session_state.capture = EXAMPLES[st.session_state.example][1]
    clear_result()


def reset():
    st.session_state.capture = ""
    clear_result()


def main():
    st.set_page_config(page_title="CNN-Based Web Attack Detection", layout="wide")
    st.title("CNN-Based Web Attack Detection")
    st.caption(
        "Academic research demonstration · Methodological reproduction of the published approach"
    )
    st.warning(
        "Research prototype for academic demonstration. Not validated for operational security use."
    )
    try:
        inference = service()
    except (ArtifactError, OSError) as exc:
        st.error(str(exc))
        return
    registry = inference.registry
    choices = list(registry.models)
    identifier = st.selectbox(
        "Approved model",
        choices,
        index=choices.index(DEFAULT),
        format_func=lambda key: registry.models[key].name,
        on_change=clear_result,
    )
    model = registry.select(identifier)
    try:
        registry.artifact(identifier)
        usable = True
        st.caption("Model artifact SHA-256 verified")
    except (ArtifactError, OSError) as exc:
        usable = False
        st.error(str(exc))
    st.caption(f"Track {model.track} encoder · {model.artifact.name}")
    if model.roles:
        st.caption("Experimental roles · " + ", ".join(model.roles))
    else:
        st.json(model.parameters)

    st.subheader("Synthetic HTTP request")
    st.selectbox(
        "Predefined example",
        list(EXAMPLES),
        key="example",
        format_func=lambda key: EXAMPLES[key][0],
        on_change=set_example,
    )
    load, clear = st.columns(2)
    load.button("Load example", on_click=set_example)
    clear.button("Clear request", on_click=reset)
    capture = st.text_area(
        "HTTP/1.x capture",
        key="capture",
        height=200,
        max_chars=MAX_BYTES,
        help="End the header section with a blank line. Captures are analyzed as inert text.",
        on_change=clear_result,
    )
    if st.button("Analyze", type="primary", disabled=not usable):
        clear_result()
        try:
            st.session_state.outcome = inference.analyze(identifier, capture)
        except (InputError, ArtifactError) as exc:
            st.error(str(exc))
    outcome = st.session_state.get("outcome")
    if outcome is not None and usable:
        st.subheader("Synthetic request result")
        columns = st.columns(4)
        columns[0].metric("Predicted class", outcome.predicted_class)
        columns[1].metric("Anomaly score", f"{outcome.anomaly_score:.8f}")
        columns[2].metric("Anomalous when score is above", str(outcome.threshold))
        columns[3].metric("Inference", f"{outcome.milliseconds['inference']:.2f} ms")
        st.caption(
            "The anomaly score has no established probability calibration. "
            "A single prediction does not establish generalization."
        )
        st.code(outcome.model_sha256, language=None)
        with st.expander("Preprocessing and load timings"):
            st.json(outcome.milliseconds)
        st.subheader("Feature representation")
        features = outcome.features
        columns = st.columns(3)
        columns[0].metric("Tokens", features["token_count"])
        columns[1].metric("Active feature cells", features["active_cells"])
        columns[2].metric("Feature density", f"{features['density']:.4%}")
        with st.expander("Encoder configuration"):
            st.json(features)

    st.subheader("Verified model evaluation")
    st.caption(
        "Phase 07 independent CNN evaluation"
        if model.family == "cnn"
        else "Phase 08 classical follow-up independent evaluation"
    )
    for column, (key, label) in zip(st.columns(len(METRICS)), METRICS.items(), strict=True):
        value = model.metrics[key]
        column.metric(
            label,
            "Undefined"
            if value is None
            else f"{value:.2%}"
            if key != "roc_auc"
            else f"{value:.4f}",
        )
    if model.family == "cnn":
        st.caption(
            "Development validation accuracy at checkpoint · "
            f"{model.metrics['development_validation_accuracy']:.2%}"
        )
    st.caption(model.metrics_path.as_posix())
    st.subheader("Research limitations")
    st.markdown(
        "- CNN independent test results showed weak generalization and high false-positive rates.\n"
        "- Classical models show trade-offs between recall and false-positive rates.\n"
        "- CNN results use one training seed.\n"
        "- Reconstructed benchmark captures and binary features limit deployment relevance. "
        "Token order, collisions, and unseen tokens constrain the representation.\n"
        "- Operational reliability has not been established."
    )


main()
