import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

from src.cleaner import clean_text, extract_pdf_text


PROJECT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
ARTIFACT_PATHS = {
    "model": ARTIFACTS_DIR / "best_model.joblib",
    "vectorizer": ARTIFACTS_DIR / "tfidf_vectorizer.joblib",
    "label_encoder": ARTIFACTS_DIR / "label_encoder.joblib",
    "results": ARTIFACTS_DIR / "evaluation_results.json",
}

SAMPLE_JOB_DESCRIPTIONS = {
    "ACCOUNTANT": "Seeking an accountant to prepare financial statements, reconcile accounts, manage general ledger entries, support month-end close, and ensure compliance with accounting standards. Requires Excel, bookkeeping, and attention to detail.",
    "ADVOCATE": "Seeking an advocate to research case law, prepare legal documents, advise clients, and represent them in court. Requires strong legal research, litigation, negotiation, and communication skills.",
    "AGRICULTURE": "Seeking an agriculture specialist to support crop production, soil health, irrigation planning, farm operations, and sustainable agricultural practices. Requires field research and knowledge of agronomy.",
    "APPAREL": "Seeking an apparel professional to support garment design, pattern development, textile selection, production planning, quality control, and merchandising.",
    "ARTS": "Seeking an arts professional with experience in creative projects, visual or performing arts, production, storytelling, collaboration, and presentation of original work.",
    "AUTOMOBILE": "Seeking an automotive technician or engineer to diagnose vehicle systems, perform maintenance and repairs, understand engines and electronics, and follow workshop safety procedures.",
    "BANKING": "Seeking a banking professional to assist customers, process transactions, review credit and loan applications, follow compliance procedures, and support financial services operations.",
    "BPO": "Seeking a customer support representative to handle inbound and outbound calls, resolve customer issues, document interactions, and meet service quality targets in a BPO environment.",
    "BUSINESS-DEVELOPMENT": "Seeking a business development professional to identify prospects, generate leads, build client relationships, develop proposals, negotiate contracts, and grow revenue.",
    "CHEF": "Seeking a chef to plan menus, prepare meals, maintain food quality, manage kitchen operations, control inventory, and follow food safety and sanitation standards.",
    "CONSTRUCTION": "Seeking a construction professional to coordinate site activities, interpret drawings, track schedules and materials, maintain safety standards, and support project delivery.",
    "CONSULTANT": "Seeking a consultant to analyze client needs, research business problems, develop recommendations, present findings, and support implementation of process improvements.",
    "DESIGNER": "Seeking a designer to create concepts and visual assets, use design tools, develop layouts and prototypes, incorporate feedback, and maintain brand consistency.",
    "DIGITAL-MEDIA": "Seeking a digital media specialist to create and publish online content, manage social channels, analyze campaign performance, and support audience growth and engagement.",
    "ENGINEERING": "Seeking an engineer to develop technical solutions, produce and review designs, conduct testing and analysis, document results, and collaborate across engineering teams.",
    "FINANCE": "Seeking a finance professional to build budgets and forecasts, analyze financial performance, prepare reports, support audits, and provide data-driven recommendations.",
    "FITNESS": "Seeking a fitness trainer to assess client goals, design safe exercise programs, coach proper technique, monitor progress, and motivate clients toward measurable outcomes.",
    "HEALTHCARE": "Seeking a healthcare professional to provide patient-centered care, document clinical information, coordinate with care teams, follow safety protocols, and support positive patient outcomes.",
    "HR": "Seeking an HR professional to support recruitment, onboarding, employee relations, benefits, performance processes, and confidential personnel records.",
    "INFORMATION-TECHNOLOGY": "Seeking an IT professional to support software and systems, troubleshoot technical issues, work with networks or databases, document solutions, and collaborate on technology projects.",
    "PUBLIC-RELATIONS": "Seeking a public relations specialist to write press materials, coordinate media outreach, manage communications campaigns, prepare spokespeople, and monitor public coverage.",
    "SALES": "Seeking a sales representative to prospect new customers, manage a sales pipeline, deliver product presentations, negotiate agreements, maintain CRM records, and meet revenue targets.",
    "TEACHER": "Seeking a teacher to prepare lesson plans, deliver engaging instruction, assess student progress, adapt learning activities, and communicate with students and families.",
}


@st.cache_resource
def load_artifacts():
    missing = [str(path) for path in ARTIFACT_PATHS.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Model artifacts are incomplete: "
            + ", ".join(missing)
            + ". Run `python -m src.preprocess_and_split` followed by "
            "`python -m src.train_and_evaluate`."
        )
    return (
        joblib.load(ARTIFACT_PATHS["model"]),
        joblib.load(ARTIFACT_PATHS["vectorizer"]),
        joblib.load(ARTIFACT_PATHS["label_encoder"]),
        json.loads(ARTIFACT_PATHS["results"].read_text(encoding="utf-8")),
    )


def predict_top_roles(model, vectorizer, label_encoder, cleaned_resume: str):
    resume_vector = vectorizer.transform([cleaned_resume])
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(resume_vector)[0]
    else:
        decision_scores = np.asarray(model.decision_function(resume_vector))
        if decision_scores.ndim == 1:
            decision_scores = np.column_stack([-decision_scores, decision_scores])
        shifted_scores = decision_scores[0] - decision_scores[0].max()
        exponentials = np.exp(shifted_scores)
        scores = exponentials / exponentials.sum()

    top_indices = np.argsort(scores)[::-1][:3]
    roles = label_encoder.inverse_transform(top_indices)
    return [
        {"role": str(role), "confidence": float(scores[index])}
        for role, index in zip(roles, top_indices)
    ]


def analyze_keywords(vectorizer, cleaned_resume: str, cleaned_jd: str, limit: int = 15):
    resume_terms = set(vectorizer.build_analyzer()(cleaned_resume))
    jd_vector = vectorizer.transform([cleaned_jd])
    if jd_vector.nnz == 0:
        return [], []
    ranked_indices = np.argsort(jd_vector.toarray()[0])[::-1]
    feature_names = vectorizer.get_feature_names_out()
    top_terms = [
        str(feature_names[index])
        for index in ranked_indices
        if jd_vector[0, index] > 0
    ][:limit]
    matched = [term for term in top_terms if term in resume_terms]
    missing = [term for term in top_terms if term not in resume_terms]
    return matched, missing


def screen_resume(uploaded_file, model, vectorizer, label_encoder, cleaned_jd):
    try:
        resume_text = extract_pdf_text(uploaded_file)
    except Exception as error:
        return {
            "candidate": uploaded_file.name,
            "error": f"PDF could not be read: {error}",
        }

    if not resume_text.strip():
        return {
            "candidate": uploaded_file.name,
            "error": "No selectable text found; this may be a scanned or unreadable PDF.",
        }

    cleaned_resume = clean_text(resume_text)
    if not cleaned_resume:
        return {
            "candidate": uploaded_file.name,
            "error": "Resume text was extracted but contained no usable words.",
        }

    resume_vector = vectorizer.transform([cleaned_resume])
    jd_vector = vectorizer.transform([cleaned_jd])
    match_score = float(cosine_similarity(resume_vector, jd_vector)[0][0] * 100)
    roles = predict_top_roles(model, vectorizer, label_encoder, cleaned_resume)
    matched, missing = analyze_keywords(vectorizer, cleaned_resume, cleaned_jd)
    return {
        "candidate": uploaded_file.name,
        "resume_text": resume_text,
        "match_score": match_score,
        "top_roles": roles,
        "matched_keywords": matched,
        "missing_keywords": missing,
    }


st.set_page_config(
    page_title="Automated Resume Screener", page_icon="📄", layout="wide"
)
st.title("Automated Resume-to-Job Screener")
st.caption(
    "Batch resume triage with role predictions and job-description alignment. "
    "Use these scores as decision support, not as the sole basis for hiring."
)

try:
    model, vectorizer, label_encoder, evaluation = load_artifacts()
except (FileNotFoundError, OSError, ValueError, KeyError) as error:
    st.error(str(error))
    st.stop()

screening_tab, performance_tab = st.tabs(
    ["Batch Screening", "Model Performance"]
)

with screening_tab:
    with st.sidebar:
        st.header("Screening Setup")
        sample_role = st.selectbox(
            "Load a sample job description",
            ["Custom"] + sorted(SAMPLE_JOB_DESCRIPTIONS),
        )
        if st.button("Load selected sample"):
            if sample_role == "Custom":
                st.session_state["job_description"] = ""
            else:
                st.session_state["job_description"] = SAMPLE_JOB_DESCRIPTIONS[
                    sample_role
                ]
        target_role = st.selectbox(
            "Optional target role filter",
            ["All roles"] + label_encoder.classes_.tolist(),
        )

    job_description = st.text_area(
        "Target job description",
        key="job_description",
        height=220,
        placeholder="Paste the role requirements and responsibilities...",
    )
    uploaded_files = st.file_uploader(
        "Upload candidate resumes (PDF; select multiple)",
        type=["pdf"],
        accept_multiple_files=True,
    )
    st.caption(
        "The target-role filter uses each candidate's highest-ranked predicted role. "
        "PDF text is processed for this session and is not saved by the app."
    )

    if st.button("Screen resumes", type="primary", disabled=not uploaded_files):
        if not job_description.strip():
            st.error("Enter a target job description before screening.")
        elif not uploaded_files:
            st.error("Upload at least one PDF resume.")
        else:
            cleaned_jd = clean_text(job_description)
            if not cleaned_jd:
                st.error("The job description contains no usable text.")
            else:
                results = []
                progress = st.progress(0, text="Screening resumes...")
                for index, uploaded_file in enumerate(uploaded_files, start=1):
                    results.append(
                        screen_resume(
                            uploaded_file,
                            model,
                            vectorizer,
                            label_encoder,
                            cleaned_jd,
                        )
                    )
                    progress.progress(
                        index / len(uploaded_files),
                        text=f"Processed {index} of {len(uploaded_files)} resumes",
                    )
                st.session_state["screening_results"] = results

    screening_results = st.session_state.get("screening_results", [])
    if screening_results:
        errors = [item for item in screening_results if "error" in item]
        for item in errors:
            st.warning(f"{item['candidate']}: {item['error']}")

        valid_results = [item for item in screening_results if "error" not in item]
        if target_role != "All roles":
            valid_results = [
                item
                for item in valid_results
                if item["top_roles"][0]["role"] == target_role
            ]
        valid_results.sort(key=lambda item: item["match_score"], reverse=True)

        if not valid_results:
            st.info("No readable candidates match the selected role filter.")
        else:
            leaderboard = pd.DataFrame(
                [
                    {
                        "Rank": rank,
                        "Candidate": item["candidate"],
                        "JD alignment (%)": round(item["match_score"], 2),
                        "Predicted role": item["top_roles"][0]["role"],
                        "Top-3 roles": " | ".join(
                            f"{role['role']} ({role['confidence']:.1%})"
                            for role in item["top_roles"]
                        ),
                    }
                    for rank, item in enumerate(valid_results, start=1)
                ]
            )
            st.subheader("Ranked Candidate Leaderboard")
            st.dataframe(leaderboard, hide_index=True, use_container_width=True)
            st.download_button(
                "Download leaderboard CSV",
                data=leaderboard.to_csv(index=False).encode("utf-8"),
                file_name="resume_screening_leaderboard.csv",
                mime="text/csv",
            )

            selected_candidate = st.selectbox(
                "Inspect candidate",
                options=[item["candidate"] for item in valid_results],
            )
            selected = next(
                item
                for item in valid_results
                if item["candidate"] == selected_candidate
            )
            st.subheader(f"Candidate Inspector: {selected_candidate}")
            st.metric("JD alignment", f"{selected['match_score']:.1f}%")
            role_columns = st.columns(3)
            for column, role in zip(role_columns, selected["top_roles"]):
                column.metric(role["role"], f"{role['confidence']:.1%}")
            matched_column, missing_column = st.columns(2)
            with matched_column:
                st.markdown("**Matched JD keywords**")
                st.write(", ".join(selected["matched_keywords"]) or "None identified")
            with missing_column:
                st.markdown("**Potentially missing JD keywords**")
                st.write(", ".join(selected["missing_keywords"]) or "None identified")
            with st.expander("Extracted text (sensitive personal data)"):
                st.text(selected["resume_text"])

with performance_tab:
    st.subheader("Locked Test-Set Performance")
    test_metrics = evaluation["test_metrics"]
    metric_columns = st.columns(len(test_metrics))
    for column, (metric, score) in zip(metric_columns, test_metrics.items()):
        column.metric(metric.replace("_", " ").title(), f"{score:.3f}")
    st.write(
        f"Selected model: **{evaluation['best_model']}** "
        f"(configuration: {evaluation['best_configuration']}; selected by validation macro F1)."
    )

    comparison_path = ARTIFACTS_DIR / "model_comparison.csv"
    comparison_image = ARTIFACTS_DIR / "model_comparison.png"
    confusion_image = ARTIFACTS_DIR / "confusion_matrix.png"
    if comparison_path.is_file():
        st.markdown("**Validation-set model comparison**")
        st.dataframe(
            pd.read_csv(comparison_path), hide_index=True, use_container_width=True
        )
    if comparison_image.is_file():
        st.image(str(comparison_image), caption="Validation model comparison")
    if confusion_image.is_file():
        st.image(str(confusion_image), caption="Selected model — locked test set")

    with st.expander("Test-set classification report"):
        report = pd.DataFrame(evaluation["test_classification_report"]).transpose()
        st.dataframe(report, use_container_width=True)
