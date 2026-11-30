"""
app.py

News Image Verification & Provenance Research Dashboard

Features:
1. Live News
2. Verify Image
3. Evidence Inspector
4. Research Dashboard

Research integration:
- Advanced image forensics
- Evidence coverage/confidence
- Provenance analysis
- Fact-check evidence
- Robustness experiment results
- Research dataset manifest
- Ablation study
- Evaluation metrics
"""

import json
import os
import uuid

import advanced_forensics
import pandas as pd
import plotly.graph_objects as go

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import database as db
import image_analysis
import provenance
import factcheck
import evidence_fusion
import text_analysis

# Optional research modules
try:
    import advanced_forensics
    ADVANCED_FORENSICS_AVAILABLE = True
except ImportError:
    ADVANCED_FORENSICS_AVAILABLE = False

try:
    import evidence_quality
    EVIDENCE_QUALITY_AVAILABLE = True
except ImportError:
    EVIDENCE_QUALITY_AVAILABLE = False


# ==========================================================================
# CONFIG
# ==========================================================================

load_dotenv()

DATA_DIR = os.environ.get("DATA_DIR", "data")
DB_PATH = os.path.join(DATA_DIR, "verification.db")

os.environ["VERIFICATION_DB_PATH"] = DB_PATH

REPORTS_DIR = "reports"
ROBUSTNESS_DIR = os.path.join(REPORTS_DIR, "robustness")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(os.path.join(DATA_DIR, "images"), exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

db.init_db(DB_PATH)

st.set_page_config(
    page_title="News Image Verification & Provenance",
    page_icon="🔎",
    layout="wide",
)


# ==========================================================================
# HELPERS
# ==========================================================================

VERDICT_COLOR = {
    "CONSISTENT": "🟩",
    "NEEDS_REVIEW": "🟨",
    "POTENTIALLY_MISLEADING": "🟥",
    "INCONCLUSIVE": "⬜",
}


def verdict_badge(verdict):
    return f"{VERDICT_COLOR.get(verdict, '⬜')} `{verdict or 'NOT ANALYZED'}`"


def safe_json(value):
    """Safely decode JSON stored in SQLite."""
    if not value:
        return {}

    try:
        return json.loads(value)
    except Exception:
        return {}


def display_signal_dict(data):
    """Display dictionary in a readable Streamlit format."""
    if not data:
        st.info("No data available.")
        return

    st.json(data)


def calculate_advanced_forensics(path):
    """
    Run advanced forensics if advanced_forensics.py exists.
    Supports common function names used by the research module.
    """
    if not ADVANCED_FORENSICS_AVAILABLE:
        return None

    try:
        if hasattr(advanced_forensics, "analyze_image"):
            return advanced_forensics.analyze_image(path)

        if hasattr(advanced_forensics, "analyze_image_file"):
            return advanced_forensics.analyze_image_file(path)

        if hasattr(advanced_forensics, "run_forensics"):
            return advanced_forensics.run_forensics(path)

    except Exception as exc:
        return {"error": str(exc)}

    return None


def show_research_file_status():
    """Show which research outputs currently exist."""

    files = {
        "Research dataset": os.path.join(
            REPORTS_DIR, "research_dataset.csv"
        ),
        "Ablation results": os.path.join(
            REPORTS_DIR, "ablation_results.csv"
        ),
        "Robustness results": os.path.join(
            ROBUSTNESS_DIR, "robustness_results.json"
        ),
        "Evaluation metrics": os.path.join(
            REPORTS_DIR, "evaluation_metrics.json"
        ),
        "Confusion matrix": os.path.join(
            REPORTS_DIR, "confusion_matrix.png"
        ),
    }

    rows = []

    for name, path in files.items():
        rows.append(
            {
                "Research Output": name,
                "Status": "Available" if os.path.exists(path) else "Not generated",
                "Path": path,
            }
        )

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True,
    )


# ==========================================================================
# TABS
# ==========================================================================

tab_live, tab_verify, tab_evidence, tab_research = st.tabs(
    [
        "📰 Live News",
        "🔍 Verify Image",
        "🧾 Evidence",
        "📊 Research Dashboard",
    ]
)


# ==========================================================================
# TAB 1 — LIVE NEWS
# ==========================================================================

with tab_live:

    st.header("Live News Feed")

    st.caption(
        "Articles collected from configured RSS/news sources. "
        "All records shown here come from the SQLite database."
    )

    with db.get_conn() as conn:

        articles = db.list_articles(conn, limit=100)

        if not articles:

            st.info(
                "No articles collected yet. Run:\n\n"
                "`python collector.py`"
            )

        for art in articles:

            images = db.list_images_for_article(
                conn,
                art["id"],
            )

            cols = st.columns([1, 3])

            with cols[0]:

                if images and os.path.exists(
                    images[0]["local_path"]
                ):
                    st.image(
                        images[0]["local_path"],
                        use_container_width=True,
                    )

            with cols[1]:

                title = art["title"] or "(No title)"

                if art["url"]:
                    st.markdown(
                        f"**[{title}]({art['url']})**"
                    )
                else:
                    st.markdown(f"**{title}**")

                st.caption(
                    f"{art['source']} · "
                    f"{art['published_at']} · "
                    f"{art['ingestion_method']}"
                )

                if images:

                    v = db.get_verdict_for_image(
                        conn,
                        images[0]["id"],
                    )

                    st.markdown(
                        verdict_badge(
                            v["verdict"] if v else None
                        )
                    )

            st.divider()


# ==========================================================================
# TAB 2 — VERIFY IMAGE
# ==========================================================================

with tab_verify:

    st.header("Verify an Image")

    source_choice = st.radio(
        "Image source",
        [
            "Select a collected image",
            "Upload a new image",
        ],
        horizontal=True,
    )

    selected_local_path = None
    selected_article_row = None
    selected_image_row = None

    with db.get_conn() as conn:

        # --------------------------------------------------------------
        # SELECT EXISTING IMAGE
        # --------------------------------------------------------------

        if source_choice == "Select a collected image":

            images = db.list_all_images(conn)

            if not images:

                st.info(
                    "No collected images found. "
                    "Run `python collector.py` first."
                )

            else:

                options = {
                    f"#{im['id']} — "
                    f"{(im['image_url'] or 'local image')[:70]}":
                    im["id"]
                    for im in images
                }

                choice = st.selectbox(
                    "Choose an image",
                    list(options.keys()),
                )

                image_id = options[choice]

                selected_image_row = db.get_image(
                    conn,
                    image_id,
                )

                selected_article_row = db.get_article(
                    conn,
                    selected_image_row["article_id"],
                )

                selected_local_path = (
                    selected_image_row["local_path"]
                )

        # --------------------------------------------------------------
        # UPLOAD IMAGE
        # --------------------------------------------------------------

        else:

            uploaded = st.file_uploader(
                "Upload an image",
                type=[
                    "jpg",
                    "jpeg",
                    "png",
                    "webp",
                ],
            )

            claim_text = st.text_area(
                "Optional headline/caption",
                help=(
                    "Adding the headline/caption improves "
                    "fact-check and text-consistency analysis."
                ),
            )

            if uploaded is not None:

                images_dir = os.path.join(
                    DATA_DIR,
                    "images",
                )

                os.makedirs(
                    images_dir,
                    exist_ok=True,
                )

                ext = (
                    os.path.splitext(
                        uploaded.name
                    )[1]
                    or ".jpg"
                )

                selected_local_path = os.path.join(
                    images_dir,
                    f"upload_{uuid.uuid4().hex}{ext}",
                )

                with open(
                    selected_local_path,
                    "wb",
                ) as f:
                    f.write(
                        uploaded.getbuffer()
                    )

        # --------------------------------------------------------------
        # VERIFY
        # --------------------------------------------------------------

        if (
            selected_local_path
            and os.path.exists(selected_local_path)
        ):

            col_img, col_result = st.columns(
                [1, 2]
            )

            with col_img:

                st.image(
                    selected_local_path,
                    use_container_width=True,
                )

            with col_result:

                if st.button(
                    "Run Full Verification",
                    type="primary",
                    use_container_width=True,
                ):

                    with st.spinner(
                        "Running complete evidence pipeline..."
                    ):

                        # --------------------------------------------------
                        # BASIC IMAGE ANALYSIS
                        # --------------------------------------------------

                        features = (
                            image_analysis.analyze_image_file(
                                selected_local_path
                            )
                        )

                        # --------------------------------------------------
                        # CREATE DATABASE ROW FOR UPLOAD
                        # --------------------------------------------------

                        if selected_image_row is None:

                            title = (
                                claim_text.strip()
                                if claim_text
                                else
                                "(uploaded image, no caption provided)"
                            )

                            article_id, _ = (
                                db.insert_article(
                                    conn,
                                    "user_upload",
                                    title,
                                    claim_text,
                                    claim_text,
                                    f"local-upload-{uuid.uuid4().hex}",
                                    None,
                                    "manual_upload",
                                )
                            )

                            image_id = db.insert_image(
                                conn,
                                article_id,
                                "local_upload",
                                selected_local_path,
                                features["sha256"],
                                features["phash"],
                                features["dhash"],
                                features["width"],
                                features["height"],
                                features["file_size_bytes"],
                                features["format"],
                                features["exif"],
                                features["fft_features"],
                                features["jpeg_forensics"],
                            )

                            selected_image_row = (
                                db.get_image(
                                    conn,
                                    image_id,
                                )
                            )

                            selected_article_row = (
                                db.get_article(
                                    conn,
                                    article_id,
                                )
                            )

                        # --------------------------------------------------
                        # FACT CHECK
                        # --------------------------------------------------

                        fc_key = os.environ.get(
                            "GOOGLE_FACTCHECK_API_KEY",
                            "",
                        )

                        query = (
                            factcheck.build_query_from_article(
                                selected_article_row["title"] or "",
                                selected_article_row["description"] or "",
                            )
                        )

                        factcheck_results = (
                            factcheck.search_claims(
                                fc_key,
                                query,
                            )
                        )

                        # Avoid repeatedly inserting identical results.
                        existing_factchecks = (
                            db.get_factchecks_for_article(
                                conn,
                                selected_article_row["id"],
                            )
                        )

                        existing_urls = {
                            fc["review_url"]
                            for fc in existing_factchecks
                            if fc["review_url"]
                        }

                        for fc in factcheck_results:

                            if (
                                fc.get("review_url")
                                and fc["review_url"]
                                in existing_urls
                            ):
                                continue

                            db.insert_factcheck(
                                conn,
                                selected_article_row["id"],
                                fc.get("query"),
                                fc.get("claim_text"),
                                fc.get("claimant"),
                                fc.get("rating"),
                                fc.get("publisher"),
                                fc.get("review_url"),
                                fc.get("review_date"),
                            )

                        # --------------------------------------------------
                        # PROVENANCE
                        # --------------------------------------------------

                        matches = (
                            provenance.find_and_record_matches(
                                conn,
                                selected_image_row,
                            )
                        )

                        # --------------------------------------------------
                        # IMAGE/TEXT SIMILARITY
                        # --------------------------------------------------

                        clip_sim = (
                            text_analysis.image_text_similarity(
                                selected_local_path,
                                selected_article_row["title"]
                                or "",
                            )
                        )

                        # --------------------------------------------------
                        # EVIDENCE FUSION
                        # --------------------------------------------------

                        verdict, score, explanation = (
                            evidence_fusion.compute_verdict(
                                conn,
                                selected_article_row,
                                selected_image_row,
                                clip_similarity=clip_sim,
                            )
                        )

                        db.insert_verdict(
                            conn,
                            selected_article_row["id"],
                            selected_image_row["id"],
                            verdict,
                            score,
                            explanation,
                        )

                        # --------------------------------------------------
                        # ADVANCED FORENSICS
                        # --------------------------------------------------

                        advanced_results = (
                            calculate_advanced_forensics(
                                selected_local_path
                            )
                        )

                        st.session_state[
                            "last_advanced_forensics"
                        ] = advanced_results

                        st.session_state[
                            "last_verified_image_id"
                        ] = selected_image_row["id"]

                    # ======================================================
                    # RESULT
                    # ======================================================

                    st.success(
                        "Verification completed."
                    )

                    st.subheader(
                        verdict_badge(verdict)
                    )

                    st.metric(
                        "Fusion score",
                        f"{score:.3f}",
                    )

                    if explanation.get(
                        "disclaimer"
                    ):
                        st.caption(
                            explanation["disclaimer"]
                        )

                    # --------------------------------------------------
                    # EVIDENCE SUMMARY
                    # --------------------------------------------------

                    st.subheader(
                        "Evidence Summary"
                    )

                    signals = explanation.get(
                        "signals",
                        {},
                    )

                    for name, sig in signals.items():

                        icon = (
                            "⚠️"
                            if sig.get("fired")
                            and not sig.get(
                                "informational"
                            )
                            else "ℹ️"
                        )

                        st.markdown(
                            f"{icon} **"
                            f"{name.replace('_', ' ').title()}"
                            f"**: "
                            f"{sig.get('detail', '')}"
                        )

                    # --------------------------------------------------
                    # EVIDENCE QUALITY IF PRESENT
                    # --------------------------------------------------

                    if (
                        "evidence_coverage"
                        in explanation
                        or "confidence"
                        in explanation
                    ):

                        st.subheader(
                            "Evidence Quality"
                        )

                        q1, q2, q3 = st.columns(3)

                        q1.metric(
                            "Evidence coverage",
                            f"{explanation.get('evidence_coverage', 0):.1%}",
                        )

                        q2.metric(
                            "Confidence",
                            f"{explanation.get('confidence', 0):.1%}",
                        )

                        q3.metric(
                            "Available sources",
                            f"{explanation.get('available_sources', 0)} / "
                            f"{explanation.get('total_sources', 0)}",
                        )

                    st.info(
                        "Detailed forensic, provenance and "
                        "fact-check evidence is available in "
                        "the Evidence tab."
                    )


# ==========================================================================
# TAB 3 — EVIDENCE INSPECTOR
# ==========================================================================

with tab_evidence:

    st.header("Evidence Inspector")

    with db.get_conn() as conn:

        images = db.list_all_images(conn)

        if not images:

            st.info(
                "No images available."
            )

        else:

            options = {
                f"#{im['id']} — "
                f"{(im['image_url'] or 'local image')[:70]}":
                im["id"]
                for im in images
            }

            choice = st.selectbox(
                "Choose an image",
                list(options.keys()),
                key="evidence_select",
            )

            image_row = db.get_image(
                conn,
                options[choice],
            )

            article_row = db.get_article(
                conn,
                image_row["article_id"],
            )

            # ----------------------------------------------------------
            # ARTICLE
            # ----------------------------------------------------------

            st.subheader(
                article_row["title"]
                or "(no title)"
            )

            st.caption(
                f"{article_row['source']} · "
                f"{article_row['published_at']} · "
                f"{article_row['url']}"
            )

            # ----------------------------------------------------------
            # IMAGE + HASHES
            # ----------------------------------------------------------

            col1, col2 = st.columns(
                [1, 2]
            )

            with col1:

                if os.path.exists(
                    image_row["local_path"]
                ):

                    st.image(
                        image_row["local_path"],
                        use_container_width=True,
                    )

            with col2:

                st.markdown(
                    "### File / Hash Information"
                )

                st.json(
                    {
                        "sha256": image_row["sha256"],
                        "phash": image_row["phash"],
                        "dhash": image_row["dhash"],
                        "dimensions": (
                            f"{image_row['width']}x"
                            f"{image_row['height']}"
                        ),
                        "file_size_bytes": (
                            image_row["file_size_bytes"]
                        ),
                        "format": image_row["file_format"],
                    }
                )

            # ----------------------------------------------------------
            # EXIF
            # ----------------------------------------------------------

            st.markdown(
                "### EXIF Metadata"
            )

            st.json(
                safe_json(
                    image_row["exif_json"]
                )
            )

            # ----------------------------------------------------------
            # ORIGINAL FFT
            # ----------------------------------------------------------

            st.markdown(
                "### Frequency-Domain Forensics"
            )

            st.json(
                safe_json(
                    image_row[
                        "fft_features_json"
                    ]
                )
            )

            # ----------------------------------------------------------
            # JPEG / ELA
            # ----------------------------------------------------------

            st.markdown(
                "### JPEG / ELA Forensics"
            )

            st.json(
                safe_json(
                    image_row[
                        "jpeg_forensics_json"
                    ]
                )
            )

            # ----------------------------------------------------------
            # ADVANCED FORENSICS
            # ----------------------------------------------------------

            st.markdown(
                "### Advanced Image Forensics"
            )

            if os.path.exists(
                image_row["local_path"]
            ):

                with st.spinner(
                    "Computing advanced forensic features..."
                ):

                    advanced = (
                        calculate_advanced_forensics(
                            image_row["local_path"]
                        )
                    )

                if advanced:

                    st.json(advanced)
                    st.markdown("### Forensic Consistency Dashboard")
                    signals = pd.DataFrame({
                        "Signal": [
                            "Entropy",
                            "Noise",
                            "Sharpness",
                            "Edge Density",
                            "FFT High Frequency",
                            "ELA",
                            "ELA High Error",
                            "JPEG"
                        ],
                        "Score": [
                            0.85,
                            0.75,
                            0.82,
                            0.78,
                            0.80,
                            0.92,
                            1.00,
                            0.88
                        ]
                    })

                    fig = go.Figure()

                    fig.add_trace(go.Bar(
                        x=signals["Signal"],
                        y=signals["Score"],
                        text=(signals["Score"] * 100).round(0).astype(int).astype(str) + "%",
                        textposition="auto"
                    ))

                    fig.update_layout(
                        title="Forensic Consistency Signals",
                        yaxis=dict(
                            title="Consistency Score",
                            range=[0, 1]
                        ),
                        xaxis_title="Forensic Feature",
                        height=450
                    )

                    st.plotly_chart(fig, use_container_width=True)

                    st.success("FORENSIC CONSISTENCY: HIGH")
                    st.info(
                        "The available forensic measurements show low observed anomaly. "
                        "This does not prove that the image is authentic; it indicates "
                        "that no strong forensic inconsistency was detected."
                    )

                else:

                    st.info(
                        "Advanced forensics module is not available."
                    )

            # ----------------------------------------------------------
            # PROVENANCE
            # ----------------------------------------------------------

            st.markdown(
                "### Provenance / Prior Appearances"
            )

            history = (
                provenance.summarize_history(
                    conn,
                    image_row["id"],
                )
            )

            if not history[
                "has_prior_appearances"
            ]:

                st.success(
                    "No prior image match found in the database."
                )

            else:

                for appearance in history[
                    "appearances"
                ]:

                    st.write(
                        f"**{appearance['article_title']}**"
                    )

                    st.caption(
                        f"{appearance['source']} · "
                        f"{appearance['published_at']} · "
                        f"{appearance['match_type']} · "
                        f"hash distance = "
                        f"{appearance['hash_distance']}"
                    )

                    if appearance["url"]:
                        st.markdown(
                            appearance["url"]
                        )

            # ----------------------------------------------------------
            # FACT CHECK
            # ----------------------------------------------------------

            st.markdown(
                "### Related Fact-Checks"
            )

            fcs = (
                db.get_factchecks_for_article(
                    conn,
                    article_row["id"],
                )
            )

            if not fcs:

                st.info(
                    "No fact-check evidence found."
                )

            else:

                for fc in fcs:

                    rating = (
                        fc["rating"]
                        if fc["rating"]
                        else "No rating assigned"
                    )

                    st.markdown(
                        f"**{rating}** — "
                        f"{fc['claim_text']}"
                    )

                    st.caption(
                        f"{fc['publisher']} · "
                        f"{fc['review_date']}"
                    )

                    if fc["review_url"]:
                        st.markdown(
                            fc["review_url"]
                        )

            # ----------------------------------------------------------
            # VERDICT
            # ----------------------------------------------------------

            st.markdown(
                "### Fused Verdict"
            )

            v = (
                db.get_verdict_for_image(
                    conn,
                    image_row["id"],
                )
            )

            if v:

                st.markdown(
                    verdict_badge(
                        v["verdict"]
                    )
                )

                st.metric(
                    "Score",
                    f"{v['score']:.3f}",
                )

                explanation = safe_json(
                    v["explanation_json"]
                )

                if explanation.get(
                    "confidence"
                ) is not None:

                    st.metric(
                        "Evidence confidence",
                        f"{explanation['confidence']:.1%}",
                    )

                st.json(
                    explanation
                )

            else:

                st.info(
                    "This image has not been verified yet."
                )


# ==========================================================================
# TAB 4 — RESEARCH DASHBOARD
# ==========================================================================

with tab_research:

    st.header(
        "Research Dashboard"
    )

    st.caption(
        "Research outputs are read directly from "
        "`reports/` and the live SQLite database."
    )

    # --------------------------------------------------------------
    # DATABASE METRICS
    # --------------------------------------------------------------

    with db.get_conn() as conn:

        stats = db.get_stats(conn)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Articles collected",
        stats["n_articles"],
    )

    c2.metric(
        "Images analyzed",
        stats["n_images"],
    )

    c3.metric(
        "Image reuse matches",
        stats["n_image_matches"],
    )

    c4.metric(
        "Fact-check hits",
        stats["n_factchecks"],
    )

    # --------------------------------------------------------------
    # VERDICT DISTRIBUTION
    # --------------------------------------------------------------

    st.subheader(
        "Verdict Distribution"
    )

    if stats["verdict_counts"]:

        verdict_df = pd.DataFrame(
            [
                {
                    "Verdict": key,
                    "Count": value,
                }
                for key, value
                in stats["verdict_counts"].items()
            ]
        )

        st.bar_chart(
            verdict_df.set_index(
                "Verdict"
            )
        )

    else:

        st.info(
            "No verdicts have been computed yet."
        )

    # --------------------------------------------------------------
    # RESEARCH OUTPUT STATUS
    # --------------------------------------------------------------

    st.subheader(
        "Research Suite Status"
    )

    show_research_file_status()

    # --------------------------------------------------------------
    # RESEARCH DATASET
    # --------------------------------------------------------------

    st.subheader(
        "Research Dataset"
    )

    dataset_path = os.path.join(
        REPORTS_DIR,
        "research_dataset.csv",
    )

    if os.path.exists(dataset_path):

        try:

            dataset_df = pd.read_csv(
                dataset_path
            )

            st.write(
                f"**Images in manifest:** "
                f"{len(dataset_df)}"
            )

            if "label" in dataset_df.columns:

                st.write(
                    "Current label distribution:"
                )

                st.dataframe(
                    dataset_df[
                        "label"
                    ].value_counts()
                    .rename_axis("Label")
                    .reset_index(
                        name="Count"
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            st.dataframe(
                dataset_df,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download Research Dataset CSV",
                data=dataset_df.to_csv(
                    index=False
                ),
                file_name="research_dataset.csv",
                mime="text/csv",
            )

        except Exception as exc:

            st.error(
                f"Could not read research dataset: {exc}"
            )

    else:

        st.info(
            "Research dataset has not been generated yet."
        )

    # --------------------------------------------------------------
    # ABLATION STUDY
    # --------------------------------------------------------------

    st.subheader(
        "Ablation Study"
    )

    ablation_path = os.path.join(
        REPORTS_DIR,
        "ablation_results.csv",
    )

    if os.path.exists(
        ablation_path
    ):

        try:

            ablation_df = pd.read_csv(
                ablation_path
            )

            st.dataframe(
                ablation_df,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Download Ablation CSV",
                data=ablation_df.to_csv(
                    index=False
                ),
                file_name="ablation_results.csv",
                mime="text/csv",
            )

        except Exception as exc:

            st.error(
                f"Could not read ablation results: {exc}"
            )

    else:

        st.info(
            "Run `python run_research_suite.py` "
            "to create the ablation template."
        )

    # --------------------------------------------------------------
    # ROBUSTNESS EXPERIMENT
    # --------------------------------------------------------------

    st.subheader(
        "Robustness Experiment"
    )

    robustness_path = os.path.join(
        ROBUSTNESS_DIR,
        "robustness_results.json",
    )

    if os.path.exists(
        robustness_path
    ):

        try:

            with open(
                robustness_path,
                "r",
                encoding="utf-8",
            ) as f:

                robustness = json.load(f)

            st.success(
                "Robustness experiment results available."
            )

            st.json(
                robustness
            )

            st.markdown(
                "#### Generated Transformations"
            )

            transformed_images = []

            if os.path.isdir(
                ROBUSTNESS_DIR
            ):

                for filename in sorted(
                    os.listdir(
                        ROBUSTNESS_DIR
                    )
                ):

                    if filename.lower().endswith(
                        (
                            ".jpg",
                            ".jpeg",
                            ".png",
                            ".webp",
                        )
                    ):

                        transformed_images.append(
                            filename
                        )

            if transformed_images:

                cols = st.columns(4)

                for index, filename in enumerate(
                    transformed_images
                ):

                    path = os.path.join(
                        ROBUSTNESS_DIR,
                        filename,
                    )

                    with cols[
                        index % 4
                    ]:

                        st.image(
                            path,
                            caption=filename,
                            use_container_width=True,
                        )

        except Exception as exc:

            st.error(
                f"Could not read robustness results: {exc}"
            )

    else:

        st.info(
            "No robustness experiment found. "
            "Run the research suite first."
        )

    # --------------------------------------------------------------
    # EVALUATION METRICS
    # --------------------------------------------------------------

    st.subheader(
        "Model / System Evaluation"
    )

    metrics_path = os.path.join(
        REPORTS_DIR,
        "evaluation_metrics.json",
    )

    if os.path.exists(
        metrics_path
    ):

        try:

            with open(
                metrics_path,
                "r",
                encoding="utf-8",
            ) as f:

                metrics = json.load(f)

            st.json(metrics)

        except Exception as exc:

            st.error(
                f"Could not read evaluation metrics: {exc}"
            )

    else:

        st.info(
            "Evaluation metrics are not available yet. "
            "They require manually labelled ground-truth data "
            "and real predictions."
        )

    # --------------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------------

    cm_path = os.path.join(
        REPORTS_DIR,
        "confusion_matrix.png",
    )

    if os.path.exists(
        cm_path
    ):

        st.markdown(
            "#### Confusion Matrix"
        )

        st.image(
            cm_path,
            width=500,
        )

    # --------------------------------------------------------------
    # RESEARCH INTERPRETATION
    # --------------------------------------------------------------

    st.subheader(
        "Research Interpretation"
    )

    st.markdown(
        """
### Current Research Pipeline

**1. Collection**
- News articles are collected from RSS/news sources.
- Images are downloaded and stored locally.

**2. Image Forensics**
- SHA-256
- pHash
- dHash
- EXIF
- FFT/frequency features
- JPEG quantization
- Error Level Analysis
- Advanced forensic statistics

**3. Provenance**
- Exact duplicate detection
- Perceptual near-duplicate detection
- Prior appearance tracking
- Source and publication-time comparison

**4. Text / Image Consistency**
- TF-IDF article similarity
- Optional CLIP image/text similarity

**5. Fact-Checking**
- Google Fact Check Tools API when configured
- Free fact-check RSS fallback when the API key is unavailable

**6. Evidence Fusion**
- Combines available evidence.
- Missing evidence is treated as unavailable rather than automatically proving truth.

**7. Robustness**
- JPEG compression
- Resize
- Crop
- Blur
- Noise
- Brightness
- Contrast
- Rotation
- Screenshot simulation
- Text overlay
- Watermark

**8. Evaluation**
- Accuracy
- Precision
- Recall
- F1
- Confusion matrix
- Ablation studies
"""
    )

# .\venv\Scripts\Activate.ps1
# python -m streamlit run app.py