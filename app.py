# ==============================================================================
# FILE: app.py
# PURPOSE:
#   Interactive Streamlit UI (Deliverable 4) supporting:
#     - Clicking a "👍 Enter Profile Data" button on the home page to add new users
#     - Viewing Top 5 ranked matches with sub-score breakdowns
#     - Clicking Thumbs Up (1) / Thumbs Down (0) to adapt weights in real time
#     - Pairwise User ID compatibility checker (0-100%)
#     - Performance Analysis Report visualization & Dataset Explorer
# ==============================================================================

import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from nlp_majorproject import HybridMatchingEngine, VALID_MBTI

# Configure page layout
st.set_page_config(page_title="Hybrid Profile Matcher", page_icon="🤝", layout="wide")

# Initialize engine and home-page form toggle inside Streamlit session state
if "engine" not in st.session_state:
    st.session_state.engine = HybridMatchingEngine("users.csv", "feedback.csv")
if "show_entry_form" not in st.session_state:
    st.session_state.show_entry_form = False
if "active_user_id" not in st.session_state:
    st.session_state.active_user_id = st.session_state.engine.df["user_id"].iloc[0]

engine = st.session_state.engine
df = engine.df

st.title("🤝 Intelligent Hybrid Profile-Based Matching System")
st.caption("NLP Semantic Analysis + MBTI Compatibility + Location + Per-User Adaptive ML Feedback")

# ------------------------------------------------------------------------------
# Home Page: "👍 Enter Profile Data" Prompt & Interactive Form
# ------------------------------------------------------------------------------
with st.container(border=True):
    col_prompt, col_btn = st.columns([4, 1.5])
    with col_prompt:
        st.markdown("### New here? Click **👍** to enter your profile data and find your Top 5 matches!")
    with col_btn:
        if st.button("👍 Enter Profile Data", type="primary", use_container_width=True):
            st.session_state.show_entry_form = not st.session_state.show_entry_form

    if st.session_state.show_entry_form:
        st.divider()
        with st.form("home_new_user_form"):
            st.subheader("📝 Enter Your Profile Details")
            f1, f2, f3 = st.columns(3)
            with f1:
                new_name = st.text_input("Full Name *", placeholder="e.g., Siva Rama")
                new_age = st.number_input("Age *", min_value=20, max_value=45, value=24)
            with f2:
                new_loc = st.selectbox("Location *", ["Bangalore", "Hyderabad", "Pune", "Mumbai", "Delhi NCR", "Chennai"])
                new_mbti = st.selectbox("MBTI Type *", sorted(list(VALID_MBTI)))
            with f3:
                new_prof = st.text_input("Profession *", placeholder="e.g., AI / ML Engineer")
                new_exp = st.number_input("Experience (Years) *", min_value=0, max_value=25, value=2)

            new_interests = st.text_input("Interests (comma-separated) *", placeholder="AI, Cricket, Machine Learning")
            new_prof_sum = st.text_area("Professional Summary (2-4 lines) *", placeholder="Describe your career goals, skills, and industry...")
            new_about = st.text_area("About Me (2-4 lines) *", placeholder="Describe your personality, work style, and values...")

            submitted = st.form_submit_button("✅ Save Profile & See Top 5 Matches", type="primary")
            if submitted:
                if new_name and new_prof and new_prof_sum and new_about:
                    created_id = engine.add_new_user(
                        new_name, new_age, new_loc, new_prof, new_exp,
                        new_prof_sum, new_about, new_mbti, new_interests
                    )
                    st.session_state.active_user_id = created_id
                    st.session_state.show_entry_form = False
                    st.success(f"Profile created for {new_name} ({created_id})!")
                    st.rerun()
                else:
                    st.warning("Please fill in Name, Profession, Professional Summary, and About Me.")

# ------------------------------------------------------------------------------
# Sidebar: Active User Selector & Live Adaptive Weight Metrics
# ------------------------------------------------------------------------------
user_ids = df["user_id"].tolist()
default_idx = user_ids.index(st.session_state.active_user_id) if st.session_state.active_user_id in user_ids else 0

user_labels = [f"{row.user_id} - {row.name} ({row.mbti})" for row in df.itertuples()]
selected_label = st.sidebar.selectbox("Select Active User:", user_labels, index=default_idx)
active_id = selected_label.split(" - ")[0]
st.session_state.active_user_id = active_id

w = engine.user_weights[active_id]
st.sidebar.subheader("🧠 Learned User Weights")
st.sidebar.metric("w₁ (NLP Text Similarity)", f"{w[0]:.3f}")
st.sidebar.metric("w₂ (MBTI Compatibility)", f"{w[1]:.3f}")
st.sidebar.metric("w₃ (Location Alignment)", f"{w[2]:.3f}")

# ------------------------------------------------------------------------------
# Main Tabs
# ------------------------------------------------------------------------------
tab_matches, tab_pairwise, tab_perf, tab_data = st.tabs([
    "🎯 Top 5 Matches", "🔍 Pairwise ID Scorer", "📈 Performance Analysis", "📂 Dataset Explorer"
])

# Tab 1: Top 5 Matches + Live Thumbs Up / Thumbs Down Feedback
with tab_matches:
    active_user = df[df["user_id"] == active_id].iloc[0]
    st.info(
        f"**{active_user['name']} ({active_user['user_id']})** | {active_user['profession']} ({active_user['experience_years']} yrs) | "
        f"📍 {active_user['location']} | 🧠 `{active_user['mbti']}`\n\n"
        f"**Professional:** {active_user['professional_summary']}\n\n"
        f"**About Me:** {active_user['about_me']}"
    )

    st.subheader("Top 5 Recommended Matches")
    top_5 = engine.recommend_top_5(active_id)

    for rank, match in enumerate(top_5, 1):
        cand = df[df["user_id"] == match["matched_user_id"]].iloc[0]
        with st.container(border=True):
            c1, c2, c3 = st.columns([1.8, 3.5, 1.2])
            with c1:
                st.metric(f"#{rank} {cand['name']} ({cand['user_id']})", f"{match['compatibility_pct']}%")
                st.write(f"**{cand['profession']}** ({cand['experience_years']}y)")
                st.write(f"📍 {cand['location']} | 🧠 `{cand['mbti']}`")
            with c2:
                st.write(f"**Professional:** {cand['professional_summary']}")
                st.write(f"**About:** {cand['about_me']}")
                st.caption(
                    f"Text Sim: {match['text_sim_pct']}% | "
                    f"MBTI Match: {match['mbti_sim_pct']}% | "
                    f"Location: {match['location_sim_pct']}%"
                )
            with c3:
                st.write("**Rate Match:**")
                b1, b2 = st.columns(2)
                if b1.button("👍", key=f"up_{active_id}_{cand['user_id']}"):
                    engine.update_weights(active_id, cand["user_id"], action=1, persist=True)
                    st.rerun()
                if b2.button("👎", key=f"down_{active_id}_{cand['user_id']}"):
                    engine.update_weights(active_id, cand["user_id"], action=0, persist=True)
                    st.rerun()

# Tab 2: Pairwise User ID Compatibility Calculator
with tab_pairwise:
    st.subheader("Pairwise User Compatibility Scorer (0–100%)")
    col_a, col_b = st.columns(2)
    id_a = col_a.selectbox("User A ID", df["user_id"].tolist(), index=0)
    id_b = col_b.selectbox("User B ID", df["user_id"].tolist(), index=1)

    if id_a == id_b:
        st.warning("Please select two distinct User IDs.")
    else:
        res = engine.calculate_compatibility(id_a, id_b)
        st.metric("Overall Compatibility Score", f"{res['compatibility_pct']}%")
        st.json(res)

# Tab 3: Performance Analysis Report
with tab_perf:
    st.subheader("Adaptive Feedback Loop Performance Report")
    perf_df = engine.evaluate_feedback_improvement(save_plot=False)

    c1, c2 = st.columns(2)
    c1.metric("Initial Acceptance Rate", f"{perf_df['Acceptance_Rate'].iloc[0]:.1f}%")
    c2.metric("Post-Training Acceptance Rate", f"{perf_df['Acceptance_Rate'].iloc[-3:].mean():.1f}%")

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(perf_df["Iteration"], perf_df["Acceptance_Rate"], marker="o", color="#2563eb", linewidth=2)
    axes[0].set_title("Acceptance Rate Improvement Over Feedback Iterations")
    axes[0].set_xlabel("Feedback Round")
    axes[0].set_ylabel("Acceptance Rate (%)")
    axes[0].set_ylim(0, 105)

    axes[1].plot(perf_df["Iteration"], perf_df["w1_Text"], label="w1: Text Sim", linewidth=2)
    axes[1].plot(perf_df["Iteration"], perf_df["w2_MBTI"], label="w2: MBTI", linewidth=2)
    axes[1].plot(perf_df["Iteration"], perf_df["w3_Location"], label="w3: Location", linewidth=2)
    axes[1].set_title("Adaptive Weight Convergence")
    axes[1].set_xlabel("Feedback Round")
    axes[1].set_ylabel("Weight")
    axes[1].legend()

    plt.tight_layout()
    st.pyplot(fig)

# Tab 4: Dataset Inspection
with tab_data:
    st.subheader(f"users.csv ({len(df)} Profiles)")
    st.dataframe(df.drop(columns=["combined_text", "cleaned_text"], errors="ignore"), use_container_width=True)
    st.subheader(f"feedback.csv ({len(engine.feedback_df)} Interactions)")
    st.dataframe(engine.feedback_df.tail(50), use_container_width=True)