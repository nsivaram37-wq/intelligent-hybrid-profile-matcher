# ==============================================================================
# FILE: nlp_majorproject.py
# PURPOSE:
#   1. Generates synthetic datasets: users.csv (75 users) & feedback.csv (500+ rows)
#   2. Module 1 (NLP Layer): Text cleaning, TF-IDF vectorization, Cosine Similarity
#   3. Module 2 (Logic Layer): MBTI compatibility matrix + Location + Weighted Score
#   4. Module 3 (ML Layer): Per-user Projected Gradient Descent feedback loop
#   5. Generates performance_analysis_report.png proving acceptance rate improvement
# ==============================================================================

import os
import random
import re
from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK corpora silently
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

# Fix random seeds for reproducible synthetic datasets and evaluation metrics
random.seed(42)
np.random.seed(42)

# Allowed 16 Myers-Briggs personality types per dataset guidelines
VALID_MBTI = {
    "INTJ", "INTP", "ENTJ", "ENTP", "INFJ", "INFP", "ENFJ", "ENFP",
    "ISTJ", "ISFJ", "ESTJ", "ESFJ", "ISTP", "ISFP", "ESTP", "ESFP"
}

# Static MBTI compatibility pairing rules (complementary pairs score up to 1.0)
MBTI_COMPATIBILITY = {
    ("INTJ", "ENFP"): 1.00, ("ENFP", "INTJ"): 1.00,
    ("INTJ", "ENTP"): 0.95, ("ENTP", "INTJ"): 0.95,
    ("INFJ", "ENFP"): 0.95, ("ENFP", "INFJ"): 0.95,
    ("INFJ", "ENTP"): 1.00, ("ENTP", "INFJ"): 1.00,
    ("INTJ", "INTJ"): 0.85, ("ENTJ", "INTP"): 0.95,
    ("INTP", "ENTJ"): 0.95, ("ISTJ", "ESFP"): 0.90,
}

# Name pools and cities for realistic synthetic user generation
FIRST_NAMES = [
    "Aarav", "Neha", "Rahul", "Priya", "Amit", "Sneha", "Karan", "Ananya", "Rohan", "Divya",
    "Vikram", "Pooja", "Siddharth", "Meera", "Aditya", "Kavya", "Nikhil", "Shreya", "Arjun", "Nandini",
    "Varun", "Ishita", "Manish", "Ritika", "Suresh", "Tanya", "Deepak", "Swati", "Harsh", "Anjali",
    "Pranav", "Simran", "Gaurav", "Nisha", "Abhishek", "Preeti", "Rakesh", "Komal", "Yash", "Sakshi",
    "Tarun", "Bhavna", "Mayank", "Pallavi", "Kunal", "Rashmi", "Vivek", "Sonal", "Akash", "Chitra",
    "Rajesh", "Geeta", "Sandeep", "Rekha", "Mohit", "Jyoti", "Alok", "Madhuri", "Pankaj", "Seema",
    "Naveen", "Archana", "Sumit", "Vandana", "Tushar", "Lakshmi", "Hemant", "Gayatri", "Chirag", "Aparna",
    "Dev", "Shruti", "Ashish", "Monica", "Ritesh"
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Reddy", "Nair", "Iyer", "Gupta", "Mehta", "Joshi", "Kulkarni",
    "Singh", "Rao", "Das", "Chatterjee", "Malhotra", "Kapoor", "Bose", "Menon", "Desai", "Chopra"
]

LOCATIONS = ["Bangalore", "Hyderabad", "Pune", "Mumbai", "Delhi NCR", "Chennai"]

# Career archetypes aligning roles, realistic MBTI types, industries, skills, and goals
ROLE_ARCHETYPES = [
    {
        "professions": ["Data Analyst", "Machine Learning Engineer", "Data Scientist", "Quantitative Researcher", "BI Developer"],
        "mbti_pool": ["INTJ", "INTP", "ISTJ"],  # Analytical roles
        "industries": ["healthcare analytics", "fintech risk modeling", "e-commerce personalization", "supply chain optimization", "climate tech"],
        "skills": ["Python, SQL, and predictive modeling", "NLP pipelines, PyTorch, and statistical inference", "Snowflake, dbt, and executive dashboarding", "deep learning, transformers, and MLOps"],
        "goals": [
            "aiming to lead end-to-end AI product deployments that solve measurable business bottlenecks.",
            "focused on transitioning into a principal data science role building scalable recommendation systems.",
            "passionate about turning messy enterprise datasets into transparent, high-impact decision engines."
        ],
        "interests_pool": ["Data Science", "Chess", "Running", "Reading", "Open Source", "Finance", "Podcasts"]
    },
    {
        "professions": ["Product Manager", "Engineering Manager", "Startup Founder", "Strategy Consultant", "Operations Lead"],
        "mbti_pool": ["ENTJ", "ENFJ", "ENTP"],  # Leadership roles
        "industries": ["B2B SaaS", "digital payments", "edtech platforms", "enterprise cloud", "healthtech startups"],
        "skills": ["product roadmapping, agile execution, and user discovery", "cross-functional team leadership, GTM strategy, and OKR alignment", "growth experimentation, stakeholder management, and pricing strategy"],
        "goals": [
            "looking to partner with strong technical builders to launch user-centric AI products.",
            "driven to scale high-performing teams and mentor emerging product leaders.",
            "focused on bridging customer empathy with rigorous data-backed product strategy."
        ],
        "interests_pool": ["Startups", "Public Speaking", "Marathon", "Mentoring", "Investing", "Travel", "Leadership"]
    },
    {
        "professions": ["UX Designer", "Content Strategist", "Brand Designer", "AI Interaction Designer", "Developer Advocate"],
        "mbti_pool": ["INFP", "ENFP", "INFJ"],  # Creative roles
        "industries": ["consumer mobile apps", "design systems", "creator economy tools", "interactive media", "social impact tech"],
        "skills": ["Figma, user research, and human-centered interaction design", "storytelling, community building, and design thinking workshops", "prototyping, accessibility auditing, and visual communication"],
        "goals": [
            "committed to crafting intuitive digital experiences that feel genuinely human and accessible.",
            "hoping to collaborate with engineers on creative AI tools that empower independent creators.",
            "focused on building meaningful communities around ethical design and lifelong learning."
        ],
        "interests_pool": ["Design", "Photography", "Writing", "Psychology", "Music", "Travel", "Volunteering"]
    },
    {
        "professions": ["Backend Engineer", "Full-Stack Developer", "Cloud Architect", "DevOps Engineer", "Security Analyst"],
        "mbti_pool": ["ISTJ", "INTP", "ISTP"],  # Technical engineering roles
        "industries": ["high-throughput fintech systems", "cloud infrastructure", "distributed microservices", "developer tooling", "cybersecurity"],
        "skills": ["Python, FastAPI, Docker, and Kubernetes orchestration", "distributed systems, PostgreSQL tuning, and AWS architecture", "React, TypeScript, and resilient REST/GraphQL APIs"],
        "goals": [
            "focused on architecting low-latency, fault-tolerant backend platforms for millions of users.",
            "eager to contribute to open-source infrastructure and mentor junior software engineers.",
            "working toward becoming a staff systems architect specializing in reliable cloud-native apps."
        ],
        "interests_pool": ["Coding", "Fitness", "Gaming", "Trekking", "Linux", "Cycling", "Coffee"]
    }
]

WORK_STYLES = [
    "I thrive in collaborative, low-ego environments where constructive feedback and deep focus are equally respected.",
    "I value structured problem-solving, clear communication, and async-friendly workflows that leave room for deep creative thinking.",
    "I enjoy mentoring juniors, leading brainstorming sessions, and turning ambiguous ideas into structured action plans.",
    "I prefer calm, thoughtful discussions over noisy meetings and always bring curiosity and reliability to every team."
]

PERSONAL_VALUES = [
    "Outside of work, I prioritize continuous learning, physical fitness, and building authentic long-term friendships.",
    "On weekends you will usually find me exploring local coffee shops, reading non-fiction, or training for my next 10K run.",
    "I strongly believe in lifelong curiosity, empathy, and surrounding myself with people who challenge my perspective.",
    "I love weekend treks, board game nights, and connecting with builders who care deeply about their craft."
]


# ==============================================================================
# STEP 1: Synthetic Dataset Generation (users.csv & feedback.csv)
# ==============================================================================
def generate_datasets(num_users: int = 75, users_file: str = "users.csv", feedback_file: str = "feedback.csv"):
    """Generates compliant users.csv and feedback.csv datasets with strict quality checks."""
    users = []
    used_names = set()

    for i in range(1, num_users + 1):
        user_id = f"U{i:03d}"

        # Ensure unique full names
        while True:
            full_name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
            if full_name not in used_names:
                used_names.add(full_name)
                break

        archetype = random.choice(ROLE_ARCHETYPES)
        profession = random.choice(archetype["professions"])
        mbti = random.choice(archetype["mbti_pool"])
        location = random.choice(LOCATIONS)

        # Correlate age (20-45) realistically with years of experience
        experience_years = random.randint(1, 18)
        age = min(45, max(20, 21 + experience_years + random.randint(0, 3)))

        # Construct rich 2-4 line career summary and personal bio
        prof_summary = (
            f"{profession} with {experience_years} years of experience in {random.choice(archetype['industries'])}, "
            f"skilled in {random.choice(archetype['skills'])}. Currently {random.choice(archetype['goals'])}"
        )

        selected_interests = random.sample(archetype["interests_pool"], k=3)
        about_me = (
            f"{random.choice(WORK_STYLES)} {random.choice(PERSONAL_VALUES)} "
            f"Always excited to connect over {', '.join(selected_interests[:2]).lower()}, and {selected_interests[2].lower()}."
        )

        users.append({
            "user_id": user_id,
            "name": full_name,
            "age": age,
            "location": location,
            "profession": profession,
            "experience_years": experience_years,
            "professional_summary": prof_summary,
            "about_me": about_me,
            "mbti": mbti,
            "interests": ", ".join(selected_interests)
        })

    users_df = pd.DataFrame(users)

    # Simulate realistic user accept/reject behavior (6-9 interactions per user)
    feedback_rows = []
    base_date = datetime(2025, 1, 1)
    records = users_df.to_dict("records")

    for idx, viewer in enumerate(records):
        # Assign latent preference modes: 0 = Career/Interests, 1 = MBTI, 2 = Location
        pref_mode = idx % 3
        candidates = [u for u in records if u["user_id"] != viewer["user_id"]]
        shown = random.sample(candidates, k=random.randint(6, 9))

        for step, target in enumerate(shown):
            shared_int = len(set(viewer["interests"].split(", ")) & set(target["interests"].split(", ")))
            same_loc = int(viewer["location"] == target["location"])
            same_mbti = int(viewer["mbti"][1:3] == target["mbti"][1:3])
            exp_close = int(abs(viewer["experience_years"] - target["experience_years"]) <= 4)

            if pref_mode == 0:
                affinity = 0.50 * (shared_int / 3.0) + 0.30 * exp_close + 0.20 * same_loc
            elif pref_mode == 1:
                affinity = 0.55 * same_mbti + 0.25 * (shared_int / 3.0) + 0.20 * same_loc
            else:
                affinity = 0.50 * same_loc + 0.30 * exp_close + 0.20 * same_mbti

            # Binary decision (1 = Accept, 0 = Reject) with slight behavioral noise
            action = 1 if (affinity + np.random.normal(0, 0.07)) >= 0.42 else 0
            ts = (base_date + timedelta(days=random.randint(0, 45), hours=step)).strftime("%Y-%m-%d")

            feedback_rows.append({
                "user_id": viewer["user_id"],
                "matched_user_id": target["user_id"],
                "action": action,
                "timestamp": ts
            })

    feedback_df = pd.DataFrame(feedback_rows)

    # Strict validation checks per dataset guidelines
    assert users_df["user_id"].is_unique, "Duplicate user_id detected!"
    assert set(users_df["mbti"]).issubset(VALID_MBTI), "Invalid MBTI type detected!"
    assert not users_df.isnull().any().any(), "Null values found in users.csv!"
    assert not feedback_df.isnull().any().any(), "Null values found in feedback.csv!"

    users_df.to_csv(users_file, index=False)
    feedback_df.to_csv(feedback_file, index=False)
    return users_df, feedback_df


# ==============================================================================
# STEP 2: NLP Preprocessing Helper
# ==============================================================================
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """Lowercases text, removes punctuation/digits, filters stopwords, and lemmatizes."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[^a-zA-Z\s]", "", text.lower())
    return " ".join(LEMMATIZER.lemmatize(w) for w in text.split() if w not in STOP_WORDS)


# ==============================================================================
# STEP 3: Three-Layer Hybrid Matching & Adaptive Learning Engine
# ==============================================================================
class HybridMatchingEngine:
    """Combines NLP Cosine Similarity, MBTI Compatibility, Location, and ML Feedback."""

    def __init__(self, users_path: str = "users.csv", feedback_path: str = "feedback.csv"):
        # Auto-generate datasets if they do not exist yet
        if not os.path.exists(users_path) or not os.path.exists(feedback_path):
            generate_datasets(users_file=users_path, feedback_file=feedback_path)

        self.users_path = users_path
        self.feedback_path = feedback_path
        self.df = pd.read_csv(users_path)
        self.feedback_df = pd.read_csv(feedback_path)
        self._rebuild_matrices()

        # Initialize per-user personalized weights: [w1 (Text), w2 (MBTI), w3 (Location)]
        self.user_weights = {
            uid: np.array([0.50, 0.30, 0.20], dtype=float)
            for uid in self.df["user_id"]
        }

        # Train personalized weights from historical interactions in feedback.csv
        self.train_from_feedback_history()

    def _rebuild_matrices(self):
        """Preprocesses combined profile text and computes N x N TF-IDF Cosine Similarity."""
        self.df["combined_text"] = (
            self.df["profession"] + " "
            + self.df["professional_summary"] + " "
            + self.df["about_me"] + " "
            + self.df["interests"]
        )
        self.df["cleaned_text"] = self.df["combined_text"].apply(clean_text)

        self.vectorizer = TfidfVectorizer(max_features=5000)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df["cleaned_text"])
        self.text_sim_matrix = cosine_similarity(self.tfidf_matrix)

    def add_new_user(self, name: str, age: int, location: str, profession: str,
                     experience_years: int, prof_summary: str, about_me: str,
                     mbti: str, interests: str) -> str:
        """Appends a new user profile to users.csv and updates similarity matrices."""
        new_id = f"U{len(self.df) + 1:03d}"
        new_row = pd.DataFrame([{
            "user_id": new_id,
            "name": name,
            "age": age,
            "location": location,
            "profession": profession,
            "experience_years": experience_years,
            "professional_summary": prof_summary,
            "about_me": about_me,
            "mbti": mbti.upper(),
            "interests": interests
        }])
        self.df = pd.concat([self.df, new_row], ignore_index=True)
        self.df.drop(columns=["combined_text", "cleaned_text"], errors="ignore").to_csv(self.users_path, index=False)
        self._rebuild_matrices()
        self.user_weights[new_id] = np.array([0.50, 0.30, 0.20], dtype=float)
        return new_id

    @staticmethod
    def get_mbti_score(mbti_a: str, mbti_b: str) -> float:
        """Returns compatibility score [0.0 - 1.0] using static MBTI pairing dictionary."""
        pair = (mbti_a.upper(), mbti_b.upper())
        if pair in MBTI_COMPATIBILITY:
            return MBTI_COMPATIBILITY[pair]
        matches = sum(1 for a, b in zip(mbti_a.upper(), mbti_b.upper()) if a == b)
        return round(0.40 + (matches * 0.12), 2)

    @staticmethod
    def get_location_score(loc_a: str, loc_b: str) -> float:
        """Returns 1.0 if both users reside in the same city, else 0.2."""
        return 1.0 if loc_a.strip().lower() == loc_b.strip().lower() else 0.2

    def get_feature_vector(self, user_a_id: str, user_b_id: str) -> np.ndarray:
        """Extracts normalized feature vector [TextSim, MBTIMatch, Location] in [0, 1]."""
        idx_a = self.df[self.df["user_id"] == user_a_id].index[0]
        idx_b = self.df[self.df["user_id"] == user_b_id].index[0]

        text_sim = float(self.text_sim_matrix[idx_a, idx_b])
        mbti_sim = self.get_mbti_score(self.df.loc[idx_a, "mbti"], self.df.loc[idx_b, "mbti"])
        loc_sim = self.get_location_score(self.df.loc[idx_a, "location"], self.df.loc[idx_b, "location"])
        return np.array([text_sim, mbti_sim, loc_sim], dtype=float)

    def update_weights(self, user_id: str, matched_user_id: str, action: int, lr: float = 0.12, persist: bool = False):
        """Module 3: Updates user weights [w1, w2, w3] via Projected Gradient Descent."""
        features = self.get_feature_vector(user_id, matched_user_id)
        weights = self.user_weights[user_id]
        predicted = float(np.dot(weights, features))

        # Gradient update step based on prediction error (action - predicted)
        error = action - predicted
        updated = np.clip(weights + lr * error * features, 0.05, 0.90)
        updated /= np.sum(updated)  # Re-normalize so weights sum to 1.0
        self.user_weights[user_id] = updated

        # Persist live UI clicks back to feedback.csv
        if persist:
            new_fb = pd.DataFrame([{
                "user_id": user_id,
                "matched_user_id": matched_user_id,
                "action": int(action),
                "timestamp": datetime.now().strftime("%Y-%m-%d")
            }])
            self.feedback_df = pd.concat([self.feedback_df, new_fb], ignore_index=True)
            self.feedback_df.to_csv(self.feedback_path, index=False)

    def train_from_feedback_history(self, epochs: int = 5):
        """Trains per-user weights over multiple epochs on historical feedback.csv."""
        valid_ids = set(self.df["user_id"])
        for _ in range(epochs):
            for row in self.feedback_df.itertuples():
                if row.user_id in valid_ids and row.matched_user_id in valid_ids:
                    self.update_weights(row.user_id, row.matched_user_id, int(row.action), persist=False)

    def calculate_compatibility(self, user_a_id: str, user_b_id: str) -> dict:
        """Deliverable 2: Takes two User IDs and returns Compatibility Score (0-100%)."""
        features = self.get_feature_vector(user_a_id, user_b_id)
        weights = self.user_weights[user_a_id]
        total_pct = round(float(np.dot(weights, features)) * 100.0, 2)
        return {
            "user_id": user_a_id,
            "matched_user_id": user_b_id,
            "compatibility_pct": total_pct,
            "text_sim_pct": round(features[0] * 100, 1),
            "mbti_sim_pct": round(features[1] * 100, 1),
            "location_sim_pct": round(features[2] * 100, 1),
            "weights": np.round(weights, 3).tolist()
        }

    def recommend_top_5(self, user_id: str) -> list:
        """Returns the Top 5 highest-scoring matches for user_id."""
        results = [
            self.calculate_compatibility(user_id, cid)
            for cid in self.df["user_id"] if cid != user_id
        ]
        return sorted(results, key=lambda x: x["compatibility_pct"], reverse=True)[:5]

    def evaluate_feedback_improvement(self, save_plot: bool = False) -> pd.DataFrame:
        """Deliverable 3: Simulates acceptance rate improvement over feedback rounds."""
        test_user = self.df["user_id"].iloc[0]
        sim_weights = np.array([0.33, 0.34, 0.33], dtype=float)
        history = []

        for step in range(1, 16):
            scores = []
            for cid in self.df["user_id"]:
                if cid != test_user:
                    feats = self.get_feature_vector(test_user, cid)
                    scores.append((cid, float(np.dot(sim_weights, feats)), feats))
            scores.sort(key=lambda x: x[1], reverse=True)
            top_5 = scores[:5]

            accepted = 0
            for cid, pred, feats in top_5:
                # Simulated preference: user favors high NLP text similarity or same city
                action = 1 if (feats[0] >= 0.08 or feats[2] == 1.0) else 0
                accepted += action
                sim_weights = np.clip(sim_weights + 0.15 * (action - pred) * feats, 0.05, 0.90)
                sim_weights /= np.sum(sim_weights)

            history.append({
                "Iteration": step,
                "Acceptance_Rate": (accepted / 5.0) * 100,
                "w1_Text": sim_weights[0],
                "w2_MBTI": sim_weights[1],
                "w3_Location": sim_weights[2]
            })

        perf_df = pd.DataFrame(history)

        if save_plot:
            sns.set_theme(style="whitegrid")
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            axes[0].plot(perf_df["Iteration"], perf_df["Acceptance_Rate"], marker="o", color="#2563eb", linewidth=2)
            axes[0].set_title("Recommendation Acceptance Rate Over Feedback Rounds")
            axes[0].set_xlabel("Feedback Iteration")
            axes[0].set_ylabel("Acceptance Rate (%)")
            axes[0].set_ylim(0, 105)

            axes[1].plot(perf_df["Iteration"], perf_df["w1_Text"], label="w1: Text Sim", linewidth=2)
            axes[1].plot(perf_df["Iteration"], perf_df["w2_MBTI"], label="w2: MBTI", linewidth=2)
            axes[1].plot(perf_df["Iteration"], perf_df["w3_Location"], label="w3: Location", linewidth=2)
            axes[1].set_title("Per-User Adaptive Weight Convergence")
            axes[1].set_xlabel("Feedback Iteration")
            axes[1].set_ylabel("Learned Weight")
            axes[1].legend()

            plt.tight_layout()
            plt.savefig("performance_analysis_report.png", dpi=300)
            plt.close(fig)

        return perf_df


if __name__ == "__main__":
    # 1. Generate synthetic datasets
    u_df, f_df = generate_datasets(num_users=75)
    print(f"Generated users.csv ({u_df.shape[0]} rows) and feedback.csv ({f_df.shape[0]} rows).")

    # 2. Initialize engine and verify pairwise compatibility scorer (0-100%)
    engine = HybridMatchingEngine("users.csv", "feedback.csv")
    print("Pairwise Compatibility (U001 vs U014):", engine.calculate_compatibility("U001", "U014"))

    # 3. Generate performance analysis report chart
    report_df = engine.evaluate_feedback_improvement(save_plot=True)
    print(f"Initial Acceptance Rate: {report_df['Acceptance_Rate'].iloc[0]:.1f}%")
    print(f"Post-Training Acceptance Rate: {report_df['Acceptance_Rate'].iloc[-3:].mean():.1f}%")
    print("Saved performance_analysis_report.png successfully.")