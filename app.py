import json
import os
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

# PDF Reader import with fallback
try:
    from pypdf import PdfReader

    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

# ---------------------------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM CSS (ULTRA-MODERN UI)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SkillBridge AI - Universal Career Engine",
    page_icon="⚡",
    layout="wide",
)

st.markdown(
    """
<style>
    /* Main Background & Font Styling */
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Card Container Glassmorphism */
    div[data-testid="stVerticalBlock"] > div[style*="border"] {
        background: rgba(30, 41, 59, 0.7) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        border-radius: 12px !important;
        backdrop-filter: blur(10px);
        padding: 18px !important;
    }

    /* Metric Box Customization */
    div[data-testid="stMetricValue"] {
        font-size: 26px !important;
        font-weight: 700 !important;
        color: #38bdf8 !important;
    }

    /* Primary Button Styling */
    .stButton>button {
        background: linear-gradient(90deg, #2563eb 0%, #3b82f6 100%) !important;
        color: white !important;
        font-weight: bold !important;
        border-radius: 8px !important;
        padding: 12px 28px !important;
        font-size: 16px !important;
        border: none !important;
        transition: all 0.3s ease !important;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 14px rgba(59, 130, 246, 0.5);
    }

    /* File Uploader Customization */
    div[data-testid="stFileUploader"] {
        background: rgba(15, 23, 42, 0.5);
        border-radius: 10px;
        padding: 10px;
        border: 1px dashed #38bdf8;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 48px;
        white-space: pre-wrap;
        background-color: rgba(30, 41, 59, 0.5);
        border-radius: 8px;
        color: #94a3b8;
        font-weight: 600;
        border: 1px solid rgba(255, 255, 255, 0.05);
    }
    .stTabs [aria-selected="true"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: 1px solid #3b82f6 !important;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. PERMANENT USER DATABASE (PERSISTENT JSON STORAGE)
# ---------------------------------------------------------------------------
DB_FILE = "users_db.json"


def load_users():
  """Loads user accounts from JSON file."""
  if not os.path.exists(DB_FILE):
    # Default initial accounts
    default_users = {"admin": "admin123", "user": "password123"}
    save_users(default_users)
    return default_users

  try:
    with open(DB_FILE, "r") as f:
      return json.load(f)
  except Exception:
    return {"admin": "admin123", "user": "password123"}


def save_users(users_dict):
  """Saves user accounts permanently to JSON file."""
  with open(DB_FILE, "w") as f:
    json.dump(users_dict, f, indent=4)


# Session state initialization
if "logged_in" not in st.session_state:
  st.session_state.logged_in = False

if "current_user" not in st.session_state:
  st.session_state.current_user = ""


def login_user(username, password):
  users_db = load_users()
  username = username.strip()

  if username in users_db and users_db[username] == password:
    st.session_state.logged_in = True
    st.session_state.current_user = username
    st.success(f"Welcome back, {username}!")
    st.rerun()
  else:
    st.error("Invalid Username or Password!")


def register_user(username, password):
  users_db = load_users()
  username = username.strip()

  if not username or not password:
    st.warning("Username and Password cannot be empty.")
  elif username in users_db:
    st.warning("Username already exists! Please choose a different one.")
  else:
    users_db[username] = password
    save_users(users_db)
    st.success("Account created and saved permanently! Please log in now.")


# 🔒 SHOW LOGIN SCREEN IF NOT LOGGED IN
if not st.session_state.logged_in:
  st.title("⚡ SkillBridge AI")
  st.subheader("Please Login or Sign Up to Access Your Career Dashboard")

  auth_col1, auth_col2, auth_col3 = st.columns([1, 1.2, 1])

  with auth_col2:
    with st.container(border=True):
      auth_tab1, auth_tab2 = st.tabs(["🔐 Login", "📝 Sign Up"])

      with auth_tab1:
        st.markdown("#### Login to Your Account")
        login_user_input = st.text_input("Username", key="login_user")
        login_pass_input = st.text_input(
            "Password", type="password", key="login_pass"
        )
        st.write("")
        if st.button("LOG IN"):
          login_user(login_user_input, login_pass_input)

      with auth_tab2:
        st.markdown("#### Create New Account")
        reg_user_input = st.text_input("Choose Username", key="reg_user")
        reg_pass_input = st.text_input(
            "Choose Password", type="password", key="reg_pass"
        )
        st.write("")
        if st.button("SIGN UP"):
          register_user(reg_user_input, reg_pass_input)

  # Stop execution here so nothing else is shown until logged in
  st.stop()

# ---------------------------------------------------------------------------
# 3. SIDEBAR LOGOUT OPTION
# ---------------------------------------------------------------------------
with st.sidebar:
  st.markdown(f"### 👤 Logged in as: `{st.session_state.current_user}`")
  if st.button("🚪 LOG OUT"):
    st.session_state.logged_in = False
    st.session_state.current_user = ""
    st.rerun()


# ---------------------------------------------------------------------------
# 4. AUTO DATASET LOAD & MODEL TRAINING
# ---------------------------------------------------------------------------
@st.cache_data
def get_dataset() -> pd.DataFrame:
  possible_paths = [
      Path("skillbridge_career_dataset.csv"),
      Path.cwd() / "skillbridge_career_dataset.csv",
  ]
  try:
    possible_paths.append(
        Path(__file__).resolve().parent / "skillbridge_career_dataset.csv"
    )
  except NameError:
    pass

  for path in possible_paths:
    if path.exists():
      return pd.read_csv(path)

  # Synthetic Dataset Fallback
  rng = np.random.default_rng(42)
  n_samples = 120
  skill_level = rng.integers(1, 11, size=n_samples)
  education_level = rng.choice([1, 2, 3], size=n_samples)
  daily_hours = rng.integers(1, 11, size=n_samples)
  hobby_category = rng.integers(0, 3, size=n_samples)

  monthly_income = (
      12000
      + (3800 * skill_level)
      + (2800 * education_level)
      + (2200 * daily_hours)
  )

  hiring_score = 0.5 * skill_level + 0.45 * daily_hours + 0.35 * education_level
  hired_prob = 1 / (1 + np.exp(-(hiring_score - 7.0)))
  hired_status = (rng.random(n_samples) < hired_prob).astype(int)

  readiness_grade = np.select(
      [skill_level < 4, skill_level < 7],
      [0, 1],
      default=2,
  )

  return pd.DataFrame({
      "Skill_Level": skill_level,
      "Education_Level": education_level,
      "Daily_Hours": daily_hours,
      "Hobby_Category": hobby_category,
      "Hired_Status": hired_status,
      "Monthly_Income": monthly_income,
      "Readiness_Grade": readiness_grade,
  })


@st.cache_data
def train_models():
  df = get_dataset()

  X_reg = df[["Skill_Level", "Education_Level", "Daily_Hours"]]
  X_all = df[
      ["Skill_Level", "Education_Level", "Daily_Hours", "Hobby_Category"]
  ]

  model_logistic = LogisticRegression().fit(X_reg, df["Hired_Status"])
  model_linear = LinearRegression().fit(X_all, df["Monthly_Income"])
  model_rf = RandomForestClassifier(random_state=42).fit(
      X_all, df["Readiness_Grade"]
  )

  return model_logistic, model_linear, model_rf


model_log, model_lin, model_rf = train_models()


def get_resource_links(skill_name: str) -> dict[str, str]:
  query = quote_plus(skill_name.strip() or "beginner guide")
  return {
      # Free Learning Hub
      "YouTube": (
          f"https://www.youtube.com/results?search_query={query}+full+course"
      ),
      "SoloLearn": f"https://www.sololearn.com/en/search?q={query}",
      "freeCodeCamp": f"https://www.freecodecamp.org/news/search/?query={query}",
      "GeeksforGeeks": f"https://www.geeksforgeeks.org/search/?gq={query}",
      "Coursera": f"https://www.coursera.org/search?query={query}",
      "Udemy": f"https://www.udemy.com/courses/search/?q={query}",
      # Jobs & Opportunities Hub
      "LinkedIn Jobs": (
          f"https://www.linkedin.com/jobs/search/?keywords={query}"
      ),
      "Indeed": f"https://www.indeed.com/jobs?q={query}",
      "Naukri": f"https://www.naukri.com/{query}-jobs",
      "Internshala": f"https://internshala.com/internships/keywords-{query}",
      "Unstop": f"https://unstop.com/opportunities?search={query}",
      "Wellfound": f"https://wellfound.com/jobs?q={query}",
      "Upwork": f"https://www.upwork.com/nx/search/jobs/?q={query}",
  }


def generate_domain_roadmap(skill_name: str):
  """Generates dynamic 90-day beginner-to-advanced roadmap tasks based on domain."""
  skill_lower = skill_name.lower()

  if any(
      k in skill_lower
      for k in ["python", "data", "analytics", "machine learning", "ai", "sql"]
  ):
    return {
        "m1": [
            f"Learn {skill_name} Core Syntax, Variables & Data Structures",
            "Master NumPy, Pandas & Data Manipulation",
            "Set up VS Code & Jupyter Notebook Environment",
        ],
        "m2": [
            "Build 1st Exploratory Data Analysis (EDA) Project",
            "Master Data Visualization (Plotly / Seaborn)",
            "Create an Automated Data Pipeline / ML Model",
        ],
        "m3": [
            "Build & Host an Interactive Dashboard (Streamlit / Tableau)",
            "Push Complete Code & Documentation to GitHub",
            "Apply to 10+ Data & AI Roles with Tailored Resume",
        ],
    }
  elif any(
      k in skill_lower
      for k in [
          "web",
          "frontend",
          "backend",
          "fullstack",
          "react",
          "node",
          "html",
      ]
  ):
    return {
        "m1": [
            "Master HTML5, CSS3, & Modern JavaScript (ES6+)",
            "Understand Git Version Control & Web Architecture",
            f"Learn Core Concepts of {skill_name}",
        ],
        "m2": [
            "Build 2 Responsive Web UI Projects",
            "Connect Frontend with Backend APIs / Databases",
            "Implement User Authentication & Database Storage",
        ],
        "m3": [
            "Deploy Live Web Application on Vercel / Render",
            "Build Custom Portfolio Site showcasing 3 Projects",
            "Pitch Freelance Clients or Apply to Developer Internships",
        ],
    }
  elif any(
      k in skill_lower
      for k in ["design", "ui", "ux", "graphic", "figma", "video"]
  ):
    return {
        "m1": [
            "Master Visual Design Principles & Color Theory",
            "Learn Industry Tools (Figma / Adobe Suite)",
            f"Recreate 3 Famous Design Layouts in {skill_name}",
        ],
        "m2": [
            "Design Full Mobile / Web UI Design System",
            "Conduct UX User Research & Wireframing",
            "Create 2 End-to-End Client Case Studies",
        ],
        "m3": [
            "Publish Interactive Case Studies on Behance / Dribbble",
            "Create Personal Portfolio & Reel",
            "Apply to Design Agencies & Pitch Freelance Gigs",
        ],
    }
  else:
    return {
        "m1": [
            f"Learn Fundamentals & Core Concepts of {skill_name}",
            "Set Up Essential Tools & Workspace",
            "Solve 10 Guided Beginner Practice Exercises",
        ],
        "m2": [
            f"Build 1st Real-World Project in {skill_name}",
            "Master Advanced Workflows & Optimization Techniques",
            "Get Project Reviewed by Industry Mentors",
        ],
        "m3": [
            "Build Proof-of-Work Portfolio showcasing 3 Projects",
            f"Optimize LinkedIn & Resume for {skill_name}",
            (
                "Apply to 10+ Target Companies & Freelance"
                " Marketplaces"
            ),
        ],
    }


# Session State for Prediction Trigger
if "predicted" not in st.session_state:
  st.session_state.predicted = False

# ---------------------------------------------------------------------------
# 5. HEADER & INPUT FORM (LOGGED-IN USER DASHBOARD)
# ---------------------------------------------------------------------------
st.title("⚡ SkillBridge AI: Universal Career & Learning Engine")
st.write(
    "Zero-to-Hero Personalized Roadmap • Market Valuation • Smart AI Resume"
    " Analyzer"
)

with st.container(border=True):
  st.markdown("### 👤 User Profile Setup / Apni Details Bharein")

  col_a, col_b = st.columns(2, gap="medium")
  with col_a:
    user_persona = st.selectbox(
        "📍 Current Professional Status",
        options=[
            "🌱 Absolute Beginner (Zero Knowledge / Siku Shuruwat Se)",
            "🎓 Student / Recent Graduate",
            "💼 Working Professional (Looking for Career Switch or Hike)",
            "💻 Freelancer / Self-Employed",
            "🔄 Returning to Workforce (Career Break)",
        ],
    )
  with col_b:
    target_skill = st.text_input(
        "🎯 Target Skill / Domain to Master",
        value="Python & Data Analytics",
        placeholder=(
            "e.g. Graphic Design, Web Development, Digital Marketing, AI Tools"
        ),
    )

  st.markdown("---")
  col1, col2, col3 = st.columns([1.2, 1, 1], gap="medium")

  with col1:
    category_idx = st.selectbox(
        "📂 Industry Field / Domain",
        options=[0, 1, 2],
        format_func=lambda x: [
            "🎨 Creative Arts, Design & Media",
            "✍️ Marketing, Business, Content & Sales",
            "💻 Technology, Coding & Data Science",
        ][x],
    )

    user_edu = st.selectbox(
        "🎓 Education Level",
        options=[1, 2, 3],
        format_func=lambda x: [
            "📜 High School / Self-Taught Learner",
            "🎓 Graduate / Bachelor's / Diploma",
            "🎓 Postgraduate / Master's Degree",
        ][x - 1],
    )

  with col2:
    user_skill = st.slider(
        "⚡ Current Expertise Level (1 = Complete Beginner, 10 = Expert)",
        min_value=1,
        max_value=10,
        value=1 if "Absolute Beginner" in user_persona else 5,
    )

    if user_skill <= 2:
      st.info("🌱 Status: Absolute Beginner (Starting from Scratch)")
    elif user_skill <= 5:
      st.warning("🟡 Status: Intermediate Learner (Knows Fundamentals)")
    else:
      st.success("🟣 Status: Proficient / Senior Specialist")

  with col3:
    user_hours = st.slider(
        "⏱️ Daily Upskilling Time (Hours/Day)",
        min_value=1,
        max_value=10,
        value=3 if user_skill <= 2 else 4,
    )

  st.write("")
  # PREDICTION BUTTON
  predict_btn = st.button("🚀 PREDICT MY MARKET POTENTIAL & GENERATE ROADMAP")

if predict_btn:
  st.session_state.predicted = True

if user_skill <= 2:
  st.success(
      "🌱 **Welcome to Step 0!** No prior experience required. This platform"
      " will guide you step-by-step from zero to expert."
  )

st.divider()

# Model Calculations
user_data_reg = pd.DataFrame([{
    "Skill_Level": user_skill,
    "Education_Level": user_edu,
    "Daily_Hours": user_hours,
}])
user_data_all = pd.DataFrame([{
    "Skill_Level": user_skill,
    "Education_Level": user_edu,
    "Daily_Hours": user_hours,
    "Hobby_Category": category_idx,
}])

hiring_prob = model_log.predict_proba(user_data_reg)[0, 1] * 100
est_salary = model_lin.predict(user_data_all)[0]
readiness_grade = int(model_rf.predict(user_data_all)[0])

readiness_map = {
    0: (
        "Foundational Stage",
        "Focus on basic concepts, guided tutorials, and introductory exercises.",
    ),
    1: (
        "Job & Project Ready",
        (
            "Suitable for junior roles, entry internships, or entry-level"
            " freelance tasks."
        ),
    ),
    2: (
        "High-Value Specialist",
        (
            "Qualified for senior roles, high-ticket clients, or major career"
            " transition."
        ),
    ),
}
r_title, r_desc = readiness_map[readiness_grade]

# ---------------------------------------------------------------------------
# 6. TABBED INTERFACE LAYOUT (PREDICTION DISPLAY)
# ---------------------------------------------------------------------------
if st.session_state.predicted:
  tab1, tab2, tab3, tab4, tab5 = st.tabs([
      "📊 Market Value Assessment",
      "🎛️ Earning Boost Simulator",
      "🗺️ Interactive 90-Day Roadmap",
      "📄 AI Resume Analyzer",
      "🌐 Free Resources & Opportunities",
  ])

  # TAB 1: DIAGNOSTIC RESULTS
  with tab1:
    st.markdown(
        "### 📊 Valuation & Opportunity Assessment for"
        f" **'{target_skill.title()}'**"
    )

    col_m1, col_m2, col_m3 = st.columns(3)

    with col_m1:
      with st.container(border=True):
        st.metric("Market Readiness Score", f"{hiring_prob:.1f}%")
        st.progress(min(100, max(0, int(hiring_prob))))

    with col_m2:
      with st.container(border=True):
        st.metric("Estimated Monthly Potential", f"₹{est_salary:,.0f}")
        st.caption("AI Projected Earning Value")

    with col_m3:
      with st.container(border=True):
        st.metric(
            "Expertise Grade Level", f"Grade {readiness_grade} · {r_title}"
        )
        st.caption(r_desc)

    st.write("")

    # Income Trajectory Graph
    st.markdown("#### 📈 Potential Earning Trajectory vs Skill Level")
    skill_range = np.arange(1, 11)
    chart_data = pd.DataFrame({
        "Skill_Level": skill_range,
        "Education_Level": [user_edu] * 10,
        "Daily_Hours": [user_hours] * 10,
        "Hobby_Category": [category_idx] * 10,
    })

    projected_incomes = model_lin.predict(chart_data)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=skill_range,
            y=projected_incomes,
            mode="lines+markers",
            name="Value Trajectory",
            line=dict(color="#38bdf8", width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[user_skill],
            y=[est_salary],
            mode="markers",
            name="Your Current Position",
            marker=dict(color="#ef4444", size=14, symbol="cross"),
        )
    )
    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Skill Level (1 = Beginner, 10 = Expert)",
        yaxis_title="Monthly Income Potential (INR)",
        height=360,
        margin=dict(l=20, r=20, t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)

  # TAB 2: SALARY BOOST SIMULATOR
  with tab2:
    st.markdown("### 🎛️ 'What-If' Effort vs Earning Boost Simulator")
    st.write(
        "See how increasing your daily effort and skill level directly boosts"
        " your potential income:"
    )

    sim_col1, sim_col2 = st.columns(2, gap="medium")

    with sim_col1:
      extra_hours = st.slider("➕ Additional Daily Practice Hours", 0, 5, 2)
      extra_skills = st.slider("➕ Targeted Skill Increase (+ Levels)", 0, 5, 2)

    new_skill = min(10, user_skill + extra_skills)
    new_hours = min(10, user_hours + extra_hours)

    sim_data = pd.DataFrame([{
        "Skill_Level": new_skill,
        "Education_Level": user_edu,
        "Daily_Hours": new_hours,
        "Hobby_Category": category_idx,
    }])

    new_salary = model_lin.predict(sim_data)[0]
    salary_diff = new_salary - est_salary

    with sim_col2:
      with st.container(border=True):
        st.markdown("#### 💡 Simulated Value Growth")
        st.metric(
            "Upgraded Monthly Potential",
            f"₹{new_salary:,.0f}",
            delta=f"+₹{salary_diff:,.0f} / month",
        )
        st.success(
            f"🔥 With **{new_hours} hours/day** practice and reaching **Level"
            f" {new_skill}**, your monthly earning potential increases by"
            f" **₹{salary_diff:,.0f}**!"
        )

  # TAB 3: DYNAMIC BEGINNER-TO-ADVANCE INTERACTIVE ROADMAP
  with tab3:
    st.markdown(
        "### 🗺️ Zero-to-Hero 90-Day Roadmap for"
        f" **'{target_skill.title()}'**"
    )
    st.caption(
        "Customized beginner-to-advanced curriculum. Mark tasks as completed"
        " to track progress!"
    )

    # Dynamic Roadmap Generation
    roadmap_tasks = generate_domain_roadmap(target_skill)

    col_t1, col_t2, col_t3 = st.columns(3)

    with col_t1:
      with st.container(border=True):
        st.markdown("#### 📅 Month 1: Core Fundamentals")
        t1 = st.checkbox(roadmap_tasks["m1"][0])
        t2 = st.checkbox(roadmap_tasks["m1"][1])
        t3 = st.checkbox(roadmap_tasks["m1"][2])

    with col_t2:
      with st.container(border=True):
        st.markdown("#### 📅 Month 2: Advanced & Real Projects")
        t4 = st.checkbox(roadmap_tasks["m2"][0])
        t5 = st.checkbox(roadmap_tasks["m2"][1])
        t6 = st.checkbox(roadmap_tasks["m2"][2])

    with col_t3:
      with st.container(border=True):
        st.markdown("#### 📅 Month 3: Portfolio & Job Readiness")
        t7 = st.checkbox(roadmap_tasks["m3"][0])
        t8 = st.checkbox(roadmap_tasks["m3"][1])
        t9 = st.checkbox(roadmap_tasks["m3"][2])

    completed_tasks = sum([t1, t2, t3, t4, t5, t6, t7, t8, t9])
    progress_pct = int((completed_tasks / 9) * 100)

    st.write("")
    st.markdown(f"**Overall Roadmap Completion Progress: {progress_pct}%**")
    st.progress(progress_pct)

    # 🎉 100% COMPLETION DISPLAY CARD
    if progress_pct == 100:
      st.balloons()
      st.write("")

      with st.container(border=True):
        st.markdown(
            f"""
                    <div style="text-align: center; padding: 10px;">
                        <h1 style="color: #4ade80; margin-bottom: 5px;">🎉 CONGRATULATIONS! 🎉</h1>
                        <h3 style="color: #f8fafc; margin-top: 0;">You Have Completed 100% of Your Roadmap!</h3>
                        <p style="color: #94a3b8; font-size: 16px;">
                            You have successfully achieved all foundational, project, and hiring milestones for <b>{target_skill}</b>.
                        </p>
                    </div>
                    """,
            unsafe_allow_html=True,
        )

        col_cert1, col_cert2 = st.columns([1.5, 1], gap="medium")

        with col_cert1:
          st.markdown("#### 🏆 Official SkillBridge AI Mastery Badge")
          st.markdown(f"""
                    * **Domain Mastered:** `{target_skill}`
                    * **Status:** `Job & Market Ready Specialist`
                    * **Projected Market Value:** `₹{est_salary:,.0f} / Month`
                    * **Completion Date:** `{datetime.now().strftime("%d %B, %Y")}`
                    """)
          st.success(
              "🌟 **You are now fully prepared to apply for job roles, client"
              " projects, and internships!**"
          )

        with col_cert2:
          st.markdown("#### 🚀 Immediate Action Steps:")
          st.markdown("""
                    1. 📄 Head over to **Tab 4 (AI Resume Analyzer)** & build your cold pitch.
                    2. 💼 Head over to **Tab 5 (Free Resources & Opportunities)** to apply on LinkedIn / Internshala.
                    3. 🤝 Reach out directly to 5 hiring managers or clients today!
                    """)

  # TAB 4: AI RESUME UPLOADER & ANALYZER
  with tab4:
    st.markdown("### 📄 AI Resume Upload & Cold Email Pitch Generator")
    st.caption(
        "Upload your resume (PDF/TXT) or paste text directly for instant"
        " feedback and cold pitch creation."
    )

    upload_col, paste_col = st.columns(2, gap="medium")

    extracted_text = ""

    with upload_col:
      with st.container(border=True):
        st.markdown("#### 📤 Upload Resume File")
        uploaded_file = st.file_uploader(
            "Choose a Resume File (PDF or TXT)",
            type=["pdf", "txt"],
            help="Upload your resume file to automatically extract content.",
        )

        if uploaded_file is not None:
          if uploaded_file.name.endswith(".pdf"):
            if HAS_PYPDF:
              reader = PdfReader(uploaded_file)
              text_list = [
                  page.extract_text()
                  for page in reader.pages
                  if page.extract_text()
              ]
              extracted_text = "\n".join(text_list)
              st.success(
                  f"✅ Successfully extracted text from '{uploaded_file.name}'!"
              )
            else:
              st.error(
                  "⚠️ 'pypdf' library is missing. Please run `pip install"
                  " pypdf` in terminal."
              )
          elif uploaded_file.name.endswith(".txt"):
            extracted_text = uploaded_file.read().decode("utf-8")
            st.success(f"✅ Successfully read '{uploaded_file.name}'!")

    with paste_col:
      with st.container(border=True):
        st.markdown("#### 📝 Or Edit / Paste Resume Text")
        user_resume_text = st.text_area(
            "Resume Content:",
            value=(
                extracted_text
                if extracted_text
                else (
                    f"I am learning {target_skill}. I have foundational"
                    " knowledge of practical tools and I am seeking entry-level"
                    " roles or internship opportunities."
                )
            ),
            height=180,
        )

    st.write("")
    analyze_btn = st.button("✨ ANALYZE RESUME & GENERATE COLD PITCH")

    if analyze_btn:
      with st.spinner("Analyzing resume content and domain compatibility..."):
        rev_col1, rev_col2 = st.columns(2)

        word_count = len(user_resume_text.split())
        has_target_skill = target_skill.lower() in user_resume_text.lower()

        with rev_col1:
          with st.container(border=True):
            st.markdown("#### 🔍 AI Critique & Feedback")

            st.write(f"📏 **Resume Word Count:** {word_count} words")
            if word_count < 50:
              st.warning(
                  "⚠️ **Length:** Resume seems too short. Add more project"
                  " details."
              )
            else:
              st.success("✅ **Length:** Good concise format.")

            if has_target_skill:
              st.success(
                  f"✅ **Keyword Match:** Mentioned '{target_skill}' clearly."
              )
            else:
              st.error(
                  "❌ **Missing Keyword:** Make sure to explicitly mention"
                  f" '{target_skill}' in your skills section!"
              )

            st.markdown(f"""
                        * **Strengths:** Clear domain intent focused on {target_skill}.
                        * **Improvement Tip:** Add 1-2 measurable outcomes (e.g., *'Built a model with 85% accuracy'* or *'Created 5 design assets'*).
                        * **Portfolio Link:** Always add a link to your GitHub, Behance, or LinkedIn profile.
                        """)

        with rev_col2:
          with st.container(border=True):
            st.markdown("#### ✉️ Optimized Cold Pitch Email")
            pitch_email = f"""Subject: Passionate {target_skill} Specialist - Application / Portfolio Inquiry

Dear Hiring Manager,

I am writing to express my strong interest in opportunities at your organization. I specialize in {target_skill} and have hands-on experience building practical projects.

Key Highlights of My Experience:
- Focused experience in {target_skill} application.
- Dedicated practice of {user_hours} hours/day to continuously upgrade my skills.

You can review my practical work and portfolio here: [Your Portfolio / GitHub Link]. I would welcome the opportunity to discuss how I can add value to your team.

Best regards,
[Your Name]"""
            st.code(pitch_email, language="text")

  # TAB 5: DEDICATED FREE RESOURCES & OPPORTUNITIES HUB
  with tab5:
    st.markdown(
        "### 🌐 Free Learning & Monetization Hub for"
        f" **'{target_skill.title()}'**"
    )
    st.write(
        "Direct curated search links across top learning platforms, job portals,"
        " and freelance marketplaces."
    )

    links = get_resource_links(target_skill)

    res_col1, res_col2 = st.columns(2, gap="medium")

    with res_col1:
      with st.container(border=True):
        st.markdown("#### 📚 Free Learning & Coding Hub")
        st.write("Top structured platforms to learn and master your domain:")
        st.markdown(
            "- ▶️ **YouTube:** [Watch Free Complete Playlists]"
             f"({links['YouTube']})"
        )
        st.markdown(
            "- 📱 **SoloLearn:** [Interactive Mobile & Web Exercises]"
             f"({links['SoloLearn']})"
        )
        st.markdown(
            "- 💻 **freeCodeCamp:** [Free Certifications & Tutorials]"
             f"({links['freeCodeCamp']})"
        )
        st.markdown(
            "- 📖 **GeeksforGeeks:** [Technical Articles & Notes]"
             f"({links['GeeksforGeeks']})"
        )
        st.markdown(
            "- 🎓 **Coursera:** [Top Rated University Courses]"
             f"({links['Coursera']})"
        )
        st.markdown(
            "- 📹 **Udemy:** [Highest Rated Masterclasses]({links['Udemy']})"
        )

    with res_col2:
      with st.container(border=True):
        st.markdown("#### 💼 Internship, Jobs & Freelance Hub")
        st.write("Apply directly to active openings and client gigs:")
        st.markdown(
            "- 💼 **LinkedIn Jobs:** [Search Entry-Level & Remote Roles]"
             f"({links['LinkedIn Jobs']})"
        )
        st.markdown(
            f"- 🔍 **Indeed:** [Search Global Job Postings]({links['Indeed']})"
        )
        st.markdown(
            "- 🇮🇳 **Naukri.com:** [India's Top Job Portal Openings]"
             f"({links['Naukri']})"
        )
        st.markdown(
            f"- 🎯 **Internshala:** [Paid Internships for {target_skill}]"
             f"({links['Internshala']})"
        )
        st.markdown(
            "- 🏆 **Unstop:** [Hackathons, Competitions & Hiring Drives]"
             f"({links['Unstop']})"
        )
        st.markdown(
            "- 🚀 **Wellfound:** [Startup Roles & Remote Positions]"
             f"({links['Wellfound']})"
        )
        st.markdown(
            "- 💻 **Upwork:** [Freelance Gigs & Contract Projects]"
             f"({links['Upwork']})"
        )
else:
  st.info(
      "👆 Please fill in your profile details above and click the **'🚀 PREDICT"
      " MY MARKET POTENTIAL & GENERATE ROADMAP'** button to view your custom"
      " analytics!"
  )