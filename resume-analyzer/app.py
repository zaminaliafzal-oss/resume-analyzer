from flask import Flask, render_template, request
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# 🔥 Large Skills Database
skills_db = [
    "python","java","c++","c","machine learning","deep learning","ai",
    "data science","data analysis","nlp","computer vision",
    "sql","mysql","mongodb","excel","power bi","tableau",
    "html","css","javascript","react","angular","node.js",
    "flask","django","fastapi","git","github",
    "aws","azure","docker","kubernetes",
    "problem solving","communication","teamwork","leadership"
]

# 🔥 Multiple Job Roles Database
jobs_db = {
    "Data Scientist": "python machine learning data analysis pandas numpy sql statistics",
    "Web Developer": "html css javascript react node.js frontend backend",
    "AI Engineer": "python ai deep learning nlp tensorflow pytorch",
    "Software Engineer": "java c++ algorithms data structures system design",
    "Cloud Engineer": "aws azure docker kubernetes devops"
}

# -------- PDF Reader --------
def extract_text(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text.lower()

# -------- Skill Extraction --------
def extract_skills(text):
    return [skill for skill in skills_db if skill in text]

# -------- Match Function --------
def calculate_match(text1, text2):
    vectorizer = TfidfVectorizer(stop_words='english')
    vectors = vectorizer.fit_transform([text1, text2])
    score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(score * 100, 2)

# -------- Routes --------
@app.route("/", methods=["GET", "POST"])
def index():
    result = {}

    if request.method == "POST":
        resume = request.files["resume"]
        job_desc = request.form["job_desc"].lower()

        resume_text = extract_text(resume)

        # Match Score
        score = calculate_match(resume_text, job_desc)

        # Skills
        resume_skills = extract_skills(resume_text)
        job_skills = extract_skills(job_desc)

        missing = list(set(job_skills) - set(resume_skills))

        # 🔥 Job Matching
        job_matches = {}
        for job, desc in jobs_db.items():
            job_matches[job] = calculate_match(resume_text, desc)

        # Sort jobs
        job_matches = dict(sorted(job_matches.items(), key=lambda x: x[1], reverse=True))

        # Suggestions
        suggestions = []
        if missing:
            suggestions.append("Learn: " + ", ".join(missing))
        if score < 50:
            suggestions.append("Improve resume wording")
        if "project" not in resume_text:
            suggestions.append("Add projects section")

        result = {
            "score": score,
            "resume_skills": resume_skills,
            "missing": missing,
            "suggestions": suggestions,
            "jobs": job_matches
        }

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=False)
