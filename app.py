import streamlit as st
import fitz  # PyMuPDF
import nltk
import pandas as pd
import numpy as np
import re
import string
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# NLTK Downloads
# -----------------------------
nltk.download('punkt')
nltk.download('stopwords')

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="AI Resume Screening System",
    layout="wide"
)

# -----------------------------
# Skills Database
# -----------------------------
SKILLS_DB = [
    "python",
    "java",
    "c++",
    "sql",
    "html",
    "css",
    "javascript",
    "react",
    "machine learning",
    "deep learning",
    "nlp",
    "data analysis",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "streamlit",
    "power bi",
    "excel",
    "mysql"
]

# -----------------------------
# Extract Text from PDF
# -----------------------------
def extract_text_from_pdf(pdf_file):
    text = ""

    try:
        doc = fitz.open(stream=pdf_file.read(), filetype="pdf")

        for page in doc:
            text += page.get_text("text")

    except Exception as e:
        st.error(f"Error reading PDF: {e}")

    return text


# -----------------------------
# Text Preprocessing
# -----------------------------
def preprocess_text(text):

    text = text.lower()

    text = re.sub(f"[{string.punctuation}]", " ", text)

    text = re.sub(r"\s+", " ", text)

    tokens = word_tokenize(text)

    stop_words = set(stopwords.words("english"))

    tokens = [word for word in tokens if word not in stop_words]

    cleaned_text = " ".join(tokens)

    return cleaned_text


# -----------------------------
# Extract Skills
# -----------------------------
def extract_skills(text):

    text = text.lower()

    found_skills = []

    for skill in SKILLS_DB:

        if skill.lower() in text:
            found_skills.append(skill)

    return list(set(found_skills))


# -----------------------------
# Extract Email
# -----------------------------
def extract_email(text):

    email_pattern = r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"

    emails = re.findall(email_pattern, text)

    if emails:
        return emails[0]

    return "Not Found"


# -----------------------------
# Extract Phone Number
# -----------------------------
def extract_phone(text):

    phone_pattern = r"\+?\d[\d\s\-]{8,15}"

    phones = re.findall(phone_pattern, text)

    if phones:
        return phones[0]

    return "Not Found"


# -----------------------------
# ATS Score Calculation
# -----------------------------
def calculate_similarity(resume, job_desc):

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform([resume, job_desc])

    similarity = cosine_similarity(
        tfidf_matrix[0:1],
        tfidf_matrix[1:2]
    )[0][0]

    return round(similarity * 100, 2)


# -----------------------------
# Recommendation Function
# -----------------------------
def get_recommendation(score):

    if score >= 80:
        return "✅ Highly Recommended"

    elif score >= 60:
        return "👍 Recommended"

    else:
        return "⚠️ Needs Improvement"


# -----------------------------
# Streamlit App
# -----------------------------
def main():

    st.title("AI-Powered ATS Resume Screening System")

    st.write("Upload resumes and compare them with job description.")

    # -----------------------------
    # Job Description Input
    # -----------------------------
    st.subheader("Enter Job Description")

    job_description = st.text_area(
        "Paste Job Description Here",
        height=200
    )

    # -----------------------------
    # Resume Upload
    # -----------------------------
    uploaded_files = st.file_uploader(
        "Upload Resume PDFs",
        type=["pdf"],
        accept_multiple_files=True
    )

    # -----------------------------
    # Process Button
    # -----------------------------
    if st.button("Analyze Resumes"):

        if not job_description:
            st.warning("Please enter job description.")
            return

        if not uploaded_files:
            st.warning("Please upload at least one resume.")
            return

        results = []

        processed_job_desc = preprocess_text(job_description)

        job_skills = extract_skills(job_description)

        # -----------------------------
        # Process Each Resume
        # -----------------------------
        for file in uploaded_files:

            resume_text = extract_text_from_pdf(file)

            processed_resume = preprocess_text(resume_text)

            similarity_score = calculate_similarity(
                processed_resume,
                processed_job_desc
            )

            resume_skills = extract_skills(resume_text)

            missing_skills = list(
                set(job_skills) - set(resume_skills)
            )

            email = extract_email(resume_text)

            phone = extract_phone(resume_text)

            recommendation = get_recommendation(similarity_score)

            results.append({
                "Resume Name": file.name,
                "ATS Score": similarity_score,
                "Email": email,
                "Phone": phone,
                "Skills": ", ".join(resume_skills),
                "Missing Skills": ", ".join(missing_skills),
                "Recommendation": recommendation
            })

        # -----------------------------
        # Create DataFrame
        # -----------------------------
        results_df = pd.DataFrame(results)

        results_df = results_df.sort_values(
            by="ATS Score",
            ascending=False
        )

        # -----------------------------
        # Display Results
        # -----------------------------
        st.subheader("Resume Ranking Results")

        st.dataframe(results_df)

        # -----------------------------
        # Download CSV
        # -----------------------------
        csv = results_df.to_csv(index=False)

        st.download_button(
            label="Download Results CSV",
            data=csv,
            file_name="resume_screening_results.csv",
            mime="text/csv"
        )

        # -----------------------------
        # Top Candidate
        # -----------------------------
        top_candidate = results_df.iloc[0]

        st.success(
            f"Top Candidate: {top_candidate['Resume Name']} "
            f"with ATS Score {top_candidate['ATS Score']}%"
        )

        # -----------------------------
        # Visualization
        # -----------------------------
        st.subheader("ATS Score Visualization")

        fig, ax = plt.subplots(figsize=(10, 5))

        ax.bar(
            results_df["Resume Name"],
            results_df["ATS Score"]
        )

        ax.set_xlabel("Resume")

        ax.set_ylabel("ATS Score")

        ax.set_title("Resume ATS Scores")

        plt.xticks(rotation=45)

        st.pyplot(fig)

        # -----------------------------
        # Detailed Resume Analysis
        # -----------------------------
        st.subheader("Detailed Analysis")

        for index, row in results_df.iterrows():

            with st.expander(f"{row['Resume Name']}"):

                st.write(f"### ATS Score: {row['ATS Score']}%")

                st.write(f"### Recommendation: {row['Recommendation']}")

                st.write(f"### Email: {row['Email']}")

                st.write(f"### Phone: {row['Phone']}")

                st.write(f"### Extracted Skills:")
                st.write(row["Skills"])

                st.write(f"### Missing Skills:")
                st.write(row["Missing Skills"])


# -----------------------------
# Run App
# -----------------------------
if __name__ == "__main__":
    main()