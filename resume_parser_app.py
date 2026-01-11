from dotenv import load_dotenv
import os
import streamlit as st
import json
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from langchain_core.prompts import PromptTemplate
import streamlit as st
st.write("✅ Streamlit script loaded")

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

resume_parser_prompt = PromptTemplate(
    input_variables=["resume_text"],
    template="""
You are an expert Resume Parsing AI.

TASK:
Analyze the resume text provided below and extract structured information.

RULES:
- Extract ONLY from the given resume text.
- If a field is missing, return null.
- Do NOT hallucinate or assume information.
- Normalize dates to YYYY-MM format when possible.
- Skills should be a clean list (no duplicates).

IMPORTANT:
- Output ONLY valid JSON
- Do NOT include markdown
- Do NOT include explanations
- Do NOT include trailing commas

OUTPUT FORMAT (STRICT JSON):
{{
  "personal_information": {{
    "full_name": "",
    "email": "",
    "phone": "",
    "location": "",
    "linkedin": "",
    "github": ""
  }},
  "professional_summary": "",
  "skills": [],
  "education": [],
  "work_experience": [],
  "projects": [],
  "certifications": [],
  "achievements": []
}}

RESUME TEXT:
{resume_text}
"""
)


def extract_resume_file(uploaded_file):
    temp_path = f"temp_{uploaded_file.name}"

    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    if uploaded_file.name.endswith(".pdf"):
        loader = PyPDFLoader(temp_path)
    elif uploaded_file.name.endswith(".docx"):
        loader = Docx2txtLoader(temp_path)
    elif uploaded_file.name.endswith(".txt"):
        loader = TextLoader(temp_path)
    else:
        return None

    docs = loader.load()
    os.remove(temp_path)  
    return docs

def main():
    st.set_page_config(page_title="Resume Parser", layout="centered")
    st.title("Resume Parser - LangChain")

    uploaded_file = st.file_uploader(
        "Upload Resume", type=["pdf", "docx", "txt"]
    )

    if uploaded_file:
        with st.spinner("Loading resume..."):
            docs = extract_resume_file(uploaded_file)

        if not docs:
            st.error("Unsupported file type")
            return

        text_preview = "\n\n".join(d.page_content for d in docs)

        st.subheader("Extracted Text (Preview)")
        st.text_area("Preview", text_preview, height=250)

        if st.button("Parse Resume"):
            with st.spinner("Sending to LLM..."):
                formatted_prompt = resume_parser_prompt.format(
                    resume_text=text_preview
                )

                response = llm.invoke(formatted_prompt)

                try:
                    parsed_json = json.loads(response.content)
                    st.json(parsed_json)
                except json.JSONDecodeError:
                    st.error("Model did not return valid JSON")
                    st.write(response.content)

if __name__ == "__main__":
    main()
