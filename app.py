import os
import re
import json
import random
import uuid
from typing import List, Optional, Literal
from flask import Flask, render_template, request, jsonify
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from pypdf import PdfReader

app = Flask(__name__)

# Initialize Gemini client (automatically reads GEMINI_API_KEY from environment)
client = genai.Client()

# In-memory storage for uploaded PDF packet questions (use a DB/Redis for multi-worker persistence)
UPLOADED_QUESTIONS = []

# Built-in fallback/starter bank so Exact PDF mode works immediately if tested before upload
STARTER_BANK = [
    {
        "id": "sb-1",
        "source": "PDF",
        "category": "Physics",
        "difficulty": "High School",
        "tossup_type": "Short Answer",
        "tossup_question": "What is the name of the dimensionless number in fluid mechanics defined as the ratio of inertial forces to viscous forces?",
        "tossup_answer": "Reynolds number",
        "bonus_type": "Multiple Choice",
        "bonus_question": "Which of the following regimes best describes fluid flow when the Reynolds number in a pipe exceeds 4,000? W) Laminar X) Transitional Y) Turbulent Z) Stokes flow",
        "bonus_answer": "Y) Turbulent"
    },
    {
        "id": "sb-2",
        "source": "PDF",
        "category": "Biology",
        "difficulty": "High School",
        "tossup_type": "Multiple Choice",
        "tossup_question": "Which of the following organelles is primarily responsible for the synthesis of lipids and detoxification of drugs in eukaryotic cells? W) Rough endoplasmic reticulum X) Smooth endoplasmic reticulum Y) Golgi apparatus Z) Peroxisome",
        "tossup_answer": "X) Smooth endoplasmic reticulum",
        "bonus_type": "Short Answer",
        "bonus_question": "In skeletal muscle cells, what is the specialized name given to the smooth endoplasmic reticulum that stores and releases calcium ions?",
        "bonus_answer": "Sarcoplasmic reticulum"
    },
    {
        "id": "sb-3",
        "source": "PDF",
        "category": "Chemistry",
        "difficulty": "Middle School",
        "tossup_type": "Short Answer",
        "tossup_question": "What is the chemical formula for the polyatomic ion known as permanganate?",
        "tossup_answer": "MnO4- (accept MnO4 minus)",
        "bonus_type": "Multiple Choice",
        "bonus_question": "What is the oxidation state of manganese in the permanganate ion? W) +4 X) +5 Y) +6 Z) +7",
        "bonus_answer": "Z) +7"
    },
    {
        "id": "sb-4",
        "source": "PDF",
        "category": "Earth and Space",
        "difficulty": "High School",
        "tossup_type": "Short Answer",
        "tossup_question": "What is the name of the boundary between Earth's crust and mantle characterized by an abrupt increase in seismic wave velocity?",
        "tossup_answer": "Mohorovicic discontinuity (accept Moho)",
        "bonus_type": "Short Answer",
        "bonus_question": "Which type of seismic body wave cannot travel through Earth's liquid outer core?",
        "bonus_answer": "S-waves (accept Secondary waves or Shear waves)"
    },
    {
        "id": "sb-5",
        "source": "PDF",
        "category": "Mathematics",
        "difficulty": "High School",
        "tossup_type": "Short Answer",
        "tossup_question": "Evaluate the limit as x approaches 0 of (sin(5x)) / (2x).",
        "tossup_answer": "5/2 (accept 2.5)",
        "bonus_type": "Short Answer",
        "bonus_question": "What is the derivative with respect to x of ln(x^3 + 1)?",
        "bonus_answer": "(3x^2) / (x^3 + 1)"
    },
    {
        "id": "sb-6",
        "source": "PDF",
        "category": "Energy",
        "difficulty": "High School",
        "tossup_type": "Multiple Choice",
        "tossup_question": "Which of the following isotopes is most commonly used as fuel in commercial pressurized water nuclear reactors? W) Uranium-235 X) Uranium-238 Y) Thorium-232 Z) Plutonium-238",
        "tossup_answer": "W) Uranium-235",
        "bonus_type": "Short Answer",
        "bonus_question": "In a standard lithium-ion battery, which element typically serves as the intercalation host material for the anode?",
        "bonus_answer": "Carbon (accept Graphite)"
    }
]


# Pydantic Models for Structured Gemini Outputs
class QuestionPair(BaseModel):
    category: str = Field(description="Science Bowl category: Biology, Chemistry, Physics, Earth and Space, Mathematics, or Energy")
    difficulty: str = Field(description="Difficulty level: Middle School, High School, or Collegiate/National")
    tossup_type: Literal["Multiple Choice", "Short Answer"]
    tossup_question: str = Field(description="Official DOE Science Bowl style tossup question. If Multiple Choice, include W), X), Y), Z) options clearly.")
    tossup_answer: str = Field(description="Exact official answer. If Multiple Choice, include letter and text e.g., 'W) Mitosis'.")
    bonus_type: Literal["Multiple Choice", "Short Answer"]
    bonus_question: str = Field(description="Official DOE Science Bowl style bonus question related to the tossup topic.")
    bonus_answer: str = Field(description="Exact official bonus answer.")


class QuestionBatch(BaseModel):
    questions: List[QuestionPair]


class GradeResult(BaseModel):
    is_correct: bool = Field(description="True if the user's answer matches the official answer according to National Science Bowl rules (accepting phonetic equivalents, valid aliases, or just the correct option letter W/X/Y/Z for multiple choice).")
    explanation: str = Field(description="Brief 1-sentence feedback explaining why the answer is right or wrong.")


def parse_science_bowl_pdf(text: str, default_difficulty: str = "High School") -> List[dict]:
    """
    Parses standard DOE National Science Bowl PDF packet text into Tossup/Bonus pairs.
    """
    # Normalize whitespace
    clean_text = re.sub(r'\r\n|\r', '\n', text)
    
    # Pattern matching standard DOE NSB format: TOSS-UP / BONUS blocks
    tossup_pattern = re.compile(
        r'TOSS-?UP\s*\n\s*\d+\)\s*([A-Za-z\s&]+?)\s*[-–—]\s*(Multiple Choice|Short Answer)\s*(.*?)\n\s*ANSWER:\s*(.*?)(?=\n\s*(?:BONUS|TOSS-?UP|\Z))',
        re.DOTALL | re.IGNORECASE
    )
    bonus_pattern = re.compile(
        r'BONUS\s*\n\s*\d+\)\s*([A-Za-z\s&]+?)\s*[-–—]\s*(Multiple Choice|Short Answer)\s*(.*?)\n\s*ANSWER:\s*(.*?)(?=\n\s*(?:TOSS-?UP|BONUS|\Z))',
        re.DOTALL | re.IGNORECASE
    )

    tossups = tossup_pattern.findall(clean_text)
    bonuses = bonus_pattern.findall(clean_text)

    parsed_pairs = []
    for i, t in enumerate(tossups):
        cat = t[0].strip().title()
        # Normalize category names
        if "Earth" in cat:
            cat = "Earth and Space"
        elif "Math" in cat:
            cat = "Mathematics"
        elif "Bio" in cat:
            cat = "Biology"
        elif "Chem" in cat:
            cat = "Chemistry"
        elif "Phys" in cat:
            cat = "Physics"
        elif "Energy" in cat:
            cat = "Energy"

        t_type = "Multiple Choice" if "multiple" in t[1].lower() else "Short Answer"
        t_q = re.sub(r'\s+', ' ', t[2]).strip()
        t_a = re.sub(r'\s+', ' ', t[3]).strip()

        if i < len(bonuses):
            b = bonuses[i]
            b_type = "Multiple Choice" if "multiple" in b[1].lower() else "Short Answer"
            b_q = re.sub(r'\s+', ' ', b[2]).strip()
            b_a = re.sub(r'\s+', ' ', b[3]).strip()
        else:
            b_type = t_type
            b_q = f"Follow-up on {cat}: State the primary underlying principle or mechanism related to the previous question."
            b_a = t_a

        parsed_pairs.append({
            "id": f"pdf-{uuid.uuid4().hex[:8]}",
            "source": "PDF",
            "category": cat,
            "difficulty": default_difficulty,
            "tossup_type": t_type,
            "tossup_question": t_q,
            "tossup_answer": t_a,
            "bonus_type": b_type,
            "bonus_question": b_q,
            "bonus_answer": b_a
        })

    return parsed_pairs


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload_pdf", methods=["POST"])
def upload_pdf():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    difficulty = request.form.get("difficulty", "High School")
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        reader = PdfReader(file)
        full_text = ""
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                full_text += extracted + "\n"

        parsed = parse_science_bowl_pdf(full_text, default_difficulty=difficulty)
        
        # Fallback if PDF uses non-standard formatting: use Gemini to extract exact questions from PDF text
        if not parsed and len(full_text.strip()) > 50:
            prompt = f"""
            Extract up to 15 exact Science Bowl Toss-up and Bonus question pairs from the following text. 
            Preserve the exact wording of questions and answers from the text without inventing new ones.
            Text:
            {full_text[:25000]}
            """
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=QuestionBatch,
                    temperature=0.1,
                ),
            )
            data = json.loads(response.text)
            for item in data.get("questions", []):
                item["id"] = f"pdf-{uuid.uuid4().hex[:8]}"
                item["source"] = "PDF"
                parsed.append(item)

        if not parsed:
            return jsonify({"error": "Could not extract any Science Bowl questions from this PDF."}), 400

        UPLOADED_QUESTIONS.extend(parsed)
        return jsonify({
            "message": f"Successfully imported {len(parsed)} Tossup/Bonus pairs from {file.filename}.",
            "count": len(parsed),
            "total_pdf_bank": len(UPLOADED_QUESTIONS) + len(STARTER_BANK),
            "questions": parsed
        })
    except Exception as e:
        return jsonify({"error": f"Failed to parse PDF: {str(e)}"}), 500


@app.route("/api/generate_questions", methods=["POST"])
def generate_questions():
    data = request.json or {}
    topics = data.get("topics", ["Biology", "Chemistry", "Physics", "Earth and Space", "Mathematics", "Energy"])
    source_mode = data.get("source_mode", "AI")  # "AI", "PDF", "AI+PDF"
    difficulty = data.get("difficulty", "High School")
    count = min(int(data.get("count", 5)), 15)

    if not topics:
        topics = ["Biology", "Chemistry", "Physics", "Earth and Space", "Mathematics", "Energy"]

    pdf_pool = [
        q for q in (UPLOADED_QUESTIONS + STARTER_BANK)
        if any(t.lower() in q["category"].lower() for t in topics)
    ]
    if not pdf_pool:
        pdf_pool = UPLOADED_QUESTIONS + STARTER_BANK

    result_questions = []

    if source_mode == "PDF":
        selected = random.sample(pdf_pool, min(count, len(pdf_pool)))
        return jsonify({"questions": selected})

    ai_count = count if source_mode == "AI" else max(1, count // 2)
    pdf_count = 0 if source_mode == "AI" else (count - ai_count)

    if pdf_count > 0 and pdf_pool:
        result_questions.extend(random.sample(pdf_pool, min(pdf_count, len(pdf_pool))))

    # Generate remaining with Gemini
    needed_ai = count - len(result_questions)
    if needed_ai > 0:
        topics_str = ", ".join(topics)
        prompt = f"""
        Generate {needed_ai} authentic Department of Energy (DOE) National Science Bowl question pairs (each containing 1 Toss-up and 1 related Bonus).
        - Topics allowed: {topics_str}
        - Difficulty level: {difficulty}
        - Formatting rules:
          * Multiple Choice questions MUST include options formatted cleanly as: W) ... X) ... Y) ... Z) ...
          * Multiple Choice answers MUST include the letter and option text, e.g., "X) Endoplasmic reticulum".
          * Short Answer questions should have crisp, unambiguous scientific answers.
          * Match official DOE Science Bowl style, rigor, and phrasing.
        """
        try:
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=QuestionBatch,
                    temperature=0.7,
                ),
            )
            generated_data = json.loads(response.text)
            for q in generated_data.get("questions", []):
                q["id"] = f"ai-{uuid.uuid4().hex[:8]}"
                q["source"] = "AI"
                result_questions.append(q)
        except Exception as e:
            # Fallback to starter bank if API key is missing or quota fails
            if not result_questions:
                fallback = random.sample(pdf_pool, min(count, len(pdf_pool)))
                return jsonify({"questions": fallback, "warning": f"AI generation fallback used: {str(e)}"})

    random.shuffle(result_questions)
    return jsonify({"questions": result_questions})


@app.route("/api/grade_answer", methods=["POST"])
def grade_answer():
    data = request.json or {}
    question = data.get("question", "")
    official_answer = data.get("official_answer", "")
    user_answer = data.get("user_answer", "").strip()
    q_type = data.get("q_type", "Short Answer")

    if not user_answer:
        return jsonify({"is_correct": False, "explanation": "No answer submitted."})

    # Fast exact / multiple-choice letter matching
    norm_user = re.sub(r'[^a-z0-9]', '', user_answer.lower())
    norm_official = re.sub(r'[^a-z0-9]', '', official_answer.lower())

    if q_type == "Multiple Choice":
        # Check if official starts with W/X/Y/Z
        mc_match = re.match(r'^([wxyz])\)', official_answer.strip().lower())
        if mc_match:
            correct_letter = mc_match.group(1)
            correct_text = re.sub(r'^[wxyz]\)\s*', '', official_answer.strip().lower())
            norm_correct_text = re.sub(r'[^a-z0-9]', '', correct_text)
            if norm_user == correct_letter or norm_user == norm_official or (len(norm_user) > 2 and norm_user == norm_correct_text):
                return jsonify({"is_correct": True, "explanation": f"Correct! {official_answer}"})

    if norm_user == norm_official:
        return jsonify({"is_correct": True, "explanation": "Exact match!"})

    # Semantic Science Bowl judging via Gemini
    try:
        prompt = f"""
        You are an official National Science Bowl moderator/judge. Determine if the contestant's answer is acceptable.
        Rules:
        - For Multiple Choice, the contestant may say just the letter (W, X, Y, Z) or the option text. If they give the wrong letter even with right text, mark incorrect.
        - For Short Answer, accept standard scientific synonyms, minor spelling/speech-to-text phonetic errors (e.g., "bohr" vs "bore"), or equivalent chemical/mathematical forms unless specifically restricted.
        
        Question: {question}
        Official Answer: {official_answer}
        Contestant Answer: {user_answer}
        """
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GradeResult,
                temperature=0.0,
            ),
        )
        result = json.loads(response.text)
        return jsonify(result)
    except Exception:
        # Basic fallback containment check
        is_corr = (norm_official in norm_user or norm_user in norm_official) and len(norm_user) >= 3
        return jsonify({
            "is_correct": is_corr,
            "explanation": f"Official answer: {official_answer}"
        })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=True)
