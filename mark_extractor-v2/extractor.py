import os
import json
from typing import List
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY, vertexai=False) if API_KEY else None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


class MarkItem(BaseModel):
    question: str = Field(description="Question number or label, e.g., Q1, Q2")
    score: float = Field(description="Marks awarded for this question")


class AnswerSheetSchema(BaseModel):
    roll_no: str = Field(description="Student roll number or register number")
    student_name: str = Field(default="", description="Student name if visible")
    subject: str = Field(default="", description="Subject name or code if visible")
    marks: List[MarkItem] = Field(description="List of question numbers and marks awarded")
    written_total: float = Field(description="Total marks written on the sheet")
    anomalies: List[str] = Field(
        default=[],
        description=(
            "List any visible signs of tampering, e.g., crossed-out marks, "
            "overwritten totals, correction fluid/whitener, or messy alterations"
        ),
    )


def extract_marks_from_image(image_bytes: bytes, mime_type: str = "image/jpeg") -> dict:
    if client is None:
        raise RuntimeError("GEMINI_API_KEY is not set in your .env file.")

    prompt = (
        "Extract the student's roll number, name (if visible), subject (if visible), "
        "individual question marks as a list of {question, score}, and the written total "
        "from this handwritten answer sheet image. Also inspect carefully for any anomalies "
        "such as crossed-out/scratched numbers, overwritten totals, or whitener/correction fluid, "
        "and list them in anomalies. Return strict JSON matching the schema."
    )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            prompt,
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AnswerSheetSchema,
            temperature=0.1,
        ),
    )

    parsed = json.loads(response.text)
    marks_list = parsed.get("marks") or []
    marks_dict = {
        str(item["question"]): float(item["score"])
        for item in marks_list
        if "question" in item and "score" in item
    }
    calc_total = round(sum(marks_dict.values()), 2)
    written_total = round(float(parsed.get("written_total", calc_total)), 2)

    return {
        "roll_no": parsed.get("roll_no", "UNKNOWN"),
        "student_name": parsed.get("student_name", ""),
        "subject": parsed.get("subject", ""),
        "marks": marks_dict,
        "calculated_total": calc_total,
        "written_total": written_total,
        "mismatch": abs(calc_total - written_total) > 0.01,
        "anomalies": parsed.get("anomalies") or [],
    }