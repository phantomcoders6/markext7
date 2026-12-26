import json
import os
import re
import time
from io import BytesIO
from typing import Dict, Any, List

from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable.")

client = genai.Client(api_key=API_KEY)

# Primary model from Render env var, plus automatic fallback models if busy
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
FALLBACK_MODELS: List[str] = [
    PRIMARY_MODEL,
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
]
# Deduplicate while preserving order
MODEL_QUEUE = list(dict.fromkeys([m for m in FALLBACK_MODELS if m]))

PROMPT = """
You are an expert university exam answer-sheet marks extractor.
Carefully inspect this scanned exam sheet image and extract ALL visible header metadata and question-wise marks.

Return ONLY valid JSON (no markdown fences, no commentary) with this exact schema:
{
  "roll_no": "Register Number or Roll Number (string, e.g. 21CS101; use UNKNOWN if not found)",
  "student_name": "Student name if visible, else empty string",
  "subject_code": "Subject/Course code if visible (e.g. CS302), else empty string",
  "subject": "Subject/Course title if visible, else empty string",
  "exam_date": "Exam date if visible (e.g. 2026-12-26 or 26/12/2026), else empty string",
  "session": "Session if visible (e.g. FN, AN, Morning, Afternoon), else empty string",
  "semester": "Semester if visible (e.g. III, IV, 5), else empty string",
  "written_total": 0,
  "marks": {
    "Q1": 0,
    "Q2": 0
  },
  "anomalies": []
}

Rules:
- Read handwritten marks carefully (distinguish 1/7, 3/8, 5/6, 0/6, decimal halves like 4.5).
- Include every question/sub-question mark that is clearly awarded in the "marks" object using clean keys (e.g. "Q1", "Q2a", "Q2b").
- "written_total" must be the total written by the evaluator on the sheet (numeric float/int). If no written total is present, sum the extracted marks.
- In "anomalies", list any suspected overwriting, crossed-out totals, blank marks, or illegible digits as short strings.
- Output strictly valid JSON only.
"""


def _parse_json_response(text: str) -> Dict[str, Any]:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Model did not return valid JSON: {cleaned[:250]}")


def _to_float(val, default: float = 0.0) -> float:
    try:
        return round(float(val), 2)
    except (TypeError, ValueError):
        return default


def _call_gemini_with_retry(image_bytes: bytes, mime_type: str) -> str:
    last_err = None
    for model_name in MODEL_QUEUE:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                        PROMPT,
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                    ),
                )
                if response and response.text:
                    return response.text
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                # Retry on high demand (503), rate limit (429), or temporary overload
                if any(k in msg for k in ("503", "429", "unavailable", "overload", "high demand", "resource_exhausted", "quota")):
                    wait = 2 * (attempt + 1)  # 2s, 4s, 6s
                    time.sleep(wait)
                    continue
                # If model name doesn't exist (404), jump straight to next fallback model
                if "404" in msg or "not found" in msg:
                    break
                raise
    raise RuntimeError(f"All Gemini models busy or failed. Last error: {last_err}")


def extract_marks_from_image(image_bytes: bytes, mime_type: str = "image/png") -> Dict[str, Any]:
    if not mime_type or not mime_type.startswith("image/"):
        try:
            with Image.open(BytesIO(image_bytes)) as im:
                fmt = (im.format or "PNG").lower()
                mime_type = f"image/{'jpeg' if fmt == 'jpg' else fmt}"
        except Exception:
            mime_type = "image/png"

    text = _call_gemini_with_retry(image_bytes, mime_type)
    raw = _parse_json_response(text)

    marks_clean: Dict[str, float] = {}
    for k, v in (raw.get("marks") or {}).items():
        key = str(k).strip()
        if key:
            marks_clean[key] = _to_float(v, 0.0)

    calc_sum = round(sum(marks_clean.values()), 2)
    written_total = _to_float(raw.get("written_total"), calc_sum)

    anomalies = raw.get("anomalies") or []
    if not isinstance(anomalies, list):
        anomalies = [str(anomalies)]

    roll_no = str(raw.get("roll_no") or "UNKNOWN").strip() or "UNKNOWN"

    return {
        "roll_no": roll_no,
        "student_name": str(raw.get("student_name") or "").strip(),
        "subject_code": str(raw.get("subject_code") or "").strip(),
        "subject": str(raw.get("subject") or "").strip(),
        "exam_date": str(raw.get("exam_date") or "").strip(),
        "session": str(raw.get("session") or "").strip(),
        "semester": str(raw.get("semester") or "").strip(),
        "written_total": written_total,
        "calculated_total": calc_sum,
        "marks": marks_clean,
        "anomalies": [str(a).strip() for a in anomalies if str(a).strip()],
    }
