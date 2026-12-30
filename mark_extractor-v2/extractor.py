import json
import os
import re
from google import genai
from google.genai import types

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

PROMPT = """
You are an expert exam answer-sheet mark extractor. Read this exact Continuous Assessment Test front page layout carefully.

### 1. Header Metadata (Top Grid)
- `roll_no`: Read the **Register Number** box digit-by-digit (12-digit number in separate boxes, e.g., `821126106001`). Do NOT confuse with "Roll No." (`26ECA01`).
- `semester`: Read the **Semester** box at the top right (e.g., `I`, `II`, `III`).
- `subject_code`: Code before `/` or `(` in **Subject Code / Subject Title** (e.g., `24CSES101`).
- `subject`: Title after the code (e.g., `Problem Solving Python Programming`).
- `exam_date`: Date from **Date/Session** (e.g., `14/12/2026`).
- `session`: `FN` or `AN` from **Date/Session**.
- IGNORE "Name of the Invigilator" and "Signature of the Invigilator".

### 2. Marks Extraction (ONLY red-ink awarded marks; ignore ticks ✓)
**Left Table — Part - A (Q1 to Q5):**
- Extract `Q1`, `Q2`, `Q3`, `Q4`, `Q5` from the `Marks` column.
- Read `part_a_total`: The number in the bottom-left **Total** box of Part-A (e.g., `10`).

**Right Table — Part - B & C (Q6, Q7, Q8):**
- Each row (`6a`, `6b`, `7a`, `7b`, `8a`, `8b`) has `(i) Marks`, `(ii) Marks`, and `Total Marks`.
- **NEVER** include the row `Total Marks` column inside `marks` (do not double-count).
- Extract sub-marks as `Q6a`, `Q7b(i)`, `Q7b(ii)`, etc. (only where a mark is written).
- Read `part_b_total`: The number at the bottom of the **Total Marks** column of Part - B & C (e.g., `26`). This is the **second-to-last** box on the bottom row — it is **NOT** the Grand Total.

### 3. Grand Total
- `grand_total_words`: Read the handwritten words inside the **Grand Total in words** box on the far right (e.g., `"Three Six"`).
- `written_total`: Read the number in the **Grand Total** box at the very bottom-right corner, directly underneath the words box (e.g., `36`). It MUST equal `part_a_total + part_b_total`.

### 4. Output Format
Return ONLY valid JSON matching this exact structure (no markdown, no explanation):
{
  "roll_no": "821126106001",
  "subject_code": "24CSES101",
  "subject": "Problem Solving Python Programming",
  "exam_date": "14/12/2026",
  "session": "FN",
  "semester": "I",
  "part_a_total": 10,
  "part_b_total": 26,
  "grand_total_words": "Three Six",
  "written_total": 36,
  "marks": {
    "Q1": 2,
    "Q2": 2,
    "Q3": 2,
    "Q4": 2,
    "Q5": 2,
    "Q6a": 15,
    "Q7b(i)": 7,
    "Q7b(ii)": 4
  },
  "anomalies": []
}
"""


def _clean_json_text(text: str) -> str:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def extract_marks_from_image(image_bytes: bytes, mime_type: str = "image/jpeg") -> dict:
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            PROMPT,
        ],
        config=types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )

    raw = _clean_json_text(response.text)
    data = json.loads(raw)

    # Defaults required by main.py
    data.setdefault("roll_no", "UNKNOWN")
    data.setdefault("subject_code", "")
    data.setdefault("subject", "")
    data.setdefault("exam_date", "")
    data.setdefault("session", "General")
    data.setdefault("semester", "")
    data.setdefault("marks", {})
    data.setdefault("anomalies", [])

    part_a = float(data.get("part_a_total") or 0)
    part_b = float(data.get("part_b_total") or 0)
    marks_sum = sum(float(v) for v in (data.get("marks") or {}).values())

    # Always lock Grand Total to Part A Total + Part B Total
    if part_a > 0 or part_b > 0:
        data["written_total"] = round(part_a + part_b, 2)
    else:
        data["written_total"] = round(float(data.get("written_total") or marks_sum), 2)

    return data
