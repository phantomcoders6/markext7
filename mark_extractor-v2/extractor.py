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
- `roll_no`: Read the **Register Number** box digit-by-digit (12-digit number in separate boxes, e.g., `821126106001`). Do NOT confuse this with "Roll No." (`26ECA01`).
- `semester`: Read the **Semester** box at the top right (e.g., `I`, `II`, `III`).
- `subject_code`: Code before the `/` or `(` in **Subject Code / Subject Title** (e.g., `24CSES101`).
- `subject`: Title after the code (e.g., `Problem Solving Python Programming`).
- `exam_date`: Date from **Date/Session** (e.g., `14/12/2026`).
- `session`: `FN` or `AN` from **Date/Session**.
- IGNORE "Name of the Invigilator" and "Signature of the Invigilator".

### 2. Marks Extraction (CRITICAL — Follow Exact Grid)
The marks table is split into TWO sections. Extract ONLY the awarded marks (usually in **red ink**). Ignore checkmark ticks (✓).

**Left Table — Part - A (Questions 1 to 5):**
- Extract keys `Q1`, `Q2`, `Q3`, `Q4`, `Q5` from the `Marks` column.
- Note the Part-A `Total` at the bottom left (e.g., `10`) to verify: Q1 + Q2 + Q3 + Q4 + Q5 = Part-A Total.

**Right Table — Part - B & C (Questions 6, 7, 8 with choices `a` or `b`):**
- Each row (`6a`, `6b`, `7a`, `7b`, `8a`, `8b`) has columns: `(i) Marks`, `(ii) Marks`, and `Total Marks`.
- **DO NOT DOUBLE-COUNT** the row `Total Marks` column alongside `(i)` and `(ii)`.
- Extract individual sub-marks using these keys ONLY if a mark is written:
  - e.g., `Q6a` (if only (i) or a single total is written), or `Q6a(i)` and `Q6a(ii)` if both sub-parts have marks.
  - Same for `Q7a`, `Q7b`, `Q8a`, `Q8b` (e.g., `Q7b(i): 7`, `Q7b(ii): 4`).
- Note the Part-B & C `Total` at the bottom right (e.g., `26`) to verify: sum of Part-B & C marks = Part-B & C Total.

### 3. Grand Total & Self-Verification
- `written_total`: Read the number in the **Grand Total** box at the bottom right (e.g., `36`).
- Cross-check it against **Grand Total in words** (e.g., "Three Six" = 36) AND against `Part-A Total + Part-B & C Total` (e.g., 10 + 26 = 36).
- Before outputting, sum all values in your `marks` dictionary. If your sum does not match `written_total`, re-examine the red handwritten digits (watch out for `2` vs `z`, `1` vs `7`, `4` vs `9`, `0` vs `6`) and check if you missed a `(ii)` sub-part mark or accidentally included a row subtotal.

### 4. Output Format
Return ONLY valid JSON matching this exact structure (no markdown, no explanation):
{
  "roll_no": "821126106001",
  "subject_code": "24CSES101",
  "subject": "Problem Solving Python Programming",
  "exam_date": "14/12/2026",
  "session": "FN",
  "semester": "I",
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

    # Ensure required defaults exist for main.py
    data.setdefault("roll_no", "UNKNOWN")
    data.setdefault("subject_code", "")
    data.setdefault("subject", "")
    data.setdefault("exam_date", "")
    data.setdefault("session", "General")
    data.setdefault("semester", "")
    data.setdefault("written_total", 0)
    data.setdefault("marks", {})
    data.setdefault("anomalies", [])
    return data
