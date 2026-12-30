import json
import os
import re
import time
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from google import genai
from google.genai import types

try:
    from PIL import Image, ImageEnhance, ImageOps
except ImportError:
    Image = None
    ImageEnhance = None
    ImageOps = None

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=API_KEY) if API_KEY else genai.Client()

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
_VERIFY_ENV = os.getenv("GEMINI_VERIFY_MODEL", "").strip()
VERIFY_MODELS: List[str] = list(
    dict.fromkeys([m for m in [_VERIFY_ENV, "gemini-3.5-flash", MODEL_NAME] if m])
)

PROMPT = """
You are an expert exam answer-sheet mark extractor specializing in difficult handwritten digits.
Carefully inspect this exam front page image and extract header metadata and awarded marks.

### 1. Header Metadata (Top Grid)
- `roll_no`: Read the **Register Number** box strictly digit-by-digit, left to right (e.g., 12 separate boxes). Do NOT confuse it with "Roll No." (short alphanumeric class roll like `26ECA01`). Register numbers are digits only; never swap `0`↔`O`, `1`↔`I`/`l`, `2`↔`Z`, `5`↔`S`, `6`↔`G`, `8`↔`B`.
- `semester`: Read the **Semester** box at the top right (Roman numeral or digit, e.g., `I`, `II`, `III`).
- `subject_code`: Code before `/` or `(` in **Subject Code / Subject Title**.
- `subject`: Subject title after the code.
- `exam_date`: Date from **Date/Session** (`DD/MM/YYYY` or as written).
- `session`: `FN` or `AN` from **Date/Session** (empty string if not visible).
- IGNORE "Name of the Invigilator", "Signature of the Invigilator", and examiner signatures.

### 2. Marks Extraction (CRITICAL — Careful Handwriting Rules)
- Extract ONLY **awarded marks** written in the `Marks` column (typically in **red ink**; if no red ink is used on this sheet format, read the examiner's handwritten marks in the marks column).
- **IGNORE** checkmark ticks (`✓`), dashes (`-`, `—`), slashes without numbers (`/`), blank cells, printed question numbers, printed maximum marks, and signatures. Do NOT mistake a slanted tick `✓` for `1` or `7`.
- **Confusable handwritten digits — zoom in and inspect stroke shape carefully:**
  - `1` vs `7` (check for top horizontal stroke or crossbar)
  - `2` vs `z` vs `7` (check bottom horizontal base)
  - `3` vs `5` vs `8` (check open vs closed loops)
  - `4` vs `9` (check open corner vs closed top loop)
  - `0` vs `6` vs `8` (check single closed loop vs tail/waist)
  - `5` vs `6` (check flat top bar vs curved loop)
- **Half / decimal marks:** Read `.5`, `½`, or `1/2` carefully as `0.5` (e.g., `1½` = `1.5`, `7½` = `7.5`).
- **Corrections / crossed-out marks:** If a mark is crossed out and replaced, read ONLY the **final clearly intended mark**, and describe the overwrite/crossing-out in `anomalies`.

**Left Table — Part - A (Q1 to Q5):**
- Extract `Q1`, `Q2`, `Q3`, `Q4`, `Q5` from the `Marks` column (only rows with written marks).
- Read `part_a_total`: The number in the bottom-left **Total** box of Part - A. Use `0` if this table/box does not exist.

**Right Table — Part - B & C (Q6, Q7, Q8):**
- Each row (`6a`, `6b`, `7a`, `7b`, `8a`, `8b`) has `(i) Marks`, `(ii) Marks`, and `Total Marks`.
- **NEVER** include the row `Total Marks` column inside `marks` when `(i)` or `(ii)` sub-marks are present (do not double-count).
- Extract sub-marks as `Q6a`, `Q6b`, `Q7a(i)`, `Q7a(ii)`, `Q7b(i)`, `Q7b(ii)`, `Q8a`, `Q8b`, etc. (only where a mark is written).
- Read `part_b_total`: The number at the bottom of the **Total Marks** column of Part - B & C. This is the **second-to-last** box on the bottom row — it is **NOT** the Grand Total. Use `0` if this table/box does not exist.

### 3. Grand Total & Self-Check
- `grand_total_words`: Read the exact handwritten words inside the **Grand Total in words** box on the far right (copy verbatim, e.g., digit-by-digit or English words; empty string if absent).
- `written_total`: Read the exact handwritten number in the **Grand Total** box at the bottom-right corner directly under the words box (do NOT guess or calculate it — transcribe what is physically written).
- `uncertain_fields`: List any field or question key whose handwriting is blurry, cramped, overwritten, faint, or genuinely ambiguous (e.g., `["Q7b(ii)", "roll_no"]`), or `[]` if every digit is completely clear.
- `anomalies`: List any visible signs of tampering, crossed-out marks, overwritten totals, correction fluid/whitener, or inconsistent handwritten totals, or `[]` if clean.

### 4. Arithmetic Double-Check Before Responding
1. Compare your `part_a_total` against the sum of `Q1`–`Q5`.
2. Compare your `part_b_total` against the sum of Part - B & C sub-marks (without row totals).
3. Compare `part_a_total + part_b_total` against `written_total` and `grand_total_words`.
4. If any check fails, visually re-read the handwritten digits in that exact box before producing the final JSON.

### 5. Output Format
Return ONLY valid JSON matching these exact keys (no markdown fences, no commentary):
{
  "roll_no": "<register number digits only>",
  "subject_code": "<subject code>",
  "subject": "<subject title>",
  "exam_date": "<date as written>",
  "session": "<FN or AN or empty>",
  "semester": "<semester>",
  "part_a_total": 0,
  "part_b_total": 0,
  "grand_total_words": "<verbatim words or empty>",
  "written_total": 0,
  "marks": {
    "<Q_key>": 0
  },
  "uncertain_fields": [],
  "anomalies": []
}
"""

VERIFY_PROMPT_TEMPLATE = """
You are performing a HIGH-PRECISION SECOND-PASS verification of handwritten exam marks.
The first scan detected these potential handwriting mistakes or inconsistencies:
{issues}

Previous extraction (treat EVERY suspicious digit as potentially misread — re-read directly from the image):
{previous_json}

Re-examine the image very carefully, box by box:
1. Check every **Register Number** box individually from left to right (digits only).
2. Inspect ONLY the examiner's awarded marks (usually red ink). Ignore ticks (`✓`), dashes (`-`), question numbers, max marks, and signatures.
3. Closely verify confusable handwritten digits:
   - `1` vs `7`, `2` vs `z` vs `7`, `3` vs `5` vs `8`, `4` vs `9`, `0` vs `6` vs `8`, `5` vs `6`.
   - Half/decimal marks (`.5`, `½`, `1/2`).
   - Any crossed-out/overwritten mark (use the final intended value and note it in `anomalies`).
4. Ensure you did NOT include any row `Total Marks` column alongside `(i)`/`(ii)` sub-marks, and did NOT miss any small `(ii)` mark.
5. Re-read `part_a_total`, `part_b_total`, `grand_total_words`, and `written_total` literally from their boxes — do NOT fabricate numbers just to force totals to match. If the examiner genuinely made an addition error on the paper, report the TRUE handwritten digits and note it in `anomalies`.

Return ONLY valid JSON with the exact same keys:
roll_no, subject_code, subject, exam_date, session, semester, part_a_total, part_b_total, grand_total_words, written_total, marks, uncertain_fields, anomalies.
"""

_DIGIT_WORDS = {
    "zero": 0, "oh": 0, "o": 0, "nil": 0, "nill": 0,
    "one": 1, "two": 2, "three": 3, "thre": 3, "four": 4, "for": 4,
    "five": 5, "fife": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "nien": 9,
}

_TEEN_WORDS = {
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}

_TENS_WORDS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "eigthy": 80, "ninety": 90,
}

_OCR_DIGIT_MAP = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0",
    "I": "1", "l": "1", "|": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5",
    "G": "6",
    "B": "8",
})


def _preprocess_image(image_bytes: bytes, mime_type: str, high_res: bool = False) -> Tuple[bytes, str]:
    """Fix EXIF rotation and gently boost readability while preserving red ink."""
    if Image is None or not image_bytes:
        return image_bytes, mime_type

    try:
        with Image.open(BytesIO(image_bytes)) as im:
            im = ImageOps.exif_transpose(im)

            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                im = bg
            elif im.mode != "RGB":
                im = im.convert("RGB")

            w, h = im.size
            max_side = max(w, h)
            if high_res:
                min_target, max_target, hard_cap, quality = 1500, 2200, 2800, 92
                down_target = 2400
            else:
                # Skip resize when already in the browser-compressed sweet spot (1000..1900px)
                min_target, max_target, hard_cap, quality = 1000, 1550, 1900, 86
                down_target = 1600

            if 0 < max_side < min_target:
                scale = min(max_target / max_side, 2.2)
                im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BILINEAR)
            elif max_side > hard_cap:
                scale = down_target / max_side
                im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.BILINEAR)

            # Mild enhancements keep faint red-ink marks crisp without blowing out paper texture
            im = ImageEnhance.Contrast(im).enhance(1.16)
            im = ImageEnhance.Color(im).enhance(1.10)
            im = ImageEnhance.Sharpness(im).enhance(1.25)

            out = BytesIO()
            # subsampling=0 (4:4:4) keeps red ink crisp; optimize=False avoids slow CPU pass on free tier
            im.save(out, format="JPEG", quality=quality, subsampling=0)
            return out.getvalue(), "image/jpeg"
    except Exception:
        return image_bytes, mime_type


def _clean_json_text(text: str) -> str:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _parse_json_response(text: str) -> Dict[str, Any]:
    cleaned = _clean_json_text(text)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        raise ValueError(f"Model did not return valid JSON: {cleaned[:250]}")


def _parse_mark_value(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return round(float(val), 2)

    s = str(val).strip()
    if not s or s.lower() in {"-", "—", "–", "ab", "absent", "na", "n/a", "nil", "none", "null", "✓", "x"}:
        return None

    # Normalize common unicode fractions (e.g. "7½", "½")
    s = s.replace("¼", " 1/4").replace("½", " 1/2").replace("¾", " 3/4").strip()
    m_mixed = re.fullmatch(r"(\d+)\s+(\d+)\s*/\s*(\d+)", s)
    if m_mixed:
        whole, num, den = float(m_mixed.group(1)), float(m_mixed.group(2)), float(m_mixed.group(3))
        if den != 0:
            return round(whole + num / den, 2)
    m_frac = re.fullmatch(r"(\d+)\s*/\s*(\d+)", s)
    if m_frac:
        num, den = float(m_frac.group(1)), float(m_frac.group(2))
        if den != 0:
            return round(num / den, 2)

    s = s.replace(",", ".")
    s = re.sub(r"[^0-9.\-]", "", s)
    if not s or s in {".", "-", "-."}:
        return None
    try:
        return round(float(s), 2)
    except ValueError:
        return None


def _words_to_number(words: str) -> Optional[float]:
    """Parse both digit-by-digit ('Three Six' -> 36) and cardinal ('Thirty Six' -> 36)."""
    if not words:
        return None
    cleaned = str(words).lower().strip()
    cleaned = re.sub(r"[-_/]", " ", cleaned)
    cleaned = re.sub(r"[^a-z0-9.\s]", " ", cleaned)
    tokens = [t for t in cleaned.split() if t not in {"only", "marks", "mark", "and", "a", "total", "grand", "rs"}]
    if not tokens:
        return None

    # Direct numeric string (e.g. "36")
    if len(tokens) == 1 and re.fullmatch(r"\d+(?:\.\d+)?", tokens[0]):
        return round(float(tokens[0]), 2)

    # Handle decimal/half markers
    frac = 0.0
    if "half" in tokens:
        frac = 0.5
        tokens = [t for t in tokens if t != "half"]
    elif "point" in tokens:
        idx = tokens.index("point")
        dec_tokens = tokens[idx + 1:]
        tokens = tokens[:idx]
        dec_digits = "".join(str(_DIGIT_WORDS[t]) for t in dec_tokens if t in _DIGIT_WORDS)
        if dec_digits:
            frac = float(f"0.{dec_digits}")
    elif "dot" in tokens:
        idx = tokens.index("dot")
        dec_tokens = tokens[idx + 1:]
        tokens = tokens[:idx]
        dec_digits = "".join(str(_DIGIT_WORDS[t]) for t in dec_tokens if t in _DIGIT_WORDS)
        if dec_digits:
            frac = float(f"0.{dec_digits}")

    if not tokens:
        return round(frac, 2) if frac > 0 else None

    # Case 1: Pure digit-by-digit sequence (e.g., "three six" -> 36, "one zero" -> 10)
    if all(t in _DIGIT_WORDS for t in tokens):
        if len(tokens) == 1:
            return round(_DIGIT_WORDS[tokens[0]] + frac, 2)
        digits_str = "".join(str(_DIGIT_WORDS[t]) for t in tokens)
        return round(int(digits_str) + frac, 2)

    # Case 2: Standard English number words (e.g., "thirty six", "one hundred twenty")
    total = 0
    current = 0
    matched_any = False
    for t in tokens:
        if t in _DIGIT_WORDS:
            current += _DIGIT_WORDS[t]
            matched_any = True
        elif t in _TEEN_WORDS:
            current += _TEEN_WORDS[t]
            matched_any = True
        elif t in _TENS_WORDS:
            current += _TENS_WORDS[t]
            matched_any = True
        elif t == "hundred":
            current = (current or 1) * 100
            matched_any = True
        elif t == "thousand":
            total += (current or 1) * 1000
            current = 0
            matched_any = True
        else:
            # Unknown word — don't falsely guess a number
            return None

    if not matched_any:
        return None
    return round(total + current + frac, 2)


def _clean_roll_no(raw_roll: Any) -> str:
    s = str(raw_roll or "").strip()
    if not s:
        return "UNKNOWN"
    compact = re.sub(r"[\s\-]+", "", s)
    if compact.upper() in {"UNKNOWN", "NA", "N/A", "NONE", "NULL"}:
        return "UNKNOWN"

    # If the roll number is predominantly numeric (Register Number style), fix classic OCR letter typos
    digit_count = sum(ch.isdigit() for ch in compact)
    if len(compact) >= 6 and digit_count / len(compact) >= 0.7:
        fixed = compact.translate(_OCR_DIGIT_MAP)
        if fixed.isdigit():
            return fixed
    return s


def _normalize_q_key(key: Any) -> str:
    k = str(key or "").strip()
    if not k:
        return ""
    k = re.sub(r"\s+", "", k)
    return k


def _split_part_sums(marks: Dict[str, float]) -> Tuple[float, float, bool, bool]:
    """Sum Part-A (Q1-Q5) and Part-B/C (Q6-Q8) marks if keys match those patterns."""
    part_a_vals: List[float] = []
    part_b_vals: List[float] = []
    for k, v in marks.items():
        m = re.match(r"^(?:Q|q)?(\d+)", k)
        if not m:
            continue
        qnum = int(m.group(1))
        if 1 <= qnum <= 5:
            part_a_vals.append(v)
        elif 6 <= qnum <= 8:
            part_b_vals.append(v)
    return (
        round(sum(part_a_vals), 2),
        round(sum(part_b_vals), 2),
        len(part_a_vals) > 0,
        len(part_b_vals) > 0,
    )


def _find_duplicate_row_keys(marks: Dict[str, float]) -> List[str]:
    """Detect row total keys (e.g., Q7b) present alongside sub-part keys (e.g., Q7b(i), Q7b(ii))."""
    dups: List[str] = []
    lower_map = {k.lower(): k for k in marks}
    for k in list(marks.keys()):
        m = re.fullmatch(r"^(q?\d+[ab])$", k, flags=re.IGNORECASE)
        if not m:
            continue
        base = m.group(1).lower()
        sub_keys = [
            orig for lk, orig in lower_map.items()
            if lk.startswith(f"{base}(") and lk.endswith(")")
        ]
        if sub_keys:
            dups.append(k)
    return dups


def _sanitize_result(raw: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str], List[str]]:
    marks_clean: Dict[str, float] = {}
    for k, v in (raw.get("marks") or {}).items():
        key = _normalize_q_key(k)
        if not key:
            continue
        parsed_v = _parse_mark_value(v)
        if parsed_v is not None:
            marks_clean[key] = parsed_v

    # Safely drop redundant row-total keys when they exactly equal the sum of their (i)/(ii) sub-parts
    for dup_key in _find_duplicate_row_keys(marks_clean):
        base = dup_key.lower()
        sub_sum = round(
            sum(v for k, v in marks_clean.items() if k.lower().startswith(f"{base}(") and k.lower().endswith(")")),
            2,
        )
        if abs(marks_clean[dup_key] - sub_sum) <= 0.01:
            del marks_clean[dup_key]

    part_a_val = _parse_mark_value(raw.get("part_a_total")) or 0.0
    part_b_val = _parse_mark_value(raw.get("part_b_total")) or 0.0
    written_raw = _parse_mark_value(raw.get("written_total"))
    marks_sum = round(sum(marks_clean.values()), 2)
    grand_words = str(raw.get("grand_total_words") or "").strip()

    if written_raw is not None:
        written_total = written_raw
    elif part_a_val > 0 or part_b_val > 0:
        written_total = round(part_a_val + part_b_val, 2)
    else:
        written_total = marks_sum

    anomalies = raw.get("anomalies") or []
    if not isinstance(anomalies, list):
        anomalies = [str(anomalies)]
    anomalies_clean = [str(a).strip() for a in anomalies if str(a).strip()]

    uncertain = raw.get("uncertain_fields") or []
    if not isinstance(uncertain, list):
        uncertain = [str(uncertain)]
    uncertain_clean = [str(u).strip() for u in uncertain if str(u).strip()]

    data: Dict[str, Any] = {
        "roll_no": _clean_roll_no(raw.get("roll_no")),
        "subject_code": str(raw.get("subject_code") or "").strip(),
        "subject": str(raw.get("subject") or "").strip(),
        "exam_date": str(raw.get("exam_date") or "").strip(),
        "session": str(raw.get("session") or "").strip(),
        "semester": str(raw.get("semester") or "").strip(),
        "part_a_total": round(part_a_val, 2),
        "part_b_total": round(part_b_val, 2),
        "grand_total_words": grand_words,
        "written_total": round(written_total, 2),
        "marks": marks_clean,
        "anomalies": anomalies_clean,
    }
    return data, uncertain_clean, _find_duplicate_row_keys(marks_clean)


def _find_consistency_issues(
    data: Dict[str, Any],
    uncertain_fields: List[str],
    remaining_dups: List[str],
) -> List[str]:
    issues: List[str] = []
    marks = data.get("marks") or {}
    marks_sum = round(sum(marks.values()), 2)
    written_total = float(data.get("written_total") or 0)
    part_a_total = float(data.get("part_a_total") or 0)
    part_b_total = float(data.get("part_b_total") or 0)
    words_raw = data.get("grand_total_words") or ""
    words_total = _words_to_number(words_raw)

    if not marks:
        issues.append("No individual question marks were extracted.")

    if any(v < 0 for v in marks.values()):
        issues.append("One or more extracted marks are negative.")

    if remaining_dups:
        issues.append(f"Possible double-counted row totals alongside sub-parts: {', '.join(remaining_dups)}.")

    if data.get("roll_no") in ("", "UNKNOWN"):
        issues.append("Register number could not be read clearly.")
    elif re.search(r"[A-Za-z]", data["roll_no"]) and sum(c.isdigit() for c in data["roll_no"]) >= 6:
        issues.append(f"Register number '{data['roll_no']}' contains unexpected letters.")

    part_a_sum, part_b_sum, has_a, has_b = _split_part_sums(marks)
    if part_a_total > 0 and has_a and abs(part_a_sum - part_a_total) > 0.01:
        issues.append(f"Part-A sum ({part_a_sum}) != part_a_total ({part_a_total}).")
    if part_b_total > 0 and has_b and abs(part_b_sum - part_b_total) > 0.01:
        issues.append(f"Part-B&C sum ({part_b_sum}) != part_b_total ({part_b_total}).")
    if (part_a_total > 0 or part_b_total > 0) and abs((part_a_total + part_b_total) - written_total) > 0.01:
        issues.append(
            f"part_a_total ({part_a_total}) + part_b_total ({part_b_total}) = "
            f"{round(part_a_total + part_b_total, 2)} != written_total ({written_total})."
        )

    if marks and abs(marks_sum - written_total) > 0.01:
        issues.append(f"Sum of extracted marks ({marks_sum}) != written_total ({written_total}).")

    if words_total is not None:
        if abs(words_total - written_total) > 0.01:
            issues.append(
                f"grand_total_words ('{words_raw}' = {words_total}) != written_total ({written_total})."
            )
        elif marks and abs(words_total - marks_sum) > 0.01:
            issues.append(
                f"grand_total_words ('{words_raw}' = {words_total}) != marks sum ({marks_sum})."
            )

    if uncertain_fields:
        issues.append(f"Uncertain handwritten fields reported: {', '.join(uncertain_fields)}.")

    return issues


def _score_result(data: Dict[str, Any], uncertain_fields: List[str], remaining_dups: List[str]) -> Tuple[int, int, int]:
    """Lower tuple is better: (hard_issue_count, total_issue_count, -num_marks)."""
    issues = _find_consistency_issues(data, uncertain_fields, remaining_dups)
    hard_issues = [
        i for i in issues
        if "Uncertain handwritten fields" not in i
    ]
    return (len(hard_issues), len(issues), -len(data.get("marks") or {}))


def _normalize_mime(mime_type: str) -> str:
    m = (mime_type or "image/jpeg").strip().lower()
    if m == "image/jpg" or m == "image/pjpeg":
        return "image/jpeg"
    if not m.startswith("image/"):
        return "image/jpeg"
    return m


# Remember at runtime if the connected Gemini model rejects media_resolution / thinking_config
_SUPPORTS_MEDIA_RES: Optional[bool] = None


def _build_config(high_res: bool = False, include_media_res: bool = True) -> types.GenerateContentConfig:
    kwargs: Dict[str, Any] = {
        "temperature": 0.0,
        "response_mime_type": "application/json",
    }
    if include_media_res and _SUPPORTS_MEDIA_RES is not False and hasattr(types, "MediaResolution"):
        if high_res and hasattr(types.MediaResolution, "MEDIA_RESOLUTION_HIGH"):
            kwargs["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_HIGH
        elif not high_res and hasattr(types.MediaResolution, "MEDIA_RESOLUTION_MEDIUM"):
            kwargs["media_resolution"] = types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
    return types.GenerateContentConfig(**kwargs)


def _call_gemini(
    image_bytes: bytes,
    mime_type: str,
    prompt: str,
    models: List[str],
    high_res: bool = False,
) -> str:
    global _SUPPORTS_MEDIA_RES
    last_err: Optional[Exception] = None
    safe_mime = _normalize_mime(mime_type)
    config = _build_config(high_res=high_res, include_media_res=True)

    for model_name in models:
        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type=safe_mime),
                        prompt,
                    ],
                    config=config,
                )
                if response and response.text:
                    if "media_resolution" in config.model_dump(exclude_none=True):
                        _SUPPORTS_MEDIA_RES = True
                    return response.text
            except Exception as e:
                last_err = e
                msg = str(e).lower()
                dumped = config.model_dump(exclude_none=True)
                is_invalid_arg = (
                    "400" in msg
                    or "invalid_argument" in msg
                    or "invalid argument" in msg
                    or "unknown name" in msg
                )
                # If any optional config param triggers 400 INVALID_ARGUMENT, strip it immediately and cache
                if is_invalid_arg and "thinking_config" in dumped:
                    dumped.pop("thinking_config", None)
                    config = types.GenerateContentConfig(**dumped)
                    continue
                if is_invalid_arg and "media_resolution" in dumped:
                    _SUPPORTS_MEDIA_RES = False
                    dumped.pop("media_resolution", None)
                    config = types.GenerateContentConfig(**dumped)
                    continue
                if any(k in msg for k in ("404", "not found", "unsupported")):
                    break
                if any(k in msg for k in ("503", "429", "unavailable", "overload", "high demand", "resource_exhausted", "quota")):
                    # Fail fast to next fallback model when multiple models exist; brief retry otherwise
                    if len(models) > 1 and model_name != models[-1]:
                        break
                    if attempt == 0:
                        time.sleep(0.8)
                        continue
                    break
                raise

    raise RuntimeError(f"Gemini extraction failed: {last_err}")


def extract_marks_from_image(image_bytes: bytes, mime_type: str = "image/jpeg") -> dict:
    t_total0 = time.perf_counter()

    # Pass 1: Fast medium-resolution, zero-thinking extraction
    t_pre0 = time.perf_counter()
    fast_bytes, fast_mime = _preprocess_image(image_bytes, mime_type, high_res=False)
    preprocess_ms = round((time.perf_counter() - t_pre0) * 1000)

    t_p10 = time.perf_counter()
    pass1_text = _call_gemini(fast_bytes, fast_mime, PROMPT, [MODEL_NAME], high_res=False)
    pass1_ms = round((time.perf_counter() - t_p10) * 1000)

    pass1_raw = _parse_json_response(pass1_text)
    best_data, best_uncertain, best_dups = _sanitize_result(pass1_raw)
    all_issues = _find_consistency_issues(best_data, best_uncertain, best_dups)
    # Only trigger Pass 2 on real math/total/roll-number/double-count errors (saves free-tier time & quota)
    hard_issues = [i for i in all_issues if "Uncertain handwritten fields" not in i]

    pass2_ms = 0
    pass2_triggered = False

    if hard_issues:
        pass2_triggered = True
        t_p20 = time.perf_counter()
        try:
            hi_bytes, hi_mime = _preprocess_image(image_bytes, mime_type, high_res=True)
            verify_prompt = VERIFY_PROMPT_TEMPLATE.format(
                issues="\n".join(f"- {issue}" for issue in hard_issues),
                previous_json=json.dumps(best_data, indent=2),
            )
            pass2_text = _call_gemini(hi_bytes, hi_mime, verify_prompt, VERIFY_MODELS, high_res=True)
            pass2_raw = _parse_json_response(pass2_text)
            cand_data, cand_uncertain, cand_dups = _sanitize_result(pass2_raw)
            if _score_result(cand_data, cand_uncertain, cand_dups) < _score_result(best_data, best_uncertain, best_dups):
                best_data, best_uncertain, best_dups = cand_data, cand_uncertain, cand_dups
        except Exception:
            # Keep Pass 1 result if verification call is temporarily unavailable
            pass
        pass2_ms = round((time.perf_counter() - t_p20) * 1000)

    # Record any remaining discrepancy clearly so evaluators catch true errors
    final_issues = _find_consistency_issues(best_data, best_uncertain, best_dups)
    existing_lower = {a.lower() for a in best_data["anomalies"]}
    for issue in final_issues:
        note = f"Needs review: {issue}"
        if note.lower() not in existing_lower:
            best_data["anomalies"].append(note)

    # Clean default required by main.py
    if not best_data.get("session"):
        best_data["session"] = "General"

    best_data["timing_ms"] = {
        "preprocess_ms": preprocess_ms,
        "pass1_ms": pass1_ms,
        "pass2_ms": pass2_ms,
        "total_ms": round((time.perf_counter() - t_total0) * 1000),
        "pass2_triggered": pass2_triggered,
    }
    return best_data
