import csv
import json
import os
import uuid
from datetime import datetime
from io import BytesIO, StringIO
from typing import Dict, List, Optional

import pymupdf as fitz  # PyMuPDF (no deprecation warning)
import qrcode
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from pydantic import BaseModel
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import auth
import db
from extractor import extract_marks_from_image

load_dotenv()
db.init_db()
auth.seed_admin_from_env()

app = FastAPI(title="MarkFlow Studio Pro v3")

UPLOAD_DIR = os.path.join("static", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

DATA_FILE = "records.json"
SETTINGS_FILE = "settings.json"


def load_json(path: str, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json(path: str, data) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


DEFAULT_SETTINGS = {
    "college_name": "State University of Technology",
    "department": "Computer Science & Engineering",
    "subject_code": "CS-302",
    "evaluator_name": "Faculty Evaluator",
    "default_max_total": 100,
    "pass_mark": 40,
    "best_of_n": 0,  # 0 = sum all questions
    "question_max": {},  # e.g. {"Q1": 10, "Q2": 10}
}

# Undo buffer scoped strictly per admin username
LAST_DELETED_BY_USER: Dict[str, Optional[dict]] = {}


def _owner_of(user: dict) -> str:
    return (user.get("username") or "").strip().lower()


def _get_records(user: dict) -> List[dict]:
    return db.load_records(_owner_of(user))


def _save_records(user: dict, records: List[dict]) -> None:
    db.save_records(_owner_of(user), records)


def _get_settings(user: dict) -> dict:
    return db.load_settings(_owner_of(user), DEFAULT_SETTINGS)


def _save_settings(user: dict, settings: dict) -> None:
    db.save_settings(_owner_of(user), settings)


def recompute(rec: dict, settings: Optional[dict] = None) -> dict:
    active_settings = settings or DEFAULT_SETTINGS
    marks = {}
    for k, v in (rec.get("marks") or {}).items():
        key = str(k).strip()
        if not key:
            continue
        marks[key] = round(float(v), 2)

    best_n = int(active_settings.get("best_of_n") or 0)
    sorted_scores = sorted(marks.values(), reverse=True)
    if best_n > 0 and len(sorted_scores) > best_n:
        calc_total = round(sum(sorted_scores[:best_n]), 2)
        best_n_applied = True
    else:
        calc_total = round(sum(marks.values()), 2)
        best_n_applied = False

    written_total = round(float(rec.get("written_total", calc_total)), 2)

    q_max = active_settings.get("question_max") or {}
    over_marked = []
    for q, score in marks.items():
        if q in q_max and float(q_max[q]) > 0 and score > float(q_max[q]):
            over_marked.append(f"{q} ({score}>{q_max[q]})")
    max_total = float(active_settings.get("default_max_total") or 0)
    if max_total > 0 and calc_total > max_total:
        over_marked.append(f"Total ({calc_total}>{max_total})")

    rec["marks"] = marks
    rec["subject_code"] = str(rec.get("subject_code") or "").strip()
    rec["subject"] = str(rec.get("subject") or "").strip()
    rec["exam_date"] = str(rec.get("exam_date") or "").strip()
    rec["session"] = str(rec.get("session") or "General").strip() or "General"
    rec["semester"] = str(rec.get("semester") or "").strip()
    rec["calculated_total"] = calc_total
    rec["written_total"] = written_total
    rec["mismatch"] = abs(calc_total - written_total) > 0.01
    rec["over_marked"] = over_marked
    rec["best_n_applied"] = best_n_applied
    rec.setdefault("anomalies", [])
    rec.setdefault("audit_log", [])
    return rec


class UpdateRecordIn(BaseModel):
    roll_no: str
    subject_code: str = ""
    subject: str = ""
    exam_date: str = ""
    session: str = "General"
    semester: str = ""
    written_total: float
    marks: Dict[str, float]


class SettingsIn(BaseModel):
    college_name: str = ""
    department: str = ""
    subject_code: str = ""
    evaluator_name: str = ""
    default_max_total: float = 100
    pass_mark: float = 40
    best_of_n: int = 0
    question_max: Dict[str, float] = {}


class LoginIn(BaseModel):
    identifier: str
    password: str


class RegisterAdminIn(BaseModel):
    username: str
    email: str
    password: str


class ForgotPasswordIn(BaseModel):
    identifier: str
    new_password: str


class ForgotUsernameIn(BaseModel):
    email: str


@app.get("/")
def serve_home():
    return FileResponse(
        "static/index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


@app.get("/manifest.json")
def serve_manifest():
    return FileResponse("static/manifest.json", media_type="application/manifest+json")


@app.get("/auth/status")
def auth_status(request: Request):
    return auth.auth_status_payload(request)


@app.post("/auth/login")
def auth_login(payload: LoginIn, request: Request, response: Response):
    user = auth.authenticate_user(request, payload.identifier, payload.password)
    auth.set_session_cookie(response, user, request)
    return {"status": "ok", "user": auth._public_user(user)}


@app.post("/auth/register")
def auth_register(payload: RegisterAdminIn, request: Request, response: Response):
    user = auth.register_admin(
        request,
        username=payload.username,
        password=payload.password,
        email=payload.email,
    )
    if auth.get_current_user(request) is None:
        auth.set_session_cookie(response, user, request)
    return {"status": "ok", "user": auth._public_user(user)}


@app.post("/auth/logout")
def auth_logout(response: Response):
    auth.clear_session_cookie(response)
    return {"status": "ok"}


@app.post("/auth/forgot-password")
def auth_forgot_password(payload: ForgotPasswordIn, request: Request):
    user = auth.reset_password(
        request,
        identifier=payload.identifier,
        new_password=payload.new_password,
    )
    return {"status": "ok", "username": user["username"]}


@app.post("/auth/forgot-username")
def auth_forgot_username(payload: ForgotUsernameIn, request: Request):
    username = auth.recover_username(request, email=payload.email)
    return {"status": "ok", "username": username}


@app.get("/auth/admins")
def auth_list_admins(_: dict = Depends(auth.require_admin)):
    return {"admins": auth.list_admins_public()}


@app.get("/media/{image_id}")
def serve_private_media(image_id: str, current_user: dict = Depends(auth.require_admin)):
    found = db.load_image(_owner_of(current_user), image_id)
    if not found:
        raise HTTPException(status_code=404, detail="Image not found.")
    img_bytes, mime_type = found
    return StreamingResponse(BytesIO(img_bytes), media_type=mime_type)


@app.get("/records")
def get_records(current_user: dict = Depends(auth.require_admin)):
    return {"records": _get_records(current_user), "settings": _get_settings(current_user)}


@app.get("/settings")
def get_settings(current_user: dict = Depends(auth.require_admin)):
    return {"settings": _get_settings(current_user)}


@app.put("/settings")
def update_settings(payload: SettingsIn, current_user: dict = Depends(auth.require_admin)):
    settings = {**DEFAULT_SETTINGS, **payload.model_dump()}
    _save_settings(current_user, settings)
    records = [recompute(r, settings) for r in _get_records(current_user)]
    _save_records(current_user, records)
    return {"status": "ok", "settings": settings, "records": records}


@app.post("/scan")
async def scan_sheet(
    file: UploadFile = File(...),
    session: str = Form("General"),
    current_user: dict = Depends(auth.require_admin),
):
    content_type = file.content_type or ""
    filename = (file.filename or "").lower()
    is_pdf = content_type == "application/pdf" or filename.endswith(".pdf")

    if not is_pdf and not content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image or PDF file.")

    raw_bytes = await file.read()
    session_override = (session or "").strip()

    pages_to_scan = []
    if is_pdf:
        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
            for i, page in enumerate(doc):
                pix = page.get_pixmap(dpi=300)
                pages_to_scan.append((pix.tobytes("png"), "image/png", ".png", f"Page {i + 1}"))
            doc.close()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to read PDF: {e}")
    else:
        ext = ".jpg"
        if "png" in content_type:
            ext = ".png"
        elif "webp" in content_type:
            ext = ".webp"
        pages_to_scan.append((raw_bytes, content_type, ext, "Image"))

    if not pages_to_scan:
        raise HTTPException(status_code=400, detail="No pages found in the uploaded file.")

    owner = _owner_of(current_user)
    user_settings = _get_settings(current_user)
    added_records = []
    last_index = -1
    any_duplicate = False
    total_dup_count = 0

    try:
        for image_bytes, mime_type, ext, page_label in pages_to_scan:
            image_url = db.save_image(owner, image_bytes, mime_type, ext)

            data = await run_in_threadpool(extract_marks_from_image, image_bytes, mime_type)
            if not data.get("session"):
                data["session"] = session_override or "General"
            if not data.get("subject_code") and user_settings.get("subject_code"):
                data["subject_code"] = user_settings.get("subject_code", "")

            data["image_url"] = image_url
            data["scanned_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            data["edited"] = False
            data = recompute(data, user_settings)

            data["audit_log"] = [
                f"{data['scanned_at']} — Initial AI scan ({page_label}, Total: {data['calculated_total']})"
            ]

            records = _get_records(current_user)
            dup_indices = [
                i for i, r in enumerate(records)
                if r.get("roll_no", "").strip().lower() == data["roll_no"].strip().lower()
                and r.get("session", "General") == data["session"]
            ]
            if dup_indices:
                any_duplicate = True
                total_dup_count += len(dup_indices)

            records.append(data)
            _save_records(current_user, records)
            added_records.append(data)
            last_index = len(records) - 1

        return {
            "status": "ok",
            "total_pages": len(added_records),
            "record": added_records[-1],
            "records": added_records,
            "index": last_index,
            "duplicate": any_duplicate,
            "duplicate_count": total_dup_count,
            "timing_ms": added_records[-1].get("timing_ms"),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.put("/records/{index}")
def update_record(index: int, payload: UpdateRecordIn, current_user: dict = Depends(auth.require_admin)):
    records = _get_records(current_user)
    user_settings = _get_settings(current_user)
    if not (0 <= index < len(records)):
        raise HTTPException(status_code=404, detail="Record not found.")
    rec = records[index]
    old_total = rec.get("calculated_total", 0)
    rec["roll_no"] = payload.roll_no.strip() or "UNKNOWN"
    rec["subject_code"] = payload.subject_code.strip()
    rec["subject"] = payload.subject.strip()
    rec["exam_date"] = payload.exam_date.strip()
    rec["session"] = payload.session.strip() or "General"
    rec["semester"] = payload.semester.strip()
    rec["written_total"] = payload.written_total
    rec["marks"] = payload.marks
    rec = recompute(rec, user_settings)
    rec["edited"] = True
    rec["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    rec.setdefault("audit_log", []).append(
        f"{rec['updated_at']} — Edited by {user_settings.get('evaluator_name', current_user['username'])} "
        f"(Total: {old_total} -> {rec['calculated_total']})"
    )
    records[index] = rec
    _save_records(current_user, records)
    return {"status": "updated", "record": rec, "index": index}


@app.delete("/delete/{index}")
def delete_record(index: int, current_user: dict = Depends(auth.require_admin)):
    owner = _owner_of(current_user)
    records = _get_records(current_user)
    if 0 <= index < len(records):
        removed = records.pop(index)
        LAST_DELETED_BY_USER[owner] = {"record": removed, "index": index}
        _save_records(current_user, records)
        return {"status": "deleted", "removed": removed}
    raise HTTPException(status_code=404, detail="Record not found.")


@app.post("/undo-delete")
def undo_delete(current_user: dict = Depends(auth.require_admin)):
    owner = _owner_of(current_user)
    last_deleted = LAST_DELETED_BY_USER.get(owner)
    if not last_deleted:
        raise HTTPException(status_code=404, detail="Nothing to undo.")
    records = _get_records(current_user)
    idx = min(last_deleted["index"], len(records))
    records.insert(idx, last_deleted["record"])
    restored = last_deleted["record"]
    LAST_DELETED_BY_USER[owner] = None
    _save_records(current_user, records)
    return {"status": "restored", "record": restored, "index": idx}


@app.post("/clear")
def clear_records(current_user: dict = Depends(auth.require_admin)):
    owner = _owner_of(current_user)
    LAST_DELETED_BY_USER[owner] = None
    _save_records(current_user, [])
    db.delete_all_images(owner)
    return {"status": "cleared"}


def filter_by_session(records: List[dict], session: str) -> List[dict]:
    if not session or session == "__ALL__":
        return records
    return [r for r in records if r.get("session", "General") == session]


@app.get("/export")
@app.get("/export/xlsx")
def export_excel(session: str = "__ALL__", current_user: dict = Depends(auth.require_admin)):
    items = filter_by_session(_get_records(current_user), session)
    wb = Workbook()
    ws = wb.active
    ws.title = "Extracted Marks"

    headers = [
        "S.No", "Register No", "Subject Code", "Subject Title",
        "Date", "Session", "Semester", "Written Total", "Calculated Total",
        "Status", "Over-Marked", "Anomalies", "Marks Breakdown"
    ]
    ws.append(headers)

    header_fill = PatternFill(start_color="047857", end_color="047857", fill_type="solid")
    header_font = Font(color="FFFFFF", bold=True, size=11)
    mismatch_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")
    ok_fill = PatternFill(start_color="D1FAE5", end_color="D1FAE5", fill_type="solid")
    thin_border = Border(
        left=Side(style="thin", color="CBD5E1"),
        right=Side(style="thin", color="CBD5E1"),
        top=Side(style="thin", color="CBD5E1"),
        bottom=Side(style="thin", color="CBD5E1"),
    )

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border = thin_border

    for idx, rec in enumerate(items, start=1):
        status = "MISMATCH" if rec.get("mismatch") else "OK"
        over = ", ".join(rec.get("over_marked") or []) or "-"
        anoms = ", ".join(rec.get("anomalies") or []) or "-"
        breakdown = ", ".join(f"{k}: {v}" for k, v in (rec.get("marks") or {}).items())
        ws.append([
            idx,
            rec.get("roll_no", ""),
            rec.get("subject_code", ""),
            rec.get("subject", ""),
            rec.get("exam_date", ""),
            rec.get("session", "General"),
            rec.get("semester", ""),
            rec.get("written_total", 0),
            rec.get("calculated_total", 0),
            status,
            over,
            anoms,
            breakdown,
        ])
        row_num = idx + 1
        row_fill = mismatch_fill if rec.get("mismatch") else ok_fill
        for col_idx in range(1, len(headers) + 1):
            c = ws.cell(row=row_num, column=col_idx)
            c.border = thin_border
            if col_idx == 10:
                c.fill = row_fill
                c.font = Font(bold=True, color="991B1B" if rec.get("mismatch") else "065F46")
                c.alignment = Alignment(horizontal="center")

    col_widths = [7, 16, 14, 24, 14, 14, 11, 13, 15, 12, 18, 26, 36]
    for i, width in enumerate(col_widths, start=1):
        ws.column_dimensions[chr(64 + i)].width = width

    buf = BytesIO()
    wb.save(buf)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=MarkFlow_Marks.xlsx"},
    )


@app.get("/export/csv")
def export_csv(session: str = "__ALL__", current_user: dict = Depends(auth.require_admin)):
    items = filter_by_session(_get_records(current_user), session)
    sio = StringIO()
    writer = csv.writer(sio)
    writer.writerow([
        "S.No", "Register No", "Subject Code", "Subject Title",
        "Date", "Session", "Semester", "Written Total", "Calculated Total",
        "Status", "Over-Marked", "Anomalies", "Marks Breakdown"
    ])
    for idx, rec in enumerate(items, start=1):
        breakdown = "; ".join(f"{k}={v}" for k, v in (rec.get("marks") or {}).items())
        over = "; ".join(rec.get("over_marked") or [])
        anoms = "; ".join(rec.get("anomalies") or [])
        writer.writerow([
            idx, rec.get("roll_no", ""),
            rec.get("subject_code", ""), rec.get("subject", ""),
            rec.get("exam_date", ""), rec.get("session", "General"),
            rec.get("semester", ""), rec.get("written_total", 0),
            rec.get("calculated_total", 0),
            "MISMATCH" if rec.get("mismatch") else "OK", over, anoms, breakdown,
        ])
    buf = BytesIO(sio.getvalue().encode("utf-8-sig"))
    return StreamingResponse(
        buf,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=MarkFlow_Marks.csv"},
    )


@app.get("/export/json")
def export_json(session: str = "__ALL__", current_user: dict = Depends(auth.require_admin)):
    items = filter_by_session(_get_records(current_user), session)
    buf = BytesIO(json.dumps(items, indent=2).encode("utf-8"))
    return StreamingResponse(
        buf,
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=MarkFlow_Marks.json"},
    )


@app.get("/export/pdf")
def export_pdf(session: str = "__ALL__", current_user: dict = Depends(auth.require_admin)):
    items = filter_by_session(_get_records(current_user), session)
    user_settings = _get_settings(current_user)
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=landscape(A4), leftMargin=20, rightMargin=20, topMargin=22, bottomMargin=22)
    styles = getSampleStyleSheet()
    college_style = ParagraphStyle("College", parent=styles["Heading1"], textColor=colors.HexColor("#064E3B"), fontSize=16, spaceAfter=2)
    dept_style = ParagraphStyle("Dept", parent=styles["Normal"], textColor=colors.HexColor("#047857"), fontSize=9.5, spaceAfter=4)
    sub_style = ParagraphStyle("Sub", parent=styles["Normal"], textColor=colors.HexColor("#4B6359"), fontSize=8, spaceAfter=10)

    elements = [
        Paragraph(user_settings.get("college_name") or "MarkFlow Studio Pro", college_style),
        Paragraph(f"{user_settings.get('department', '')} &bull; Subject: {user_settings.get('subject_code', '')} &bull; Session: {'All Sessions' if session == '__ALL__' else session}", dept_style),
        Paragraph(f"Generated on {datetime.now().strftime('%d %b %Y, %I:%M %p')} &bull; Total Records: {len(items)} &bull; Evaluator: {user_settings.get('evaluator_name', '')}", sub_style),
    ]

    data = [["#", "Reg No", "Sub Code", "Subject Title", "Date", "Sess", "Sem", "Wrt", "Calc", "Status", "Marks"]]
    for idx, rec in enumerate(items, start=1):
        breakdown = ", ".join(f"{k}:{v}" for k, v in (rec.get("marks") or {}).items())
        data.append([
            str(idx),
            rec.get("roll_no", ""),
            rec.get("subject_code", "-") or "-",
            (rec.get("subject", "-") or "-")[:22],
            rec.get("exam_date", "-") or "-",
            rec.get("session", "Gen"),
            rec.get("semester", "-") or "-",
            str(rec.get("written_total", 0)),
            str(rec.get("calculated_total", 0)),
            "MISMATCH" if rec.get("mismatch") else "OK",
            breakdown[:55],
        ])

    tbl = Table(data, colWidths=[22, 68, 56, 110, 62, 42, 34, 38, 40, 56, 270], repeatRows=1)
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#047857")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("FONTSIZE", (0, 1), (-1, -1), 7.2),
        ("ALIGN", (0, 0), (0, -1), "CENTER"),
        ("ALIGN", (5, 0), (9, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5F3")]),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for row_idx, rec in enumerate(items, start=1):
        if rec.get("mismatch"):
            style_cmds.append(("BACKGROUND", (9, row_idx), (9, row_idx), colors.HexColor("#FEE2E2")))
            style_cmds.append(("TEXTCOLOR", (9, row_idx), (9, row_idx), colors.HexColor("#991B1B")))
        else:
            style_cmds.append(("BACKGROUND", (9, row_idx), (9, row_idx), colors.HexColor("#D1FAE5")))
            style_cmds.append(("TEXTCOLOR", (9, row_idx), (9, row_idx), colors.HexColor("#065F46")))

    tbl.setStyle(TableStyle(style_cmds))
    elements.append(tbl)
    elements.append(Spacer(1, 20))
    elements.append(Paragraph(f"Verified &amp; Signed by: _________________________ ({user_settings.get('evaluator_name', 'Evaluator')})", sub_style))
    doc.build(elements)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=MarkFlow_Report.pdf"},
    )


@app.get("/export/student/{index}/pdf")
def export_student_pdf(index: int, current_user: dict = Depends(auth.require_admin)):
    records = _get_records(current_user)
    user_settings = _get_settings(current_user)
    if not (0 <= index < len(records)):
        raise HTTPException(status_code=404, detail="Record not found.")
    rec = records[index]
    buf = BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    title_s = ParagraphStyle("T", parent=styles["Heading1"], textColor=colors.HexColor("#064E3B"), fontSize=18, spaceAfter=4)
    sub_s = ParagraphStyle("S", parent=styles["Normal"], textColor=colors.HexColor("#4B6359"), fontSize=10, spaceAfter=12)

    elements = [
        Paragraph(user_settings.get("college_name") or "MarkFlow Studio Pro", title_s),
        Paragraph(f"Individual Student Mark Slip &bull; {user_settings.get('department', '')}", sub_s),
        Paragraph(f"<b>Register No:</b> {rec.get('roll_no', '')} &nbsp;&nbsp; <b>Semester:</b> {rec.get('semester', '-') or '-'}", styles["Normal"]),
        Paragraph(f"<b>Subject Code:</b> {rec.get('subject_code', '-') or '-'} &nbsp;&nbsp; <b>Subject Title:</b> {rec.get('subject', '-') or '-'}", styles["Normal"]),
        Paragraph(f"<b>Date:</b> {rec.get('exam_date', '-') or '-'} &nbsp;&nbsp; <b>Session:</b> {rec.get('session', 'General')} &nbsp;&nbsp; <b>Scanned:</b> {rec.get('scanned_at', '-')}", sub_s),
    ]

    q_data = [["Question", "Marks Awarded"]]
    for k, v in (rec.get("marks") or {}).items():
        q_data.append([str(k), str(v)])
    q_data.append(["Written Total", str(rec.get("written_total", 0))])
    q_data.append(["Calculated Total", str(rec.get("calculated_total", 0))])
    q_data.append(["Verification Status", "MISMATCH" if rec.get("mismatch") else "VERIFIED OK"])

    tbl = Table(q_data, colWidths=[240, 240])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#047857")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ALIGN", (1, 0), (1, -1), "CENTER"),
        ("BACKGROUND", (0, -3), (-1, -1), colors.HexColor("#F1F5F3")),
        ("FONTNAME", (0, -2), (-1, -1), "Helvetica-Bold"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    elements.append(tbl)

    anoms = rec.get("anomalies") or []
    if anoms:
        elements.append(Spacer(1, 10))
        elements.append(Paragraph(f"<b>Tamper / Anomaly Alerts:</b> {', '.join(anoms)}", sub_s))

    qr_payload = (
        f"MARKFLOW VERIFIED SLIP\n"
        f"Reg No: {rec.get('roll_no', '')}\n"
        f"Sub: {rec.get('subject_code', '-')}\n"
        f"Date: {rec.get('exam_date', '-')}\n"
        f"Total: {rec.get('calculated_total', 0)} (Written: {rec.get('written_total', 0)})\n"
        f"Status: {'MISMATCH' if rec.get('mismatch') else 'OK'}"
    )
    qr_img = qrcode.make(qr_payload)
    qr_buf = BytesIO()
    qr_img.save(qr_buf, format="PNG")
    qr_buf.seek(0)

    elements.append(Spacer(1, 18))
    elements.append(RLImage(qr_buf, width=95, height=95))
    elements.append(Paragraph("Scan QR to verify authentic mark summary &amp; tamper status.", sub_s))

    elements.append(Spacer(1, 18))
    elements.append(Paragraph(f"Evaluator Signature: _________________________ ({user_settings.get('evaluator_name', 'Evaluator')})", sub_s))
    doc.build(elements)
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=MarkSlip_{rec.get('roll_no', 'student')}.pdf"},
    )
