MarkFlow Studio Pro — Quick Start
1. Install dependencies:
   pip install -r requirements.txt
2. Copy .env.example to .env and add your GEMINI_API_KEY.
3. Run the server:
   uvicorn main:app --host 0.0.0.0 --port 8000 --reload
4. Open on PC: http://127.0.0.1:8000
   Open on phone (same Wi-Fi/hotspot): http://<YOUR_PC_IP>:8000

Features:
- Multi-view navigation (Dashboard, Live Scanner, Records & Editor, Export Center)
- Full Mark Editor modal (edit Roll No, Name, Subject, Written Total, add/remove/edit per-question marks with live mismatch recalculation)
- Persistent local storage (records.json)
- Multi-format exports: PDF (.pdf), Excel (.xlsx), CSV (.csv), JSON (.json)
