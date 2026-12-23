import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from pypdf import PdfReader
from google import genai

app = FastAPI(title="My PDF RAG Bot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

DOCS_DIR = Path("docs")

def load_docs_text() -> str:
    texts = []
    if DOCS_DIR.exists():
        for pdf_path in sorted(DOCS_DIR.glob("*.pdf")):
            reader = PdfReader(str(pdf_path))
            pages = [p.extract_text() or "" for p in reader.pages]
            texts.append(f"[{pdf_path.name}]\n" + "\n".join(pages))
    return "\n\n".join(texts)[:25000]

KB_TEXT = load_docs_text()

class AskRequest(BaseModel):
    question: str
    k: int = 4

@app.get("/health")
def health():
    return {"status": "ok", "docs_loaded": bool(KB_TEXT)}

@app.post("/ask")
def ask(req: AskRequest):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return {"answer": "Server မှာ GEMINI_API_KEY မသတ်မှတ်ရသေးပါ။"}

    client = genai.Client(api_key=api_key)
    prompt = (
        "အောက်ပါ PDF အချက်အလက်များကို အခြေခံပြီး မေးခွန်းကို ရှင်းလင်းစွာ ဖြေပါ။ "
        "အချက်အလက်ထဲမှာ မပါရင် မသိကြောင်း ဖြေပါ။\n\n"
        f"PDF CONTEXT:\n{KB_TEXT}\n\n"
        f"QUESTION:\n{req.question}"
    )
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    return {"answer": resp.text or "အဖြေမထွက်ပါ။"}
