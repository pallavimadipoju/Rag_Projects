import os
from datetime import datetime
from threading import Lock

from fastapi import FastAPI, HTTPException
from openpyxl import Workbook, load_workbook
from pydantic import BaseModel, Field

import rag

EXCEL_FILE = "questions_log.xlsx"
excel_lock = Lock()
app = FastAPI(title="Ask About Me - Naive RAG")


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=500)


def save_to_excel(question, answer, context):
    with excel_lock:
        if os.path.exists(EXCEL_FILE):
            book = load_workbook(EXCEL_FILE)
        else:
            book = Workbook()
            book.active.append(["time", "question", "answer", "retrieved_context"])
        sheet = book.active
        sheet.append([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), question, answer, context])
        for cell in sheet[sheet.max_row]:
            cell.data_type = "s"  # store as text, never as an Excel formula
        book.save(EXCEL_FILE)


@app.post("/ask")
def ask(query: Query):
    # Save the question even if the LLM call fails
    try:
        text, results = rag.answer(query.question)
        context = "\n\n".join(chunk for chunk, _ in results)
        error = None
    except Exception as exc:
        text, results, context, error = f"ERROR: {exc}", [], "", exc

    saved = True
    try:
        save_to_excel(query.question, text, context)
    except PermissionError:
        saved = False  # the file is probably open in Excel

    if error:
        raise HTTPException(status_code=503, detail=text)
    return {
        "question": query.question,
        "answer": text,
        "sources": [{"text": c, "score": round(s, 3)} for c, s in results],
        "saved_to_excel": saved,
    }