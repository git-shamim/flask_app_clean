from .utils.document_reader import extract_text
from .utils.groq_llm import ask_groq_llm

def extract_documents(files, logger=None):
    combined_text = ""
    filenames = []

    for file in files:
        try:
            text = extract_text(file)
            combined_text += f"\n{text}"
            filenames.append(file.filename)
            if logger: logger.info(f"📄 Extracted from {file.filename}")
        except Exception as e:
            if logger: logger.error(f"❌ Failed to extract from {file.filename}: {e}")

    if not combined_text.strip():
        return {
            "error": "⚠️ None of the uploaded files contain readable text.",
            "filenames": filenames,
            "combined_text": "",
        }

    return {
        "error": None,
        "filenames": filenames,
        "combined_text": combined_text,
    }


def answer_question(question, combined_text, logger=None):
    if not (combined_text or "").strip():
        return {
            "error": "No document context available. Upload documents first."
        }

    try:
        if logger: logger.info("🧠 Invoking Groq API...")
        response = ask_groq_llm(question, combined_text[:15000])
        return {
            "answer": response,
        }
    except Exception as e:
        if logger: logger.error(f"❌ Groq API call failed: {e}")
        return {
            "error": "Sorry, the GenAI model could not process your request.",
        }


def process_document_query(files, question, logger=None):
    extracted = extract_documents(files, logger=logger)
    if extracted.get("error"):
        return {
            "error": extracted.get("error"),
            "filenames": extracted.get("filenames", []),
        }

    answered = answer_question(question, extracted.get("combined_text", ""), logger=logger)
    return {
        "answer": answered.get("answer"),
        "error": answered.get("error"),
        "filenames": extracted.get("filenames", []),
        "combined_text": extracted.get("combined_text", ""),
    }
