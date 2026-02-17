# playground/document_query/document_query_routes.py

import uuid
from flask import Blueprint, render_template, request, current_app, session

document_query_bp = Blueprint('document_query_bp', __name__, template_folder='templates')
_DOC_CONTEXT_CACHE = {}


@document_query_bp.route("/playground/document-query", methods=["GET", "POST"])
def document_query():
    answer = error = None
    uploaded_filenames = []
    question_value = ""

    cache_key = session.get("document_query_cache_key")
    if not cache_key:
        cache_key = str(uuid.uuid4())
        session["document_query_cache_key"] = cache_key

    if request.method == "POST":
        # Lazy import so base app can start without document parsing deps.
        try:
            from .document_query_app import extract_documents, answer_question
        except Exception as exc:
            error = (
                "Document query dependencies are not installed. "
                f"Import error: {exc}"
            )
            return render_template(
                "playground/document_query.html",
                answer=None,
                error=error,
                uploaded_filenames=uploaded_filenames,
                question_value=question_value,
            )

        if request.form.get("clear_documents") == "1":
            _DOC_CONTEXT_CACHE.pop(cache_key, None)
        else:
            uploaded_files = [f for f in request.files.getlist("documents") if getattr(f, "filename", "")]
            question = request.form.get("question", "").strip()
            question_value = question

            # If new files are uploaded, replace the cached document context.
            if uploaded_files:
                current_app.logger.info(f"📥 Extracting {len(uploaded_files)} uploaded file(s)")
                extracted = extract_documents(uploaded_files, logger=current_app.logger)
                if extracted.get("error"):
                    error = extracted.get("error")
                    uploaded_filenames = extracted.get("filenames", [])
                else:
                    _DOC_CONTEXT_CACHE[cache_key] = {
                        "combined_text": extracted.get("combined_text", ""),
                        "filenames": extracted.get("filenames", []),
                    }
                    uploaded_filenames = extracted.get("filenames", [])

            cached = _DOC_CONTEXT_CACHE.get(cache_key)
            if cached:
                uploaded_filenames = cached.get("filenames", uploaded_filenames)

            if not question:
                if not error:
                    error = "Please enter a question."
            elif not cached:
                if not error:
                    error = "Please upload at least one document before asking a question."
            else:
                current_app.logger.info(
                    f"🧠 Answering question with {len(cached.get('filenames', []))} cached file(s)"
                )
                result = answer_question(
                    question=question,
                    combined_text=cached.get("combined_text", ""),
                    logger=current_app.logger,
                )
                answer = result.get("answer")
                error = result.get("error")
    else:
        cached = _DOC_CONTEXT_CACHE.get(cache_key)
        if cached:
            uploaded_filenames = cached.get("filenames", [])

    return render_template(
        "playground/document_query.html",
        answer=answer,
        error=error,
        uploaded_filenames=uploaded_filenames,
        question_value=question_value,
    )
