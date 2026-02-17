# playground/resume_scanner/resume_scanner_routes.py
from __future__ import annotations

import json
import traceback
from flask import Blueprint, render_template, request, current_app, jsonify
from werkzeug.datastructures import FileStorage
from typing import Optional, Tuple, Any

resume_scanner_bp = Blueprint('resume_scanner_bp', __name__, template_folder='templates')


def _is_ajax_request(req) -> bool:
    return req.is_json or req.headers.get("X-Requested-With") == "XMLHttpRequest"


def _get_file_size(fs: Optional[FileStorage]) -> int:
    try:
        if not fs:
            return 0
        stream = getattr(fs, "stream", None)
        if stream and hasattr(stream, "seek") and hasattr(stream, "tell"):
            pos = stream.tell()
            stream.seek(0, 2)
            size = stream.tell()
            stream.seek(pos)
            return size
        # fallback to reading (may consume stream) — avoid unless needed
        if hasattr(fs, "read"):
            b = fs.read()
            # restore if possible
            try:
                fs.stream.seek(0)
            except Exception:
                pass
            return len(b or b"")
    except Exception:
        current_app.logger.debug("Could not determine uploaded file size", exc_info=True)
    return 0


@resume_scanner_bp.route("/playground/resume-scanner", methods=["GET", "POST"])
def resume_scanner():
    """
    Renders the resume scanner page (GET) and handles form/API submissions (POST).

    This route ensures:
    - Uploaded filenames are detected and passed to the template as `resume_filename` and `jd_filename`.
    - JD source label ('Uploaded File' or 'Pasted Text') is passed as `jd_source_label`.
    - suggestions is always a non-empty string before rendering.
    """
    result = None
    error = None
    resume_filename = None
    jd_filename = None
    jd_source_label = "Unknown"

    if request.method == "POST":
        # Lazy import to keep app boot light; resume scanner deps are heavy.
        try:
            from .resume_scanner_app import analyze_resume
        except Exception:
            try:
                from resume_scanner_app import analyze_resume  # type: ignore
            except Exception as exc:
                error = (
                    "Resume scanner dependencies are not installed. "
                    f"Import error: {exc}"
                )
                if _is_ajax_request(request):
                    return jsonify(result=None, error=error)
                return render_template(
                    "playground/resume_scanner.html",
                    result=None,
                    error=error,
                    resume_filename=resume_filename,
                    jd_filename=jd_filename,
                    jd_source_label=jd_source_label
                )

        # --- Accept many common field names ---
        resume_file = (
            request.files.get("resume")
            or request.files.get("file")
            or request.files.get("cv")
            or request.files.get("candidate_resume")
        )

        jd_file = (
            request.files.get("jd_file")
            or request.files.get("jd")
            or request.files.get("job_description_file")
            or request.files.get("job_file")
            or request.files.get("jobdesc_file")
        )

        # JD text aliases (form fields)
        jd_text_input = (
            (request.form.get("jd_text_input")
             or request.form.get("jd_text")
             or request.form.get("jd")
             or request.form.get("job_description_text")
             or request.form.get("job_description")
             or "")
        )
        jd_text_input = jd_text_input.strip() if isinstance(jd_text_input, str) else ""

        # Checkbox / toggle for GenAI
        use_genai = False
        if request.form:
            use_genai = request.form.get("use_genai") in ["on", "true", "True", "1"]

        # JSON body support
        resume_text_direct = None
        jd_text_direct = None
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            resume_text_direct = payload.get("resume_text") or payload.get("resumeText")
            jd_text_direct = payload.get("jd_text") or payload.get("jdText") or payload.get("job_description_text")
            if "use_genai" in payload:
                use_genai = bool(payload["use_genai"])

        # Determine presence
        has_resume = bool(resume_file) or bool(resume_text_direct)
        has_jd = bool(jd_file) or bool(jd_text_input) or bool(jd_text_direct)

        # Debug logs
        current_app.logger.debug(
            "Resume scanner POST keys: form_keys=%s files_keys=%s is_json=%s",
            list(request.form.keys()), list(request.files.keys()), request.is_json
        )

        # Attach filenames for showing in template (if available)
        if resume_file and getattr(resume_file, "filename", None):
            resume_filename = getattr(resume_file, "filename")
        if jd_file and getattr(jd_file, "filename", None):
            jd_filename = getattr(jd_file, "filename")

        # Decide JD source label (priority: direct JSON text > form text > uploaded file)
        if resume_text_direct:
            resume_source_label = "Pasted Text"
        else:
            resume_source_label = "Uploaded File" if resume_file else "Unknown"

        if jd_text_direct:
            jd_source_label = "Pasted Text"
        elif jd_text_input:
            jd_source_label = "Pasted Text"
        elif jd_file:
            jd_source_label = "Uploaded File"
        else:
            jd_source_label = "Unknown"

        current_app.logger.debug("Derived: has_resume=%s has_jd=%s resume_filename=%s jd_filename=%s use_genai=%s",
                                 has_resume, has_jd, resume_filename, jd_filename, use_genai)

        if not has_resume or not has_jd:
            error = "Please provide a resume (file or text) and either a JD file or JD text."
            current_app.logger.warning("Validation failed: has_resume=%s has_jd=%s", has_resume, has_jd)
            if _is_ajax_request(request):
                return jsonify(result=None, error=error)
            return render_template("playground/resume_scanner.html", result=None, error=error,
                                   resume_filename=resume_filename, jd_filename=jd_filename,
                                   jd_source_label=jd_source_label)

        # Prefer direct text if available, otherwise pass file objects
        final_resume_input = resume_text_direct if resume_text_direct else resume_file
        final_jd_input = jd_text_direct if jd_text_direct else (jd_text_input if jd_text_input else jd_file)

        current_app.logger.info(
            "📥 Analyzing resume | resume_source=%s | jd_source=%s | use_genai=%s",
            "text" if isinstance(final_resume_input, str) else "file",
            "text" if isinstance(final_jd_input, str) else "file",
            use_genai,
        )

        try:
            result = analyze_resume(
                resume_file=final_resume_input,
                jd_file=final_jd_input if not isinstance(final_jd_input, str) else None,
                jd_text_input=final_jd_input if isinstance(final_jd_input, str) else None,
                use_genai=use_genai
            )

            # Ensure result shape
            if isinstance(result, dict) and "error" in result:
                error = result["error"]
                result = None
            else:
                # ensure suggestions is a non-empty string for the template
                if isinstance(result, dict):
                    suggestions = result.get("suggestions")
                    if not suggestions or not isinstance(suggestions, str) or len(suggestions.strip()) == 0:
                        # safe fallback message
                        fallback = "No suggestions available. Please try again or enable GenAI. (Fallback suggestions not found.)"
                        current_app.logger.debug("Empty suggestions from analyze_resume; applying fallback.")
                        result["suggestions"] = fallback

        except Exception as e:
            current_app.logger.error("❌ Resume scanner failed: %s\n%s", e, traceback.format_exc())
            error = "Something went wrong while analyzing the resume."
            result = None

        # If AJAX/JSON request, return JSON (include filename and source labels)
        if _is_ajax_request(request):
            payload = {"result": result, "error": error, "resume_filename": resume_filename,
                       "jd_filename": jd_filename, "jd_source_label": jd_source_label}
            return jsonify(payload)

    # For GET or final render, pass filenames and source label to template
    return render_template(
        "playground/resume_scanner.html",
        result=result,
        error=error,
        resume_filename=resume_filename,
        jd_filename=jd_filename,
        jd_source_label=jd_source_label
    )
