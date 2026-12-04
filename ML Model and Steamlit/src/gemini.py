"""Minimal Gemini REST client (no extra dependency besides `requests`)."""
from __future__ import annotations

import requests

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiError(RuntimeError):
    pass


def chat(api_key: str, model: str, system_text: str, history: list[dict],
         temperature: float = 0.6, max_tokens: int = 1200, timeout: int = 60) -> str:
    """history: [{'role': 'user'|'assistant', 'content': str}, ...] (last item is the new user turn)."""
    if not api_key:
        raise GeminiError("Missing Gemini API key.")
    history = list(history)
    while history and history[0]["role"] != "user":  # Gemini needs the first turn to be the user's
        history.pop(0)
    payload = {
        "system_instruction": {"parts": [{"text": system_text}]},
        "contents": [{"role": "user" if m["role"] == "user" else "model",
                      "parts": [{"text": m["content"]}]} for m in history],
        "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
    }
    try:
        r = requests.post(API.format(model=model), json=payload, timeout=timeout,
                          headers={"x-goog-api-key": api_key, "Content-Type": "application/json"})
    except requests.RequestException as e:
        raise GeminiError(f"Network error: {e}") from e
    if r.status_code != 200:
        try:
            msg = r.json().get("error", {}).get("message", r.text)
        except Exception:
            msg = r.text
        raise GeminiError(f"Gemini {r.status_code}: {msg[:300]}")
    data = r.json()
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError):
        reason = data.get("promptFeedback", {}).get("blockReason") or "empty response"
        raise GeminiError(f"Gemini returned no text ({reason}).")
    return text or "…"


def build_system_prompt(dataset_summary: str, prediction_text: str | None, model_info: str) -> str:
    return (
        "You are the AI Productivity Coach inside a Streamlit analytics dashboard.\n"
        "Rules: answer in the user's language (if they write Arabic, reply in Egyptian-friendly Arabic). "
        "Be concise, practical and warm; use short bullets for plans. Ground answers in the context below. "
        "The model predicts a survey 'actual productivity score' (3–10) from habits; its recommendations are "
        "statistical associations, not guaranteed causes, and this is not medical advice. "
        "If asked something the context cannot answer, say so instead of inventing numbers.\n\n"
        f"MODEL: {model_info}\n\nDATASET SUMMARY:\n{dataset_summary}\n\n"
        f"USER'S LATEST PREDICTION:\n{prediction_text or 'No prediction has been run yet — invite the user to use the Predict page.'}"
    )
