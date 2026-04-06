"""
gemini_review.py  —  Book Review Generator  (v2 — quota-safe)
─────────────────────────────────────────────────────────────
Generates book reviews using the Google Gemini API.

Key fixes over v1:
  - Auto-retry with exponential backoff on 429 (up to 3 attempts)
  - Model fallback chain: tries multiple models automatically if one
    is quota-limited  (flash-lite → flash → 1.5-flash → 1.5-pro)
  - Shorter prompt to reduce token usage
  - Configurable retry delay and max attempts
  - Better error messages that explain free-tier limits clearly

Free tier limits (as of 2025):
  gemini-2.0-flash-lite  : 30 RPM  ← most generous, try this first
  gemini-2.0-flash       : 15 RPM
  gemini-1.5-flash       : 15 RPM
  gemini-1.5-pro         :  2 RPM  ← most conservative

Requirements:
    pip install google-generativeai python-dotenv

API Key:
    Set GEMINI_API_KEY in .env  OR  paste in Streamlit sidebar.
    Get a free key at: https://aistudio.google.com/app/apikey
─────────────────────────────────────────────────────────────
"""

import os
import re
import time
import textwrap

# ── Load .env if available ────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ─────────────────────────────────────────────────────────────
#  MODEL FALLBACK CHAIN
#  Ordered from most-quota-friendly to most-capable.
#  gemini_generate() tries each in order until one succeeds.
# ─────────────────────────────────────────────────────────────

MODEL_FALLBACK_CHAIN = [
    "gemini-2.0-flash-lite",   # 30 RPM free — try first
    "gemini-2.0-flash",        # 15 RPM free
    "gemini-1.5-flash",        # 15 RPM free
    "gemini-1.5-flash-8b",     # 15 RPM free — smaller/faster
    "gemini-1.5-pro",          # 2 RPM free  — last resort
]

DEFAULT_GEMINI_MODEL = "gemini-2.0-flash-lite"   # safest for free tier

# ── Retry settings ────────────────────────────────────────────
MAX_RETRIES   = 3     # attempts per model before moving to next
RETRY_DELAY   = 6     # seconds between retries (exponential: 6, 12, 24)

# ─────────────────────────────────────────────────────────────
#  PROMPT BUILDING
# ─────────────────────────────────────────────────────────────

_TONE_GUIDE = {
    "Positive": "enthusiastic and warm — highlight what makes it special",
    "Neutral":  "balanced and objective — acknowledge both strengths and weaknesses",
    "Negative": "honest and critical — point out specific disappointments clearly",
}

_STYLE_GUIDE = {
    "casual":       "conversational, like a friend recommending a book",
    "professional": "structured and clear, like a magazine review",
    "literary":     "rich and analytical, with vivid language",
}

_REC_PHRASE = {
    "Yes":   "clearly recommend this book",
    "No":    "do NOT recommend this book",
    "Maybe": "would only recommend it to specific readers",
}


def _build_prompt(book_name: str,
                  sentiment: str,
                  rating: int,
                  recommendation: str,
                  description: str,
                  max_words: int,
                  style: str) -> str:
    """Build a compact, effective prompt for Gemini."""

    tone   = _TONE_GUIDE.get(sentiment, _TONE_GUIDE["Neutral"])
    style_ = _STYLE_GUIDE.get(style, _STYLE_GUIDE["casual"])
    rec    = _REC_PHRASE.get(recommendation, "have mixed feelings about recommending")

    desc_line = (
        f"\nBook description: {description.strip()}"
        if description and description.strip() else ""
    )

    # Compact prompt — fewer tokens = lower quota consumption
    return textwrap.dedent(f"""
        Write a book review for "{book_name}".{desc_line}
        Rating: {rating}/5 stars. Sentiment: {sentiment}. You {rec}.

        Tone: {tone}.
        Style: {style_}.

        Rules (follow strictly):
        - Exactly ~{max_words} words
        - No heading, no "Review:" prefix, no bullet points
        - No markdown formatting
        - Start directly with the review text (not with "I")
        - Single paragraph or 2 short paragraphs
        - Reflect the {sentiment.lower()} sentiment throughout
    """).strip()


# ─────────────────────────────────────────────────────────────
#  OUTPUT CLEANING
# ─────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    """Strip markdown artefacts and fix spacing."""
    text = re.sub(r"^\s*#+\s.*\n?", "", text)          # headings
    text = re.sub(r"^\s*\*\*[^*]+\*\*\s*\n?", "", text) # bold title
    text = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text) # inline bold/italic
    text = re.sub(r"^(Book\s+)?Review:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    text = text.strip()
    if text:
        text = text[0].upper() + text[1:]
    return text


# ─────────────────────────────────────────────────────────────
#  QUOTA ERROR DETECTION
# ─────────────────────────────────────────────────────────────

def _is_quota_error(err_str: str) -> bool:
    """Return True if the error is a rate-limit / quota error."""
    indicators = [
        "429", "quota", "RESOURCE_EXHAUSTED",
        "rate limit", "too many requests", "TooManyRequests",
        "per_minute", "rpm", "limit exceeded",
    ]
    lower = err_str.lower()
    return any(ind.lower() in lower for ind in indicators)


def _is_auth_error(err_str: str) -> bool:
    return any(k in err_str for k in [
        "API_KEY_INVALID", "API key not valid",
        "invalid api key", "UNAUTHENTICATED",
    ])


def _is_safety_error(err_str: str) -> bool:
    return "SAFETY" in err_str or "safety" in err_str.lower()


# ─────────────────────────────────────────────────────────────
#  SINGLE MODEL CALL  (with retry)
# ─────────────────────────────────────────────────────────────

def _call_model(genai,
                model_name: str,
                prompt: str,
                max_retries: int = MAX_RETRIES,
                retry_delay: int = RETRY_DELAY) -> tuple[str, str | None]:
    """
    Try to call one specific Gemini model with exponential backoff.

    Returns (review_text, error_or_None).
    If the error is a quota error, returns ("", "QUOTA") as a signal
    to the caller to try the next model in the fallback chain.
    """
    generation_config = genai.GenerationConfig(
        temperature=0.8,
        top_p=0.92,
        top_k=40,
        max_output_tokens=400,   # ~100 words is well within this
        candidate_count=1,
    )

    for attempt in range(1, max_retries + 1):
        try:
            model    = genai.GenerativeModel(model_name)
            response = model.generate_content(
                prompt,
                generation_config=generation_config,
            )
            text = _clean(response.text)
            if text:
                return text, None
            return "", "Model returned empty response."

        except Exception as e:
            err = str(e)

            # Auth errors — no point retrying any model
            if _is_auth_error(err):
                return "", "AUTH_ERROR"

            # Safety block — no point retrying
            if _is_safety_error(err):
                return "", "SAFETY_ERROR"

            # Quota error — signal caller to try next model
            if _is_quota_error(err):
                if attempt < max_retries:
                    wait = retry_delay * (2 ** (attempt - 1))  # 6, 12, 24 s
                    time.sleep(wait)
                else:
                    return "", "QUOTA"   # special sentinel

            else:
                # Unknown error — retry with backoff
                if attempt < max_retries:
                    time.sleep(retry_delay)
                else:
                    return "", f"API error with {model_name}: {err}"

    return "", f"Failed after {max_retries} attempts with {model_name}."


# ─────────────────────────────────────────────────────────────
#  MAIN PUBLIC FUNCTION
# ─────────────────────────────────────────────────────────────

def gemini_generate(book_name:      str,
                    sentiment:      str   = "Positive",
                    rating:         int   = 5,
                    recommendation: str   = "Yes",
                    description:    str   = "",
                    max_words:      int   = 100,
                    style:          str   = "casual",
                    api_key:        str   = "",
                    model_name:     str   = DEFAULT_GEMINI_MODEL,
                    use_fallback:   bool  = True
                    ) -> tuple[str, str | None]:
    """
    Generate a book review using Gemini API with automatic
    quota handling and model fallback.

    Parameters
    ----------
    book_name      : Book title
    sentiment      : "Positive" | "Neutral" | "Negative"
    rating         : 1–5
    recommendation : "Yes" | "No" | "Maybe"
    description    : Optional book description (enriches Gemini prompt)
    max_words      : Target word count (~30–200)
    style          : "casual" | "professional" | "literary"
    api_key        : Gemini API key (falls back to env GEMINI_API_KEY)
    model_name     : Starting Gemini model
    use_fallback   : If True, automatically try other models on quota error

    Returns
    -------
    (review_text, error_message)
      Success → (non-empty string, None)
      Failure → ("",             error description)
    """

    # ── Resolve API key ───────────────────────────────────────
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return "", (
            "Gemini API key not provided.\n"
            "Enter it in the sidebar, or set GEMINI_API_KEY in a .env file.\n"
            "Get a free key at: https://aistudio.google.com/app/apikey"
        )

    # ── Import SDK ────────────────────────────────────────────
    try:
        import google.generativeai as genai
    except ImportError:
        return "", (
            "google-generativeai is not installed.\n"
            "Run:  pip install google-generativeai"
        )

    # ── Configure ─────────────────────────────────────────────
    try:
        genai.configure(api_key=key)
    except Exception as e:
        return "", f"Failed to configure Gemini: {e}"

    # ── Build prompt ──────────────────────────────────────────
    prompt = _build_prompt(
        book_name=book_name,
        sentiment=sentiment,
        rating=rating,
        recommendation=recommendation,
        description=description,
        max_words=max_words,
        style=style,
    )

    # ── Build fallback chain starting from requested model ────
    if use_fallback:
        # Put the requested model first, then the rest of the chain
        chain = [model_name] + [
            m for m in MODEL_FALLBACK_CHAIN if m != model_name
        ]
    else:
        chain = [model_name]

    # ── Try each model in chain ───────────────────────────────
    last_error = "Unknown error."
    tried      = []

    for current_model in chain:
        tried.append(current_model)
        review, err = _call_model(genai, current_model, prompt)

        if err is None:
            # Success
            return review, None

        if err == "AUTH_ERROR":
            return "", (
                "Invalid Gemini API key.\n"
                "Check your key at: https://aistudio.google.com/app/apikey"
            )

        if err == "SAFETY_ERROR":
            return "", (
                "Gemini blocked this request for safety reasons.\n"
                "Try changing the book title or description."
            )

        if err == "QUOTA" and use_fallback:
            # Try next model in chain
            last_error = err
            continue

        # Any other error — stop and report
        return "", err

    # ── All models exhausted ──────────────────────────────────
    models_tried = ", ".join(tried)
    return "", (
        f"All Gemini models hit quota limits ({models_tried}).\n\n"
        f"**Why this happens on free tier:**\n"
        f"- Free tier has per-minute rate limits (RPM), not just daily limits\n"
        f"- Even 1–2 rapid requests can trigger a 429 error\n\n"
        f"**Quick fixes:**\n"
        f"1. Wait 60 seconds and try again\n"
        f"2. Use the LSTM engine instead (no quota, runs locally)\n"
        f"3. Upgrade to Gemini API paid tier for higher limits\n"
        f"4. Get a second free API key from a different Google account"
    )


# ─────────────────────────────────────────────────────────────
#  HELPER: check which models are currently available
# ─────────────────────────────────────────────────────────────

def list_available_models(api_key: str = "") -> list[str]:
    """
    Return a list of generative models available with this API key.
    Useful for debugging quota issues.
    """
    key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return []
    try:
        import google.generativeai as genai
        genai.configure(api_key=key)
        models = [
            m.name.replace("models/", "")
            for m in genai.list_models()
            if "generateContent" in m.supported_generation_methods
        ]
        return sorted(models)
    except Exception:
        return []


# ─────────────────────────────────────────────────────────────
#  CLI DEMO
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  GEMINI BOOK REVIEW GENERATOR  v2 — Demo")
    print("  (with auto-retry + model fallback)")
    print("=" * 60)

    api_key = os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        print("\n⚠  GEMINI_API_KEY not set.")
        print("   Windows : set GEMINI_API_KEY=AIza...")
        print("   Mac/Linux: export GEMINI_API_KEY=AIza...")
        exit(1)

    # Show available models
    print("\n🔍 Checking available models…")
    available = list_available_models(api_key)
    if available:
        print(f"   Available: {', '.join(available[:5])}{'…' if len(available)>5 else ''}")

    test_cases = [
        dict(book_name="Atomic Habits",   sentiment="Positive",
             rating=5, recommendation="Yes",  style="casual",       max_words=80),
        dict(book_name="The Great Gatsby", sentiment="Neutral",
             rating=3, recommendation="Maybe", style="literary",    max_words=80),
    ]

    for i, tc in enumerate(test_cases, 1):
        print(f"\n── Test {i} {'─'*46}")
        print(f"   Book  : {tc['book_name']}")
        print(f"   Tone  : {tc['sentiment']}  |  {tc['rating']}/5  |  Rec: {tc['recommendation']}")
        print(f"   Style : {tc['style']}")
        print(f"   Generating (with fallback)…\n")

        review, error = gemini_generate(
            book_name=tc["book_name"],
            sentiment=tc["sentiment"],
            rating=tc["rating"],
            recommendation=tc["recommendation"],
            max_words=tc["max_words"],
            style=tc["style"],
            api_key=api_key,
            use_fallback=True,
        )

        if error:
            print(f"   ❌ {error}")
        else:
            words = review.split()
            lines, line = [], []
            for w in words:
                line.append(w)
                if sum(len(x)+1 for x in line) > 65:
                    lines.append(" ".join(line[:-1]))
                    line = [line[-1]]
            if line:
                lines.append(" ".join(line))
            print(f"   Review ({len(words)} words):")
            for ln in lines:
                print(f"   {ln}")

    print("\n" + "=" * 60)
    print("Run:  streamlit run app.py")