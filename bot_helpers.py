"""
Runtime helpers for the template bot: environment validation, startup/result
banners, and suppression of noisy upstream warnings.

Kept separate from main.py so that file can focus on the bot's forecasting
logic. main_with_no_framework.py keeps its own inline copies on purpose --
it's meant to be a single-file reference implementation.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
import warnings
from typing import Any, Sequence

import dotenv


# Placeholder values shipped in .env.template. If a real env var still equals
# one of these the user forgot to replace it; we'd rather fail loudly here than
# inside the SDK three layers down.
_PLACEHOLDER_ENV_VALUES = {
    "1234567890",
    "REPLACE_ME",
    "your-token-here",
    "your-api-key-here",
}


def _is_real_env(name: str) -> bool:
    val = os.getenv(name)
    return bool(val and val.strip() and val.strip() not in _PLACEHOLDER_ENV_VALUES)


def load_and_normalize_env(repo_dir: Path | None = None) -> None:
    """Carga .env local (y fallback del workspace Wonka) y normaliza alias de Gemini/Metaculus."""
    base_dir = repo_dir or Path(__file__).resolve().parent
    local_env = base_dir / ".env"
    if local_env.is_file():
        dotenv.load_dotenv(local_env, override=False)

    # Fallback local en monorepo Wonka (inofensivo en GitHub Actions donde no existe)
    workspace_env = base_dir.parent.parent / ".env"
    if workspace_env.is_file():
        dotenv.load_dotenv(workspace_env, override=False)

    # Alias configurados por el Director -> variables estándar del SDK / LiteLLM
    if not _is_real_env("METACULUS_TOKEN") and _is_real_env("METACULUS_BOT_1_API_KEY"):
        os.environ["METACULUS_TOKEN"] = os.environ["METACULUS_BOT_1_API_KEY"].strip()

    if not _is_real_env("GEMINI_API_KEY") and _is_real_env("GEMINI_METACULUS_BOT_1_API_KEY"):
        os.environ["GEMINI_API_KEY"] = os.environ["GEMINI_METACULUS_BOT_1_API_KEY"].strip()


def build_llm_config() -> dict[str, Any] | None:
    """Devuelve configuración de modelos Gemini vía LiteLLM cuando GEMINI_API_KEY está activa.

    Si no hay GEMINI_API_KEY, devuelve None para que forecasting-tools use sus defaults.
    """
    if not _is_real_env("GEMINI_API_KEY"):
        return None

    from forecasting_tools import GeneralLlm

    default_model = os.getenv("GEMINI_DEFAULT_MODEL", "gemini/gemini-3.5-flash-lite").strip()
    fast_model = os.getenv("GEMINI_FAST_MODEL", "gemini/gemini-3.5-flash-lite").strip()

    # Si hay AskNews configurado lo aprovechamos; si no, Gemini Flash hace research + oracle_enrichment
    has_asknews = _is_real_env("ASKNEWS_CLIENT_ID") and _is_real_env("ASKNEWS_SECRET")
    researcher: Any = (
        "asknews/news-summaries"
        if has_asknews
        else GeneralLlm(model=fast_model, timeout=60, allowed_tries=4)
    )

    return {
        "default": GeneralLlm(
            model=default_model,
            timeout=90,
            allowed_tries=4,
        ),
        "researcher": researcher,
        "summarizer": GeneralLlm(model=fast_model, timeout=60, allowed_tries=4),
        "parser": GeneralLlm(model=fast_model, timeout=60, allowed_tries=4),
    }


def silence_noisy_dependencies() -> None:
    """
    Quiet warnings from transitive deps that fire on import and confuse new
    users. Must be called *before* importing forecasting_tools.
    """
    warnings.filterwarnings(
        "ignore", message=r".*does not support cost tracking.*"
    )
    logging.getLogger("forecasting_tools.ai_models.model_tracker").setLevel(
        logging.ERROR
    )
    # Streamlit installs its own logger hierarchy; suppress via its own API.
    try:
        from streamlit.logger import set_log_level

        set_log_level("error")
    except ImportError:
        pass
    # LiteLLM is verbose at INFO; its WARNING level is enough for us.
    litellm_logger = logging.getLogger("LiteLLM")
    litellm_logger.setLevel(logging.WARNING)
    litellm_logger.propagate = False


def check_environment(strict: bool = True) -> None:
    """
    Verify METACULUS_TOKEN and at least one LLM key are set. On failure with
    strict=True, exits the process with a non-zero status.
    """
    problems: list[str] = []

    if not _is_real_env("METACULUS_TOKEN"):
        problems.append(
            "METACULUS_TOKEN is missing or still a placeholder. "
            "Get one at https://www.metaculus.com/futureeval/participate/"
        )

    has_llm_key = any(
        _is_real_env(k)
        for k in (
            "GEMINI_API_KEY",
            "OPENROUTER_API_KEY",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
        )
    )
    if not has_llm_key:
        problems.append(
            "No LLM key set. Set GEMINI_API_KEY (or GEMINI_METACULUS_BOT_1_API_KEY), "
            "OPENROUTER_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY."
        )

    if problems:
        print("❌  Setup problems:")
        for p in problems:
            print(f"    • {p}")
        if strict:
            sys.exit(1)


def print_startup_banner(run_mode: str, will_publish: bool) -> None:
    publish = "publish=yes" if will_publish else "publish=no (dry run)"
    print(f"🤖  Running mode={run_mode}, {publish}\n")


def print_run_summary_banner(
    forecast_reports: Sequence[Any],
    will_publish: bool,
    tournament_url: str | None = None,
) -> None:
    """
    End-of-run summary printed via print() (not logger) so it survives log
    filtering. Shows count, per-question URLs, and any failure tracebacks.
    If tournament_url is given, it's included as a footer link.
    """
    # Lazy import so this module is usable in contexts where forecasting_tools
    # isn't installed (e.g. unit tests of the banner format).
    from forecasting_tools import ForecastReport

    valid = [r for r in forecast_reports if isinstance(r, ForecastReport)]
    exceptions = [r for r in forecast_reports if isinstance(r, BaseException)]
    banner = "=" * 80

    print()
    print(banner)

    if not forecast_reports:
        print("ℹ️   No new questions to forecast on this run.")
        print(banner)
        print()
        return

    if valid and not exceptions:
        verb = "submitted" if will_publish else "produced (dry run)"
        print(f"🎉  Bot {verb} {len(valid)} forecast(s).")
    elif valid and exceptions:
        print(
            f"⚠️   Partial — {len(valid)} succeeded, {len(exceptions)} failed."
        )
    else:
        print(f"❌  All {len(exceptions)} attempt(s) failed.")

    if valid:
        print()
        for r in valid:
            note = f"  (with {len(r.errors)} minor error(s))" if r.errors else ""
            print(f"  ✅ {r.question.page_url}{note}")
        if will_publish and tournament_url:
            print(f"\n  Tournament: {tournament_url}")

    if exceptions:
        print()
        for exc in exceptions:
            msg = str(exc)
            if len(msg) > 200:
                msg = msg[:200] + "..."
            print(f"  ❌ {type(exc).__name__}: {msg}")

    print(banner)
    print()


def _extract_last_forecast_ts(question: Any) -> float:
    """Devuelve el timestamp del último pronóstico propio (0.0 si no existe)."""
    api_json = getattr(question, "api_json", None)
    if not isinstance(api_json, dict):
        return 0.0
    q_data = api_json.get("question")
    if not isinstance(q_data, dict):
        return 0.0
    my_forecasts = q_data.get("my_forecasts")
    if not isinstance(my_forecasts, dict):
        return 0.0
    latest = my_forecasts.get("latest")
    if not isinstance(latest, dict):
        return 0.0
    ts = latest.get("start_time")
    return float(ts) if isinstance(ts, (int, float)) else 0.0


def select_cup_questions(questions: Sequence[Any], max_per_run: int) -> list[Any]:
    """Prioriza preguntas nuevas de la Cup y luego las más antiguas por actualizar."""
    ordered = sorted(
        questions,
        key=lambda q: (
            1 if getattr(q, "already_forecasted", False) else 0,
            _extract_last_forecast_ts(q),
        ),
    )
    if max_per_run > 0:
        return ordered[:max_per_run]
    return ordered


def should_fail_run(forecast_reports: Sequence[Any]) -> bool:
    """Solo falla el job si fallaron TODOS los intentos (no por un error parcial)."""
    if not forecast_reports:
        return False
    has_exception = any(isinstance(r, BaseException) for r in forecast_reports)
    has_valid = any(not isinstance(r, BaseException) for r in forecast_reports)
    return has_exception and not has_valid
