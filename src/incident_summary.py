from __future__ import annotations

import os
from typing import Any

from google import genai

DEFAULT_MODEL = "gemini-3.6-flash"


def _get_client() -> genai.Client:
    """Create the Gemini client using GEMINI_API_KEY environment variable."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
    return genai.Client(api_key=api_key)


def _build_prompt(alert: dict[str, Any]) -> str:
    """Build a constrained analyst-oriented incident prompt."""
    return f"""
You are an AI assistant supporting a Security Operations Center (SOC) analyst.

Interpret the following machine-learning alert.

IMPORTANT RULES:
1. Do not change or reinterpret the predicted attack type.
2. Do not change the risk score or severity.
3. Do not claim that you independently detected the attack.
4. Do not invent IP addresses, users, systems, commands, malware names,
   vulnerabilities, timestamps, or other facts that are not provided.
5. Treat the ML prediction as evidence, not absolute proof.
6. The risk score is an engineered prioritization score.
7. SHAP, when available, explains model prediction behavior, not the risk
   formula itself.

Alert data:

Alert ID:
{alert.get("alert_id")}

Predicted attack type:
{alert.get("predicted_attack_type")}

Detection confidence:
{alert.get("detection_confidence")}

Classifier confidence:
{alert.get("classifier_confidence")}

Classifier reliability:
{alert.get("reliability")}

Risk score:
{alert.get("risk_score")}

Severity:
{alert.get("severity")}

Provide exactly these sections:

INCIDENT SUMMARY:
A concise 2-3 sentence explanation of what the alert represents.

WHY IT MATTERS:
Explain why an analyst should care about this alert based only on
the supplied attack type, confidence, severity and risk score.

RECOMMENDED ACTIONS:
Give 3 concrete analyst investigation steps.
Do not claim that the attack is confirmed.

ANALYST NOTE:
One short sentence stating that this is an ML-generated prioritization
and should be validated against additional security telemetry.
"""


def generate_incident_summary(
    alert: dict[str, Any],
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate an analyst-facing incident summary using Gemini LLM."""
    client = _get_client()
    prompt = _build_prompt(alert)

    interaction = client.interactions.create(
        model=model,
        input=prompt,
    )

    text = getattr(interaction, "output_text", None)
    if not text:
        raise RuntimeError("LLM returned an empty response.")

    return text.strip()


if __name__ == "__main__":
    test_alert = {
        "alert_id": 1220,
        "predicted_attack_type": "Exploits",
        "detection_confidence": 1.0,
        "classifier_confidence": 1.0,
        "reliability": 1.0,
        "risk_score": 93.0,
        "severity": "Critical",
    }

    print("=" * 70)
    print("CipherMind Incident Intelligence Smoke Test")
    print("=" * 70)

    summary = generate_incident_summary(test_alert)
    print("\n" + summary)