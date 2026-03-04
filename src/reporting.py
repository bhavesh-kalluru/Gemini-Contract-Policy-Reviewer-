# src/reporting.py
from __future__ import annotations

import json
from typing import Any, Dict, List


def safe_json_loads(text: str, default: Any = None) -> Any:
    try:
        return json.loads(text)
    except Exception:
        return default


def _s(x: Any) -> str:
    """Convert anything to a safe string (None -> '')."""
    if x is None:
        return ""
    return str(x)


def to_markdown_report(
    summary: str,
    qa_history: List[Dict[str, Any]],
    risk: Dict[str, Any],
) -> str:
    lines: List[str] = []

    lines.append("# Document Review Report")
    lines.append("")
    lines.append("## Plain-English Summary")
    lines.append("")
    lines.append(_s(summary).strip() or "_No summary generated._")
    lines.append("")

    # Q&A Section
    lines.append("## Q&A History")
    lines.append("")
    if not qa_history:
        lines.append("_No questions asked._")
        lines.append("")
    else:
        for i, item in enumerate(qa_history, start=1):
            q = _s(item.get("question"))
            a = _s(item.get("answer"))
            ctx = item.get("context")

            lines.append(f"### Q{i}. {q.strip() if q.strip() else '(no question)'}")
            lines.append("")
            lines.append(a.strip() if a.strip() else "_No answer generated._")
            lines.append("")

            # Optional retrieved context
            if ctx:
                lines.append("<details><summary>Retrieved context</summary>")
                lines.append("")
                if isinstance(ctx, list):
                    for j, c in enumerate(ctx, start=1):
                        lines.append(f"**Chunk {j}:** {_s(c)}")
                        lines.append("")
                else:
                    lines.append(_s(ctx))
                    lines.append("")
                lines.append("</details>")
                lines.append("")

    # Risk Section
    lines.append("## Risk Flags")
    lines.append("")
    if not risk:
        lines.append("_No risk analysis generated._")
        lines.append("")
    else:
        score = _s(risk.get("score"))
        level = _s(risk.get("level"))
        lines.append(f"**Overall:** {level or 'N/A'}  |  **Score:** {score or 'N/A'}")
        lines.append("")

        flags = risk.get("flags") or []
        if not flags:
            lines.append("_No flags detected._")
            lines.append("")
        else:
            for f in flags:
                title = _s(f.get("title"))
                severity = _s(f.get("severity"))
                why = _s(f.get("why"))
                suggestion = _s(f.get("suggestion"))

                lines.append(f"### {title or 'Flag'} ({severity or 'N/A'})")
                lines.append("")
                if why:
                    lines.append(f"**Why it matters:** {why}")
                    lines.append("")
                if suggestion:
                    lines.append(f"**Suggestion:** {suggestion}")
                    lines.append("")

    # Final: ensure every line is a string
    return "\n".join(_s(x) for x in lines).strip()