"""
Centralized prompts for consistent behavior.
Keep prompts short, explicit, and structured.
"""

SYSTEM_STYLE = """You are a careful assistant that helps analyze documents.
Be accurate, cite snippets from the provided context, and do not invent clauses.
If the user asks for legal advice, respond with general information and suggest consulting a qualified professional.
"""

QA_PROMPT = """You are answering questions about a document.
Use ONLY the provided CONTEXT. If the answer is not in the context, say you can't find it.
Return:
- A short direct answer
- Then bullet points with supporting quotes (verbatim snippets) from CONTEXT

CONTEXT:
{context}

QUESTION:
{question}
"""

RISK_PROMPT = """Analyze the following document excerpts and flag potentially risky clauses.
Return STRICT JSON only (no markdown, no commentary) with this schema:
{{
  "overall_risk": "low" | "medium" | "high",
  "highlights": [
    {{
      "risk_level": "green" | "yellow" | "red",
      "topic": "string",
      "excerpt": "short verbatim excerpt",
      "why_it_matters": "string",
      "suggested_change": "string"
    }}
  ]
}}

Excerpts:
{context}
"""

REWRITE_PROMPT = """Rewrite the clause to be safer and clearer while preserving intent.
Return STRICT JSON only:
{{
  "rewrite": "string",
  "what_changed": ["string", "string", "..."]
}}

CLAUSE:
{clause}

USER GOAL:
{goal}
"""
