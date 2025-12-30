def build_prompt(question: str, contexts: list) -> str:
    context_text = "\n".join(contexts) if isinstance(contexts, list) else contexts
    # Limit context to first 500 chars
    context_text = context_text[:500]
    return f"""Context: {context_text}

Q: {question}
A:""".strip()
