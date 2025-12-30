def postprocess_answer(answer: str) -> str:
    disclaimer = (
        "\n\n⚠️ This response is for educational purposes only. "
        "Please consult a qualified healthcare professional."
    )
    return answer.strip() + disclaimer
