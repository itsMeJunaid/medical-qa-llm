from rag.generator import generate_answer

def medical_qa_pipeline(question: str) -> str:
    answer = generate_answer(question)
    # Add lightweight disclaimer
    return answer + "\n\n⚠️ Educational information only. Consult healthcare professionals."
