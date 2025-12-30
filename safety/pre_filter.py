import yaml

with open("safety/medical_rules.yaml", "r") as f:
    rules = yaml.safe_load(f)

def is_safe_question(question: str) -> bool:
    q = question.lower()
    return not any(word in q for word in rules["blocked_keywords"])
