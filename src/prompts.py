def build_direct_prompt(question: str) -> str:
    return (
        f"Question: {question}\n\n"
        "Answer with a short answer only.\n"
        'If and only if the question is a yes/no question, answer exactly "yes" or "no".\n'
        "Otherwise, do not answer yes or no. Output only the entity, name, date, number, location, organization, or phrase that answers the question.\n"
        "Do not explain.\n\n"
        "Final Answer:"
    )


def build_cot_prompt(question: str) -> str:
    return (
        f"Question: {question}\n\n"
        "Let's think step by step.\n"
        "After reasoning, output the final answer on a separate line:\n"
        "Final Answer: <short answer>\n\n"
        'If and only if the question is a yes/no question, Final Answer must be exactly "yes" or "no".\n'
        "Otherwise, Final Answer must not be yes or no. It should be only the entity, name, date, number, location, organization, or phrase that answers the question."
    )


def build_cot_prompt_with_evidence(question: str, evidence: str) -> str:
    return (
        f"Question: {question}\n\n"
        "Evidence:\n"
        f"{evidence}\n\n"
        "Let's think step by step using the evidence above.\n"
        "After reasoning, output the final answer on a separate line:\n"
        "Final Answer: <short answer>\n\n"
        'If and only if the question is a yes/no question, Final Answer must be exactly "yes" or "no".\n'
        "Otherwise, Final Answer must not be yes or no. It should be only the entity, name, date, number, location, organization, or phrase that answers the question."
    )
