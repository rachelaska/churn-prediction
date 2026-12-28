
def make_target(document):
    categories = (
        "Parties",
        "Expiration Date",
        "Renewal Term",
        "Notice Period To Terminate Renewal",
        "Governing Law",
        "Cap On Liability",
        "Termination For Convenience"
    )
    answers = {}

    for paragraph in document["paragraphs"]:
        for question in paragraph["qas"]:
            parts = question["question"].split('"')
            if len(parts) < 3:
                continue

            category = parts[1]
            if category in categories:
                answers.setdefault(category, [])
                for answer in question["answers"]:
                    value = " ".join(answer["text"].split())
                    if value and value not in answers[category]:
                        answers[category].append(value)

    return "\n".join(
        f"- {category}: {'; '.join(answers[category])}"
        for category in categories
        if answers.get(category)
    )
