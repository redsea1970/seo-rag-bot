import ollama


LLM_MODEL = "qwen2.5:3b"


def generate_answer(
    question: str,
    search_results: list[dict],
    model: str = LLM_MODEL,
) -> dict:
    if not question.strip():
        raise ValueError("question must not be empty")

    if not search_results:
        return {
            "answer": "В базе знаний не найдено информации, достаточной для ответа.",
            "sources": [],
        }

    context_parts = []
    sources = []

    for index, result in enumerate(search_results, start=1):
        source = result["source"]
        chunk_id = result.get("id", source)

        context_parts.append(
            f"[Источник {index}: {source}; ID: {chunk_id}]\n"
            f"{result['text']}"
        )

        source_info = {
            "source": source,
            "id": chunk_id,
        }
        if source_info not in sources:
            sources.append(source_info)

    context = "\n\n".join(context_parts)

    system_prompt = """
Ты — учебный SEO-ассистент.

Отвечай на вопрос пользователя только на основании предоставленного контекста.

Правила:
1. Не используй сведения, которых нет в контексте.
2. Не придумывай факты, рекомендации и ссылки.
3. Если контекст не содержит достаточной информации, прямо сообщи об этом.
4. Если информация противоречива, укажи на противоречие.
5. Пиши на русском языке.
6. Формулируй ответ понятно и по существу.
7. Не утверждай, что выполнил действия на сайте или проверил его.
"""

    user_prompt = f"""
Контекст из базы знаний:

{context}

Вопрос пользователя:
{question}

Дай ответ, опираясь только на контекст.
"""

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        stream=False,
    )

    answer = response.message.content.strip()

    return {
        "answer": answer,
        "sources": sources,
    }