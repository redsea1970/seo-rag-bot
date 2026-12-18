from pathlib import Path

import streamlit as st

from src.vector_store import VectorStore
from src.retrieval import Retrieval
from src.answer_generator import generate_answer


PROJECT_ROOT = Path(__file__).resolve().parent
DB_PATH = PROJECT_ROOT / "chroma_db"

DATABASES = {
    "Google": "google_seo",
    "Яндекс": "yandex_seo",
}

METHODS = {
    "BM25": "bm25",
    "Vector": "vector",
    "Hybrid (RRF)": "hybrid",
}


st.set_page_config(
    page_title="SEO RAG Assistant",
    page_icon="🔎",
    layout="wide",
)

st.title("SEO RAG Assistant")
st.caption("Учебный RAG-ассистент для поиска по документации Google и Яндекса.")

with st.sidebar:
    st.header("Настройки поиска")

    selected_database = st.selectbox(
        "База знаний",
        options=list(DATABASES.keys()),
    )

    selected_method = st.selectbox(
        "Метод поиска",
        options=list(METHODS.keys()),
    )

    n_results = st.slider(
        "Количество фрагментов",
        min_value=1,
        max_value=10,
        value=5,
    )

st.subheader("Задайте вопрос")

question = st.text_area(
    "Вопрос по SEO",
    placeholder="Например: как поисковая система оценивает качество контента?",
    height=100,
)

if st.button("Получить ответ", type="primary"):
    if not question.strip():
        st.warning("Введите вопрос.")
    else:
        try:
            with st.spinner("Поиск информации и генерация ответа..."):
                collection_name = DATABASES[selected_database]

                vector_store = VectorStore(
                    persist_dir=DB_PATH,
                    collection_name=collection_name,
                )

                retrieval = Retrieval(vector_store)

                search_results = retrieval.search(
                    question,
                    method=METHODS[selected_method],
                    n_results=n_results,
                )

                result = generate_answer(
                    question,
                    search_results,
                )

            st.subheader("Ответ")
            st.markdown(result["answer"])

            st.subheader("Источники")

            if result["sources"]:
                for source in result["sources"]:
                    st.markdown(
                        f"- `{source['source']}` — "
                        f"`{source['id']}`"
                    )
            else:
                st.info("Источники не найдены.")

            with st.expander("Результаты поиска"):
                for index, item in enumerate(search_results, start=1):
                    st.markdown(f"**Фрагмент {index}**")
                    st.caption(
                        f"Источник: {item['source']} | "
                        f"Метод: {item['method']} | "
                        f"Оценка: {item['score']:.4f}"
                    )
                    st.write(item["text"])
                    st.divider()

        except Exception as error:
            st.error(f"Ошибка при обработке вопроса: {error}")