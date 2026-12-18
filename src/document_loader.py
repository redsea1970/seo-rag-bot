from pathlib import Path
import re


def load_markdown_files(data_dir: Path) -> list[dict]:
    documents = []

    for path in sorted(data_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8-sig").strip()

        if text:
            documents.append({
                "source": path.name,
                "text": text,
            })

    return documents


def split_into_chunks(
    text: str,
    source: str,
    chunk_size: int = 1200,
    overlap: int = 150,
) -> list[dict]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    def is_section_heading(paragraph: str) -> bool:
        first_line = paragraph.strip().splitlines()[0].strip()

        if re.match(r"^##\s+\d+\.\s+", first_line):
            return True

        match = re.match(r"^\d+\.\s+(.+)$", first_line)
        if not match:
            return False

        letters = [c for c in match.group(1) if c.isalpha()]
        return bool(letters) and (
            sum(c.isupper() for c in letters) / len(letters) > 0.8
        )

    def is_question(paragraph: str) -> bool:
        value = paragraph.strip()

        if value.startswith("### "):
            return True

        if "\n" in value or len(value) > 180:
            return False

        if re.match(r"^(?:[-*+]|\d+[.)])\s", value):
            return False

        return value.endswith("?")

    paragraphs = [
        p.strip()
        for p in text.split("\n\n")
        if p.strip()
    ]

    sections = []
    heading = ""
    content = []

    for paragraph in paragraphs:
        if is_section_heading(paragraph):
            if content:
                sections.append((heading, content))
            heading = paragraph
            content = []
        else:
            content.append(paragraph)

    if content:
        sections.append((heading, content))

    chunks = []

    for heading, paragraphs in sections:
        groups = []
        current_group = []
        protected_block = None

        for paragraph in paragraphs:
            value = paragraph.strip()

            if value == "Оцените свой контент по вопросам:":
                protected_block = "helpful_content"

            elif value == "Вопросы на собеседовании:":
                protected_block = "interview"

            elif (
                protected_block == "helpful_content"
                and value.startswith("Что такое E-E-A-T?")
            ):
                protected_block = None

            elif (
                protected_block == "interview"
                and value.startswith("Красные флаги (мошенники):")
            ):
                protected_block = None

            question_start = (
                is_question(paragraph)
                and protected_block is None
            )

            if question_start and current_group:
                groups.append(current_group)
                current_group = []

            current_group.append(paragraph)

        if current_group:
            groups.append(current_group)

        for group in groups:
            current = heading

            for paragraph in group:
                candidate = (
                    f"{current}\n\n{paragraph}" if current else paragraph
                )

                if len(candidate) <= chunk_size:
                    current = candidate
                    continue

                if current:
                    chunks.append({
                        "source": source,
                        "text": current,
                    })

                current = heading

                available = (
                    chunk_size - len(heading) - 2
                    if heading else chunk_size
                )

                if len(paragraph) <= available:
                    current = (
                        f"{heading}\n\n{paragraph}"
                        if heading else paragraph
                    )
                    continue

                start = 0
                while start < len(paragraph):
                    end = start + available
                    part = paragraph[start:end]

                    chunks.append({
                        "source": source,
                        "text": (
                            f"{heading}\n\n{part}"
                            if heading else part
                        ),
                    })

                    start += max(1, available - overlap)

                current = ""

            if current and current != heading:
                chunks.append({
                    "source": source,
                    "text": current,
                })

    return chunks
