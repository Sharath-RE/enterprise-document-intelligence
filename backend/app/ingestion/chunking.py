def chunk_page(page_number, text, max_words=100):
    if max_words < 1:
        raise ValueError("max_words must be at least 1")

    words = text.split()
    chunks = []

    for start in range(0, len(words), max_words):
        chunk_words = words[start : start + max_words]
        chunks.append((page_number, " ".join(chunk_words)))

    return chunks


if __name__ == "__main__":
    text = "Annual leave requires approval. Requests go to managers."

    for page_number, passage in chunk_page(2, text, max_words=4):
        print(f"Page {page_number} | {passage}")