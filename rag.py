import os
import re

import numpy as np
from sentence_transformers import SentenceTransformer

from llm import MODEL, get_client

TOP_K = 2

# Load and chunk: one paragraph = one chunk
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "profile.txt"), encoding="utf-8") as f:
    chunks = [c.strip() for c in f.read().split("\n\n") if c.strip()]

embedder = SentenceTransformer("all-MiniLM-L6-v2")
vectors = embedder.encode(chunks, normalize_embeddings=True)


STOPWORDS = {"what", "whats", "where", "when", "who", "which", "how", "does", "did", "do",
             "is", "are", "the", "a", "an", "of", "in", "at", "to", "and", "his", "her",
             "their", "you", "your", "have", "has", "tell", "me", "about"}


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


chunk_words = [words(c) for c in chunks]


def keyword_scores(question):
    # ignore filler words, and words found in many paragraphs (such as a person's name)
    keys = [w for w in words(question) - STOPWORDS
            if sum(w in cw for cw in chunk_words) <= len(chunks) / 3]
    if not keys:
        return np.zeros(len(chunks))
    return np.array([sum(any(x.startswith(k) for x in cw) for k in keys) / len(keys)
                     for cw in chunk_words])


def retrieve(question, k=TOP_K):
    q = embedder.encode([question], normalize_embeddings=True)[0]  # embed the question
    scores = vectors @ q + 0.5 * keyword_scores(question)  # meaning + keywords
    top = np.argsort(scores)[::-1][:k]
    return [(chunks[i], float(scores[i])) for i in top]


def answer(question):
    results = retrieve(question)
    context = "\n\n".join(chunk for chunk, _ in results)
    system = (
        "Answer questions about the person described in the context, using only the context. "
        "'You' and 'your' in a question refer to that person. "
        "Questions about work or a job are answered by work experience or internship details. "
        "Answer in one or two sentences. If the context does not contain the answer, "
        "say: I don't know based on the profile."
    )
    reply = get_client().chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
        temperature=0,
    )
    return reply.choices[0].message.content, results