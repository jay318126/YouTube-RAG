"""Create a FAISS vector store from transcript text."""

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from youtube_rag.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    EMBEDDING_MODEL
)


def build_vector_store(transcript: str):

    # Text splitting
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    documents = splitter.create_documents([transcript])

    if not documents:
        raise ValueError(
            "No text chunks were created."
        )

    # Embedding generation
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # FAISS vector database
    vector_store = FAISS.from_documents(
        documents,
        embeddings
    )

    return vector_store