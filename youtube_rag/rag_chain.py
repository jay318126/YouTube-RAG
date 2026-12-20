"""Build the retrieval-augmented generation chain."""

from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import (
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda
)

from youtube_rag.config import RETRIEVER_K


PROMPT = PromptTemplate(

    template="""
You are a helpful assistant.

Answer only using the provided YouTube transcript context.

If the context does not contain the answer,
say you don't know.

Transcript Context:

{context}

Question: {question}

Answer:
""",

    input_variables=["context", "question"]
)


def format_documents(documents):

    context = "\n\n".join(
        doc.page_content
        for doc in documents
    )

    return context


def create_rag_chain(vector_store, llm):

    # Retriever
    retriever = vector_store.as_retriever(

        search_type="similarity",

        search_kwargs={
            "k": RETRIEVER_K
        }
    )

    # Retrieval chain
    retrieval_chain = RunnableParallel({

        "context": (
            retriever
            | RunnableLambda(format_documents)
        ),

        "question": RunnablePassthrough()

    })

    # Complete RAG chain
    rag_chain = (
        retrieval_chain
        | PROMPT
        | llm
        | StrOutputParser()
    )

    return rag_chain