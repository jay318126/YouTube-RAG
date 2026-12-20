"""Command-line entry point for the YouTube RAG application."""

from youtube_rag.youtube_utils import extract_video_id

from youtube_rag.ingestion import fetch_transcript

from youtube_rag.vector_store import build_vector_store

from youtube_rag.llm import load_llm

from youtube_rag.rag_chain import create_rag_chain

from dotenv import load_dotenv 

load_dotenv()

def prepare_video_rag(video_input: str):

    # Extract video ID
    video_id = extract_video_id(video_input)

    print("\nFetching transcript...")

    transcript = fetch_transcript(video_id)

    print("Creating chunks and FAISS vector store...")

    vector_store = build_vector_store(transcript)

    print("Loading language model...")

    llm = load_llm()

    print("Preparing RAG chain...")

    rag_chain = create_rag_chain(
        vector_store,
        llm
    )

    return rag_chain


def main():

    print("======================================")
    print("       YouTube Transcript RAG")
    print("======================================")

    while True:

        video_input = input(
            "\nPaste YouTube URL or video ID "
            "(or type 'exit'): "
        ).strip()

        if video_input.lower() in {"exit", "quit"}:

            print("Goodbye!")

            break

        try:

            rag_chain = prepare_video_rag(video_input)

        except (ValueError, RuntimeError) as exc:

            print(f"\nError: {exc}")

            continue

        except Exception as exc:

            print(f"\nUnexpected setup error: {exc}")

            continue

        print("\nVideo is ready!")

        print(
            "Ask questions about this video."
        )

        print(
            "Type 'new video' to load another video."
        )

        while True:

            question = input(
                "\nYour question: "
            ).strip()

            if question.lower() in {"exit", "quit"}:

                print("Goodbye!")

                return

            if question.lower() == "new video":

                break

            if not question:

                continue

            try:

                answer = rag_chain.invoke(question)

                print("\nAnswer:", answer)

            except Exception as exc:

                print(
                    f"\nCould not generate an answer: {exc}"
                )


if __name__ == "__main__":

    main()