"""Central configuration for models and retrieval settings."""
from dotenv import load_dotenv


load_dotenv()

LANGUAGES = ["en", "hi"]

# Text splitting
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embedding model
EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# LLM
LLM_MODEL = "Qwen/Qwen2.5-3B-Instruct"

# Retrieval
RETRIEVER_K = 4

# Generation
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.4