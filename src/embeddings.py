from langchain_huggingface import HuggingFaceEmbeddings
from src.config import EMBEDDING_MODEL, EMBEDDING_DEVICE

embedding_model = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": EMBEDDING_DEVICE},
    encode_kwargs={"normalize_embeddings": True},
)


def get_embedding_function():
    return embedding_model
