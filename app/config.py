from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    embed_dim: int = 768
    llm_model: str = "llama3.1:8b"

    reranker: str = "cross-encoder"  # "cross-encoder" | "none"
    reranker_model: str = "BAAI/bge-reranker-base"

    top_k_candidates: int = 20  # per retriever, before fusion
    top_k_final: int = 5  # after fusion / rerank
    rrf_k: int = 60

    llm_timeout_s: float = 60.0
    max_retries: int = 3


settings = Settings()
