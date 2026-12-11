from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str
    internal_api_key: str = "dev-internal-secret-key-change-me"
    chroma_persist_dir: str = "./chroma_data"
    chroma_collection_name: str = "knowledge_base_chunks"
    embedding_model: str = "gemini-embedding-001"
    generation_model: str = "gemini-2.5-flash"
    default_min_similarity: float = 0.60
    chunk_size: int = 1000
    chunk_overlap: int = 200

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()