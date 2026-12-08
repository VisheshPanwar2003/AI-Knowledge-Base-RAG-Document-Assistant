from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    gemini_api_key: str
    chroma_db_path: str = "./chroma_db"
    embedding_model: str = "gemini-embedding-001"
    llm_model: str = "gemini-2.5-flash"

    class Config:
        env_file = ".env"

settings = Settings()