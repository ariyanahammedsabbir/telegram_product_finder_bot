import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

class Config:
    BOT_TOKEN: str = os.getenv("BOT_TOKEN", "")
    CHANNEL_ID: str = os.getenv("CHANNEL_ID", "")
    CHANNEL_USERNAME: str = os.getenv("CHANNEL_USERNAME", "")
    
    # Telegram API_ID and API_HASH for history scraping via Telethon
    API_ID: int = int(os.getenv("API_ID", "0") or 0)
    API_HASH: str = os.getenv("API_HASH", "")
    
    # Parse admin IDs list
    _admin_ids_str = os.getenv("ADMIN_IDS", "")
    ADMIN_IDS: set[int] = {
        int(uid.strip()) for uid in _admin_ids_str.split(",") if uid.strip().isdigit()
    }
    
    # Matching threshold (default 0.80 = 80%)
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.80"))
    
    # Group chat behavior
    ONLY_COMMAND_IN_GROUPS: bool = os.getenv("ONLY_COMMAND_IN_GROUPS", "false").lower() in ("true", "1", "yes")
    
    # Database paths
    VECTOR_DB_DIR: str = str(BASE_DIR / os.getenv("VECTOR_DB_DIR", "data/chroma_db"))
    SQLITE_DB_PATH: str = str(BASE_DIR / os.getenv("SQLITE_DB_PATH", "data/bot_database.db"))
    SESSION_FILE_PATH: str = str(BASE_DIR / "data/backfiller_session.session")
    
    # Embedding options
    EMBEDDING_ENGINE: str = os.getenv("EMBEDDING_ENGINE", "local_clip")
    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
    
    @classmethod
    def validate(cls):
        """Validate critical configuration options."""
        if not cls.BOT_TOKEN:
            print("WARNING: BOT_TOKEN is not set in environment or .env file!")
        
        # Ensure data directories exist
        Path(cls.VECTOR_DB_DIR).mkdir(parents=True, exist_ok=True)
        Path(cls.SQLITE_DB_PATH).parent.mkdir(parents=True, exist_ok=True)
