import logging
import sys
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters

from config import Config
from database.sqlite_db import SQLiteDB
from database.vector_db import VectorDBManager
from services.embedding_service import EmbeddingService
from services.backfill_service import BackfillService
from handlers.channel_handler import ChannelPostHandler
from handlers.user_handler import UserSearchHandler
from handlers.admin_handler import AdminHandler

# Configure logging
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

def main():
    """Start the Telegram Image-Based Product Finder Bot."""
    print("=" * 60)
    print("  Telegram Image-Based Product Finder Bot starting...")
    print("=" * 60)

    # 1. Validate environment configuration
    Config.validate()
    
    if not Config.BOT_TOKEN or Config.BOT_TOKEN == "123456789:ABCdefGhIJKlmNoPQRsTUVwxyZ":
        logger.error("BOT_TOKEN is missing or set to placeholder! Please update your .env file.")
        sys.exit(1)

    # 2. Initialize Database & Services
    logger.info(f"Initializing SQLite database at {Config.SQLITE_DB_PATH}...")
    sqlite_db = SQLiteDB(Config.SQLITE_DB_PATH)

    logger.info(f"Initializing Vector DB (ChromaDB) at {Config.VECTOR_DB_DIR}...")
    vector_db = VectorDBManager(Config.VECTOR_DB_DIR)

    logger.info(f"Initializing Embedding Service (Engine: {Config.EMBEDDING_ENGINE})...")
    embedding_service = EmbeddingService(
        engine=Config.EMBEDDING_ENGINE,
        gemini_api_key=Config.GEMINI_API_KEY
    )

    logger.info("Initializing Backfill Service...")
    backfill_service = BackfillService(vector_db, sqlite_db, embedding_service)

    # 3. Initialize Handlers
    channel_post_handler = ChannelPostHandler(vector_db, sqlite_db, embedding_service)
    user_search_handler = UserSearchHandler(vector_db, sqlite_db, embedding_service)
    admin_handler = AdminHandler(vector_db, sqlite_db, embedding_service, backfill_service)

    # 4. Build Telegram Application
    application = ApplicationBuilder().token(Config.BOT_TOKEN).build()

    # 5. Register Admin & Public Command Handlers
    application.add_handler(CommandHandler("start", admin_handler.start_command))
    application.add_handler(CommandHandler("help", admin_handler.help_command))
    application.add_handler(CommandHandler("stats", admin_handler.stats_command))
    application.add_handler(CommandHandler("set_threshold", admin_handler.set_threshold_command))
    
    # Backfill Scraper Command Handlers
    application.add_handler(CommandHandler("backfill_start", admin_handler.backfill_start_command))
    application.add_handler(CommandHandler("backfill_status", admin_handler.backfill_status_command))
    application.add_handler(CommandHandler("backfill_pause", admin_handler.backfill_pause_command))

    # 6. Register Channel Post Handler (Auto-Indexing channel product photos)
    application.add_handler(
        MessageHandler(
            filters.ChatType.CHANNEL & filters.PHOTO,
            channel_post_handler.handle_channel_post
        )
    )

    # 7. Register User Photo Handler (Visual product search in groups/private chats)
    application.add_handler(
        MessageHandler(
            (filters.ChatType.PRIVATE | filters.ChatType.GROUPS) & filters.PHOTO & ~filters.COMMAND,
            user_search_handler.handle_user_photo
        )
    )

    logger.info("Bot handlers registered successfully. Starting long polling worker...")
    print("-> Telegram Bot is now RUNNING and listening for updates...")

    # Start long polling
    application.run_polling(drop_pending_updates=True)

if __name__ == "__main__":
    main()
