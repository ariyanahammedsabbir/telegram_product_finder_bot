import os
import shutil
import unittest
import numpy as np

from database.sqlite_db import SQLiteDB
from database.vector_db import VectorDBManager

class TestBotSystem(unittest.TestCase):
    def setUp(self):
        self.test_dir = "./test_data_dir"
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)
        os.makedirs(self.test_dir, exist_ok=True)
        
        self.sqlite_path = os.path.join(self.test_dir, "test_db.db")
        self.vector_dir = os.path.join(self.test_dir, "test_chroma")
        
        self.sqlite_db = SQLiteDB(self.sqlite_path)
        self.vector_db = VectorDBManager(self.vector_dir)

    def tearDown(self):
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_sqlite_db_operations(self):
        """Test SQLite settings, channel post metadata, and search logging."""
        self.sqlite_db.set_setting("similarity_threshold", "0.85")
        val = self.sqlite_db.get_setting("similarity_threshold")
        self.assertEqual(val, "0.85")

        self.sqlite_db.add_channel_post(
            message_id=101,
            channel_id=-100123456,
            post_link="https://t.me/testchannel/101",
            file_id="photo_file_id_xyz",
            caption="Product Sample Shirt"
        )
        
        self.sqlite_db.log_search(user_id=123, chat_id=456, matched_post_link="https://t.me/testchannel/101", similarity_score=0.92, status="FOUND")
        
        stats = self.sqlite_db.get_stats()
        self.assertEqual(stats["total_indexed_posts"], 1)
        self.assertEqual(stats["total_searches"], 1)
        self.assertEqual(stats["successful_searches"], 1)
        print("[PASSED] SQLite database operations test")

    def test_backfill_checkpoint_operations(self):
        """Test backfill progress checkpoint tracking and resume logic in SQLite."""
        channel_id = -1003925123835
        
        # Initial state should be IDLE
        cp0 = self.sqlite_db.get_backfill_checkpoint(channel_id)
        self.assertEqual(cp0["status"], "IDLE")
        self.assertEqual(cp0["last_processed_message_id"], 0)

        # Update checkpoint during scraping
        self.sqlite_db.update_backfill_checkpoint(
            channel_id=channel_id,
            last_msg_id=50,
            scanned_delta=10,
            indexed_delta=8,
            status="RUNNING"
        )

        cp1 = self.sqlite_db.get_backfill_checkpoint(channel_id)
        self.assertEqual(cp1["status"], "RUNNING")
        self.assertEqual(cp1["last_processed_message_id"], 50)
        self.assertEqual(cp1["total_scanned"], 10)
        self.assertEqual(cp1["total_indexed"], 8)

        # Resume / Second batch update
        self.sqlite_db.update_backfill_checkpoint(
            channel_id=channel_id,
            last_msg_id=100,
            scanned_delta=10,
            indexed_delta=5
        )

        cp2 = self.sqlite_db.get_backfill_checkpoint(channel_id)
        self.assertEqual(cp2["last_processed_message_id"], 100)
        self.assertEqual(cp2["total_scanned"], 20)
        self.assertEqual(cp2["total_indexed"], 13)
        print("[PASSED] Backfill progress checkpoint tracking test")

    def test_vector_db_similarity_search(self):
        """Test ChromaDB vector storage and cosine similarity search using synthetic 512-dim vectors."""
        np.random.seed(42)
        vec_a = np.random.randn(512)
        vec_a /= np.linalg.norm(vec_a)
        
        doc_id = "test_doc_101"
        metadata = {
            "post_link": "https://t.me/testchannel/101",
            "caption": "Red T-Shirt",
            "channel_id": -100123456,
            "message_id": 101
        }
        
        # Insert vector
        added = self.vector_db.add_product(doc_id, vec_a.tolist(), metadata)
        self.assertTrue(added)
        self.assertEqual(self.vector_db.count(), 1)
        
        # Query with identical vector
        matches = self.vector_db.search_product(vec_a.tolist(), top_k=1)
        self.assertEqual(len(matches), 1)
        self.assertGreaterEqual(matches[0]["similarity"], 0.95)
        self.assertEqual(matches[0]["post_link"], "https://t.me/testchannel/101")
        print(f"[PASSED] ChromaDB vector similarity search test (Match similarity: {matches[0]['similarity']*100:.1f}%)")

if __name__ == "__main__":
    unittest.main()
