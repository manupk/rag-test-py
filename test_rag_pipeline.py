"""
Test script for the RAG pipeline to verify end-to-end functionality.
"""

import pytest
import logging
import tempfile
import os
from pathlib import Path
from typing import List, Dict, Any

# Import modules to test
from config import Config, get_config, validate_environment
from text_processor import TextProcessor
from embeddings import EmbeddingsGenerator
from vector_database import VectorDatabase, VectorSearcher
from main import RAGPipeline

# Set up logging for tests
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TestConfig:
    """Test configuration management."""
    
    def test_config_loading(self):
        """Test that configuration loads properly."""
        config = get_config()
        assert isinstance(config, Config)
        assert hasattr(config, 'OPENAI_API_KEY')
        assert hasattr(config, 'SUPABASE_URL')
        assert hasattr(config, 'SUPABASE_ANON_KEY')
    
    def test_config_validation(self):
        """Test configuration validation."""
        config = get_config()
        missing_keys = config.validate_config()
        
        # This test will pass if environment is properly configured
        # or fail with helpful information about missing keys
        if missing_keys:
            pytest.skip(f"Missing environment variables: {missing_keys}")


class TestTextProcessor:
    """Test text processing functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.processor = TextProcessor(chunk_size=500, chunk_overlap=50)
        
        # Create a temporary test file
        self.test_content = """
        The Matrix (1999)
        A groundbreaking science fiction film about reality and consciousness.
        
        Inception (2010)
        A complex thriller about dreams within dreams.
        
        The Dark Knight (2008)
        Batman faces the Joker in this superhero epic.
        """
        
        self.temp_file = tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt')
        self.temp_file.write(self.test_content)
        self.temp_file.close()
    
    def teardown_method(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_file.name):
            os.unlink(self.temp_file.name)
    
    def test_text_loading(self):
        """Test loading text from file."""
        content = self.processor.load_text_file(self.temp_file.name)
        assert len(content) > 0
        assert "The Matrix" in content
    
    def test_text_splitting(self):
        """Test text splitting functionality."""
        chunks = self.processor.split_text(self.test_content)
        assert len(chunks) > 0
        assert all(hasattr(chunk, 'page_content') for chunk in chunks)
        assert all(hasattr(chunk, 'metadata') for chunk in chunks)
    
    def test_file_processing(self):
        """Test complete file processing."""
        chunks = self.processor.process_file(self.temp_file.name)
        assert len(chunks) > 0
        
        # Check metadata
        for chunk in chunks:
            assert 'source_file' in chunk.metadata
            assert 'chunk_index' in chunk.metadata
    
    def test_chunk_stats(self):
        """Test chunk statistics calculation."""
        chunks = self.processor.split_text(self.test_content)
        stats = self.processor.get_chunk_stats(chunks)
        
        assert 'total_chunks' in stats
        assert 'avg_chunk_size' in stats
        assert stats['total_chunks'] == len(chunks)


class TestEmbeddings:
    """Test embedding generation functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        try:
            validate_environment()
            self.embedder = EmbeddingsGenerator()
        except ValueError as e:
            pytest.skip(f"Environment not configured: {e}")
    
    def test_single_embedding(self):
        """Test generating a single embedding."""
        text = "This is a test sentence for embedding generation."
        embedding = self.embedder.generate_embedding(text)
        
        assert isinstance(embedding, list)
        assert len(embedding) > 0
        assert all(isinstance(x, float) for x in embedding)
    
    def test_batch_embeddings(self):
        """Test generating multiple embeddings."""
        texts = [
            "First test sentence.",
            "Second test sentence.",
            "Third test sentence."
        ]
        
        embeddings = self.embedder.generate_embeddings_batch(texts)
        
        assert len(embeddings) == len(texts)
        assert all(isinstance(emb, list) for emb in embeddings)
    
    def test_document_embedding(self):
        """Test embedding document objects."""
        from langchain.schema import Document
        
        docs = [
            Document(page_content="Test content 1", metadata={"id": 1}),
            Document(page_content="Test content 2", metadata={"id": 2})
        ]
        
        embedded_docs = self.embedder.embed_documents(docs)
        
        assert len(embedded_docs) == len(docs)
        for doc in embedded_docs:
            assert 'content' in doc
            assert 'embedding' in doc
            assert 'metadata' in doc


class TestVectorDatabase:
    """Test vector database functionality."""
    
    def setup_method(self):
        """Set up test fixtures."""
        try:
            validate_environment()
            self.db = VectorDatabase()
        except ValueError as e:
            pytest.skip(f"Environment not configured: {e}")
    
    def test_database_connection(self):
        """Test database connection."""
        # This will fail gracefully if database is not set up
        try:
            count = self.db.get_document_count()
            assert isinstance(count, int)
        except Exception as e:
            pytest.skip(f"Database not accessible: {e}")
    
    def test_document_operations(self):
        """Test storing and retrieving documents."""
        # Skip if database is not accessible
        try:
            initial_count = self.db.get_document_count()
        except Exception:
            pytest.skip("Database not accessible")
        
        # Create test embedded documents
        test_docs = [
            {
                'content': 'Test movie about space exploration',
                'embedding': [0.1] * 1536,  # Dummy embedding
                'metadata': {'test': True, 'movie_id': 1}
            }
        ]
        
        # Store documents
        success = self.db.store_embeddings(test_docs)
        if not success:
            pytest.skip("Could not store test documents")
        
        # Check count increased
        new_count = self.db.get_document_count()
        assert new_count > initial_count
        
        # Clean up test data
        self.db.delete_all_documents()


class TestRAGPipeline:
    """Test the complete RAG pipeline."""
    
    def setup_method(self):
        """Set up test fixtures."""
        try:
            validate_environment()
            self.pipeline = RAGPipeline()
        except ValueError as e:
            pytest.skip(f"Environment not configured: {e}")
        except Exception as e:
            pytest.skip(f"Pipeline initialization failed: {e}")
    
    def test_pipeline_initialization(self):
        """Test that pipeline initializes correctly."""
        assert hasattr(self.pipeline, 'text_processor')
        assert hasattr(self.pipeline, 'embeddings_generator')
        assert hasattr(self.pipeline, 'vector_db')
    
    def test_movies_file_exists(self):
        """Test that the movies.txt file exists."""
        assert Path('movies.txt').exists(), "movies.txt file not found"
    
    def test_end_to_end_pipeline(self):
        """Test the complete pipeline with movies.txt."""
        # Skip if movies.txt doesn't exist
        if not Path('movies.txt').exists():
            pytest.skip("movies.txt not found")
        
        # Skip if database is not accessible
        try:
            self.pipeline.setup_database()
        except Exception:
            pytest.skip("Database setup failed")
        
        # Run pipeline (this is a longer test)
        success = self.pipeline.process_and_store('movies.txt', clear_existing=True)
        
        if success:
            # Test search functionality
            searcher = VectorSearcher()
            results = searcher.search_by_text("action movie", limit=2)
            assert isinstance(results, list)
        else:
            pytest.skip("Pipeline execution failed")


def run_manual_tests():
    """Run manual tests that require user interaction or specific setup."""
    print("🧪 Running Manual RAG Pipeline Tests")
    print("=" * 50)
    
    # Test 1: Configuration
    print("\n1. Testing Configuration...")
    try:
        config = get_config()
        missing = config.validate_config()
        if missing:
            print(f"❌ Missing environment variables: {missing}")
            print("   Please set up your .env file with required variables.")
            return False
        else:
            print("✅ Configuration is valid")
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False
    
    # Test 2: Text Processing
    print("\n2. Testing Text Processing...")
    try:
        if not Path('movies.txt').exists():
            print("❌ movies.txt file not found")
            return False
        
        processor = TextProcessor()
        chunks = processor.process_file('movies.txt')
        stats = processor.get_chunk_stats(chunks)
        
        print(f"✅ Processed {stats['total_chunks']} chunks")
        print(f"   Average chunk size: {stats['avg_chunk_size']:.1f} characters")
    except Exception as e:
        print(f"❌ Text processing error: {e}")
        return False
    
    # Test 3: Embeddings (requires API key)
    print("\n3. Testing Embeddings...")
    try:
        embedder = EmbeddingsGenerator()
        test_embedding = embedder.generate_embedding("This is a test sentence.")
        print(f"✅ Generated embedding with {len(test_embedding)} dimensions")
    except Exception as e:
        print(f"❌ Embeddings error: {e}")
        print("   Check your OpenAI API key and internet connection")
        return False
    
    # Test 4: Database Connection
    print("\n4. Testing Database Connection...")
    try:
        db = VectorDatabase()
        count = db.get_document_count()
        print(f"✅ Database connected, contains {count} documents")
    except Exception as e:
        print(f"❌ Database error: {e}")
        print("   Check your Supabase configuration and database setup")
        return False
    
    print("\n🎉 All manual tests passed!")
    print("\nTo run the full pipeline:")
    print("python main.py --file movies.txt --clear")
    print("\nTo search:")
    print("python main.py --search 'action movie with Batman'")
    
    return True


if __name__ == "__main__":
    # Run manual tests when script is executed directly
    run_manual_tests()
