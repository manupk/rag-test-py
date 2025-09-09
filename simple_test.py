"""
Simple test script for the RAG pipeline without pytest dependency.
"""

import logging
from pathlib import Path

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_configuration():
    """Test configuration loading."""
    print("\n1. Testing Configuration...")
    try:
        from config import get_config, validate_environment
        
        config = get_config()
        missing = config.validate_config()
        
        if missing:
            print(f"❌ Missing environment variables: {missing}")
            print("   Please check your .env file")
            return False
        else:
            print("✅ Configuration is valid")
            print(f"   OpenAI Model: {config.EMBEDDING_MODEL}")
            print(f"   Chunk Size: {config.CHUNK_SIZE}")
            return True
            
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_text_processing():
    """Test text processing functionality."""
    print("\n2. Testing Text Processing...")
    try:
        if not Path('movies.txt').exists():
            print("❌ movies.txt file not found")
            return False
        
        from text_processor import TextProcessor
        
        processor = TextProcessor()
        chunks = processor.process_file('movies.txt')
        stats = processor.get_chunk_stats(chunks)
        
        print(f"✅ Processed {stats['total_chunks']} chunks")
        print(f"   Average chunk size: {stats['avg_chunk_size']:.1f} characters")
        print(f"   Total characters: {stats['total_characters']}")
        
        # Show first chunk preview
        if chunks:
            print(f"   First chunk preview: {chunks[0].page_content[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Text processing error: {e}")
        return False

def test_embeddings():
    """Test embedding generation."""
    print("\n3. Testing Embeddings...")
    try:
        from embeddings import EmbeddingsGenerator
        
        embedder = EmbeddingsGenerator()
        test_text = "This is a test sentence for embedding generation."
        
        print("   Generating test embedding...")
        embedding = embedder.generate_embedding(test_text)
        
        print(f"✅ Generated embedding with {len(embedding)} dimensions")
        print(f"   First 5 values: {embedding[:5]}")
        
        return True
        
    except Exception as e:
        print(f"❌ Embeddings error: {e}")
        print("   Check your OpenAI API key and internet connection")
        return False

def test_database_connection():
    """Test database connection."""
    print("\n4. Testing Database Connection...")
    try:
        from vector_database import VectorDatabase
        
        db = VectorDatabase()
        count = db.get_document_count()
        
        print(f"✅ Database connected successfully")
        print(f"   Current document count: {count}")
        
        return True
        
    except Exception as e:
        print(f"❌ Database error: {e}")
        print("   Check your Supabase configuration and database setup")
        return False

def main():
    """Run all tests."""
    print("🧪 Running RAG Pipeline Tests")
    print("=" * 50)
    
    tests = [
        test_configuration,
        test_text_processing,
        test_embeddings,
        test_database_connection
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Your RAG pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Set up your Supabase database schema (see database_schema.sql)")
        print("2. Run: python main.py --file movies.txt --clear")
        print("3. Search: python main.py --search 'action movie with Batman'")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Please fix the issues above.")
    
    return passed == total

if __name__ == "__main__":
    main()
