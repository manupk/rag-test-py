"""
Main RAG pipeline script that orchestrates text processing, embedding generation, and vector storage.
"""

import logging
import sys
import argparse
from typing import List, Dict, Any
from pathlib import Path

# Import our modules
from config import get_config, validate_environment
from text_processor import TextProcessor
from embeddings import EmbeddingsGenerator
from vector_database import VectorDatabase, VectorSearcher
from database_setup import DatabaseSetup

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RAGPipeline:
    """Main RAG pipeline orchestrator."""
    
    def __init__(self):
        """Initialize the RAG pipeline components."""
        try:
            # Validate environment configuration
            validate_environment()
            
            # Initialize components
            self.config = get_config()
            self.text_processor = TextProcessor()
            self.embeddings_generator = EmbeddingsGenerator()
            self.vector_db = VectorDatabase()
            self.db_setup = DatabaseSetup()
            
            logger.info("RAG Pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize RAG pipeline: {str(e)}")
            raise
    
    def setup_database(self) -> bool:
        """
        Set up the database schema and tables.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info("Setting up database...")
            
            # Check if table exists
            if self.db_setup.check_table_exists():
                logger.info("Database table already exists")
                return True
            else:
                logger.warning("Database table does not exist. Please run the SQL schema manually.")
                logger.info("See database_schema.sql for the required SQL commands")
                return False
                
        except Exception as e:
            logger.error(f"Database setup failed: {str(e)}")
            return False
    
    def process_and_store(self, file_path: str, clear_existing: bool = False) -> bool:
        """
        Process a text file and store embeddings in the vector database.
        
        Args:
            file_path: Path to the text file to process
            clear_existing: Whether to clear existing data first
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            # Check if file exists
            if not Path(file_path).exists():
                logger.error(f"File not found: {file_path}")
                return False
            
            # Clear existing data if requested
            if clear_existing:
                logger.info("Clearing existing data...")
                self.vector_db.delete_all_documents()
            
            # Step 1: Process text file into chunks
            logger.info(f"Processing text file: {file_path}")
            chunks = self.text_processor.process_file(
                file_path, 
                metadata={'source_file': file_path, 'content_type': 'movie_descriptions'}
            )
            
            if not chunks:
                logger.error("No text chunks generated")
                return False
            
            # Log chunk statistics
            stats = self.text_processor.get_chunk_stats(chunks)
            logger.info(f"Generated {stats['total_chunks']} chunks, "
                       f"avg size: {stats['avg_chunk_size']:.1f} characters")
            
            # Step 2: Generate embeddings
            logger.info("Generating embeddings...")
            embedded_docs = self.embeddings_generator.embed_documents(chunks)
            
            if not embedded_docs:
                logger.error("No embeddings generated")
                return False
            
            logger.info(f"Generated {len(embedded_docs)} embeddings")
            
            # Step 3: Store in vector database
            logger.info("Storing embeddings in vector database...")
            success = self.vector_db.store_embeddings(embedded_docs)
            
            if success:
                logger.info("RAG pipeline completed successfully!")
                
                # Show final statistics
                total_docs = self.vector_db.get_document_count()
                logger.info(f"Total documents in database: {total_docs}")
                
                return True
            else:
                logger.error("Failed to store embeddings")
                return False
                
        except Exception as e:
            logger.error(f"Pipeline execution failed: {str(e)}")
            return False
    
    def search_demo(self, query: str, limit: int = 3) -> None:
        """
        Demonstrate search functionality with a query.
        
        Args:
            query: Search query text
            limit: Number of results to show
        """
        try:
            logger.info(f"Searching for: '{query}'")
            
            searcher = VectorSearcher()
            results = searcher.search_by_text(query, limit=limit)
            
            if results:
                print(f"\n🔍 Search Results for: '{query}'")
                print("=" * 60)
                
                for i, result in enumerate(results, 1):
                    similarity = result.get('similarity', 0)
                    content = result.get('content', '')
                    metadata = result.get('metadata', {})
                    
                    print(f"\n{i}. Similarity Score: {similarity:.3f}")
                    print(f"   Content: {content[:200]}...")
                    if metadata:
                        print(f"   Metadata: {metadata}")
                    print("-" * 40)
            else:
                print(f"\n❌ No results found for: '{query}'")
                
        except Exception as e:
            logger.error(f"Search demo failed: {str(e)}")


def main():
    """Main function with command-line interface."""
    parser = argparse.ArgumentParser(description="RAG Pipeline Demo")
    parser.add_argument(
        '--file', 
        default='movies.txt',
        help='Text file to process (default: movies.txt)'
    )
    parser.add_argument(
        '--clear', 
        action='store_true',
        help='Clear existing data before processing'
    )
    parser.add_argument(
        '--search', 
        type=str,
        help='Search query to demonstrate retrieval'
    )
    parser.add_argument(
        '--setup-only', 
        action='store_true',
        help='Only set up database, do not process files'
    )
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = RAGPipeline()
        
        # Set up database
        if not pipeline.setup_database():
            logger.error("Database setup failed. Please check your configuration.")
            sys.exit(1)
        
        if args.setup_only:
            logger.info("Database setup completed. Exiting.")
            return
        
        # Process file if provided
        if args.file:
            success = pipeline.process_and_store(args.file, clear_existing=args.clear)
            if not success:
                logger.error("Pipeline execution failed")
                sys.exit(1)
        
        # Demonstrate search if query provided
        if args.search:
            pipeline.search_demo(args.search)
        
        # If no search query provided, show some example searches
        elif args.file:
            print("\n🎬 Running example searches...")
            example_queries = [
                "action movie with Batman",
                "prison drama about friendship",
                "science fiction about reality"
            ]
            
            for query in example_queries:
                pipeline.search_demo(query, limit=2)
                print()
        
    except KeyboardInterrupt:
        logger.info("Pipeline interrupted by user")
    except Exception as e:
        logger.error(f"Pipeline failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
