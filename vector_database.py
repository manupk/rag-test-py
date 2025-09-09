"""
Vector database module for storing and retrieving embeddings using Supabase with pgvector.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import json
from supabase import create_client, Client
from config import get_config, validate_environment

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VectorDatabase:
    """Handle vector database operations with Supabase and pgvector."""
    
    def __init__(self):
        """Initialize vector database connection."""
        # Validate environment first
        validate_environment()
        
        config = get_config()
        self.supabase: Client = create_client(
            config.SUPABASE_URL, 
            config.SUPABASE_ANON_KEY
        )
        self.table_name = config.TABLE_NAME
        
        logger.info(f"VectorDatabase initialized with table: {self.table_name}")
    
    def store_embeddings(self, embedded_docs: List[Dict[str, Any]]) -> bool:
        """
        Store embedded documents in the vector database.
        
        Args:
            embedded_docs: List of dictionaries with 'content', 'embedding', and 'metadata'
            
        Returns:
            bool: True if successful, False otherwise
        """
        if not embedded_docs:
            logger.warning("No embedded documents to store")
            return True
        
        try:
            # Prepare data for insertion
            records = []
            for doc in embedded_docs:
                record = {
                    'content': doc['content'],
                    'embedding': doc['embedding'],
                    'metadata': doc.get('metadata', {})
                }
                records.append(record)
            
            # Insert records in batches
            batch_size = 100
            total_inserted = 0
            
            for i in range(0, len(records), batch_size):
                batch = records[i:i + batch_size]
                
                result = self.supabase.table(self.table_name).insert(batch).execute()
                
                if result.data:
                    total_inserted += len(result.data)
                    logger.info(f"Inserted batch of {len(result.data)} records")
                else:
                    logger.error(f"Failed to insert batch starting at index {i}")
                    return False
            
            logger.info(f"Successfully stored {total_inserted} embedded documents")
            return True
            
        except Exception as e:
            logger.error(f"Error storing embeddings: {str(e)}")
            return False
    
    def search_similar(self, query_embedding: List[float], 
                      limit: int = 5, 
                      threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Search for similar documents using vector similarity.
        
        Args:
            query_embedding: Query vector embedding
            limit: Maximum number of results to return
            threshold: Minimum similarity threshold (0-1)
            
        Returns:
            List[Dict]: Similar documents with similarity scores
        """
        try:
            # Use the custom search function created in the database schema
            result = self.supabase.rpc(
                'search_similar_movies',
                {
                    'query_embedding': query_embedding,
                    'match_threshold': threshold,
                    'match_count': limit
                }
            ).execute()
            
            if result.data:
                logger.info(f"Found {len(result.data)} similar documents")
                return result.data
            else:
                logger.info("No similar documents found")
                return []
                
        except Exception as e:
            logger.error(f"Error searching similar documents: {str(e)}")
            return []
    
    def get_all_documents(self, limit: int = None) -> List[Dict[str, Any]]:
        """
        Retrieve all documents from the database.
        
        Args:
            limit: Maximum number of documents to retrieve
            
        Returns:
            List[Dict]: All documents in the database
        """
        try:
            query = self.supabase.table(self.table_name).select("*")
            
            if limit:
                query = query.limit(limit)
            
            result = query.execute()
            
            if result.data:
                logger.info(f"Retrieved {len(result.data)} documents")
                return result.data
            else:
                logger.info("No documents found in database")
                return []
                
        except Exception as e:
            logger.error(f"Error retrieving documents: {str(e)}")
            return []
    
    def delete_all_documents(self) -> bool:
        """
        Delete all documents from the database.
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            result = self.supabase.table(self.table_name).delete().neq('id', 0).execute()
            logger.info("Deleted all documents from database")
            return True
            
        except Exception as e:
            logger.error(f"Error deleting documents: {str(e)}")
            return False
    
    def get_document_count(self) -> int:
        """
        Get the total number of documents in the database.
        
        Returns:
            int: Number of documents
        """
        try:
            result = self.supabase.table(self.table_name).select("id", count="exact").execute()
            count = result.count if result.count is not None else 0
            logger.info(f"Database contains {count} documents")
            return count
            
        except Exception as e:
            logger.error(f"Error getting document count: {str(e)}")
            return 0
    
    def search_by_content(self, search_text: str, limit: int = 10) -> List[Dict[str, Any]]:
        """
        Search documents by text content (not vector similarity).
        
        Args:
            search_text: Text to search for
            limit: Maximum number of results
            
        Returns:
            List[Dict]: Matching documents
        """
        try:
            result = self.supabase.table(self.table_name)\
                .select("*")\
                .ilike('content', f'%{search_text}%')\
                .limit(limit)\
                .execute()
            
            if result.data:
                logger.info(f"Found {len(result.data)} documents matching '{search_text}'")
                return result.data
            else:
                logger.info(f"No documents found matching '{search_text}'")
                return []
                
        except Exception as e:
            logger.error(f"Error searching by content: {str(e)}")
            return []


class VectorSearcher:
    """Helper class for performing vector searches."""
    
    def __init__(self):
        """Initialize vector searcher."""
        self.db = VectorDatabase()
        
        # Import embeddings generator for query embedding
        from embeddings import EmbeddingsGenerator
        self.embedder = EmbeddingsGenerator()
    
    def search_by_text(self, query_text: str, 
                      limit: int = 5, 
                      threshold: float = 0.7) -> List[Dict[str, Any]]:
        """
        Search for similar documents using a text query.
        
        Args:
            query_text: Text query to search for
            limit: Maximum number of results
            threshold: Minimum similarity threshold
            
        Returns:
            List[Dict]: Similar documents with similarity scores
        """
        try:
            # Generate embedding for the query text
            query_embedding = self.embedder.generate_embedding(query_text)
            
            # Search for similar documents
            results = self.db.search_similar(query_embedding, limit, threshold)
            
            return results
            
        except Exception as e:
            logger.error(f"Error in text search: {str(e)}")
            return []


if __name__ == "__main__":
    # Example usage
    try:
        db = VectorDatabase()
        
        # Check database connection and document count
        count = db.get_document_count()
        print(f"Database contains {count} documents")
        
        if count > 0:
            # Example search
            searcher = VectorSearcher()
            results = searcher.search_by_text("action movie with Batman", limit=3)
            
            print(f"\nSearch results for 'action movie with Batman':")
            for i, result in enumerate(results, 1):
                print(f"{i}. Similarity: {result.get('similarity', 'N/A'):.3f}")
                print(f"   Content: {result['content'][:100]}...")
                print()
        
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
