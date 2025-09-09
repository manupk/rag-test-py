"""
Embeddings module for generating vector embeddings using OpenAI's API.
"""

import logging
import time
from typing import List, Dict, Any, Optional
import openai
from langchain.schema import Document
from config import get_config, validate_environment

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingsGenerator:
    """Handle embedding generation using OpenAI's API."""
    
    def __init__(self, model: str = None, api_key: str = None):
        """
        Initialize embeddings generator.
        
        Args:
            model: OpenAI embedding model to use (defaults to config value)
            api_key: OpenAI API key (defaults to config value)
        """
        # Validate environment first
        validate_environment()
        
        config = get_config()
        self.model = model or config.EMBEDDING_MODEL
        self.api_key = api_key or config.OPENAI_API_KEY
        
        # Initialize OpenAI client
        openai.api_key = self.api_key
        self.client = openai.OpenAI(api_key=self.api_key)
        
        logger.info(f"EmbeddingsGenerator initialized with model: {self.model}")
    
    def generate_embedding(self, text: str, retry_count: int = 3) -> List[float]:
        """
        Generate embedding for a single text.
        
        Args:
            text: Text to generate embedding for
            retry_count: Number of retries on failure
            
        Returns:
            List[float]: Vector embedding
            
        Raises:
            Exception: If embedding generation fails after retries
        """
        if not text.strip():
            raise ValueError("Cannot generate embedding for empty text")
        
        for attempt in range(retry_count):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=text.strip()
                )
                
                embedding = response.data[0].embedding
                logger.debug(f"Generated embedding of dimension {len(embedding)}")
                return embedding
                
            except openai.RateLimitError as e:
                wait_time = 2 ** attempt  # Exponential backoff
                logger.warning(f"Rate limit hit, waiting {wait_time}s before retry {attempt + 1}")
                time.sleep(wait_time)
                
            except openai.APIError as e:
                logger.error(f"OpenAI API error on attempt {attempt + 1}: {str(e)}")
                if attempt == retry_count - 1:
                    raise
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Unexpected error on attempt {attempt + 1}: {str(e)}")
                if attempt == retry_count - 1:
                    raise
                time.sleep(1)
        
        raise Exception(f"Failed to generate embedding after {retry_count} attempts")
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.
        
        Args:
            texts: List of texts to generate embeddings for
            batch_size: Number of texts to process in each batch
            
        Returns:
            List[List[float]]: List of vector embeddings
        """
        if not texts:
            return []
        
        embeddings = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_num = i // batch_size + 1
            
            logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} texts)")
            
            try:
                # Filter out empty texts
                valid_texts = [text.strip() for text in batch if text.strip()]
                
                if not valid_texts:
                    logger.warning(f"Batch {batch_num} contains no valid texts")
                    embeddings.extend([[]] * len(batch))
                    continue
                
                response = self.client.embeddings.create(
                    model=self.model,
                    input=valid_texts
                )
                
                batch_embeddings = [data.embedding for data in response.data]
                embeddings.extend(batch_embeddings)
                
                # Add small delay to avoid rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"Error processing batch {batch_num}: {str(e)}")
                # Fall back to individual processing for this batch
                for text in batch:
                    try:
                        embedding = self.generate_embedding(text)
                        embeddings.append(embedding)
                    except Exception as individual_error:
                        logger.error(f"Failed to generate embedding for text: {str(individual_error)}")
                        embeddings.append([])
        
        logger.info(f"Generated {len(embeddings)} embeddings")
        return embeddings
    
    def embed_documents(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for a list of documents.
        
        Args:
            documents: List of Document objects
            
        Returns:
            List[Dict]: List of dictionaries with content, embedding, and metadata
        """
        if not documents:
            return []
        
        logger.info(f"Generating embeddings for {len(documents)} documents")
        
        # Extract text content from documents
        texts = [doc.page_content for doc in documents]
        
        # Generate embeddings
        embeddings = self.generate_embeddings_batch(texts)
        
        # Combine documents with their embeddings
        embedded_docs = []
        for doc, embedding in zip(documents, embeddings):
            if embedding:  # Only include documents with valid embeddings
                embedded_docs.append({
                    'content': doc.page_content,
                    'embedding': embedding,
                    'metadata': doc.metadata
                })
            else:
                logger.warning(f"Skipping document with failed embedding: {doc.page_content[:50]}...")
        
        logger.info(f"Successfully embedded {len(embedded_docs)} documents")
        return embedded_docs
    
    def get_embedding_dimension(self) -> int:
        """
        Get the dimension of embeddings for the current model.
        
        Returns:
            int: Embedding dimension
        """
        # Known dimensions for OpenAI models
        model_dimensions = {
            'text-embedding-3-small': 1536,
            'text-embedding-3-large': 3072,
            'text-embedding-ada-002': 1536
        }
        
        return model_dimensions.get(self.model, 1536)  # Default to 1536


def embed_movie_chunks(documents: List[Document]) -> List[Dict[str, Any]]:
    """
    Convenience function to embed movie document chunks.
    
    Args:
        documents: List of movie document chunks
        
    Returns:
        List[Dict]: Embedded documents ready for storage
    """
    embedder = EmbeddingsGenerator()
    return embedder.embed_documents(documents)


if __name__ == "__main__":
    # Example usage
    try:
        from text_processor import process_movies_file
        
        # Process the movies file
        logger.info("Processing movies.txt...")
        chunks = process_movies_file()
        
        # Generate embeddings
        logger.info("Generating embeddings...")
        embedded_docs = embed_movie_chunks(chunks)
        
        print(f"Successfully embedded {len(embedded_docs)} movie chunks")
        
        if embedded_docs:
            print(f"Embedding dimension: {len(embedded_docs[0]['embedding'])}")
            print(f"First chunk content preview: {embedded_docs[0]['content'][:100]}...")
            print(f"First chunk metadata: {embedded_docs[0]['metadata']}")
            
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
