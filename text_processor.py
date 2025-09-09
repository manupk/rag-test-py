"""
Text processing module for splitting documents into chunks using LangChain.
"""

import logging
from typing import List, Dict, Any
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from config import get_config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TextProcessor:
    """Handle text processing and chunking operations."""
    
    def __init__(self, chunk_size: int = None, chunk_overlap: int = None):
        """
        Initialize text processor with chunking parameters.
        
        Args:
            chunk_size: Size of each text chunk (defaults to config value)
            chunk_overlap: Overlap between chunks (defaults to config value)
        """
        config = get_config()
        self.chunk_size = chunk_size or config.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or config.CHUNK_OVERLAP
        
        # Initialize the text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        logger.info(f"TextProcessor initialized with chunk_size={self.chunk_size}, "
                   f"chunk_overlap={self.chunk_overlap}")
    
    def load_text_file(self, file_path: str) -> str:
        """
        Load text content from a file.
        
        Args:
            file_path: Path to the text file
            
        Returns:
            str: Content of the file
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            IOError: If there's an error reading the file
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            logger.info(f"Loaded {len(content)} characters from {file_path}")
            return content
            
        except FileNotFoundError:
            logger.error(f"File not found: {file_path}")
            raise
        except IOError as e:
            logger.error(f"Error reading file {file_path}: {str(e)}")
            raise
    
    def split_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Document]:
        """
        Split text into chunks using LangChain's text splitter.
        
        Args:
            text: Text content to split
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List[Document]: List of document chunks with metadata
        """
        if not text.strip():
            logger.warning("Empty text provided for splitting")
            return []
        
        # Create a document with metadata
        base_metadata = metadata or {}
        document = Document(page_content=text, metadata=base_metadata)
        
        # Split the document into chunks
        chunks = self.text_splitter.split_documents([document])
        
        # Add chunk-specific metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                'chunk_index': i,
                'chunk_size': len(chunk.page_content),
                'total_chunks': len(chunks)
            })
        
        logger.info(f"Split text into {len(chunks)} chunks")
        return chunks
    
    def process_file(self, file_path: str, metadata: Dict[str, Any] = None) -> List[Document]:
        """
        Load and process a text file into chunks.
        
        Args:
            file_path: Path to the text file
            metadata: Optional metadata to attach to each chunk
            
        Returns:
            List[Document]: List of document chunks with metadata
        """
        try:
            # Load the text file
            text_content = self.load_text_file(file_path)
            
            # Add file-specific metadata
            file_metadata = metadata or {}
            file_metadata.update({
                'source_file': file_path,
                'original_length': len(text_content)
            })
            
            # Split the text into chunks
            chunks = self.split_text(text_content, file_metadata)
            
            logger.info(f"Successfully processed {file_path} into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error processing file {file_path}: {str(e)}")
            raise
    
    def get_chunk_stats(self, chunks: List[Document]) -> Dict[str, Any]:
        """
        Get statistics about the text chunks.
        
        Args:
            chunks: List of document chunks
            
        Returns:
            Dict with chunk statistics
        """
        if not chunks:
            return {'total_chunks': 0}
        
        chunk_sizes = [len(chunk.page_content) for chunk in chunks]
        
        stats = {
            'total_chunks': len(chunks),
            'min_chunk_size': min(chunk_sizes),
            'max_chunk_size': max(chunk_sizes),
            'avg_chunk_size': sum(chunk_sizes) / len(chunk_sizes),
            'total_characters': sum(chunk_sizes)
        }
        
        return stats


def process_movies_file() -> List[Document]:
    """
    Convenience function to process the movies.txt file.
    
    Returns:
        List[Document]: Processed movie chunks
    """
    processor = TextProcessor()
    return processor.process_file('movies.txt', {'content_type': 'movie_descriptions'})


if __name__ == "__main__":
    # Example usage
    try:
        chunks = process_movies_file()
        processor = TextProcessor()
        stats = processor.get_chunk_stats(chunks)
        
        print(f"Processed movies.txt:")
        print(f"- Total chunks: {stats['total_chunks']}")
        print(f"- Average chunk size: {stats['avg_chunk_size']:.1f} characters")
        print(f"- Total characters: {stats['total_characters']}")
        
        # Show first chunk as example
        if chunks:
            print(f"\nFirst chunk preview:")
            print(f"Content: {chunks[0].page_content[:200]}...")
            print(f"Metadata: {chunks[0].metadata}")
            
    except Exception as e:
        logger.error(f"Error in main execution: {str(e)}")
