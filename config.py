"""
Configuration module for RAG demo project.
Handles environment variables and application settings.
"""

import os
from dotenv import load_dotenv
from typing import Optional

# Load environment variables from .env file
load_dotenv()

class Config:
    """Configuration class for RAG demo application."""
    
    # OpenAI Configuration
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    
    # Supabase Configuration
    SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
    SUPABASE_ANON_KEY: str = os.getenv("SUPABASE_ANON_KEY", "")
    
    # Text Processing Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Database Configuration
    TABLE_NAME: str = "movie_embeddings"
    
    @classmethod
    def validate_config(cls) -> list[str]:
        """
        Validate that all required configuration values are present.
        
        Returns:
            List of missing configuration keys.
        """
        missing_keys = []
        
        if not cls.OPENAI_API_KEY:
            missing_keys.append("OPENAI_API_KEY")
        
        if not cls.SUPABASE_URL:
            missing_keys.append("SUPABASE_URL")
            
        if not cls.SUPABASE_ANON_KEY:
            missing_keys.append("SUPABASE_ANON_KEY")
            
        return missing_keys
    
    @classmethod
    def is_valid(cls) -> bool:
        """Check if all required configuration is present."""
        return len(cls.validate_config()) == 0


def get_config() -> Config:
    """Get configuration instance."""
    return Config()


def validate_environment() -> None:
    """
    Validate environment configuration and raise error if invalid.
    
    Raises:
        ValueError: If required environment variables are missing.
    """
    config = get_config()
    missing_keys = config.validate_config()
    
    if missing_keys:
        raise ValueError(
            f"Missing required environment variables: {', '.join(missing_keys)}. "
            f"Please check your .env file or environment configuration."
        )
