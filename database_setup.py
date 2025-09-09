"""
Database setup module for creating and managing Supabase tables.
"""

import logging
from supabase import create_client, Client
from config import get_config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DatabaseSetup:
    """Handle database setup and table creation."""
    
    def __init__(self):
        """Initialize database setup with Supabase client."""
        config = get_config()
        self.supabase: Client = create_client(
            config.SUPABASE_URL, 
            config.SUPABASE_ANON_KEY
        )
        self.table_name = config.TABLE_NAME
    
    def create_table(self) -> bool:
        """
        Create the movie_embeddings table with proper schema.
        
        Returns:
            bool: True if successful, False otherwise.
        """
        try:
            # Read the SQL schema file
            with open('database_schema.sql', 'r') as file:
                sql_commands = file.read()
            
            # Execute the SQL commands
            # Note: This requires database admin privileges
            # In a real scenario, you would run this SQL directly in Supabase SQL editor
            logger.info("Database schema loaded. Please run the SQL commands in database_schema.sql")
            logger.info("in your Supabase SQL editor to create the required tables and functions.")
            
            return True
            
        except Exception as e:
            logger.error(f"Error setting up database: {str(e)}")
            return False
    
    def check_table_exists(self) -> bool:
        """
        Check if the movie_embeddings table exists.
        
        Returns:
            bool: True if table exists, False otherwise.
        """
        try:
            # Try to query the table (this will fail if table doesn't exist)
            result = self.supabase.table(self.table_name).select("id").limit(1).execute()
            logger.info(f"Table '{self.table_name}' exists and is accessible.")
            return True
            
        except Exception as e:
            logger.warning(f"Table '{self.table_name}' may not exist or is not accessible: {str(e)}")
            return False
    
    def clear_table(self) -> bool:
        """
        Clear all data from the movie_embeddings table.
        
        Returns:
            bool: True if successful, False otherwise.
        """
        try:
            result = self.supabase.table(self.table_name).delete().neq('id', 0).execute()
            logger.info(f"Cleared all data from table '{self.table_name}'.")
            return True
            
        except Exception as e:
            logger.error(f"Error clearing table: {str(e)}")
            return False


def setup_database():
    """Main function to set up the database."""
    try:
        db_setup = DatabaseSetup()
        
        # Check if table exists
        if db_setup.check_table_exists():
            logger.info("Database setup appears to be complete.")
        else:
            logger.info("Setting up database...")
            db_setup.create_table()
            
    except Exception as e:
        logger.error(f"Database setup failed: {str(e)}")
        raise


if __name__ == "__main__":
    setup_database()
