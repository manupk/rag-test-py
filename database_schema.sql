-- Enable the pgvector extension for vector operations
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the movie_embeddings table
CREATE TABLE IF NOT EXISTS movie_embeddings (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(1536), -- OpenAI text-embedding-3-small produces 1536-dimensional vectors
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create an index on the embedding column for faster similarity searches
CREATE INDEX IF NOT EXISTS movie_embeddings_embedding_idx 
ON movie_embeddings USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);

-- Create an index on created_at for time-based queries
CREATE INDEX IF NOT EXISTS movie_embeddings_created_at_idx 
ON movie_embeddings (created_at);

-- Create a function to automatically update the updated_at timestamp
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Create a trigger to automatically update the updated_at column
CREATE TRIGGER update_movie_embeddings_updated_at 
    BEFORE UPDATE ON movie_embeddings 
    FOR EACH ROW 
    EXECUTE FUNCTION update_updated_at_column();

-- Create a function for similarity search
CREATE OR REPLACE FUNCTION search_similar_movies(
    query_embedding VECTOR(1536),
    match_threshold FLOAT DEFAULT 0.7,
    match_count INT DEFAULT 5
)
RETURNS TABLE (
    id BIGINT,
    content TEXT,
    metadata JSONB,
    similarity FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        movie_embeddings.id,
        movie_embeddings.content,
        movie_embeddings.metadata,
        1 - (movie_embeddings.embedding <=> query_embedding) AS similarity
    FROM movie_embeddings
    WHERE 1 - (movie_embeddings.embedding <=> query_embedding) > match_threshold
    ORDER BY movie_embeddings.embedding <=> query_embedding
    LIMIT match_count;
END;
$$ LANGUAGE plpgsql;
