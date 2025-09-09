# RAG Demo Project

A complete Retrieval-Augmented Generation (RAG) demonstration project using Python, LangChain, OpenAI embeddings, and Supabase vector database.

## 🎯 Project Overview

This project demonstrates a full RAG pipeline that:
1. **Processes text data** from `movies.txt` using LangChain text splitters
2. **Generates embeddings** using OpenAI's text-embedding-3-small model
3. **Stores vectors** in a Supabase database with pgvector extension
4. **Enables semantic search** for similar content retrieval

## 🏗️ Architecture

```
movies.txt → Text Processing → Embedding Generation → Vector Storage → Search
    ↓              ↓                    ↓                  ↓           ↓
LangChain    Chunk splitting    OpenAI API         Supabase      Similarity
splitter     & metadata       embeddings         pgvector       search
```

## 📋 Prerequisites

- Python 3.8+
- OpenAI API account and API key
- Supabase account with a project set up
- pgvector extension enabled in Supabase

## 🚀 Quick Start

### 1. Clone and Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
```

### 2. Configure Environment Variables

Edit `.env` file with your credentials:

```env
# OpenAI API Configuration
OPENAI_API_KEY=your_openai_api_key_here

# Supabase Configuration
SUPABASE_URL=your_supabase_project_url_here
SUPABASE_ANON_KEY=your_supabase_anon_key_here

# Optional: Customize settings
EMBEDDING_MODEL=text-embedding-3-small
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
```

### 3. Set Up Supabase Database

1. Go to your Supabase project dashboard
2. Navigate to SQL Editor
3. Run the SQL commands from `database_schema.sql`:

```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the movie_embeddings table
-- (see database_schema.sql for complete schema)
```

### 4. Run the Pipeline

```bash
# Process movies.txt and store embeddings
python main.py --file movies.txt --clear

# Search for similar content
python main.py --search "action movie with Batman"
```

## 📁 Project Structure

```
rag-test-py/
├── main.py                 # Main pipeline orchestrator
├── config.py              # Configuration management
├── text_processor.py      # Text chunking with LangChain
├── embeddings.py          # OpenAI embedding generation
├── vector_database.py     # Supabase vector operations
├── database_setup.py      # Database initialization
├── database_schema.sql    # SQL schema for Supabase
├── test_rag_pipeline.py   # Test suite
├── movies.txt            # Sample movie data
├── requirements.txt      # Python dependencies
├── .env.example         # Environment template
└── README.md           # This file
```

## 🔧 Configuration Options

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | Your OpenAI API key | Required |
| `SUPABASE_URL` | Supabase project URL | Required |
| `SUPABASE_ANON_KEY` | Supabase anonymous key | Required |
| `EMBEDDING_MODEL` | OpenAI embedding model | `text-embedding-3-small` |
| `CHUNK_SIZE` | Text chunk size in characters | `1000` |
| `CHUNK_OVERLAP` | Overlap between chunks | `200` |

## 🎮 Usage Examples

### Basic Pipeline Execution
```bash
# Process and store all movie data
python main.py --file movies.txt --clear
```

### Search Examples
```bash
# Search for action movies
python main.py --search "action movie with superhero"

# Search for dramas
python main.py --search "prison drama about friendship"

# Search for sci-fi
python main.py --search "science fiction about reality"
```

### Testing
```bash
# Run automated tests
pytest test_rag_pipeline.py -v

# Run manual tests
python test_rag_pipeline.py
```

## 🧪 Testing

The project includes comprehensive tests:

- **Unit tests** for individual components
- **Integration tests** for the complete pipeline
- **Manual tests** for environment validation

Run tests to verify your setup:
```bash
python test_rag_pipeline.py
```

## 📊 Database Schema

The Supabase table structure:

```sql
CREATE TABLE movie_embeddings (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding VECTOR(1536),
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);
```

## 🔍 How It Works

1. **Text Processing**: `text_processor.py` uses LangChain's `RecursiveCharacterTextSplitter` to break down the movie descriptions into manageable chunks with configurable size and overlap.

2. **Embedding Generation**: `embeddings.py` calls OpenAI's API to generate 1536-dimensional vector embeddings for each text chunk.

3. **Vector Storage**: `vector_database.py` stores the text chunks and their embeddings in Supabase using the pgvector extension for efficient similarity search.

4. **Semantic Search**: The system can find similar content using cosine similarity between query embeddings and stored vectors.

## 🚨 Troubleshooting

### Common Issues

**Environment Variables Missing**
```bash
# Check your .env file exists and has all required variables
python -c "from config import validate_environment; validate_environment()"
```

**Database Connection Issues**
- Verify Supabase URL and keys are correct
- Ensure pgvector extension is enabled
- Check that the database schema has been created

**OpenAI API Issues**
- Verify API key is valid and has credits
- Check internet connection
- Monitor rate limits

**Import Errors**
```bash
# Install all dependencies
pip install -r requirements.txt
```

## 🎯 Next Steps

- Add more sophisticated text preprocessing
- Implement different embedding models comparison
- Add web interface for search
- Implement hybrid search (keyword + semantic)
- Add document metadata filtering
- Implement incremental updates

## 📝 License

This project is for educational purposes. Please ensure you comply with OpenAI's and Supabase's terms of service.
