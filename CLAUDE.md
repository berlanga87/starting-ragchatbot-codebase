# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

### Running the Application
```bash
# Quick start using the provided script
chmod +x run.sh
./run.sh

# Manual start from backend directory
cd backend && uv run uvicorn app:app --reload --port 8000
```

### Package Management
```bash
# Install dependencies
uv sync

# Install dev dependencies (includes code quality tools)
uv sync --group dev

# Run any Python module
uv run [module_name]
```

### Code Quality Tools

```bash
# Auto-format code (isort + black)
uv run isort backend/ main.py
uv run black backend/ main.py

# Run linting
uv run flake8 backend/ main.py

# Run type checking  
uv run mypy backend/ main.py

# Run tests
uv run pytest backend/tests/ -v

# Convenient Python scripts for quality checks
python format_code.py   # Auto-format all code
python check_quality.py # Run all quality checks
```

### Environment Setup
- Create `.env` file in root with `ANTHROPIC_API_KEY=your_api_key`
- Python 3.13+ required
- Uses `uv` package manager

## Architecture Overview

This is a **Retrieval-Augmented Generation (RAG) system** for querying course materials with the following layered architecture:

### Core Components
- **FastAPI Backend** (`backend/app.py`): REST API with CORS, static file serving
- **RAG System** (`backend/rag_system.py`): Main orchestrator coordinating all components
- **Vector Store** (`backend/vector_store.py`): ChromaDB-based semantic search with dual collections
- **AI Generator** (`backend/ai_generator.py`): Anthropic Claude integration with tool calling
- **Frontend**: Vanilla HTML/CSS/JS chat interface

### Data Processing Pipeline
1. **Document Processor** (`backend/document_processor.py`): Chunks course documents
2. **Vector Store**: Maintains two ChromaDB collections:
   - `course_catalog`: Course metadata for name resolution
   - `course_content`: Chunked course content for semantic search
3. **Search Tools** (`backend/search_tools.py`): Tool-based architecture for Claude function calling
4. **Session Manager** (`backend/session_manager.py`): Conversation history management

### Key Patterns
- **Tool-based Search**: Claude uses function calling to search course content
- **Dual Vector Collections**: Separate metadata and content collections for efficient search
- **Session Management**: Maintains conversation context across queries
- **Modular Design**: Each component has clear separation of concerns

### Data Models
- `Course`: Represents course with lessons and metadata
- `CourseChunk`: Text chunks with course/lesson context
- `SearchResults`: Structured search results with error handling

## File Structure Highlights
```
backend/
├── app.py              # FastAPI application and API endpoints
├── rag_system.py       # Main RAG orchestrator
├── vector_store.py     # ChromaDB vector storage
├── ai_generator.py     # Claude API integration
├── search_tools.py     # Function calling tools
├── document_processor.py # Text chunking
├── session_manager.py  # Conversation history
├── models.py          # Data models
└── config.py          # Configuration management

frontend/               # Static web interface
docs/                  # Course material documents
```

## Development Notes
- Uses ChromaDB for vector storage at `./chroma_db`
- Course documents loaded from `docs/` folder on startup
- Web interface available at `http://localhost:8000`
- API docs at `http://localhost:8000/docs`
- Code quality tools configured: Black, isort, flake8, mypy, pytest
- Run `python check_quality.py` before committing changes