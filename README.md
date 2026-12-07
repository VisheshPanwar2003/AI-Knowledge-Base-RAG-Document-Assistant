# AI Knowledge Base – RAG Document Assistant

An AI-powered knowledge base that allows users to upload documents, search their content using semantic retrieval, and get context-aware answers through Retrieval-Augmented Generation (RAG).

The application combines a React-based frontend, Node.js backend, and Python-based RAG service to provide document-grounded AI conversations with source citations.

## Features

- **Document Management:** Upload and manage PDF, DOCX, and TXT documents.
- **Document Processing:** Extract text, split content into smaller chunks, and prepare documents for embedding generation.
- **Semantic Search:** Retrieve relevant document sections using vector similarity search with ChromaDB.
- **AI-Powered Q&A:** Generate context-aware responses using Google Gemini based on retrieved document content.
- **Source Citations:** Display relevant document references alongside generated answers.
- **Authentication:** Secure user authentication using JWT and password hashing.
- **Knowledge Base Management:** Create and manage separate knowledge bases for organizing documents.
- **Chat History:** Maintain persistent conversations for individual knowledge bases.
- **Access Control:** Restrict document and conversation access to authorized users.

## Tech Stack

| Category | Technologies |
|---|---|
| Frontend | React.js, TypeScript, Tailwind CSS |
| Backend | Node.js, Express.js |
| AI Service | Python, FastAPI |
| LLM | Google Gemini |
| Embeddings | Gemini Embedding API |
| Vector Database | ChromaDB |
| Database | MongoDB, Mongoose |
| Authentication | JWT, bcrypt |
| Document Processing | PDF.js, Mammoth |
| API Testing | Postman |
| Version Control | Git, GitHub |

## Architecture

The application follows a modular architecture with separate responsibilities for application management and AI processing.

```text
                  React Frontend
                       |
                       v
                Node.js + Express
                       |
             ---------------------
             |                   |
             v                   v
        MongoDB              FastAPI
    (Users, Chats,               |
     Documents)                  v
                          RAG Pipeline
                                |
                    -----------------------
                    |          |          |
                    v          v          v
                 Parsing    Embedding  Retrieval
                               |          |
                               v          v
                            Gemini     ChromaDB
                               |
                               v
                         Context + Query
                               |
                               v
                         Gemini LLM
                               |
                               v
                       Answer + Sources
```

## RAG Workflow

### 1. Document Ingestion

- Users upload supported documents.
- Extract text from PDF, DOCX, and TXT files.
- Split extracted content into smaller, overlapping chunks.
- Generate vector embeddings for each chunk.
- Store embeddings and associated metadata in ChromaDB.

### 2. Question Answering

- Receive a user's question.
- Generate an embedding for the query.
- Perform semantic similarity search against ChromaDB.
- Retrieve the most relevant document chunks.
- Pass retrieved context and the question to Google Gemini.
- Generate a context-grounded response with document citations.

### 3. Response Generation

The system uses retrieved document content as context and instructs the LLM to answer using the available information. If sufficient context is unavailable, the system should indicate that the answer could not be found in the uploaded documents.

## Project Structure

```text
ai-knowledge-base/
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   └── hooks/
│   └── package.json
│
├── backend/
│   ├── src/
│   │   ├── config/
│   │   ├── controllers/
│   │   ├── middleware/
│   │   ├── models/
│   │   ├── routes/
│   │   └── services/
│   └── package.json
│
├── rag-service/
│   ├── app/
│   │   ├── routes/
│   │   ├── services/
│   │   ├── ingestion/
│   │   ├── retrieval/
│   │   └── embeddings/
│   ├── requirements.txt
│   └── main.py
│
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Node.js and npm
- Python 3.10+
- MongoDB
- ChromaDB
- Google Gemini API key

### 1. Clone the Repository

```bash
git clone <repository-url>
cd ai-knowledge-base
```

### 2. Configure the Backend

```bash
cd backend
npm install
```

Create a `.env` file:

```env
PORT=5000
MONGODB_URI=your_mongodb_connection_string
JWT_SECRET=your_jwt_secret
RAG_SERVICE_URL=http://localhost:8000
```

Start the backend:

```bash
npm run dev
```

### 3. Configure the RAG Service

```bash
cd rag-service
python -m venv venv
```

Activate the virtual environment:

**Windows**
```bash
venv\Scripts\activate
```

**macOS / Linux**
```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create a `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key
CHROMA_DB_PATH=./chroma_db
```

Start FastAPI:

```bash
uvicorn app.main:app --reload --port 8000
```

### 4. Configure the Frontend

```bash
cd frontend
npm install
npm run dev
```

Open the local development URL displayed by Vite.

## Environment Variables

| Variable | Description |
|---|---|
| `PORT` | Express server port |
| `MONGODB_URI` | MongoDB connection string |
| `JWT_SECRET` | JWT signing secret |
| `RAG_SERVICE_URL` | Python RAG service URL |
| `GEMINI_API_KEY` | Google Gemini API key |
| `CHROMA_DB_PATH` | Local ChromaDB persistence directory |

## API Modules

| Module | Responsibilities |
|---|---|
| Authentication | Registration, login, JWT verification |
| Knowledge Bases | Create, retrieve, and manage knowledge bases |
| Documents | Upload, retrieve, and delete documents |
| RAG Service | Document ingestion, embeddings, and retrieval |
| Chat | Question answering and conversation history |

## Future Enhancements

- Hybrid search combining keyword and vector retrieval.
- Reranking for improved retrieval relevance.
- Streaming AI responses.
- Conversation-aware retrieval.
- RAG evaluation using retrieval and answer-quality metrics.
- Support for additional document formats.
- Improved document processing and ingestion pipelines.

## License

This project is developed for educational and portfolio purposes.
