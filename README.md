# 🧠 DocuMind

An intelligent, self-hosted web application that lets you upload your private documents and ask questions in real-time. DocuMind uses **Retrieval-Augmented Generation (RAG)** to safely fetch dynamic context from your files without retaining long-term memory. 

Powered entirely by **OpenRouter** ecosystem and **Streamlit**.

## 🏗️ Architecture

```mermaid
graph TD;
    User[User] -->|Upload File .pdf / .txt| Frontend(Streamlit Frontend);
    Frontend -->|Send bytes| Processor(Document Processor);
    Processor -->|Chunk Text| DB[(ChromaDB In-Memory)];
    
    User -->|Ask Question| Query(Query Input);
    Query --> Retriever[Similarity Search];
    DB --> |Top 3 context chunks| Retriever;
    
    Retriever -->|Context + Query| LLM(OpenRouter API);
    LLM -->|Synthesized Answer| Frontend;
```

## 🚀 Quick Setup

Ensure you have Python installed on your system.

**1. Clone the repository**
```bash
git clone https://github.com/your-username/DocuMind.git
cd DocuMind
```

**2. Setup Virtual Environment**
```bash
python -m venv venv
```
Activate on Windows: `.\venv\Scripts\Activate.ps1`
Activate on Mac/Linux: `source venv/bin/activate`

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

**4. Set up Environment Variables**
Create a `.env` file in the root directory and add your OpenRouter API key:
```env
OPENROUTER_API_KEY=your_key_here
```
*(Your `.env` file is safely ignored via git!)*

**5. Run the Application**
```bash
streamlit run app.py
```

## 🛠️ Tech Stack
- **Frontend**: [Streamlit](https://streamlit.io/)
- **Backend Flow**: [LangChain](https://www.langchain.com/)
- **Vector Database**: [ChromaDB](https://www.trychroma.com/) (Ephemeral Sandbox execution)
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace
- **LLM Engine**: Dynamic remote connections via [OpenRouter](https://openrouter.ai/)


## ☁️ Deployment Note
DocuMind does not persist its Vector store to disk. Instead, the user session safely encapsulates document memories. When deploying to a host like **Streamlit Community Cloud**, simply push your branch and map your `OPENROUTER_API_KEY` into the Streamlit Secrets management dashboard.
