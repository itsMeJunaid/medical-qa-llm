# 🏥 Medical Q&A Assistant with RAG & LoRA Fine-tuning

A production-ready medical question-answering system powered by TinyLlama, fine-tuned with QLoRA, and augmented with FAISS vector search for evidence-based responses.

---

## ✨ Features

✅ **QLoRA Fine-tuned Model** - Efficient parameter-efficient fine-tuning with 4-bit quantization  
✅ **FAISS RAG Retrieval** - Fast semantic search over medical documents  
✅ **Prompt Grounding** - Context-aware responses from medical literature  
✅ **Safety Disclaimer** - Automatic medical advice warnings  
✅ **FastAPI Backend** - High-performance REST API  
✅ **Gradio Production UI** - Clean, professional web interface  

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    USER INTERFACE                           │
│                   (Gradio Web UI)                           │
│              http://localhost:7860                          │
└────────────────────────┬────────────────────────────────────┘
                         │ POST /predict
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   FASTAPI BACKEND                           │
│              http://localhost:8000                          │
│         • Request validation (Pydantic)                    │
│         • Model caching & warmup                           │
└────────────────────────┬────────────────────────────────────┘
                         │
        ┌────────────────┼────────────────┐
        ▼                ▼                ▼
   ┌─────────┐    ┌──────────────┐  ┌─────────┐
   │   RAG   │    │   INFERENCE  │  │ SAFETY  │
   │ Pipeline│    │   Pipeline   │  │ Filters │
   └────┬────┘    └──────┬───────┘  └─────────┘
        │                │
        │    ┌───────────┴───────────┐
        │    ▼                       ▼
        │  ┌──────────────────────────────────┐
        │  │  Fine-tuned Model (TinyLlama)    │
        │  │  • Base: TinyLlama-1.1B          │
        │  │  • LoRA Adapters                 │
        │  │  • 8-bit Quantization            │
        │  │  • Max tokens: 40                │
        │  └──────────────────────────────────┘
        │
        ▼
   ┌──────────────────────────────────┐
   │  RETRIEVAL (FAISS Vector DB)     │
   │  • 4 medical PDF documents       │
   │  • Sentence-Transformer embedder │
   │  • Top-1 semantic similarity     │
   │  • Context window: 500 chars     │
   └──────────────────────────────────┘
```

---

## 📊 Data Flow

```
User Question
      │
      ▼
┌─────────────────────┐
│ Embedding Layer     │ (Sentence-Transformers all-MiniLM-L6-v2)
│ Encode question     │
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│ FAISS Index Search  │ (Retrieve 1 most relevant chunk)
│ k=1 nearest chunks  │
└──────────┬──────────┘
           │
           ▼
┌──────────────────────────────────┐
│ Prompt Builder                   │
│ Format: "Context: ... Q: ... A:" │
└──────────┬───────────────────────┘
           │
           ▼
┌──────────────────────────────────┐
│ Model Generation                 │
│ • Tokenize (max_length=256)      │
│ • Generate (max_tokens=40)       │
│ • Extract answer after "A:"      │
└──────────┬───────────────────────┘
           │
           ▼
┌──────────────────────────────────┐
│ Post-processing                  │
│ • Add disclaimer                 │
│ • Format response                │
└──────────┬───────────────────────┘
           │
           ▼
      Response
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- CUDA 11.8+ (optional, CPU supported)
- 8GB+ RAM (4GB minimum with quantization)

### Installation

```bash
# 1. Clone and navigate
cd agentic-assistant/medical-qa-llm

# 2. Create virtual environment
python -m venv venv
.\venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirements.txt
```

### Running the System

**Option A: Automated (run.sh)**
```bash
./run.sh
```

**Option B: Manual (Two Terminals)**

Terminal 1 - FastAPI Backend:
```bash
uvicorn api.app:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2 - Gradio UI:
```bash
python ui/gradio_app.py
```

### Access Points

| Component | URL | Purpose |
|-----------|-----|---------|
| Gradio UI | http://localhost:7860 | User interface |
| FastAPI | http://localhost:8000 | REST API |
| API Docs | http://localhost:8000/docs | Swagger documentation |

---

## 📁 Project Structure

```
medical-qa-llm/
├── api/
│   └── app.py                 # FastAPI application
├── inference/
│   ├── load_model.py         # Model loading & caching
│   └── pipeline.py           # Inference pipeline
├── rag/
│   ├── retriever.py          # FAISS vector search
│   ├── prompt_builder.py     # Prompt formatting
│   └── generator.py          # Answer generation
├── training/
│   ├── qlora_train.py        # QLoRA fine-tuning
│   └── config.py             # Training configuration
├── ingestion/
│   ├── pdf_loader.py         # PDF document loading
│   └── text_chunker.py       # Document chunking
├── ui/
│   └── gradio_app.py         # Gradio interface
├── model/
│   └── finetuned/            # QLoRA adapter weights
├── vectorstore/
│   └── faiss_index/          # FAISS vector database
├── data/
│   ├── raw/                  # Original PDFs
│   └── processed/            # Chunked documents
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## ⚙️ Core Components

### 1. **Model Loading** (`inference/load_model.py`)
```
Base Model: TinyLlama-1.1B-Chat-v1.0
├── 4-bit Quantization
├── LoRA Adapters
├── Device: auto (CPU/GPU)
└── Inference Mode: eval()
```

### 2. **RAG Pipeline** (`rag/`)
```
Retriever → Prompt Builder → Generator
   ↓           ↓               ↓
FAISS      Format Context   Generate
Search     + Question        Answer
```

### 3. **API Endpoints** (`api/app.py`)
```
POST /predict
├── Input: { "prompt": "question" }
└── Output: { "response": "answer" }
```

### 4. **UI** (`ui/gradio_app.py`)
```
Clean Interface
├── Input: Medical Question (text)
├── Processing: API Call (timeout: 180s)
└── Output: Formatted Answer (HTML)
```

---

## 📈 Performance

| Metric | Value |
|--------|-------|
| Model Size | 1.1B parameters |
| Model Quantization | 8-bit |
| LoRA Rank | r=16 |
| Context Retrieval | 1 chunk (500 chars) |
| Max Generation Tokens | 40 |
| Average Response Time | 10-20 seconds |
| Max Memory Usage | ~4GB |

---

## 🔍 API Usage

### Request
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is diabetes?"}'
```

### Response
```json
{
  "response": "Diabetes is a chronic metabolic disorder characterized by high levels of glucose in the blood. There are three main types: Type 1, Type 2, and gestational diabetes. Management includes diet, exercise, and medication when needed.\n\n⚠️ Educational information only. Consult healthcare professionals."
}
```

---

## 🛠️ Configuration

### Model Parameters (`inference/load_model.py`)
- **Base Model**: TinyLlama-1.1B-Chat-v1.0
- **Quantization**: 8-bit (load_in_8bit=True)
- **Device Mapping**: auto

### Generation Parameters (`rag/generator.py`)
- **max_new_tokens**: 40
- **temperature**: 0.1
- **do_sample**: False
- **repetition_penalty**: 1.2

### RAG Parameters (`rag/retriever.py`)
- **Embedder**: all-MiniLM-L6-v2
- **k (neighbors)**: 1
- **Index**: FAISS

### API Configuration (`api/app.py`)
- **Host**: 127.0.0.1
- **Port**: 8000
- **Reload**: True

### UI Configuration (`ui/gradio_app.py`)
- **Host**: 127.0.0.1
- **Port**: 7860
- **Theme**: Soft (Purple/Blue)
- **Timeout**: 180 seconds

---

## 📚 Medical Knowledge Sources

The system is trained on:
1. **WHO Hypertension Guidelines**
2. **IDF Diabetes Recommendations 2025**
3. **IDF/IRQ Hypertension Clinical Guidelines**
4. **Medical Classification References**

---

## ⚕️ Safety & Disclaimer

The system includes:
- ✅ Automatic medical disclaimer on all responses
- ✅ Educational information only notice
- ✅ Prompt for professional consultation
- ✅ Emergency service guidance

**Important**: This tool provides educational information and should NOT be used for:
- Medical diagnosis
- Treatment decisions
- Emergency situations

Always consult qualified healthcare professionals.

---

## 🐛 Troubleshooting

### Issue: "The API took too long to respond"
**Solution**: Increase timeout in `ui/gradio_app.py` (currently 180s)

### Issue: "Cannot connect to API"
**Solution**: Ensure FastAPI is running on port 8000
```bash
uvicorn api.app:app --reload
```

### Issue: Out of Memory
**Solution**: Use smaller k in retriever or reduce max_tokens

### Issue: Model loads slowly
**Solution**: First request does model initialization (normal). Subsequent requests are faster.

---

## 📊 Tech Stack

| Layer | Technology |
|-------|-----------|
| **LLM** | TinyLlama-1.1B |
| **Fine-tuning** | QLoRA (peft) |
| **Quantization** | bitsandbytes (8-bit) |
| **RAG** | FAISS + Sentence-Transformers |
| **API** | FastAPI + Uvicorn |
| **UI** | Gradio |
| **Framework** | Transformers + PyTorch |

---

## 📝 License

Educational & Research Use

---

## 👨‍💻 Development

### Training New Model
```bash
python training/qlora_train.py --config training/config.py
```

### Building Vector Index
```bash
python ingestion/embed_store.py
```

### Testing
```bash
python rag/test.py
```

---

## 🎯 Future Improvements

- [ ] Multi-turn conversation support
- [ ] Custom knowledge base upload
- [ ] Response caching
- [ ] Rate limiting
- [ ] Authentication
- [ ] Model A/B testing
- [ ] Advanced analytics

---

## 📞 Support

For issues or questions:
1. Check troubleshooting section
2. Review API documentation at http://localhost:8000/docs
3. Check terminal logs for errors

---

**Last Updated**: December 26, 2025  
**Status**: ✅ Production Ready
