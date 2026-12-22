"""Serve disaster scene embeddings and case retrieval independently of the agent.

Run the server from this directory using the bundled launcher. It supplies
the model and index paths and listens on port 8008 by default.

Single GPU

    CUDA_VISIBLE_DEVICES=0 bash start_server.sh

Eight GPUs

    CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash start_server.sh --tensor_parallel_size 8

API endpoints

    POST /embed       Compute an embedding for a pair of images.
    POST /retrieve    Retrieve similar disaster cases.
    GET  /health      Check the model and embedding library status.
"""

import os
import json
from pathlib import Path
import numpy as np
from typing import List, Dict, Optional, Any
from PIL import Image
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import argparse

# ============================================================
# Default paths for the model and embedding library
# ============================================================
RAG_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = str(RAG_DIR / "weight" / "QwenVL_embedding")
DEFAULT_EMBEDDING_LIB_DIR = str(RAG_DIR / "embedding_lib")

# ============================================================
# Request and response models
# ============================================================
class EmbedRequest(BaseModel):
    pre_image_path: str
    post_image_path: str
    disaster_type: str
    instruction: Optional[str] = "Represent the disaster scene for retrieval."

class EmbedResponse(BaseModel):
    embedding: List[float]
    dimension: int

class RetrieveRequest(BaseModel):
    pre_image_path: str
    post_image_path: str
    disaster_type: str
    top_k: int = 3

class RetrieveResponse(BaseModel):
    results: List[Dict[str, Any]]

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    embeddings_loaded: bool
    total_embeddings: int

# ============================================================
# RAG service
# ============================================================
class RAGService:
    def __init__(
        self,
        model_path: str,
        embedding_lib_dir: str,
        tensor_parallel_size: int = 8,
        gpu_memory_utilization: float = 0.08,
    ):
        self.model_path = model_path
        self.embedding_lib_dir = embedding_lib_dir
        self.tensor_parallel_size = tensor_parallel_size
        self.gpu_memory_utilization = gpu_memory_utilization
        
        self.llm = None
        self.embedding_ids: List[str] = []
        self.embedding_vectors: Optional[np.ndarray] = None
        self.retrieval_targets: Dict[str, Dict] = {}
        
    def load_model(self):
        """Load the embedding model with the configured vLLM settings."""
        print(f"Loading the embedding model from {self.model_path}")
        from vllm import LLM
        
        self.llm = LLM(
            model=self.model_path,
            runner="pooling",
            dtype='bfloat16',
            trust_remote_code=True,
            tensor_parallel_size=self.tensor_parallel_size,
            gpu_memory_utilization=self.gpu_memory_utilization,
            enforce_eager=True,
            max_model_len=8192,
            max_num_seqs=1,
        )
        print("Embedding model loaded.")
        
    def load_embeddings(self):
        """Load precomputed vectors, case IDs, and retrieval targets."""
        print(f"Loading the embedding library from {self.embedding_lib_dir}")
        
        # Locate the three files in the embedding library.
        vectors_path = os.path.join(self.embedding_lib_dir, "embedding_vectors.npy")
        ids_path = os.path.join(self.embedding_lib_dir, "embedding_ids.json")
        targets_path = os.path.join(self.embedding_lib_dir, "rag_retrieval_targets.json")
        
        # Load the embedding matrix.
        if os.path.exists(vectors_path):
            self.embedding_vectors = np.load(vectors_path)
            print(f"  Embedding matrix shape: {self.embedding_vectors.shape}")
        else:
            raise FileNotFoundError(f"Embedding vectors file not found: {vectors_path}")
        
        # Load the case IDs in the same order as the matrix rows.
        if os.path.exists(ids_path):
            with open(ids_path, 'r', encoding='utf-8') as f:
                self.embedding_ids = json.load(f)
            print(f"  Embedding IDs: {len(self.embedding_ids)}")
        else:
            raise FileNotFoundError(f"Embedding IDs file not found: {ids_path}")
        
        # Load the descriptions and recovery advice for each case.
        if os.path.exists(targets_path):
            with open(targets_path, 'r', encoding='utf-8') as f:
                self.retrieval_targets = json.load(f)
            print(f"  Retrieval targets: {len(self.retrieval_targets)}")
        else:
            raise FileNotFoundError(f"Retrieval targets file not found: {targets_path}")
        
        # Normalize the vectors once so each query only needs a dot product.
        self.embedding_vectors_norm = self.embedding_vectors / np.linalg.norm(
            self.embedding_vectors, axis=1, keepdims=True
        )
        print("  Embedding vectors normalized.")
        
    def _prepare_input(self, pre_image_path: str, post_image_path: str, 
                       disaster_type: str, instruction: str) -> List[Dict]:
        """Build a multimodal conversation for the embedding model."""
        content = []
        
        # Add the pre-event image first, followed by the post-event image.
        for img_path in [pre_image_path, post_image_path]:
            if img_path.startswith(('http://', 'https://')):
                image_content = img_path
            else:
                abs_path = os.path.abspath(img_path)
                image_content = 'file://' + abs_path
            content.append({'type': 'image', 'image': image_content})
        
        # Describe the disaster type and the comparison task.
        content.append({
            'type': 'text', 
            'text': f"Disaster type: {disaster_type}. Compare the pre-disaster and post-disaster satellite images."
        })
        
        conversation = [
            {"role": "system", "content": [{"type": "text", "text": instruction}]},
            {"role": "user", "content": content}
        ]
        
        return conversation
    
    def _prepare_vllm_input(self, conversation: List[Dict], 
                            pre_image_path: str, post_image_path: str) -> Dict:
        """Apply the chat template and package the images for vLLM."""
        prompt_text = self.llm.llm_engine.tokenizer.apply_chat_template(
            conversation, 
            tokenize=False, 
            add_generation_prompt=True
        )
        
        # Load the images in the same order as the conversation.
        image_objects = []
        for img_path in [pre_image_path, post_image_path]:
            if img_path.startswith(('http://', 'https://')):
                from vllm.multimodal.utils import fetch_image
                image_obj = fetch_image(img_path)
            else:
                abs_path = os.path.abspath(img_path)
                image_obj = Image.open(abs_path).convert("RGB")
            image_objects.append(image_obj)
        
        return {
            "prompt": prompt_text,
            "multi_modal_data": {"image": image_objects}
        }
    
    def embed(self, pre_image_path: str, post_image_path: str, 
              disaster_type: str, instruction: str = "Represent the disaster scene for retrieval.") -> np.ndarray:
        """Compute an embedding for a pair of disaster images."""
        if self.llm is None:
            raise RuntimeError("The embedding model has not been loaded.")
        
        conversation = self._prepare_input(pre_image_path, post_image_path, disaster_type, instruction)
        vllm_input = self._prepare_vllm_input(conversation, pre_image_path, post_image_path)
        
        outputs = self.llm.embed([vllm_input])
        embedding = np.array(outputs[0].outputs.embedding)
        
        return embedding
    
    def retrieve(self, pre_image_path: str, post_image_path: str, 
                 disaster_type: str, top_k: int = 3) -> List[Dict]:
        """Return up to top_k similar cases ranked by cosine similarity.

        Rank cases of the requested disaster type when available. If the
        library has no cases of that type, search the entire library.
        """
        # Embed the query image pair.
        query_embedding = self.embed(pre_image_path, post_image_path, disaster_type)
        
        # Normalize the query vector.
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        
        # Compute cosine similarity against every normalized embedding.
        similarities = np.dot(self.embedding_vectors_norm, query_norm)
        
        # Prefer cases of the requested disaster type.
        # Collect the corresponding row indices.
        matching_indices = []
        for i, sample_id in enumerate(self.embedding_ids):
            # Case IDs end in a numeric suffix, as in "earthquake_000" or "fire_001".
            id_type = sample_id.rsplit('_', 1)[0]
            if id_type == disaster_type:
                matching_indices.append(i)
        
        if matching_indices:
            # Rank only the matching cases and map their indices back to the full library.
            filtered_similarities = similarities[matching_indices]
            top_local_indices = np.argsort(filtered_similarities)[::-1][:top_k]
            top_indices = [matching_indices[i] for i in top_local_indices]
        else:
            # Fall back to the full library when no case matches the disaster type.
            top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Attach the description and recovery advice to each result.
        results = []
        for idx in top_indices:
            sample_id = self.embedding_ids[idx]
            target = self.retrieval_targets.get(sample_id, {})
            results.append({
                "id": sample_id,
                "similarity": float(similarities[idx]),
                "caption_answer": target.get("caption_answer", ""),
                "advice_answer": target.get("advice_answer", "")
            })
        
        return results

# ============================================================
# FastAPI application
# ============================================================
app = FastAPI(title="RAG API", description="Generate disaster scene embeddings and retrieve similar cases.")
rag_service: Optional[RAGService] = None

@app.on_event("startup")
async def startup():
    """Load the embedding library and model at startup."""
    global rag_service
    
    model_path = os.environ.get("RAG_MODEL_PATH", DEFAULT_MODEL_PATH)
    embedding_lib_dir = os.environ.get("RAG_EMBEDDING_LIB_DIR", DEFAULT_EMBEDDING_LIB_DIR)
    tp_size = int(os.environ.get("RAG_TP_SIZE", "8"))
    gpu_util = float(os.environ.get("RAG_GPU_UTIL", "0.08"))
    
    rag_service = RAGService(
        model_path=model_path,
        embedding_lib_dir=embedding_lib_dir,
        tensor_parallel_size=tp_size,
        gpu_memory_utilization=gpu_util,
    )
    rag_service.load_embeddings()
    rag_service.load_model()

@app.get("/health", response_model=HealthResponse)
async def health():
    """Report the service status, model availability, and embedding count."""
    return HealthResponse(
        status="ok",
        model_loaded=rag_service is not None and rag_service.llm is not None,
        embeddings_loaded=rag_service is not None and rag_service.embedding_vectors is not None,
        total_embeddings=len(rag_service.embedding_ids) if rag_service else 0
    )

@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest):
    """Generate an embedding for the supplied image pair."""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="The RAG service is not ready.")
    
    try:
        embedding = rag_service.embed(
            request.pre_image_path,
            request.post_image_path,
            request.disaster_type,
            request.instruction
        )
        return EmbedResponse(
            embedding=embedding.tolist(),
            dimension=len(embedding)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve(request: RetrieveRequest):
    """Retrieve similar cases for the supplied image pair."""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="The RAG service is not ready.")
    
    try:
        results = rag_service.retrieve(
            request.pre_image_path,
            request.post_image_path,
            request.disaster_type,
            request.top_k
        )
        return RetrieveResponse(results=results)
    except Exception as e:
        import traceback
        error_detail = traceback.format_exc()
        print(f"[ERROR] Request to /retrieve failed.\n{error_detail}")
        raise HTTPException(status_code=500, detail=f"{str(e)}\n\n{error_detail}")

# ============================================================
# HTTP client for the agent
# ============================================================
class RAGClient:
    """Access the RAG API from the agent."""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url.rstrip("/")
        
    def embed(self, pre_image_path: str, post_image_path: str, 
              disaster_type: str, instruction: str = "Represent the disaster scene for retrieval.") -> List[float]:
        """Request an embedding for the image pair."""
        import requests
        
        response = requests.post(
            f"{self.base_url}/embed",
            json={
                "pre_image_path": pre_image_path,
                "post_image_path": post_image_path,
                "disaster_type": disaster_type,
                "instruction": instruction
            }
        )
        response.raise_for_status()
        return response.json()["embedding"]
    
    def retrieve(self, pre_image_path: str, post_image_path: str, 
                 disaster_type: str, top_k: int = 3) -> List[Dict]:
        """Request similar disaster cases."""
        import requests
        
        response = requests.post(
            f"{self.base_url}/retrieve",
            json={
                "pre_image_path": pre_image_path,
                "post_image_path": post_image_path,
                "disaster_type": disaster_type,
                "top_k": top_k
            }
        )
        response.raise_for_status()
        return response.json()["results"]
    
    def health(self) -> Dict:
        """Return the RAG service health report."""
        import requests
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

# ============================================================
# Command-line entry point
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the DisasterAgent RAG API server.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host address to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH,
                        help="Path to the embedding model")
    parser.add_argument("--embedding_lib_dir", type=str, default=DEFAULT_EMBEDDING_LIB_DIR,
                        help="Directory containing embedding_vectors.npy, embedding_ids.json, and rag_retrieval_targets.json")
    parser.add_argument("--tensor_parallel_size", type=int, default=8,
                        help="Number of GPUs used for tensor parallelism")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.08,
                        help="Fraction of GPU memory available to vLLM")
    args = parser.parse_args()
    
    # Pass the command-line settings to the application startup handler.
    os.environ["RAG_MODEL_PATH"] = args.model_path
    os.environ["RAG_EMBEDDING_LIB_DIR"] = args.embedding_lib_dir
    os.environ["RAG_TP_SIZE"] = str(args.tensor_parallel_size)
    os.environ["RAG_GPU_UTIL"] = str(args.gpu_memory_utilization)
    
    # Display the active configuration and start the server.
    print("=" * 60)
    print("DisasterAgent RAG API")
    print("=" * 60)
    print(f"Model path: {args.model_path}")
    print(f"Embedding library: {args.embedding_lib_dir}")
    print(f"Tensor parallel size: {args.tensor_parallel_size}")
    print(f"GPU memory utilization: {args.gpu_memory_utilization}")
    print(f"Listening on {args.host}:{args.port}")
    print("=" * 60)
    
    uvicorn.run(app, host=args.host, port=args.port)
