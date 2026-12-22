"""Access the DisasterAgent RAG service from a Python application.

Retrieve similar cases from a running server.

    from rag_client import RAGClient

    client = RAGClient(base_url="http://localhost:8008")
    results = client.retrieve(
        pre_image_path="/path/to/pre.png",
        post_image_path="/path/to/post.png",
        disaster_type="earthquake",
        top_k=3,
    )
"""

import requests
from typing import List, Dict, Optional


class RAGClient:
    """HTTP client for the DisasterAgent RAG service."""
    
    def __init__(self, base_url: str = "http://localhost:8008"):
        """Initialize the client with the base URL of the RAG API."""
        self.base_url = base_url.rstrip("/")
    
    def health(self) -> Dict:
        """Return the service status and the loading state of the model and embeddings."""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def embed(
        self, 
        pre_image_path: str, 
        post_image_path: str, 
        disaster_type: str, 
        instruction: str = "Represent the disaster scene for retrieval."
    ) -> List[float]:
        """Return the embedding for a pair of pre-event and post-event images.

        The server reads the images from pre_image_path and post_image_path.
        The disaster_type label and the instruction guide the embedding model.
        The result is a list of floating-point values.
        """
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
    
    def retrieve(
        self, 
        pre_image_path: str, 
        post_image_path: str, 
        disaster_type: str, 
        top_k: int = 3
    ) -> List[Dict]:
        """Retrieve up to top_k similar disaster cases.

        Provide the pre-event and post-event image paths and a disaster_type
        such as earthquake, explosion, fire, flood, hurricane, tornado, tsunami,
        or volcano. Each result includes a case ID (id), a cosine similarity
        score (similarity), a description (caption_answer), and recovery advice
        (advice_answer).
        """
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
    
    def is_available(self) -> bool:
        """Return True if the service reports a healthy status and a loaded model."""
        try:
            result = self.health()
            return result.get("status") == "ok" and result.get("model_loaded", False)
        except Exception:
            return False


# Client factory
def create_client(base_url: str = "http://localhost:8008") -> RAGClient:
    """Create a RAG client for the specified base URL."""
    return RAGClient(base_url=base_url)
