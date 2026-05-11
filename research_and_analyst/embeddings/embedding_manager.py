from typing import List
from langchain_community.embeddings import HuggingFaceEmbeddings

from research_and_analyst.logger import GLOBAL_LOGGER as log
from research_and_analyst.exception.custom_exception import ResearchAnalystException
import sys


class EmbeddingManager:
    """
    Manages HuggingFace embeddings using LangChain wrapper.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            self.model_name = model_name
            self.model = None
            self._load_model()

        except Exception as e:
            log.error("Failed to initialize EmbeddingManager", error=str(e))
            raise ResearchAnalystException("Embedding initialization failed", sys)

    # ------------------------------------------------------------------
    # Load Model
    # ------------------------------------------------------------------
    def _load_model(self):
        try:
            log.info("Loading HuggingFace embedding model", model=self.model_name)

            self.model = HuggingFaceEmbeddings(
                model_name=self.model_name
            )

            log.info("Embedding model loaded successfully")

        except Exception as e:
            log.error("Error loading embedding model", error=str(e))
            raise

    # ------------------------------------------------------------------
    # LangChain Native Methods
    # ------------------------------------------------------------------
    def embed_query(self, text: str) -> List[float]:
        return self.model.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.embed_documents(texts)