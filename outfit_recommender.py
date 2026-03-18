from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
import os
from dotenv import load_dotenv
import torch
import torch.nn.functional as F
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
os.environ["GOOGLE_GENAI_API_KEY"] = os.getenv("GOOGLE_GENAI_API_KEY")

class QwenMeanPoolingEmbeddings(Embeddings):
    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str | None = None,
        normalize: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.normalize = normalize
        self.tokenizer, self.model = self._load_model_and_tokenizer()
        self.model.eval()

    def _load_model_and_tokenizer(self) -> tuple[Any, Any]:
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            model = AutoModel.from_pretrained(self.model_name).to(self.device)
            return tokenizer, model
        except Exception as online_error:
            try:
                tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                model = AutoModel.from_pretrained(self.model_name, local_files_only=True).to(self.device)
                return tokenizer, model
            except Exception as local_error:
                raise RuntimeError(
                    "Unable to load embedding model. Online download failed and local offline files were not found.\n"
                    f"Model requested: {self.model_name}\n"
                    "If your network blocks Hugging Face, download once locally and set model path in app sidebar "
                    "(example: models/Qwen3-Embedding-0.6B)."
                ) from local_error

    @staticmethod
    def _mean_pooling(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return summed / counts

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            vectors = self._mean_pooling(outputs.last_hidden_state, inputs["attention_mask"])
            if self.normalize:
                vectors = F.normalize(vectors, p=2, dim=1)

        return vectors.cpu().tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


class OutfitRecommender:
    def __init__(
        self,
        persist_directory: str = "Notebooks/chroma_langchain_db",
        collection_name: str = "example_collection",
        image_roots: list[str] | None = None,
        model_name: str = "Qwen/Qwen3-Embedding-0.6B",
        llm_provider: str = "openai",
        llm_model: str = "gpt-5.4",
    ) -> None:
        self.repo_root = Path(__file__).resolve().parent
        self.image_roots = image_roots or ["Tribal_Print_Dress", "2 button chino"]
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.embeddings = QwenMeanPoolingEmbeddings(model_name=model_name)
        self.persist_directory = str(self.repo_root / persist_directory)
        self.collection_name = self._normalize_collection_name(collection_name)
        self.vectorstore = self._create_vectorstore(self.collection_name)

    @staticmethod
    def _normalize_collection_name(collection_name: str) -> str:
        names = [name.strip() for name in collection_name.split(",") if name.strip()]
        if not names:
            return "example_collection"
        return names[0]

    def _create_vectorstore(self, collection_name: str) -> Chroma:
        return Chroma(
            collection_name=collection_name,
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings,
        )

    def set_collection(self, collection_name: str) -> None:
        normalized_name = self._normalize_collection_name(collection_name)
        if normalized_name == self.collection_name:
            return
        self.collection_name = normalized_name
        self.vectorstore = self._create_vectorstore(self.collection_name)

    class _OutfitSuggestion(BaseModel):
        image_path: str = Field(description="Local image path for the recommended outfit.")
        recommendation_text: str = Field(description="Short outfit recommendation for the user query.")

    class _OutfitSuggestionList(BaseModel):
        suggestions: list["OutfitRecommender._OutfitSuggestion"] = Field(
            description="List of outfit recommendations."
        )

    def _generate_response(self, text: str, docs_and_scores: list, number_of_recommendations: int) -> str:
        parser = PydanticOutputParser(pydantic_object=self._OutfitSuggestionList)
        context_items: list[dict[str, Any]] = []

        for doc, score in docs_and_scores:
            file_id = doc.metadata.get("file path") or doc.metadata.get("file_path") or doc.metadata.get("image_path")
            context_items.append(
                {
                    "score": float(score),
                    "image_path": self._resolve_image_path(file_id) or str(file_id or ""),
                    "content": doc.page_content,
                }
            )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You are a fashion outfit recommendation assistant.\n"
                        "Use only the provided context.\n"
                        "Select the best matching outfits for the query, prioritizing jewelry/cloth/style match.\n"
                        "Return concise recommendations.\n"
                        "{format_instructions}"
                    ),
                ),
                (
                    "human",
                    (
                        "User query:\n{text}\n\n"
                        "Context documents and retrieval scores:\n{context}\n\n"
                        "Return {number_of_recommendations} best suggestions."
                    ),
                ),
            ]
        )

        llm = init_chat_model(
            model=self.llm_model,
            model_provider=self.llm_provider,
            temperature=0,
        )
        chain = prompt | llm | parser

        response = chain.invoke(
            {
                "text": text,
                "context": json.dumps(context_items, ensure_ascii=True, indent=2),
                "number_of_recommendations": number_of_recommendations,
                "format_instructions": parser.get_format_instructions(),
            }
        )
        return response.model_dump_json()

    def _resolve_image_path(self, file_id: str | None) -> str | None:
        if not file_id:
            return None

        if file_id.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
            candidates = [file_id]
        else:
            candidates = [f"{file_id}.jpg", f"{file_id}.jpeg", f"{file_id}.png", f"{file_id}.webp"]

        for root in self.image_roots:
            for file_name in candidates:
                image_path = self.repo_root / root / file_name
                if image_path.exists():
                    return str(image_path)
        return None

    def recommend(
        self,
        user_query: str,
        number_of_recommendations: int = 7,
        collection_name: str | None = None,
        k: int | None = None,
    ) -> list[dict[str, Any]]:
        if k is not None:
            number_of_recommendations = k
        if collection_name is not None:
            self.set_collection(collection_name)

        try:
            docs_and_scores = self.vectorstore.similarity_search_with_score(
                user_query,
                k=max(10, number_of_recommendations * 3),
            )
        except Exception:
            docs_and_scores = []

        llm_output = self._generate_response(user_query, docs_and_scores, number_of_recommendations)
        parsed = json.loads(llm_output)
        results = [
            {
                "image_path": item.get("image_path", ""),
                "recommendation_text": item.get("recommendation_text", ""),
            }
            for item in parsed.get("suggestions", [])
        ]
        return results[:number_of_recommendations]
