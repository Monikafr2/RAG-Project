"""
ChromaDB - OpenRouter integration
"""
import asyncio
import chromadb
from chromadb.config import Settings
from .openrouter import OpenRouter
from typing import List, Dict, Any, Optional
import os


class ChromaOpenRouterEmbedder:
    """
    Integration layer between OpenRouter embeddings and ChromaDB.

    Features:
        • Persistent Chroma collection support
        • OpenRouter usage/cost aggregation
        • Distance-threshold filtering when querying
        • Optional automatic pruning of non-relevant documents
        • Convenience helpers for metadata inspection and result estimation
    """

    def __init__(
        self,
        collection_name: str = "default_collection",
        persist_directory: Optional[str] = "./chroma_store"
    ):
        # Ensure directory exists
        if persist_directory:
            os.makedirs(persist_directory, exist_ok=True)
            print(f"[ INFO ] Using persistent ChromaDB storage: {os.path.abspath(persist_directory)}")

        # Configure Chroma settings
        self.chroma = chromadb.PersistentClient(
            persist_directory,
            Settings(anonymized_telemetry=False),
        )
        self.collection = self.chroma.get_or_create_collection(name=collection_name)

        # OpenRouter client and cost accounting
        self.client = OpenRouter()
        self.cost_summary = {
            "embeddings": 0.0,
            "queries": 0.0,
            "total": 0.0,
        }

    # ---------- COST MANAGEMENT ----------
    def _update_cost(self, cost: float, bucket: str) -> None:
        if cost <= 0:
            return
        if bucket not in self.cost_summary:
            raise ValueError(f"[ ERROR ] Unknown cost bucket: {bucket}")
        self.cost_summary[bucket] += cost
        self.cost_summary["total"] += cost

    def get_cost_summary(self) -> Dict[str, float]:
        """Return a snapshot of accumulated OpenRouter spend."""
        return dict(self.cost_summary)

    # ---------- EMBEDDING ----------
    async def embed_text(
        self,
        text: str,
        model: str = "openai/text-embedding-3-large",
        cost_bucket: str = "embeddings",
    ) -> Dict[str, Any]:
        """
        Generate an embedding for a single text using OpenRouter.

        Args:
            text (str): input text
            model (str): embedding model name
            cost_bucket (str): which cost bucket to update ("embeddings" or "queries")

        Returns:
            dict: {"embedding": [...], "usage": {...}, "cost": float}
        """
        result = await self.client.embed(text, model=model)
        embedding = result.get("embedding")
        if not embedding:
            raise ValueError("[ ERROR ] Failed to generate embedding for text.")

        cost = float(result.get("cost", 0.0))
        self._update_cost(cost, cost_bucket)

        return result

    # ---------- ADD DOCUMENTS ----------
    async def add_documents(
        self,
        docs: List[str],
        ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
        model: str = "openai/text-embedding-3-large",
        concurrent: bool = True,
    ):
        """
        Add documents (and metadata) to the collection after embedding them via OpenRouter.
        """
        if metadatas and len(docs) != len(metadatas):
            raise ValueError("[ ERROR ] Lengths of docs and metadatas must match.")
        if len(docs) != len(ids):
            raise ValueError("[ ERROR ] Lengths of docs and ids must match.")

        print(f"[ INFO ] Generating embeddings for {len(docs)} documents...")

        if concurrent:
            embed_results = await asyncio.gather(
                *[self.embed_text(doc, model, cost_bucket="embeddings") for doc in docs]
            )
        else:
            embed_results = []
            for doc in docs:
                embed_results.append(await self.embed_text(doc, model, cost_bucket="embeddings"))

        embeddings = [res["embedding"] for res in embed_results]
        total_cost = sum(float(res.get("cost", 0.0)) for res in embed_results)

        self.collection.add(
            documents=docs,
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        print(
            "[ INFO ] Added "
            f"{len(docs)} documents to collection '{self.collection.name}' "
            f"(embedding cost: ${total_cost:.5f})"
        )

    # ---------- RETRIEVAL ----------
    async def query(
        self,
        query_text: Optional[str] = None,
        n_results: int = 3,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
        model: str = "openai/text-embedding-3-large",
        distance_threshold: Optional[float] = None,
        prune_irrelevant: bool = False,
    ) -> Dict[str, Any]:
        """
        Perform a filtered semantic search. If a distance threshold is provided, only
        results with distance <= threshold are returned. Optionally delete the
        non-relevant items from the Chroma collection.
        """
        kwargs: Dict[str, Any] = {"n_results": n_results}
        query_cost = 0.0
        query_embedding = None

        if query_text:
            print(f"🔹 Embedding query text using model: {model}")
            query_result = await self.embed_text(query_text, model, cost_bucket="queries")
            query_embedding = query_result["embedding"]
            query_cost = float(query_result.get("cost", 0.0))
            kwargs["query_embeddings"] = [query_embedding]

        if where:
            kwargs["where"] = where
        if where_document:
            kwargs["where_document"] = where_document

        results = self.collection.query(**kwargs)

        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        pruned_ids: List[str] = []

        if distance_threshold is not None and ids:
            kept_records = []
            for doc_id, doc, meta, dist in zip(ids, docs, metadatas, distances):
                if dist <= distance_threshold:
                    kept_records.append((doc_id, doc, meta, dist))
                else:
                    pruned_ids.append(doc_id)

            if prune_irrelevant and pruned_ids:
                self.collection.delete(ids=pruned_ids)
                print(f"[ INFO ] Pruned {len(pruned_ids)} documents above distance {distance_threshold}")

            if kept_records:
                ids, docs, metadatas, distances = map(
                    list,
                    zip(*kept_records),
                )
            else:
                ids, docs, metadatas, distances = [], [], [], []

        return {
            "ids": ids,
            "documents": docs,
            "metadatas": metadatas,
            "distances": distances,
            "query_embedding": query_embedding,
            "cost": query_cost,
            "pruned_ids": pruned_ids,
            "pruned_count": len(pruned_ids),
        }

    # ---------- AUXILIARY HELPERS ----------
    def estimate_result_count(
        self,
        where: Optional[Dict[str, Any]] = None,
        where_document: Optional[Dict[str, Any]] = None,
    ) -> int:
        """Return how many vectors match the supplied filters."""
        return self.collection.count(where=where, where_document=where_document)

    def show_metadata_fields(self):
        """Print the set of metadata keys present in the collection."""
        all_meta = self.collection.get(include=["metadatas"])["metadatas"]
        fields = set()
        for meta in all_meta:
            if isinstance(meta, dict):
                fields.update(meta.keys())
        print(f"[ INFO ] Metadata fields in '{self.collection.name}': {fields}")
