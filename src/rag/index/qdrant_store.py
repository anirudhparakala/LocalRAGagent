"""Qdrant local vector store.

Per CP-05, ADR-0004 D3, D4.
"""

from pathlib import Path
from typing import List, Tuple, Optional
import json

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from ..models.chunk import ChunkRecord
from ..models.ids import generate_qdrant_point_id


class QdrantUpsertError(Exception):
    """Raised when Qdrant upsert fails."""
    pass


class QdrantStore:
    """Qdrant local vector store for chunks.

    Per ADR-0004:
    - D3: Absolute base_dir parameter (resolved at config load time)
    - D4: Create-if-not-exists, Cosine distance, on_disk_payload=False
    """

    def __init__(
        self,
        ckb_id: str,
        config: dict,
        base_dir: Path,
    ):
        """Initialize QdrantStore.

        Args:
            ckb_id: CKB identifier
            config: CKBConfig.runtime dict
            base_dir: Absolute base directory for CKB storage (config.ckb_base_dir)
        """
        self.ckb_id = ckb_id
        self.config = config
        self.base_dir = base_dir

        # Qdrant local storage path
        qdrant_path = base_dir / ckb_id / "qdrant"
        qdrant_path.mkdir(parents=True, exist_ok=True)

        # Initialize Qdrant client in local mode
        self.client = QdrantClient(path=str(qdrant_path))

        # Collection name from config
        model_id = config.get("embedding", {}).get("model_id", "snowflake-arctic-embed:l")
        dim = config.get("embedding", {}).get("dim", 1024)
        self.collection_name = self._sanitize_collection_name(model_id, dim)
        self.dim = dim

    def _sanitize_collection_name(self, model_id: str, dim: int) -> str:
        """Sanitize model_id for collection name.

        Replaces / and : with _ per ADR-0004 D4.

        Args:
            model_id: Embedding model ID
            dim: Vector dimension

        Returns:
            Sanitized collection name (e.g., chunks_snowflake-arctic-embed_l_1024_v1)
        """
        safe_model_id = model_id.replace("/", "_").replace(":", "_")
        return f"chunks_{safe_model_id}_{dim}_v1"

    def ensure_collection(self) -> None:
        """Create collection if it doesn't exist.

        If collection exists with matching config: no-op.
        If collection exists with mismatched vector config: raise error.

        Per ADR-0004 D4: Cosine distance, on_disk_payload=False.

        Raises:
            QdrantUpsertError: If collection exists with mismatched config
        """
        try:
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]

            if self.collection_name in collection_names:
                # Check if config matches
                collection_info = self.client.get_collection(self.collection_name)
                if collection_info.config.params.vectors.size != self.dim:
                    raise QdrantUpsertError(
                        f"Collection {self.collection_name} exists with dim="
                        f"{collection_info.config.params.vectors.size}, "
                        f"expected dim={self.dim}"
                    )
                # Collection exists with correct config, no-op
                return

            # Create collection
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.dim,
                    distance=Distance.COSINE,
                    on_disk=False,  # on_disk_payload=False (vectors in memory)
                ),
            )

        except QdrantUpsertError:
            raise
        except Exception as e:
            raise QdrantUpsertError(f"Failed to ensure collection: {e}") from e

    def upsert(
        self,
        chunks_with_vectors: List[Tuple[ChunkRecord, List[float]]],
    ) -> None:
        """Upsert chunks with vectors to Qdrant.

        Builds 17-field payload from ChunkRecord + metadata_json per spec_patch_round3 R3-1.

        Payload fields (17):
        - chunk_id, ckb_id, doc_id, source_id, doc_version, chunk_index, active
        - url_final, title, doc_type, language, published_at
        - heading_path, chunk_type, page
        - quality_tier, quality_score

        Point ID: uuid5(NAMESPACE_CKB, chunk_id) per ids.py

        Args:
            chunks_with_vectors: List of (ChunkRecord, vector) tuples

        Raises:
            QdrantUpsertError: On Qdrant upsert failure
        """
        if not chunks_with_vectors:
            return

        try:
            points = []
            for chunk, vector in chunks_with_vectors:
                # Build 17-field payload
                # 8 fields direct from ChunkRecord
                payload = {
                    "chunk_id": chunk.chunk_id,
                    "ckb_id": chunk.ckb_id,
                    "doc_id": chunk.doc_id,
                    "chunk_index": chunk.chunk_index,
                    "active": chunk.active,
                    "heading_path": chunk.heading_path,
                    "chunk_type": chunk.chunk_type,
                    "page": chunk.page,
                }

                # 9 fields from metadata_json (denormalized)
                # Note: metadata_json uses prefixed names like doc_quality_score,
                # but payload uses unprefixed names quality_score
                meta = chunk.metadata_json or {}
                payload["source_id"] = meta.get("source_id")
                payload["doc_version"] = meta.get("doc_version")
                payload["url_final"] = meta.get("url_final")
                payload["title"] = meta.get("title")
                payload["doc_type"] = meta.get("doc_type")
                payload["language"] = meta.get("language")
                payload["published_at"] = meta.get("published_at")
                payload["quality_tier"] = meta.get("doc_quality_tier")  # doc_quality_tier -> quality_tier
                payload["quality_score"] = meta.get("doc_quality_score")  # doc_quality_score -> quality_score

                # Generate point ID
                point_id = str(generate_qdrant_point_id(chunk.chunk_id))

                # Create point
                point = PointStruct(
                    id=point_id,
                    vector=vector,
                    payload=payload,
                )
                points.append(point)

            # Upsert batch
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
            )

        except Exception as e:
            raise QdrantUpsertError(f"Qdrant upsert failed: {e}") from e

    def search(
        self,
        query_vector: List[float],
        limit: int = 10,
        filters: Optional[dict] = None,
    ) -> List[dict]:
        """Search for similar chunks.

        Stub for Phase 2 usage.

        Args:
            query_vector: Query embedding vector
            limit: Number of results to return
            filters: Optional Qdrant filters

        Returns:
            List of search results with payload and score
        """
        try:
            # Use query_points for qdrant-client >= 1.7.0
            results = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                limit=limit,
                query_filter=filters,
            )
            return [
                {
                    "chunk_id": hit.payload.get("chunk_id"),
                    "score": hit.score,
                    "payload": hit.payload,
                }
                for hit in results.points
            ]
        except Exception as e:
            raise QdrantUpsertError(f"Qdrant search failed: {e}") from e

    def close(self) -> None:
        """Release the Qdrant local file lock.

        Must be called when the ingest-time QdrantStore is no longer needed
        so that the query-time client can open the same directory without a
        lock conflict.  Safe to call multiple times (no-op after first call).
        """
        try:
            self.client.close()
        except Exception:
            pass  # already closed or not applicable

    def delete(self, point_ids: List[str]) -> None:
        """Delete Qdrant points by their Qdrant UUID point IDs (not chunk_ids).

        Use delete_chunks_by_ids() when you have chunk_id strings — it performs
        the uuid5 conversion internally. This method accepts pre-converted UUID strings only.
        """
        if not point_ids:
            return
        from qdrant_client.models import PointIdsList
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=point_ids),
            )
        except Exception as e:
            raise QdrantUpsertError(f"Qdrant delete failed: {e}") from e

    def delete_chunks_by_ids(self, chunk_ids: List[str]) -> None:
        """Delete Qdrant points by chunk_id list.

        Converts each chunk_id to its Qdrant point UUID via
        generate_qdrant_point_id(chunk_id) before deletion.
        No-op if list is empty.
        """
        if not chunk_ids:
            return
        from qdrant_client.models import PointIdsList
        point_ids = [str(generate_qdrant_point_id(cid)) for cid in chunk_ids]
        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=PointIdsList(points=point_ids),
            )
        except Exception as e:
            raise QdrantUpsertError(f"Qdrant delete_chunks_by_ids failed: {e}") from e

    def recreate_collection(self) -> None:
        """Drop and recreate the collection. Call at the start of a full re-ingest."""
        self.delete_collection()
        self.ensure_collection()

    def delete_collection(self) -> None:
        """Delete the entire Qdrant collection for this CKB. No-op if not found."""
        try:
            self.client.delete_collection(collection_name=self.collection_name)
        except Exception:
            pass  # collection not found or already deleted — no-op
