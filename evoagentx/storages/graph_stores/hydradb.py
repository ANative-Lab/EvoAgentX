import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

import neo4j
from llama_index.core.graph_stores.types import (
    TRIPLET_SOURCE_KEY,
    ChunkNode,
    EntityNode,
    LabelledNode,
    PropertyGraphStore,
    Relation,
)
from llama_index.core.schema import BaseNode, MetadataMode, TextNode
from llama_index.core.vector_stores.types import VectorStoreQuery
from llama_index.core.vector_stores.utils import node_to_metadata_dict

from evoagentx.core.logging import logger

from .base import GraphStoreBase

CHUNK_SIZE = 1000
BASE_NODE_LABEL = "__Node__"
SCHEMA_LABEL = "__HydraSchema__"
SCHEMA_NODE_KEY = "__hydradb_internal_schema__"
VERTEX_ID_BITS = 60
VERTEX_ID_MASK = (1 << VERTEX_ID_BITS) - 1
REL_TYPE_RE = re.compile(r"[^A-Za-z0-9_]")

NODE_RETURN = """
RETURN n.evo_id AS evo_id,
       n.node_kind AS node_kind,
       n.name AS name,
       n.text AS text,
       n.entity_label AS entity_label,
       n.properties_json AS properties_json,
       n.triplet_source_id AS triplet_source_id
"""

TRIPLET_RETURN = """
RETURN a.evo_id AS source_id,
       a.node_kind AS source_kind,
       a.name AS source_name,
       a.text AS source_text,
       a.entity_label AS source_label,
       a.properties_json AS source_properties,
       a.triplet_source_id AS source_triplet_source_id,
       r.evo_label AS rel_label,
       r.properties_json AS rel_properties,
       b.evo_id AS target_id,
       b.node_kind AS target_kind,
       b.name AS target_name,
       b.text AS target_text,
       b.entity_label AS target_label,
       b.properties_json AS target_properties,
       b.triplet_source_id AS target_triplet_source_id
"""


def hydradb_vertex_id(node_id: str) -> int:
    """Map an arbitrary string node id to a deterministic 60-bit vertex id.

    HydraDB node ids are caller-supplied non-negative integers. SHA-256 is
    truncated to 60 bits so the value stays inside the signed 64-bit range
    used by Bolt clients.

    Args:
        node_id (str): Original EvoAgentX / LlamaIndex node id.

    Returns:
        int: Non-negative integer vertex id.
    """
    digest = hashlib.sha256(str(node_id).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & VERTEX_ID_MASK


def sanitize_rel_type(label: str) -> str:
    """Turn a relation label into a HydraDB-safe relationship type.

    Args:
        label (str): Original relation label.

    Returns:
        str: Identifier containing only letters, digits, and underscores.
    """
    cleaned = REL_TYPE_RE.sub("_", str(label or "RELATED"))
    if not cleaned:
        cleaned = "RELATED"
    if not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"R_{cleaned}"
    return cleaned


def _json_dumps(value: Any) -> str:
    return json.dumps(value if value is not None else {}, default=str)


def _json_loads(value: Any) -> dict[str, Any]:
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    try:
        loaded = json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _scalar(value: Any) -> str:
    if value is None:
        return ""
    return str(value)


class HydraDBPropertyGraphStore(PropertyGraphStore):
    """LlamaIndex PropertyGraphStore backed by HydraDB over Bolt.

    HydraDB speaks the Neo4j Bolt protocol, so this store reuses the neo4j
    Python driver. Writes stay inside HydraDB's OpenCypher subset: batched
    UNWIND upserts, one directed relationship type per hop, auto-commit
    queries, and explicit property projections.
    """

    supports_structured_queries: bool = True
    supports_vector_queries: bool = False

    def __init__(
        self,
        url: str,
        username: str = "hydradb",
        password: str = "",
        database: str = "default",
        driver: Any | None = None,
        **kwargs: Any,
    ) -> None:
        self._url = url
        self._username = username
        self._database = database or "default"
        self._owns_driver = driver is None
        if driver is None:
            self._driver = neo4j.GraphDatabase.driver(
                url,
                auth=(username, password),
                **kwargs,
            )
        else:
            self._driver = driver
        self._schema_vid = hydradb_vertex_id(SCHEMA_NODE_KEY)
        self._schema_cache: dict[str, Any] | None = None

    @property
    def client(self) -> Any:
        """Return the Bolt driver."""
        return self._driver

    def close(self) -> None:
        """Close the Bolt driver when this store created it."""
        if self._owns_driver and self._driver is not None:
            self._driver.close()

    def structured_query(
        self, query: str, param_map: dict[str, Any] | None = None
    ) -> Any:
        """Run a Cypher query with auto-commit semantics.

        HydraDB rejects BEGIN/COMMIT/ROLLBACK, so this method uses
        session.run and never opens an explicit transaction.

        Args:
            query (str): Cypher statement.
            param_map (Optional[Dict[str, Any]]): Query parameters.

        Returns:
            List[Dict[str, Any]]: Result rows as dictionaries.
        """
        params = param_map or {}
        with self._driver.session(database=self._database) as session:
            result = session.run(query, params)
            rows = []
            for record in result:
                if hasattr(record, "data"):
                    rows.append(record.data())
                elif isinstance(record, dict):
                    rows.append(record)
                else:
                    rows.append(dict(record))
            return rows

    def vector_query(
        self, query: VectorStoreQuery, **kwargs: Any
    ) -> tuple[list[LabelledNode], list[float]]:
        """HydraDB does not provide native vector indexes."""
        raise NotImplementedError(
            "HydraDB graph store does not support native vector queries."
        )

    def upsert_nodes(self, nodes: Sequence[LabelledNode]) -> None:
        """Insert or update entity and chunk nodes.

        Args:
            nodes (Sequence[LabelledNode]): Nodes to upsert.
        """
        entity_rows: list[dict[str, Any]] = []
        chunk_rows: list[dict[str, Any]] = []
        mention_rows: list[dict[str, Any]] = []

        for item in nodes:
            if isinstance(item, EntityNode):
                entity_rows.append(self._entity_row(item))
                source_id = (item.properties or {}).get(TRIPLET_SOURCE_KEY)
                if source_id:
                    mention_rows.append(
                        {
                            "source_id": str(source_id),
                            "target_id": item.id,
                            "label": "MENTIONS",
                            "properties": {},
                        }
                    )
            elif isinstance(item, ChunkNode):
                chunk_rows.append(self._chunk_row(item))
            else:
                logger.warning(
                    f"Skipping unsupported node type during HydraDB upsert: {type(item)}"
                )

        self._upsert_node_rows(chunk_rows)
        self._upsert_node_rows(entity_rows)
        if mention_rows:
            self.upsert_relations(
                [
                    Relation(
                        label=row["label"],
                        source_id=row["source_id"],
                        target_id=row["target_id"],
                        properties=row["properties"],
                    )
                    for row in mention_rows
                ]
            )

    def upsert_llama_nodes(self, llama_nodes: list[BaseNode]) -> None:
        """Convert LlamaIndex nodes into ChunkNodes and upsert them.

        `_node_type` and `_node_content` are preserved in serialized
        properties so `build_kv_store()` can reconstruct TextNode objects.

        Args:
            llama_nodes (List[BaseNode]): LlamaIndex nodes to store.
        """
        converted_nodes = []
        for llama_node in llama_nodes:
            metadata_dict = node_to_metadata_dict(llama_node, remove_text=True)
            converted_nodes.append(
                ChunkNode(
                    text=llama_node.get_content(metadata_mode=MetadataMode.NONE),
                    id_=llama_node.id_,
                    properties=metadata_dict,
                    embedding=llama_node.embedding,
                )
            )
        self.upsert_nodes(converted_nodes)

    def upsert_relations(self, relations: list[Relation]) -> None:
        """Insert directed relations, one sanitized type per batch.

        Endpoint nodes are created first so later label-anchored reads can
        find them. Edges are written with the HydraDB UNWIND CREATE batch
        form, which is idempotent on (source, target, type).

        Args:
            relations (List[Relation]): Relations to upsert.
        """
        if not relations:
            return

        endpoint_rows = []
        grouped: dict[str, list[Relation]] = {}
        rel_types = set(self._load_rel_types())

        for relation in relations:
            rel_type = sanitize_rel_type(relation.label)
            grouped.setdefault(rel_type, []).append(relation)
            rel_types.add(rel_type)
            endpoint_rows.append(
                {
                    "vid": hydradb_vertex_id(relation.source_id),
                    "evo_id": str(relation.source_id),
                    "node_kind": "",
                    "name": "",
                    "text": "",
                    "entity_label": "",
                    "properties_json": "",
                    "triplet_source_id": "",
                }
            )
            endpoint_rows.append(
                {
                    "vid": hydradb_vertex_id(relation.target_id),
                    "evo_id": str(relation.target_id),
                    "node_kind": "",
                    "name": "",
                    "text": "",
                    "entity_label": "",
                    "properties_json": "",
                    "triplet_source_id": "",
                }
            )

        self._ensure_endpoint_rows(endpoint_rows)

        for rel_type, group in grouped.items():
            for index in range(0, len(group), CHUNK_SIZE):
                chunk = group[index : index + CHUNK_SIZE]
                edge_rows = [
                    {
                        "src": hydradb_vertex_id(relation.source_id),
                        "dst": hydradb_vertex_id(relation.target_id),
                    }
                    for relation in chunk
                ]
                self.structured_query(
                    f"UNWIND $data AS row CREATE (a {{id: row.src}})-[:{rel_type}]->(b {{id: row.dst}})",
                    param_map={"data": edge_rows},
                )
                for relation in chunk:
                    self.structured_query(
                        f"""
                        MATCH (a {{id: $src}})-[r:{rel_type}]->(b {{id: $dst}})
                        SET r.evo_label = $evo_label, r.properties_json = $properties_json
                        """,
                        param_map={
                            "src": hydradb_vertex_id(relation.source_id),
                            "dst": hydradb_vertex_id(relation.target_id),
                            "evo_label": str(relation.label),
                            "properties_json": _json_dumps(relation.properties or {}),
                        },
                    )

        self._store_rel_types(sorted(rel_types))

    def get(
        self,
        properties: dict | None = None,
        ids: list[str] | None = None,
    ) -> list[LabelledNode]:
        """Get nodes matching ids and/or properties.

        Args:
            properties (Optional[dict]): Property filters.
            ids (Optional[List[str]]): Node ids to fetch.

        Returns:
            List[LabelledNode]: Matching entity or chunk nodes.
        """
        query = f"MATCH (n:{BASE_NODE_LABEL})"
        params: dict[str, Any] = {}
        where_clauses = []

        if ids:
            where_clauses.append("n.evo_id IN $ids")
            params["ids"] = [str(node_id) for node_id in ids]

        if properties and TRIPLET_SOURCE_KEY in properties:
            where_clauses.append("n.triplet_source_id = $triplet_source_id")
            params["triplet_source_id"] = _scalar(properties[TRIPLET_SOURCE_KEY])

        if where_clauses:
            query += " WHERE " + " AND ".join(where_clauses)
        query += NODE_RETURN

        records = self.structured_query(query, param_map=params) or []
        nodes = [self._record_to_node(record) for record in records]
        nodes = [node for node in nodes if node is not None]

        if properties:
            remaining = {
                key: value
                for key, value in properties.items()
                if key != TRIPLET_SOURCE_KEY
            }
            if remaining:
                nodes = [
                    node
                    for node in nodes
                    if all(node.properties.get(key) == value for key, value in remaining.items())
                ]
        return nodes

    def get_triplets(
        self,
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict | None = None,
        ids: list[str] | None = None,
    ) -> list[tuple[LabelledNode, Relation, LabelledNode]]:
        """Get directed triplets matching the supplied filters.

        Args:
            entity_names (Optional[List[str]]): Entity ids or names.
            relation_names (Optional[List[str]]): Relation labels.
            properties (Optional[dict]): Property filters.
            ids (Optional[List[str]]): Node ids that must appear in a triplet.

        Returns:
            List[Triplet]: Matching triplets.
        """
        rel_types = self._rel_types_for_query(relation_names)
        triplets: list[tuple[LabelledNode, Relation, LabelledNode]] = []
        seen = set()

        for rel_type in rel_types:
            query = (
                f"MATCH (a:{BASE_NODE_LABEL})-[r:{rel_type}]->(b:{BASE_NODE_LABEL})"
                + TRIPLET_RETURN
            )
            records = self.structured_query(query) or []
            for record in records:
                triplet = self._record_to_triplet(record)
                if triplet is None:
                    continue
                key = (triplet[0].id, triplet[1].label, triplet[2].id)
                if key in seen:
                    continue
                seen.add(key)
                triplets.append(triplet)

        if entity_names:
            entity_set = set(entity_names)
            triplets = [
                triplet
                for triplet in triplets
                if triplet[0].id in entity_set
                or triplet[2].id in entity_set
                or getattr(triplet[0], "name", None) in entity_set
                or getattr(triplet[2], "name", None) in entity_set
            ]

        if relation_names:
            rel_set = set(relation_names)
            triplets = [triplet for triplet in triplets if triplet[1].label in rel_set]

        if ids:
            id_set = set(ids)
            triplets = [
                triplet
                for triplet in triplets
                if triplet[0].id in id_set or triplet[2].id in id_set
            ]

        if properties:
            triplets = [
                triplet
                for triplet in triplets
                if any(
                    triplet[0].properties.get(key) == value
                    or triplet[1].properties.get(key) == value
                    or triplet[2].properties.get(key) == value
                    for key, value in properties.items()
                )
            ]

        return triplets

    def get_rel_map(
        self,
        graph_nodes: list[LabelledNode],
        depth: int = 2,
        limit: int = 30,
        ignore_rels: list[str] | None = None,
    ) -> list[tuple[LabelledNode, Relation, LabelledNode]]:
        """Collect a bounded directed neighborhood around the given nodes.

        Traversal is hop-by-hop so each query uses one relationship type and
        a fixed source set. Depth and result size stay bounded.

        Args:
            graph_nodes (List[LabelledNode]): Starting nodes.
            depth (int): Maximum hop count.
            limit (int): Maximum triplets to return.
            ignore_rels (Optional[List[str]]): Relation labels to skip.

        Returns:
            List[Triplet]: Neighborhood triplets.
        """
        if not graph_nodes or depth <= 0 or limit <= 0:
            return []

        ignore = set(ignore_rels or [])
        frontier = [node.id for node in graph_nodes]
        collected: list[tuple[LabelledNode, Relation, LabelledNode]] = []
        seen = set()

        for _ in range(depth):
            if not frontier or len(collected) >= limit:
                break
            hop = self.get_triplets(ids=frontier)
            next_frontier = []
            for triplet in hop:
                if triplet[1].label in ignore:
                    continue
                key = (triplet[0].id, triplet[1].label, triplet[2].id)
                if key in seen:
                    continue
                seen.add(key)
                collected.append(triplet)
                next_frontier.append(triplet[2].id)
                if len(collected) >= limit:
                    break
            frontier = next_frontier

        return collected[:limit]

    def delete(
        self,
        entity_names: list[str] | None = None,
        relation_names: list[str] | None = None,
        properties: dict | None = None,
        ids: list[str] | None = None,
    ) -> None:
        """Delete matching nodes and/or relations.

        Args:
            entity_names (Optional[List[str]]): Entity names to delete.
            relation_names (Optional[List[str]]): Relation labels to delete.
            properties (Optional[dict]): Property filters for node deletion.
            ids (Optional[List[str]]): Node ids to delete.
        """
        if relation_names and not entity_names and not ids and not properties:
            for rel_name in relation_names:
                rel_type = sanitize_rel_type(rel_name)
                self.structured_query(
                    f"MATCH (a:{BASE_NODE_LABEL})-[r:{rel_type}]->(b:{BASE_NODE_LABEL}) DELETE r"
                )
            remaining = [
                rel_type
                for rel_type in self._load_rel_types()
                if rel_type not in {sanitize_rel_type(name) for name in relation_names}
            ]
            self._store_rel_types(remaining)
            return

        nodes = []
        if ids or properties:
            nodes.extend(self.get(properties=properties, ids=ids))
        if entity_names:
            nodes.extend(self.get(ids=entity_names))
            named = [
                node
                for node in self.get()
                if getattr(node, "name", None) in set(entity_names)
            ]
            nodes.extend(named)

        unique_ids = []
        seen = set()
        for node in nodes:
            if node.id not in seen:
                seen.add(node.id)
                unique_ids.append(node.id)

        if relation_names and unique_ids:
            triplets = self.get_triplets(ids=unique_ids, relation_names=relation_names)
            for source, relation, target in triplets:
                rel_type = sanitize_rel_type(relation.label)
                self.structured_query(
                    f"MATCH (a {{id: $src}})-[r:{rel_type}]->(b {{id: $dst}}) DELETE r",
                    param_map={
                        "src": hydradb_vertex_id(source.id),
                        "dst": hydradb_vertex_id(target.id),
                    },
                )
            return

        self._delete_ids(unique_ids)

    def get_schema(self, refresh: bool = False) -> Any:
        """Return a lightweight schema summary without APOC or dbms calls.

        Args:
            refresh (bool): Rebuild the cached schema when True.

        Returns:
            Dict[str, Any]: Node kinds, entity labels, and relation types.
        """
        if self._schema_cache is not None and not refresh:
            return self._schema_cache

        node_records = self.structured_query(
            f"""
            MATCH (n:{BASE_NODE_LABEL})
            RETURN n.node_kind AS node_kind, n.entity_label AS entity_label
            """
        ) or []
        node_kinds = sorted(
            {record.get("node_kind") for record in node_records if record.get("node_kind")}
        )
        entity_labels = sorted(
            {
                record.get("entity_label")
                for record in node_records
                if record.get("entity_label")
            }
        )
        schema = {
            "node_labels": [BASE_NODE_LABEL],
            "node_kinds": node_kinds,
            "entity_labels": entity_labels,
            "relation_types": self._load_rel_types(),
            "node_props": [
                "id",
                "evo_id",
                "node_kind",
                "name",
                "text",
                "entity_label",
                "properties_json",
                "triplet_source_id",
            ],
            "rel_props": ["evo_label", "properties_json"],
        }
        self._schema_cache = schema
        return schema

    def get_schema_str(self, refresh: bool = False) -> str:
        """Return the schema summary as a string.

        Args:
            refresh (bool): Rebuild the cached schema when True.

        Returns:
            str: Schema string.
        """
        return str(self.get_schema(refresh=refresh))

    def _entity_row(self, node: EntityNode) -> dict[str, Any]:
        properties = dict(node.properties or {})
        return {
            "vid": hydradb_vertex_id(node.id),
            "evo_id": str(node.id),
            "node_kind": "entity",
            "name": _scalar(node.name),
            "text": "",
            "entity_label": _scalar(node.label or "entity"),
            "properties_json": _json_dumps(properties),
            "triplet_source_id": _scalar(properties.get(TRIPLET_SOURCE_KEY)),
        }

    def _chunk_row(self, node: ChunkNode) -> dict[str, Any]:
        properties = dict(node.properties or {})
        return {
            "vid": hydradb_vertex_id(node.id),
            "evo_id": str(node.id),
            "node_kind": "chunk",
            "name": "",
            "text": _scalar(node.text),
            "entity_label": _scalar(node.label or "text_chunk"),
            "properties_json": _json_dumps(properties),
            "triplet_source_id": _scalar(properties.get(TRIPLET_SOURCE_KEY)),
        }

    def _upsert_node_rows(self, rows: list[dict[str, Any]]) -> None:
        for index in range(0, len(rows), CHUNK_SIZE):
            chunk = rows[index : index + CHUNK_SIZE]
            self.structured_query(
                f"""
                UNWIND $data AS row
                MERGE (n {{id: row.vid}})
                SET n:{BASE_NODE_LABEL},
                    n.evo_id = row.evo_id,
                    n.node_kind = row.node_kind,
                    n.name = row.name,
                    n.text = row.text,
                    n.entity_label = row.entity_label,
                    n.properties_json = row.properties_json,
                    n.triplet_source_id = row.triplet_source_id
                """,
                param_map={"data": chunk},
            )

    def _ensure_endpoint_rows(self, rows: list[dict[str, Any]]) -> None:
        unique = {}
        for row in rows:
            unique[row["vid"]] = row
        existing = {
            hydradb_vertex_id(node.id): node
            for node in self.get(ids=[row["evo_id"] for row in unique.values()])
        }
        missing = []
        for vid, row in unique.items():
            if vid not in existing:
                missing.append(
                    {
                        "vid": vid,
                        "evo_id": row["evo_id"],
                        "node_kind": "entity",
                        "name": row["evo_id"],
                        "text": "",
                        "entity_label": "entity",
                        "properties_json": _json_dumps({}),
                        "triplet_source_id": "",
                    }
                )
        self._upsert_node_rows(missing)

    def _delete_ids(self, ids: list[str]) -> None:
        rows = [{"id": hydradb_vertex_id(node_id)} for node_id in ids]
        for index in range(0, len(rows), CHUNK_SIZE):
            chunk = rows[index : index + CHUNK_SIZE]
            self.structured_query(
                "UNWIND $data AS row MATCH (n {id: row.id}) DETACH DELETE n",
                param_map={"data": chunk},
            )

    def _record_to_node(self, record: dict[str, Any]) -> LabelledNode | None:
        evo_id = record.get("evo_id")
        if not evo_id:
            return None
        properties = _json_loads(record.get("properties_json"))
        triplet_source_id = record.get("triplet_source_id")
        if triplet_source_id:
            properties.setdefault(TRIPLET_SOURCE_KEY, triplet_source_id)
        node_kind = record.get("node_kind") or ""
        if node_kind == "chunk" or record.get("text"):
            return ChunkNode(
                id_=str(evo_id),
                text=record.get("text") or "",
                label=record.get("entity_label") or "text_chunk",
                properties=properties,
            )
        return EntityNode(
            name=record.get("name") or str(evo_id),
            label=record.get("entity_label") or "entity",
            properties=properties,
        )

    def _record_to_triplet(
        self, record: dict[str, Any]
    ) -> tuple[LabelledNode, Relation, LabelledNode] | None:
        source = self._record_to_node(
            {
                "evo_id": record.get("source_id"),
                "node_kind": record.get("source_kind"),
                "name": record.get("source_name"),
                "text": record.get("source_text"),
                "entity_label": record.get("source_label"),
                "properties_json": record.get("source_properties"),
                "triplet_source_id": record.get("source_triplet_source_id"),
            }
        )
        target = self._record_to_node(
            {
                "evo_id": record.get("target_id"),
                "node_kind": record.get("target_kind"),
                "name": record.get("target_name"),
                "text": record.get("target_text"),
                "entity_label": record.get("target_label"),
                "properties_json": record.get("target_properties"),
                "triplet_source_id": record.get("target_triplet_source_id"),
            }
        )
        if source is None or target is None:
            return None
        relation = Relation(
            label=record.get("rel_label") or "RELATED",
            source_id=source.id,
            target_id=target.id,
            properties=_json_loads(record.get("rel_properties")),
        )
        return (source, relation, target)

    def _load_rel_types(self) -> list[str]:
        records = self.structured_query(
            f"""
            MATCH (n:{SCHEMA_LABEL})
            RETURN n.rel_types_json AS rel_types_json
            """
        ) or []
        if not records:
            return []
        raw = records[0].get("rel_types_json") or "[]"
        try:
            values = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            return []
        if not isinstance(values, list):
            return []
        return [str(value) for value in values]

    def _store_rel_types(self, rel_types: list[str]) -> None:
        self.structured_query(
            f"""
            UNWIND $data AS row
            MERGE (n {{id: row.vid}})
            SET n:{SCHEMA_LABEL}, n.rel_types_json = row.rel_types_json
            """,
            param_map={
                "data": [
                    {
                        "vid": self._schema_vid,
                        "rel_types_json": json.dumps(rel_types),
                    }
                ]
            },
        )
        self._schema_cache = None

    def _rel_types_for_query(self, relation_names: list[str] | None) -> list[str]:
        if relation_names:
            return [sanitize_rel_type(name) for name in relation_names]
        return self._load_rel_types()


class HydraDBGraphStoreWrapper(GraphStoreBase):
    """Wrapper that exposes HydraDB through EvoAgentX GraphStoreBase."""

    def __init__(
        self,
        uri: str,
        password: str | None = None,
        username: str = "hydradb",
        database: str = "default",
        token: str | None = None,
        driver: Any | None = None,
        **kwargs: Any,
    ):
        secret = password or token
        if not secret:
            raise ValueError("HydraDB requires a password or token")
        self.graph_store = HydraDBPropertyGraphStore(
            url=uri,
            username=username or "hydradb",
            password=secret,
            database=database or "default",
            driver=driver,
        )

    def get_graph_store(self) -> PropertyGraphStore:
        """Return the LlamaIndex-compatible HydraDB graph store."""
        return self.graph_store

    @property
    def supports_vector_queries(self) -> bool:
        """HydraDB does not provide native vector indexes."""
        return False

    def clear(self) -> None:
        """Delete every node and relation in the HydraDB graph."""
        self.graph_store.structured_query(
            f"MATCH (n:{BASE_NODE_LABEL}) DETACH DELETE n"
        )
        self.graph_store.structured_query(
            f"MATCH (n:{SCHEMA_LABEL}) DETACH DELETE n"
        )
        self.graph_store._schema_cache = None

    async def aload(self, node: LabelledNode | Relation | BaseNode) -> None:
        """Load a single node or relation into HydraDB.

        Args:
            node (Union[LabelledNode, Relation, BaseNode]): Object to store.
        """
        try:
            if not isinstance(node, (BaseNode, EntityNode, ChunkNode, Relation)):
                raise TypeError(
                    f"Unsupported node type: {type(node)}. Must be BaseNode, EntityNode, ChunkNode, Relation."
                )

            if isinstance(node, (EntityNode, ChunkNode)):
                self.graph_store.upsert_nodes([node])
            elif isinstance(node, BaseNode):
                self.graph_store.upsert_llama_nodes([node])
            elif isinstance(node, Relation):
                self.graph_store.upsert_relations([node])

            if self.graph_store.supports_structured_queries:
                self.graph_store.get_schema(refresh=True)
        except Exception as e:
            node_id = getattr(node, "id", getattr(node, "id_", None))
            logger.error(f"Failed to load node with ID {node_id} into HydraDB: {e!s}")
            raise

    def build_kv_store(self) -> Sequence[LabelledNode | EntityNode | ChunkNode | Relation | TextNode]:
        """Export nodes and relations from HydraDB.

        Chunk nodes that carry serialized LlamaIndex metadata are rebuilt as
        TextNode objects so callers can round-trip the original payload.

        Returns:
            Sequence: TextNode, EntityNode, ChunkNode, and Relation objects.
        """
        try:
            node_records = self.graph_store.structured_query(
                f"""
                MATCH (n:{BASE_NODE_LABEL})
                RETURN n.evo_id AS evo_id,
                       n.node_kind AS node_kind,
                       n.name AS name,
                       n.text AS text,
                       n.entity_label AS entity_label,
                       n.properties_json AS properties_json,
                       n.triplet_source_id AS triplet_source_id
                """
            ) or []

            nodes: list[LabelledNode | EntityNode | ChunkNode | TextNode] = []
            for record in node_records:
                properties = _json_loads(record.get("properties_json"))
                node_kind = record.get("node_kind") or ""
                if node_kind == "chunk":
                    if properties.get("_node_type") == "TextNode" and properties.get("_node_content"):
                        content = json.loads(properties["_node_content"])
                        metadata = content.get("metadata")
                        if isinstance(metadata, dict) and isinstance(metadata.get("metadata"), str):
                            content["metadata"] = json.loads(metadata["metadata"])
                        # LlamaIndex stores node text on the graph node, not always
                        # inside _node_content when metadata was serialized with
                        # remove_text=True.
                        if not content.get("text"):
                            content["text"] = record.get("text") or ""
                        nodes.append(TextNode(**content))
                    else:
                        nodes.append(
                            ChunkNode(
                                id_=str(record.get("evo_id")),
                                text=record.get("text") or "",
                                label=record.get("entity_label") or "text_chunk",
                                properties=properties,
                            )
                        )
                else:
                    entity_properties = {}
                    if properties.get(TRIPLET_SOURCE_KEY) or record.get("triplet_source_id"):
                        entity_properties[TRIPLET_SOURCE_KEY] = properties.get(
                            TRIPLET_SOURCE_KEY, record.get("triplet_source_id")
                        )
                    nodes.append(
                        EntityNode(
                            name=record.get("name") or record.get("evo_id"),
                            label=record.get("entity_label") or "entity",
                            properties=entity_properties,
                        )
                    )

            relations: list[Relation] = []
            for rel_type in self.graph_store._load_rel_types():
                rel_records = self.graph_store.structured_query(
                    f"""
                    MATCH (a:{BASE_NODE_LABEL})-[r:{rel_type}]->(b:{BASE_NODE_LABEL})
                    RETURN a.evo_id AS source_id,
                           b.evo_id AS target_id,
                           r.evo_label AS label,
                           r.properties_json AS properties_json
                    """
                ) or []
                for record in rel_records:
                    relations.append(
                        Relation(
                            label=record.get("label") or rel_type,
                            source_id=record.get("source_id"),
                            target_id=record.get("target_id"),
                            properties=_json_loads(record.get("properties_json")),
                        )
                    )

            logger.info(
                f"Exported {len(nodes)} nodes and {len(relations)} relations from HydraDB graph store"
            )
            return list(nodes) + relations
        except Exception as e:
            logger.error(f"Failed to export HydraDB graph store: {e!s}")
            raise

    def close(self) -> None:
        """Close the underlying HydraDB driver."""
        self.graph_store.close()
