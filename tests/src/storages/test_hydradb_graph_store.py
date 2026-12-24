import os
from typing import Any
from unittest.mock import patch

import pytest
from llama_index.core.graph_stores.types import ChunkNode, EntityNode, Relation
from llama_index.core.schema import TextNode

from evoagentx.storages.base import StorageHandler
from evoagentx.storages.graph_stores import (
    GraphStoreFactory,
    HydraDBGraphStoreWrapper,
    HydraDBPropertyGraphStore,
    hydradb_vertex_id,
)
from evoagentx.storages.graph_stores.hydradb import (
    BASE_NODE_LABEL,
    SCHEMA_LABEL,
    sanitize_rel_type,
)
from evoagentx.storages.storages_config import DBConfig, GraphStoreConfig, StoreConfig

FORBIDDEN_SNIPPETS = (
    "APOC",
    "apoc.",
    "dbms.components",
    "db.create",
    "SET +=",
    "+=",
    "RETURN *",
    "begin_transaction",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
)


class FakeRecord:
    def __init__(self, data: dict[str, Any]):
        self._data = data

    def data(self) -> dict[str, Any]:
        return dict(self._data)

    def __getitem__(self, key):
        return self._data[key]


class FakeResult:
    def __init__(self, rows: list[dict[str, Any]]):
        self._rows = [FakeRecord(row) for row in rows]

    def __iter__(self):
        return iter(self._rows)


class FakeHydraDB:
    """In-memory stand-in for the HydraDB Cypher subset used by the store."""

    def __init__(self):
        self.nodes: dict[int, dict[str, Any]] = {}
        self.rels: dict[tuple, dict[str, Any]] = {}
        self.queries: list[str] = []
        self.param_batches: list[dict[str, Any]] = []
        self.begin_transaction_calls = 0

    def execute(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        params = params or {}
        normalized = " ".join(query.split())
        self.queries.append(query)
        self.param_batches.append(params)

        if "UNWIND $data AS row MERGE (n {id: row.vid}) SET n:" in normalized:
            return self._upsert_nodes(normalized, params.get("data") or [])
        if "UNWIND $data AS row CREATE (a {id: row.src})" in normalized:
            return self._create_edges(normalized, params.get("data") or [])
        if "UNWIND $data AS row MATCH (n {id: row.id}) DETACH DELETE n" in normalized:
            return self._delete_ids(params.get("data") or [])
        if "DETACH DELETE n" in normalized:
            return self._detach_delete_label(normalized)
        if " DELETE r" in normalized:
            return self._delete_rels(normalized, params)
        if "SET r.evo_label" in normalized:
            return self._set_rel_props(normalized, params)
        if f"MATCH (n:{SCHEMA_LABEL})" in normalized and "RETURN n.rel_types_json" in normalized:
            return self._read_schema()
        if "-[r:" in normalized and "RETURN a.evo_id AS source_id" in normalized:
            return self._read_triplets(normalized)
        if f"MATCH (n:{BASE_NODE_LABEL})" in normalized:
            return self._read_nodes(normalized, params)
        raise AssertionError(f"Fake HydraDB received an unexpected query: {query}")

    def _upsert_nodes(self, query: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        label = SCHEMA_LABEL if f"SET n:{SCHEMA_LABEL}" in query else BASE_NODE_LABEL
        for row in rows:
            vid = int(row["vid"])
            current = self.nodes.get(vid, {"id": vid, "labels": set()})
            current["labels"].add(label)
            for key, value in row.items():
                if key != "vid":
                    current[key] = value
            current["id"] = vid
            self.nodes[vid] = current
        return []

    def _create_edges(self, query: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rel_type = query.split("[:", 1)[1].split("]", 1)[0]
        for row in rows:
            src = int(row["src"])
            dst = int(row["dst"])
            self.nodes.setdefault(src, {"id": src, "labels": set(), "evo_id": str(src)})
            self.nodes.setdefault(dst, {"id": dst, "labels": set(), "evo_id": str(dst)})
            key = (src, rel_type, dst)
            self.rels.setdefault(
                key,
                {"src": src, "dst": dst, "type": rel_type, "evo_label": rel_type, "properties_json": "{}"},
            )
        return []

    def _set_rel_props(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        rel_type = query.split("[r:", 1)[1].split("]", 1)[0]
        key = (int(params["src"]), rel_type, int(params["dst"]))
        rel = self.rels.get(key)
        if rel is not None:
            rel["evo_label"] = params.get("evo_label")
            rel["properties_json"] = params.get("properties_json")
        return []

    def _delete_ids(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        ids = {int(row["id"]) for row in rows}
        for vid in ids:
            self.nodes.pop(vid, None)
        self.rels = {
            key: rel
            for key, rel in self.rels.items()
            if rel["src"] not in ids and rel["dst"] not in ids
        }
        return []

    def _detach_delete_label(self, query: str) -> list[dict[str, Any]]:
        label = query.split("MATCH (n:", 1)[1].split(")", 1)[0]
        ids = {vid for vid, node in self.nodes.items() if label in node.get("labels", set())}
        return self._delete_ids([{"id": vid} for vid in ids])

    def _delete_rels(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        rel_type = query.split("[r:", 1)[1].split("]", 1)[0]
        if "src" in params and "dst" in params:
            self.rels.pop((int(params["src"]), rel_type, int(params["dst"])), None)
            return []
        self.rels = {key: rel for key, rel in self.rels.items() if rel["type"] != rel_type}
        return []

    def _read_schema(self) -> list[dict[str, Any]]:
        rows = []
        for node in self.nodes.values():
            if SCHEMA_LABEL in node.get("labels", set()):
                rows.append({"rel_types_json": node.get("rel_types_json", "[]")})
        return rows

    def _node_matches(self, node: dict[str, Any], query: str, params: dict[str, Any]) -> bool:
        if BASE_NODE_LABEL not in node.get("labels", set()):
            return False
        if "n.evo_id IN $ids" in query and str(node.get("evo_id")) not in set(params.get("ids") or []):
            return False
        triplet_mismatch = (
            "n.triplet_source_id = $triplet_source_id" in query
            and str(node.get("triplet_source_id") or "") != str(params.get("triplet_source_id") or "")
        )
        return not triplet_mismatch

    def _project_node(self, node: dict[str, Any]) -> dict[str, Any]:
        return {
            "evo_id": node.get("evo_id"),
            "node_kind": node.get("node_kind"),
            "name": node.get("name"),
            "text": node.get("text"),
            "entity_label": node.get("entity_label"),
            "properties_json": node.get("properties_json"),
            "triplet_source_id": node.get("triplet_source_id"),
        }

    def _read_nodes(self, query: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        rows = []
        for node in self.nodes.values():
            if self._node_matches(node, query, params):
                rows.append(self._project_node(node))
        return rows

    def _read_triplets(self, query: str) -> list[dict[str, Any]]:
        rel_type = query.split("[r:", 1)[1].split("]", 1)[0]
        rows = []
        for rel in self.rels.values():
            if rel["type"] != rel_type:
                continue
            source = self.nodes.get(rel["src"], {})
            target = self.nodes.get(rel["dst"], {})
            if "RETURN a.evo_id AS source_id, b.evo_id AS target_id" in query:
                rows.append(
                    {
                        "source_id": source.get("evo_id"),
                        "target_id": target.get("evo_id"),
                        "label": rel.get("evo_label"),
                        "properties_json": rel.get("properties_json"),
                    }
                )
                continue
            rows.append(
                {
                    "source_id": source.get("evo_id"),
                    "source_kind": source.get("node_kind"),
                    "source_name": source.get("name"),
                    "source_text": source.get("text"),
                    "source_label": source.get("entity_label"),
                    "source_properties": source.get("properties_json"),
                    "source_triplet_source_id": source.get("triplet_source_id"),
                    "rel_label": rel.get("evo_label"),
                    "rel_properties": rel.get("properties_json"),
                    "target_id": target.get("evo_id"),
                    "target_kind": target.get("node_kind"),
                    "target_name": target.get("name"),
                    "target_text": target.get("text"),
                    "target_label": target.get("entity_label"),
                    "target_properties": target.get("properties_json"),
                    "target_triplet_source_id": target.get("triplet_source_id"),
                }
            )
        return rows


class FakeSession:
    def __init__(self, graph: FakeHydraDB):
        self.graph = graph

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def run(self, query, parameters=None, **kwargs):
        params = parameters if parameters is not None else kwargs
        if isinstance(params, dict) and "parameters" in params and len(params) == 1:
            params = params["parameters"]
        return FakeResult(self.graph.execute(query, params or {}))

    def begin_transaction(self, *args, **kwargs):
        self.graph.begin_transaction_calls += 1
        raise AssertionError("HydraDB store must not open explicit Bolt transactions")

    def close(self):
        return None


class FakeDriver:
    def __init__(self, graph: FakeHydraDB | None = None):
        self.graph = graph or FakeHydraDB()
        self.closed = False
        self.session_databases = []

    def session(self, database=None, **kwargs):
        self.session_databases.append(database)
        return FakeSession(self.graph)

    def close(self):
        self.closed = True


def make_store(graph: FakeHydraDB | None = None) -> HydraDBPropertyGraphStore:
    driver = FakeDriver(graph)
    return HydraDBPropertyGraphStore(
        url="bolt://localhost:7687",
        username="hydradb",
        password="test-token",
        database="default",
        driver=driver,
    )


def make_wrapper(graph: FakeHydraDB | None = None) -> HydraDBGraphStoreWrapper:
    driver = FakeDriver(graph)
    return HydraDBGraphStoreWrapper(
        uri="bolt://localhost:7687",
        password="test-token",
        driver=driver,
    )


def assert_cypher_subset(graph: FakeHydraDB) -> None:
    assert graph.begin_transaction_calls == 0
    for query in graph.queries:
        upper = query.upper()
        for snippet in FORBIDDEN_SNIPPETS:
            if snippet in ("BEGIN", "COMMIT", "ROLLBACK"):
                assert snippet not in upper.split(), f"Forbidden token {snippet} in query: {query}"
            else:
                assert snippet not in query, f"Forbidden snippet {snippet} in query: {query}"
        assert "SET n +=" not in query
        assert "SET r +=" not in query


def test_hydradb_vertex_id_is_deterministic_and_bounded():
    first = hydradb_vertex_id("Person:Ada")
    second = hydradb_vertex_id("Person:Ada")
    other = hydradb_vertex_id("Person:Grace")

    assert first == second
    assert first != other
    assert isinstance(first, int)
    assert 0 <= first < 2**60
    assert hydradb_vertex_id("") >= 0


def test_factory_creates_hydradb_wrapper_and_requires_credentials():
    graph = FakeHydraDB()
    driver = FakeDriver(graph)
    store = GraphStoreFactory().create(
        "hydradb",
        {
            "uri": "bolt://localhost:7687",
            "token": "secret-token",
            "driver": driver,
            "graph_name": "hydradb",
            "max_retries": 3,
            "timeout": 30.0,
        },
    )

    assert isinstance(store, HydraDBGraphStoreWrapper)
    assert store.supports_vector_queries is False
    assert store.get_graph_store().supports_vector_queries is False
    assert store.get_graph_store().supports_structured_queries is True

    with pytest.raises(ValueError, match="uri"):
        GraphStoreFactory().create("hydradb", {"password": "secret-token"})
    with pytest.raises(ValueError, match="password or token"):
        GraphStoreFactory().create("hydradb", {"uri": "bolt://localhost:7687"})


def test_storage_handler_initializes_hydradb_graph_store():
    graph = FakeHydraDB()
    driver = FakeDriver(graph)

    with patch(
        "evoagentx.storages.graph_stores.hydradb.neo4j.GraphDatabase.driver",
        return_value=driver,
    ):
        handler = StorageHandler(
            storageConfig=StoreConfig(
                dbConfig=DBConfig(db_name="sqlite", path=":memory:"),
                graphConfig=GraphStoreConfig(
                    graph_name="hydradb",
                    uri="bolt://localhost:7687",
                    password="secret-token",
                    database="default",
                ),
            )
        )

    assert isinstance(handler.graph_store, HydraDBGraphStoreWrapper)
    assert handler.graph_store.supports_vector_queries is False
    handler.storageDB.connection.close()
    handler.graph_store.close()


def test_wrapper_requires_password_or_token():
    with pytest.raises(ValueError, match="password or token"):
        HydraDBGraphStoreWrapper(uri="bolt://localhost:7687", driver=FakeDriver())


def test_upsert_nodes_entities_and_chunks_round_trip():
    graph = FakeHydraDB()
    store = make_store(graph)
    chunk = ChunkNode(id_="chunk-1", text="Ada wrote notes", properties={"source": "doc"})
    entity = EntityNode(
        name="Ada",
        label="Person",
        properties={"triplet_source_id": "chunk-1", "role": "author"},
    )

    store.upsert_nodes([chunk, entity])
    nodes = store.get(ids=["chunk-1", "Ada"])
    by_id = {node.id: node for node in nodes}

    assert isinstance(by_id["chunk-1"], ChunkNode)
    assert by_id["chunk-1"].text == "Ada wrote notes"
    assert by_id["chunk-1"].properties["source"] == "doc"
    assert isinstance(by_id["Ada"], EntityNode)
    assert by_id["Ada"].label == "Person"
    assert by_id["Ada"].properties["triplet_source_id"] == "chunk-1"
    mentions = store.get_triplets(relation_names=["MENTIONS"])
    assert len(mentions) == 1
    assert mentions[0][0].id == "chunk-1"
    assert mentions[0][2].id == "Ada"
    assert_cypher_subset(graph)


def test_upsert_nodes_chunks_batches_over_one_thousand_rows():
    graph = FakeHydraDB()
    store = make_store(graph)
    nodes = [EntityNode(name=f"Entity{i}", label="Thing") for i in range(1001)]

    store.upsert_nodes(nodes)

    unwind_batches = [
        params["data"]
        for query, params in zip(graph.queries, graph.param_batches)
        if "UNWIND $data AS row MERGE (n {id: row.vid})" in " ".join(query.split())
        and f"SET n:{BASE_NODE_LABEL}" in " ".join(query.split())
    ]
    assert unwind_batches
    assert all(len(batch) <= 1000 for batch in unwind_batches)
    assert sum(len(batch) for batch in unwind_batches) == 1001
    assert len(store.get()) == 1001
    assert_cypher_subset(graph)


def test_upsert_llama_nodes_preserves_textnode_payload():
    graph = FakeHydraDB()
    wrapper = make_wrapper(graph)
    store = wrapper.get_graph_store()
    text_node = TextNode(id_="text-1", text="HydraDB stores chunks", metadata={"topic": "graph"})

    store.upsert_llama_nodes([text_node])
    stored = store.get(ids=["text-1"])
    exported = wrapper.build_kv_store()

    assert len(stored) == 1
    assert stored[0].properties["_node_type"] == "TextNode"
    assert "_node_content" in stored[0].properties
    rebuilt = [item for item in exported if isinstance(item, TextNode)]
    assert len(rebuilt) == 1
    assert rebuilt[0].id_ == "text-1"
    assert rebuilt[0].text == "HydraDB stores chunks"
    assert rebuilt[0].metadata["topic"] == "graph"
    assert_cypher_subset(graph)


def test_upsert_relations_sanitizes_types_and_batches():
    graph = FakeHydraDB()
    store = make_store(graph)
    store.upsert_nodes(
        [
            EntityNode(name="A", label="Node"),
            EntityNode(name="B", label="Node"),
        ]
    )
    relations = [
        Relation(label="works-with", source_id="A", target_id="B", properties={"weight": 1})
    ]
    store.upsert_relations(relations)

    triplets = store.get_triplets(entity_names=["A"], relation_names=["works-with"])
    assert len(triplets) == 1
    assert triplets[0][1].label == "works-with"
    assert triplets[0][1].properties["weight"] == 1
    assert sanitize_rel_type("works-with") == "works_with"
    assert any("[:works_with]" in query for query in graph.queries)

    graph.queries.clear()
    graph.param_batches.clear()
    store.upsert_relations(
        [
            Relation(label="LINKS", source_id=f"S{i}", target_id=f"T{i}")
            for i in range(1001)
        ]
    )
    create_batches = [
        params["data"]
        for query, params in zip(graph.queries, graph.param_batches)
        if "UNWIND $data AS row CREATE" in " ".join(query.split())
    ]
    assert create_batches
    assert all(len(batch) <= 1000 for batch in create_batches)
    assert sum(len(batch) for batch in create_batches) == 1001
    assert_cypher_subset(graph)


def test_get_triplets_rel_map_and_delete():
    graph = FakeHydraDB()
    store = make_store(graph)
    store.upsert_nodes(
        [
            EntityNode(name="A", label="Node"),
            EntityNode(name="B", label="Node"),
            EntityNode(name="C", label="Node"),
            EntityNode(name="D", label="Node"),
        ]
    )
    store.upsert_relations(
        [
            Relation(label="NEXT", source_id="A", target_id="B"),
            Relation(label="NEXT", source_id="B", target_id="C"),
            Relation(label="SKIP", source_id="C", target_id="D"),
            Relation(label="SOURCE", source_id="A", target_id="C"),
        ]
    )

    triplets = store.get_triplets(ids=["A"])
    assert {(t[0].id, t[1].label, t[2].id) for t in triplets} == {
        ("A", "NEXT", "B"),
        ("A", "SOURCE", "C"),
    }

    rel_map = store.get_rel_map(
        [EntityNode(name="A", label="Node")],
        depth=2,
        limit=30,
        ignore_rels=["SOURCE"],
    )
    mapped = {(t[0].id, t[1].label, t[2].id) for t in rel_map}
    assert ("A", "NEXT", "B") in mapped
    assert ("B", "NEXT", "C") in mapped
    assert ("A", "SOURCE", "C") not in mapped
    assert all(item[1].label != "SOURCE" for item in rel_map)

    limited = store.get_rel_map(
        [EntityNode(name="A", label="Node")],
        depth=2,
        limit=1,
        ignore_rels=["SOURCE"],
    )
    assert len(limited) == 1

    store.delete(relation_names=["SKIP"])
    remaining = store.get_triplets(relation_names=["SKIP"])
    assert remaining == []

    store.delete(ids=["D"])
    assert store.get(ids=["D"]) == []
    assert_cypher_subset(graph)


def test_wrapper_clear_aload_and_build_kv_store():
    graph = FakeHydraDB()
    wrapper = make_wrapper(graph)
    chunk = ChunkNode(id_="chunk-9", text="chunk text")
    entity = EntityNode(name="Evo", label="Project", properties={"triplet_source_id": "chunk-9"})
    relation = Relation(label="USES", source_id="Evo", target_id="HydraDB")

    import asyncio

    asyncio.run(wrapper.aload(chunk))
    asyncio.run(wrapper.aload(entity))
    asyncio.run(wrapper.aload(relation))

    exported = wrapper.build_kv_store()
    exported_ids = []
    for item in exported:
        if isinstance(item, Relation):
            exported_ids.append((item.source_id, item.label, item.target_id))
        else:
            exported_ids.append(item.id)
    assert "chunk-9" in exported_ids
    assert "Evo" in exported_ids
    assert ("Evo", "USES", "HydraDB") in exported_ids

    wrapper.clear()
    assert wrapper.get_graph_store().get() == []
    assert wrapper.build_kv_store() == []
    assert all("APOC" not in query.upper() and "apoc." not in query for query in graph.queries)
    assert any("DETACH DELETE" in query for query in graph.queries)
    assert_cypher_subset(graph)
    wrapper.close()


def test_get_schema_does_not_use_apoc():
    graph = FakeHydraDB()
    store = make_store(graph)
    store.upsert_nodes([EntityNode(name="A", label="Person")])
    store.upsert_relations([Relation(label="KNOWS", source_id="A", target_id="A")])

    schema = store.get_schema(refresh=True)
    schema_str = store.get_schema_str(refresh=True)

    assert "KNOWS" in schema["relation_types"] or sanitize_rel_type("KNOWS") in schema["relation_types"]
    assert "Person" in schema["entity_labels"]
    assert "APOC" not in schema_str
    assert_cypher_subset(graph)


def test_structured_query_uses_autocommit_session_run():
    graph = FakeHydraDB()
    driver = FakeDriver(graph)
    store = HydraDBPropertyGraphStore(
        url="bolt://localhost:7687",
        password="token",
        driver=driver,
    )
    store.upsert_nodes([ChunkNode(id_="c1", text="hello")])
    rows = store.structured_query(
        f"MATCH (n:{BASE_NODE_LABEL}) RETURN n.evo_id AS evo_id, n.node_kind AS node_kind, n.name AS name, n.text AS text, n.entity_label AS entity_label, n.properties_json AS properties_json, n.triplet_source_id AS triplet_source_id"
    )
    assert rows[0]["evo_id"] == "c1"
    assert driver.session_databases
    assert all(database == "default" for database in driver.session_databases)
    assert graph.begin_transaction_calls == 0


@pytest.mark.skipif(not os.getenv("HYDRADB_URI"), reason="HYDRADB_URI is not set")
def test_live_hydradb_round_trip():
    uri = os.environ["HYDRADB_URI"]
    token = os.getenv("HYDRADB_TOKEN") or os.getenv("HYDRADB_PASSWORD")
    if not token:
        pytest.skip("HYDRADB_TOKEN or HYDRADB_PASSWORD is required for the live test")

    wrapper = HydraDBGraphStoreWrapper(uri=uri, token=token, database=os.getenv("HYDRADB_DATABASE", "default"))
    store = wrapper.get_graph_store()
    try:
        wrapper.clear()
        store.upsert_nodes(
            [
                ChunkNode(id_="live-chunk", text="live chunk"),
                EntityNode(name="LiveEntity", label="Thing", properties={"triplet_source_id": "live-chunk"}),
            ]
        )
        store.upsert_relations([Relation(label="RELATED_TO", source_id="LiveEntity", target_id="LiveEntity")])
        nodes = store.get(ids=["live-chunk", "LiveEntity"])
        assert {node.id for node in nodes} == {"live-chunk", "LiveEntity"}
        triplets = store.get_triplets(ids=["LiveEntity"])
        assert triplets
        wrapper.clear()
    finally:
        wrapper.close()
