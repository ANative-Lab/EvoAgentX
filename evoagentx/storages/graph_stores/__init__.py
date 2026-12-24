from typing import Any

from llama_index.core.graph_stores.types import GraphStore

from evoagentx.core.logging import logger

from .base import GraphStoreBase, GraphStoreType
from .hydradb import (
    HydraDBGraphStoreWrapper,
    HydraDBPropertyGraphStore,
    hydradb_vertex_id,
)
from .neo4j import Neo4jGraphStoreWrapper

__all__ = [
    'GraphStoreBase',
    'GraphStoreFactory',
    'HydraDBGraphStoreWrapper',
    'HydraDBPropertyGraphStore',
    'Neo4jGraphStoreWrapper',
    'hydradb_vertex_id',
]

class GraphStoreFactory:
    """Factory for creating graph stores."""

    def create(
        self,
        store_type: str,
        store_config: dict[str, Any] | None = None
    ) -> GraphStore:
        """Create a graph store based on configuration.
        
        Args:
            store_type (str): The type of graph store (e.g., 'neo4j', 'hydradb').
            store_config (Dict[str, Any], optional): Store configuration.
            
        Returns:
            GraphStore: A LlamaIndex-compatible graph store.
            
        Raises:
            ValueError: If the store type or configuration is invalid.
        """
        store_config = store_config or {}
        if store_type == GraphStoreType.NEO4J.value:
            required_fields = ["uri", "username", "password"]
            if not all(field in store_config for field in required_fields):
                raise ValueError("Neo4j requires uri, username, and password")
            graph_store = Neo4jGraphStoreWrapper(**store_config)
        elif store_type == GraphStoreType.HYDRADB.value:
            if not store_config.get("uri"):
                raise ValueError("HydraDB requires uri")
            if not (store_config.get("password") or store_config.get("token")):
                raise ValueError("HydraDB requires password or token")
            wrapper_config = dict(store_config)
            wrapper_config["username"] = wrapper_config.get("username") or "hydradb"
            database = wrapper_config.get("database")
            # GraphStoreConfig still defaults database to "neo4j" for Neo4j users.
            # HydraDB's default graph id is "default", so treat the leftover
            # Neo4j default as unset when the caller asked for HydraDB.
            if not database or database == "neo4j":
                wrapper_config["database"] = "default"
            graph_store = HydraDBGraphStoreWrapper(**wrapper_config)
        else:
            raise ValueError(f"Unsupported graph store type: {store_type}")
        logger.info(f"Created graph store: {store_type}")
        return graph_store