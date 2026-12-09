"""Persistent storage for analyses, graphs and evidence.

The repository had no relational database: Neo4j is used only for the optional
offline pilot graph export. This package adds a small stdlib SQLite store for
the online dashboard so analyses survive a browser refresh.
"""

from backend.storage.analyses import (
    DeleteResult,
    db_path,
    delete_analysis,
    get_analysis,
    get_evidence,
    get_graphs,
    init_db,
    list_analyses,
    save_analysis,
)

__all__ = [
    "DeleteResult",
    "db_path",
    "delete_analysis",
    "get_analysis",
    "get_evidence",
    "get_graphs",
    "init_db",
    "list_analyses",
    "save_analysis",
]
