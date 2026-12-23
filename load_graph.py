"""Step 5 of the pipeline: load taxonomy, documents and their links into the graph.

The load is a diff: build the desired graph from files, read the current graph,
and write only the differences. One sync therefore handles every case: an
unchanged corpus writes nothing, a tag change swaps only its edges, a new
document version re-points REFERENCES, and a removed document is deleted.

Queries use only openCypher that Neptune also supports (parameters, UNWIND,
MERGE, SET, no APOC). Uniqueness constraints are created on Neo4j only.

    python load_graph.py              # sync the graph
    python load_graph.py --dry-run    # print the differences, write nothing
    python load_graph.py --stats      # node and edge counts
    python load_graph.py --export     # write data/graph_export.json
    python load_graph.py --wipe       # delete everything in the graph (asks first)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import schema
from config import Settings, get_settings
from tag import load_registry

# (label, key value)
NodeId = tuple[str, str]
# (type, from node, to node, sorted edge properties)
Edge = tuple[str, NodeId, NodeId, tuple[tuple[str, Any], ...]]


class GraphError(ValueError):
    pass


class GraphClient(Protocol):
    backend: str

    def run(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]: ...


class Neo4jClient:
    backend = "neo4j"

    def __init__(self, uri: str, user: str, password: str) -> None:
        from neo4j import GraphDatabase

        # Notifications are off: "label does not exist" warnings on an empty database are noise.
        self.driver = GraphDatabase.driver(uri, auth=(user, password), notifications_min_severity="OFF")

    def run(self, query: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(query, params or {}, database_="neo4j")
        return [r.data() for r in records]

    def close(self) -> None:
        self.driver.close()


def make_graph_client(settings: Settings) -> GraphClient:
    # Until nodes carry a corpus, sync() would delete the synthetic graph when loading another corpus.
    if settings.corpus != "synthetic":
        raise GraphError(f"CORPUS={settings.corpus}: the graph is not corpus-aware yet, so only CORPUS=synthetic may use it")
    if settings.graph_backend == "neptune":
        raise GraphError("Neptune backend is step 10 (and blocked on this account's Free Plan)")
    if not settings.neo4j_password:
        raise GraphError("NEO4J_PASSWORD is empty: set it in .env")
    return Neo4jClient(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)


# ---------- desired graph (pure) ----------


@dataclass
class Graph:
    nodes: dict[NodeId, dict[str, Any]] = field(default_factory=dict)
    edges: set[Edge] = field(default_factory=set)

    def add_node(self, label: str, props: dict[str, Any]) -> NodeId:
        schema.validate_node(label, props)
        props = {k: v for k, v in props.items() if v is not None}  # graphs don't store nulls
        node = (label, props[schema.NODE_KEYS[label]])
        self.nodes[node] = props
        return node

    def add_edge(self, rel: str, a: NodeId, b: NodeId, props: dict[str, Any] | None = None) -> None:
        schema.validate_rel(rel, a[0], b[0], props)
        for node in (a, b):
            if node not in self.nodes:
                raise GraphError(f"{rel}: endpoint {node} is not in the graph")
        self.edges.add((rel, a, b, tuple(sorted((props or {}).items()))))


def version_key(version: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in version.split("."))


def resolve_reference(ref_number: str, versions: list[dict[str, Any]]) -> str:
    """The version a REFERENCES edge points at: the effective one, else the newest."""
    if not versions:
        raise GraphError(f"reference to {ref_number}, which is not in the registry")
    effective = [v for v in versions if v["status"] == "effective"]
    if len(effective) > 1:
        raise GraphError(f"{ref_number} has {len(effective)} effective versions")
    chosen = effective[0] if effective else max(versions, key=lambda v: version_key(v["version"]))
    return chosen["doc_id"]


def build_desired(taxonomy: dict[str, Any], registry: dict[str, Any], indexed: set[str]) -> Graph:
    g = Graph()

    def walk(nodes: list[dict[str, Any]], parent: NodeId | None) -> None:
        for n in nodes:
            node = g.add_node("ProcessNode", {"id": n["id"], "name": n["name"], "level": n["level"]})
            if parent:
                g.add_edge("CHILD_OF", node, parent)
            walk(n.get("children", []), node)

    walk(taxonomy["process_tree"], None)
    for name in taxonomy["sites"]:
        g.add_node("Site", {"name": name})
    for name in taxonomy["product_generations"]:
        g.add_node("ProductGeneration", {"name": name})
    for e in taxonomy["equipment"]:
        g.add_node("Equipment", {"id": e["id"], "name": e["name"]})

    by_number: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in registry.values():
        if entry["flagged"] or not entry["tags"]:
            raise GraphError(f"{entry['doc_id']}: registry entry is flagged ({entry['error']}); fix tagging first")
        by_number[entry["doc_number"]].append(entry)
        g.add_node("Document", {
            "doc_id": entry["doc_id"],
            "doc_number": entry["doc_number"],
            "title": entry["title"],
            "version": entry["version"],
            "status": entry["status"],
            "effective_date": entry["effective_date"],
            "content_hash": entry["content_hash"],
            "indexed": entry["doc_id"] in indexed,
        })

    for entry in registry.values():
        doc = ("Document", entry["doc_id"])
        tags = entry["tags"]
        g.add_edge("BELONGS_TO", doc, ("ProcessNode", tags["process_node"]))
        for site in tags["sites"]:
            g.add_edge("APPLIES_TO_SITE", doc, ("Site", site))
        for product in tags["product_generations"]:
            g.add_edge("APPLIES_TO_PRODUCT", doc, ("ProductGeneration", product))
        for eq in tags["equipment"]:
            g.add_edge("USES_EQUIPMENT", doc, ("Equipment", eq))
        for ref in entry["references"]:
            target = resolve_reference(ref, by_number.get(ref, []))
            g.add_edge("REFERENCES", doc, ("Document", target), {"ref_number": ref})
        if entry["supersedes"]:
            g.add_edge("SUPERSEDES", doc, ("Document", entry["supersedes"]))
    return g


# ---------- current graph and diff ----------


def read_current(client: GraphClient) -> Graph:
    g = Graph()
    for label, key in schema.NODE_KEYS.items():
        for row in client.run(f"MATCH (n:{label}) RETURN properties(n) AS p"):
            g.nodes[(label, row["p"][key])] = row["p"]
    rows = client.run(
        "MATCH (a)-[r]->(b) RETURN type(r) AS t, labels(a) AS la, properties(a) AS pa, "
        "labels(b) AS lb, properties(b) AS pb, properties(r) AS pr"
    )
    for row in rows:
        la, lb = row["la"][0], row["lb"][0]
        if la in schema.NODE_KEYS and lb in schema.NODE_KEYS:
            a, b = (la, row["pa"][schema.NODE_KEYS[la]]), (lb, row["pb"][schema.NODE_KEYS[lb]])
            g.edges.add((row["t"], a, b, tuple(sorted(row["pr"].items()))))
    return g


@dataclass
class Diff:
    upsert_nodes: list[NodeId] = field(default_factory=list)
    delete_nodes: list[NodeId] = field(default_factory=list)
    create_edges: list[Edge] = field(default_factory=list)
    delete_edges: list[Edge] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.upsert_nodes or self.delete_nodes or self.create_edges or self.delete_edges)

    def summary(self) -> str:
        return (f"nodes: {len(self.upsert_nodes)} to create or update, {len(self.delete_nodes)} to delete; "
                f"edges: {len(self.create_edges)} to create, {len(self.delete_edges)} to delete")


def diff(desired: Graph, current: Graph) -> Diff:
    d = Diff()
    d.upsert_nodes = sorted(n for n, props in desired.nodes.items() if current.nodes.get(n) != props)
    d.delete_nodes = sorted(set(current.nodes) - set(desired.nodes))
    d.create_edges = sorted(desired.edges - current.edges)
    d.delete_edges = sorted(current.edges - desired.edges)
    return d


def _edge_groups(edges: list[Edge]) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rel, a, b, props in edges:
        groups[(rel, a[0], b[0])].append({"a": a[1], "b": b[1], "props": dict(props)})
    return groups


def apply(client: GraphClient, desired: Graph, d: Diff) -> None:
    # Labels and relationship types can't be query parameters; they come only from schema.py.
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for node in d.upsert_nodes:
        by_label[node[0]].append({"key": node[1], "props": desired.nodes[node]})
    for label, rows in by_label.items():
        key = schema.NODE_KEYS[label]
        client.run(f"UNWIND $rows AS row MERGE (n:{label} {{{key}: row.key}}) SET n = row.props", {"rows": rows})
    for (rel, la, lb), rows in _edge_groups(d.delete_edges).items():
        ka, kb = schema.NODE_KEYS[la], schema.NODE_KEYS[lb]
        client.run(f"UNWIND $rows AS row MATCH (a:{la} {{{ka}: row.a}})-[r:{rel}]->(b:{lb} {{{kb}: row.b}}) DELETE r", {"rows": rows})
    for (rel, la, lb), rows in _edge_groups(d.create_edges).items():
        ka, kb = schema.NODE_KEYS[la], schema.NODE_KEYS[lb]
        client.run(
            f"UNWIND $rows AS row MATCH (a:{la} {{{ka}: row.a}}), (b:{lb} {{{kb}: row.b}}) "
            f"MERGE (a)-[r:{rel}]->(b) SET r = row.props",
            {"rows": rows},
        )
    for label in {n[0] for n in d.delete_nodes}:
        keys = [n[1] for n in d.delete_nodes if n[0] == label]
        client.run(f"UNWIND $keys AS k MATCH (n:{label} {{{schema.NODE_KEYS[label]}: k}}) DETACH DELETE n", {"keys": keys})


def sync(client: GraphClient, desired: Graph, dry_run: bool = False) -> Diff:
    if client.backend == "neo4j" and not dry_run:
        for statement in schema.NEO4J_CONSTRAINTS:
            client.run(statement)
    d = diff(desired, read_current(client))
    if not dry_run and not d.empty():
        apply(client, desired, d)
    return d


# ---------- reporting ----------


def stats(client: GraphClient) -> dict[str, dict[str, int]]:
    nodes = {label: client.run(f"MATCH (n:{label}) RETURN count(n) AS c")[0]["c"] for label in schema.NODE_KEYS}
    edges = {rel: client.run(f"MATCH ()-[r:{rel}]->() RETURN count(r) AS c")[0]["c"] for rel in schema.RELATIONSHIPS}
    return {"nodes": nodes, "edges": edges}


def export(graph: Graph, path: Path) -> None:
    data = {
        "nodes": [{"label": n[0], "properties": p} for n, p in sorted(graph.nodes.items())],
        "edges": [{"type": r, "from": list(a), "to": list(b), "properties": dict(p)} for r, a, b, p in sorted(graph.edges)],
    }
    path.write_text(json.dumps(data, indent=2) + "\n")


def load_desired(s: Settings) -> Graph:
    taxonomy = json.loads(s.taxonomy_path.read_text())
    registry = load_registry(s.registry_path)
    if not registry:
        raise GraphError("registry is empty: run python tag.py first")
    state = json.loads(s.index_state_path.read_text()) if s.index_state_path.exists() else {}
    return build_desired(taxonomy, registry, set(state.get("docs", {})))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true")
    group.add_argument("--stats", action="store_true")
    group.add_argument("--export", action="store_true")
    group.add_argument("--wipe", action="store_true")
    parser.add_argument("--yes", action="store_true", help="with --wipe: skip the confirmation prompt")
    args = parser.parse_args()
    s = get_settings()
    try:
        client = make_graph_client(s)
        if args.stats:
            print(json.dumps(stats(client), indent=2))
        elif args.export:
            export(read_current(client), s.data_dir / "graph_export.json")
            print(f"exported -> {s.data_dir / 'graph_export.json'}")
        elif args.wipe:
            count = client.run("MATCH (n) RETURN count(n) AS c")[0]["c"]
            if not args.yes and input(f"Delete all {count} nodes in {s.neo4j_uri}? Type 'yes': ").strip() != "yes":
                sys.exit("cancelled; nothing deleted")
            client.run("MATCH (n) DETACH DELETE n")
            print(f"deleted {count} nodes")
        else:
            d = sync(client, load_desired(s), dry_run=args.dry_run)
            print(("dry run: " if args.dry_run else "") + d.summary())
    except (GraphError, schema.SchemaError) as e:
        sys.exit(f"graph error: {e}")


if __name__ == "__main__":
    main()
