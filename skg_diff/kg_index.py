# -*- coding: utf-8 -*-
"""
Spatial Knowledge Graph Inverted Index & Donor Region Retrieval.
Implements Algorithm 1 (Knowledge Graph Co-occurrence Retrieval).
"""
import os
import pickle
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple
import orjson


SYNONYM_MAP = {
    "woman": "person", "man": "person", "boy": "person", "girl": "person",
    "child": "person", "kid": "person", "people": "person", "guy": "person",
    "lady": "person", "rider": "person", "pedestrian": "person",
    "scooter": "motorcycle", "motorbike": "motorcycle", "moped": "motorcycle",
    "bike": "bicycle", "cycle": "bicycle",
    "auto": "car", "vehicle": "car", "automobile": "car", "sedan": "car",
    "plane": "airplane", "jet": "airplane", "aircraft": "airplane",
    "ship": "boat", "vessel": "boat",
    "puppy": "dog", "hound": "dog", "kitty": "cat", "kitten": "cat",
    "sofa": "couch", "desk": "dining table", "table": "dining table",
    "monitor": "tv", "television": "tv", "screen": "tv",
    "computer": "laptop", "notebook": "laptop",
    "phone": "cell phone", "mobile": "cell phone", "smartphone": "cell phone",
    "mug": "cup", "glass": "cup", "plate": "bowl", "dish": "bowl",
    "sky": "sky-other", "clouds": "sky-other",
    "water": "water-other", "lake": "water-other", "puddle": "water-other",
    "ground": "ground-other", "terrain": "ground-other",
    "building": "building-other", "structure": "building-other",
    "sidewalk": "pavement", "walkway": "pavement",
    "street": "road", "highway": "road", "lane": "road",
    "field": "playingfield", "court": "playingfield", "pitch": "playingfield",
    "ceiling": "ceiling-other", "window": "window-other",
    "floor": "floor-other", "wall": "wall-other",
}


class KGIndex:
    """
    Inverted Spatial Knowledge Graph Index over COCO-Stuff / Visual Genome.
    Enables O(1) candidate lookup by category and topological spatial edge.
    """

    def __init__(self):
        self.images_db: Dict[int, dict] = {}
        self.cat_index: Dict[str, Set[int]] = defaultdict(set)
        self.edge_index: Dict[Tuple[str, str], Set[int]] = defaultdict(set)
        self.alias_index: Dict[str, Set[int]] = defaultdict(set)

    def __len__(self) -> int:
        return len(self.images_db)

    def build_from_jsonl(self, kg_path: str):
        """Construct the inverted index from a jsonlines Knowledge Graph file."""
        print(f"[SKG-Diff] Building Knowledge Graph Index from {kg_path} ...")
        count = 0
        with open(kg_path, "rb") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = orjson.loads(line)
                except Exception:
                    continue

                img_id = data["image_id"]
                split = data.get("split", "train2017")
                nodes_by_name = defaultdict(list)
                nodes_by_id = {}

                for node in data.get("nodes", []):
                    nid = node["id"]
                    name = node["name"]
                    nodes_by_name[name].append(node)
                    nodes_by_id[nid] = node

                    alias = node.get("alias")
                    if alias and alias != name:
                        nodes_by_name[alias].append(node)
                        self.alias_index[alias].add(img_id)

                    self.cat_index[name].add(img_id)

                edges = data.get("semantic_edges", []) + data.get("spatial_edges", [])
                for e in edges:
                    u_node = nodes_by_id.get(e.get("u"))
                    v_node = nodes_by_id.get(e.get("v"))
                    if u_node and v_node:
                        u_name = u_node["name"]
                        v_name = v_node["name"]
                        self.edge_index[(u_name, v_name)].add(img_id)
                        self.edge_index[(v_name, u_name)].add(img_id)

                self.images_db[img_id] = {
                    "image_id": img_id,
                    "split": split,
                    "nodes_by_name": nodes_by_name,
                    "nodes_by_id": nodes_by_id,
                    "edges": edges,
                }
                count += 1
        print(f"[SKG-Diff] Index built successfully! {count:,} images indexed.")

    def retrieve_donors(
        self,
        query_objects: List[str],
        query_relations: Optional[List[Tuple[str, str, str]]] = None,
        top_k: int = 3,
    ) -> List[dict]:
        """
        Retrieve candidate donor layouts matching the query scene graph topology.
        """
        if not query_objects:
            return []

        # Canonicalize entity names
        canon_objs = [SYNONYM_MAP.get(o.lower(), o.lower()) for o in query_objects]

        # Intersect candidate image sets
        candidate_sets = [
            self.cat_index.get(o, set()) | self.alias_index.get(o, set())
            for o in canon_objs
        ]
        
        # Exact co-occurrence candidates
        common_candidates = set.intersection(*candidate_sets) if candidate_sets else set()

        if not common_candidates and candidate_sets:
            # Fallback to majority overlap if strict intersection is empty
            scores = defaultdict(int)
            for c_set in candidate_sets:
                for img_id in c_set:
                    scores[img_id] += 1
            sorted_candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            common_candidates = {img_id for img_id, _ in sorted_candidates[:top_k * 2]}

        retrieved_layouts = []
        for img_id in list(common_candidates)[:top_k]:
            rec = self.images_db.get(img_id)
            if not rec:
                continue
            layout = []
            for obj in canon_objs:
                nodes = rec["nodes_by_name"].get(obj, [])
                if nodes:
                    best_node = max(nodes, key=lambda n: n.get("area", 0))
                    layout.append({
                        "name": obj,
                        "bbox": best_node.get("bbox", [0, 0, 1, 1]),
                        "donor_img_id": img_id,
                    })
            if layout:
                retrieved_layouts.append({
                    "donor_img_id": img_id,
                    "layout": layout,
                })

        return retrieved_layouts


def load_knowledge_graph(kg_path: str, cache_path: Optional[str] = None) -> KGIndex:
    """Load or build the spatial knowledge graph inverted index."""
    if cache_path and os.path.exists(cache_path):
        print(f"[SKG-Diff] Loading cached KG index from {cache_path}...")
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    index = KGIndex()
    index.build_from_jsonl(kg_path)

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        print(f"[SKG-Diff] Saving KG index cache to {cache_path}...")
        with open(cache_path, "wb") as f:
            pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

    return index
