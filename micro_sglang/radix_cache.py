"""RadixAttention: prefix caching as a radix tree over token sequences.

This is the idea that defines SGLang.  The KV cache of every prompt that has
ever been served stays in the token pool, indexed by a **radix tree** (a
compressed trie) keyed on token ids.  A new request walks the tree, reuses the
longest matching prefix for free, and only prefills the divergent suffix.

    root
     ├── "The capital of France is" ── " Paris"     (ref=0, evictable)
     └── "The capital of Japan is"  ── " Tokyo"     (ref=1, in use)
                                          └── " and" (ref=1)

Each tree node owns a chunk of token slots.  Nodes that a live request depends
on are reference counted through the pool (``slot.ref_count > 1``), so they can
never be evicted underneath it; everything else is LRU-evictable when the pool
runs low.

Two operations matter:

* ``match(tokens) -> (node, matched_len, matched_slots)``
    Walk the tree, splitting a node in half if the prompt shares only part of
    its chunk.  The caller gets the matched slots and is expected to hold a
    reference on them until the request finishes (``unlock``).
* ``insert(tokens, slots)``
    Splice the (prompt + generated) sequence into the tree, transferring the
    slots beyond the already-cached prefix to the tree.
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

from .memory_pool import MemoryPool


class TreeNode:
    __slots__ = ("token_ids", "slots", "children", "parent", "last_access")

    def __init__(self, token_ids: List[int], slots: List[int], parent: Optional["TreeNode"]):
        self.token_ids = list(token_ids)
        self.slots = list(slots)          # slots[i] holds the KV of token_ids[i]
        self.children: Dict[int, "TreeNode"] = {}
        self.parent = parent
        self.last_access = time.monotonic()

    @property
    def is_leaf(self) -> bool:
        return not self.children

    def path(self) -> List["TreeNode"]:
        """Nodes from just below the root down to this one."""
        out, node = [], self
        while node.parent is not None:
            out.append(node)
            node = node.parent
        out.reverse()
        return out


def _common_prefix_len(a: List[int], b: List[int], b_off: int = 0) -> int:
    n = min(len(a), len(b) - b_off)
    i = 0
    while i < n and a[i] == b[b_off + i]:
        i += 1
    return i


class RadixCache:
    """Token-level radix tree of cached prefixes, backed by a ``MemoryPool``."""

    def __init__(self, pool: MemoryPool):
        self.pool = pool
        self.root = TreeNode([], [], None)
        # stats
        self.cached_slots = 0
        self.hit_tokens = 0
        self.query_tokens = 0
        self.inserted_tokens = 0
        self.evicted_tokens = 0

    # ------------------------------------------------------------------ match

    def match(self, tokens: List[int]) -> Tuple[Optional[TreeNode], int, List[int]]:
        """Find & lock the longest cached prefix of ``tokens``.

        Returns ``(node, matched_len, matched_slots)``.  The matched slots have
        an extra reference held on behalf of the caller; release them with
        ``unlock(slots)`` when the request finishes.
        """
        node, pos = self._match(tokens)
        matched_slots = [s for n in node.path() for s in n.slots]
        assert len(matched_slots) == pos, (len(matched_slots), pos)
        self.pool.incref(matched_slots)
        self.hit_tokens += pos
        self.query_tokens += len(tokens)
        return node, pos, matched_slots

    @staticmethod
    def unlock(pool: MemoryPool, matched_slots: List[int]) -> None:
        pool.decref(matched_slots)

    def _match(self, tokens: List[int]) -> Tuple[TreeNode, int]:
        """Walk the tree, splitting nodes on a partial match.  No locking."""
        node, pos = self.root, 0
        while pos < len(tokens):
            child = node.children.get(tokens[pos])
            if child is None:
                break
            shared = _common_prefix_len(child.token_ids, tokens, pos)
            if shared == len(child.token_ids):
                node, pos = child, pos + shared
            else:
                # The prompt diverges inside this node's chunk: split it so the
                # shared part becomes its own node, then stop there.
                if shared == 0:
                    break
                node = self._split(child, shared)
                pos += shared
                break
        node.last_access = time.monotonic()
        return node, pos

    def _split(self, node: TreeNode, shared: int) -> TreeNode:
        """Split ``node`` after ``shared`` tokens; returns the new upper half."""
        parent, key = node.parent, node.token_ids[0]
        upper = TreeNode(node.token_ids[:shared], node.slots[:shared], parent)
        node.token_ids = node.token_ids[shared:]
        node.slots = node.slots[shared:]
        node.parent = upper
        upper.children[node.token_ids[0]] = node
        parent.children[key] = upper
        return upper

    # ----------------------------------------------------------------- insert

    def insert(self, tokens: List[int], slots: List[int]) -> Tuple[TreeNode, int]:
        """Cache ``tokens``/``slots``; the tree takes ownership of the new part.

        The caller keeps its own references on ``slots`` and must release them
        afterwards; ``insert`` only adds the tree's reference for the region
        that was not already cached.
        """
        assert len(tokens) == len(slots)
        node, pos = self._match(tokens)
        new_tokens, new_slots = tokens[pos:], slots[pos:]
        if new_tokens:
            if new_tokens[0] in node.children:  # pragma: no cover - _match guarantees this
                raise RuntimeError("radix insert would overwrite a child branch")
            self.pool.incref(new_slots)
            child = TreeNode(new_tokens, new_slots, node)
            node.children[new_tokens[0]] = child
            node = child
            self.cached_slots += len(new_slots)
            self.inserted_tokens += len(new_slots)
        node.last_access = time.monotonic()
        return node, pos + len(new_tokens)

    # ------------------------------------------------------------------ evict

    def evict(self, num_slots: int) -> int:
        """Free at least ``num_slots`` worth of LRU leaf nodes; returns freed."""
        freed = 0
        while freed < num_slots:
            leaf = self._lru_leaf()
            if leaf is None:
                break
            freed += len(leaf.slots)
            self.pool.decref(leaf.slots)
            del leaf.parent.children[leaf.token_ids[0]]
            self.cached_slots -= len(leaf.slots)
            self.evicted_tokens += len(leaf.slots)
        return freed

    def _lru_leaf(self) -> Optional[TreeNode]:
        best: Optional[TreeNode] = None
        stack = list(self.root.children.values())
        while stack:
            node = stack.pop()
            if node.children:
                stack.extend(node.children.values())
                continue
            if not self._evictable(node):
                continue
            if best is None or node.last_access < best.last_access:
                best = node
        return best

    def _evictable(self, node: TreeNode) -> bool:
        # ref_count == 1 means "only the tree holds this slot"
        return all(self.pool.ref_count[s] == 1 for s in node.slots)

    # ------------------------------------------------------------------ stats

    def stats(self) -> dict:
        return {
            "cached_tokens": self.cached_slots,
            "hit_tokens": self.hit_tokens,
            "query_tokens": self.query_tokens,
            "hit_rate": (self.hit_tokens / self.query_tokens) if self.query_tokens else 0.0,
            "inserted_tokens": self.inserted_tokens,
            "evicted_tokens": self.evicted_tokens,
            "pool_used": self.pool.used,
            "pool_total": self.pool.num_slots,
            "pool_usage": self.pool.usage(),
        }

    # ------------------------------------------------------------- debugging

    def pretty(self, max_nodes: int = 80, max_tokens_shown: int = 8) -> str:
        """ASCII dump of the tree — handy for understanding / debugging."""
        lines: List[str] = []
        budget = [max_nodes]

        def walk(node: TreeNode, prefix: str, is_last: bool) -> None:
            for i, child in enumerate(sorted(node.children.values(), key=lambda n: n.token_ids[0])):
                if budget[0] <= 0:
                    lines.append(prefix + ("└── " if is_last else "├── ") + "...")
                    return
                budget[0] -= 1
                last = i == len(node.children) - 1
                toks = child.token_ids
                shown = " ".join(str(t) for t in toks[:max_tokens_shown])
                if len(toks) > max_tokens_shown:
                    shown += f" …(+{len(toks) - max_tokens_shown})"
                refd = sum(1 for s in child.slots if self.pool.ref_count[s] > 1)
                lines.append(
                    prefix + ("└── " if last else "├── ")
                    + f"[{shown}] {len(child.slots)} tok"
                    + (f", {refd} shared" if refd else ", evictable")
                )
                walk(child, prefix + ("    " if last else "│   "), last)

        walk(self.root, "", True)
        if not lines:
            return "<empty radix cache>"
        return "\n".join(lines)
