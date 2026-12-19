r"""Compiled schema engine behind ``SignalSchema``.

Invariants:
- Persisted DB column names (``DEFAULT_DELIMITER`` / ``___type_tag``) and
  ``serde.py`` JSON wire formats remain backward-compatible with saved datasets
  and older ``File`` schemas missing added columns (``md5``, ``is_deleted``).
- Never infer logical structure by splitting DB column names on ``"__"``; read
  ``node.path`` / ``node.dotted`` vs ``node.db_name`` from ``SchemaGraph``.
- No upward imports from ``DataChain`` or ``DatasetQuery`` (acyclic internal
  order: ``errors`` <- ``compat`` <- ``graph`` <- ``resolver`` <- ``expr`` /
  ``serde`` / ``codec`` <- ``plan``).
"""
