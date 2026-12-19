r"""Pure logical schema graph, transforms, serialization, and row-codec engine.

Invariants:
- Pure Python (stdlib + Pydantic + L0 ``data_model`` / ``model_store`` only):
  zero imports of ``sqlalchemy``, ``sql.*``, ``query.*``, ``func.*``, ``File``,
  ``fsspec``, ``lib.dc.*``, ``diff.*``, or ``delta``.
- Persisted DB column names (``DEFAULT_DELIMITER`` / ``___type_tag``) and
  ``serialization.py`` JSON wire formats remain backward-compatible with saved datasets
  and older ``File`` schemas missing added columns (``md5``, ``is_deleted``).
- Never infer logical structure by splitting DB column names on ``"__"``; read
  ``node.path`` / ``node.dotted`` vs ``node.db_name`` from ``SchemaGraph``.
- SQL lowering of schema nodes and presence guards lives solely in
  ``datachain.query.schema_sql``.
"""
