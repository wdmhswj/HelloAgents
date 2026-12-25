"""SQLite 文档块存储实现（零外部服务默认后端）"""

import json
import os
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional


class SQLiteDocumentStore:
    """基于 SQLite 的 RAG 文档与文本块持久化存储。

    实现原理：
        使用 rag_documents 与 rag_chunks 两张表分离文档元数据和切分后的
        文本块，并以 namespace 作为逻辑隔离键（支持多知识库共用同一数据库
        文件或使用 ':memory:' 进行快速测试）。文本块向量以 JSON 数组保存，
        避免强依赖外部向量数据库。
    """

    def __init__(self, db_path: str = "./knowledge_base/rag.db") -> None:
        """初始化 SQLite 文档存储并幂等建表。

        实现原理：
            对非 ':memory:' 文件路径先自动创建父目录；开启
            check_same_thread=False 与 sqlite3.Row 以便并发复用和按列名读取。
        """
        self.db_path = db_path
        if self.db_path != ":memory:":
            parent_dir = os.path.dirname(self.db_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        """创建文档表、文本块表及命名空间索引。

        实现原理：
            使用 executescript() 幂等创建 rag_documents（联合主键
            (namespace, doc_id)）与 rag_chunks（按 chunk_id 主键存储），
            并建立命名空间与文档索引加速检索和删除。
        """
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS rag_documents (
                doc_id        TEXT NOT NULL,
                namespace     TEXT NOT NULL DEFAULT 'default',
                source        TEXT,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at    REAL NOT NULL,
                PRIMARY KEY (namespace, doc_id)
            );

            CREATE TABLE IF NOT EXISTS rag_chunks (
                chunk_id       TEXT PRIMARY KEY,
                doc_id         TEXT NOT NULL,
                namespace      TEXT NOT NULL DEFAULT 'default',
                chunk_index    INTEGER NOT NULL,
                content        TEXT NOT NULL,
                embedding_json TEXT NOT NULL DEFAULT '[]',
                metadata_json  TEXT NOT NULL DEFAULT '{}',
                created_at     REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_rag_chunks_ns_doc
                ON rag_chunks (namespace, doc_id, chunk_index);
            CREATE INDEX IF NOT EXISTS idx_rag_chunks_ns
                ON rag_chunks (namespace);
            """
        )
        self.conn.commit()

    def _parse_json_dict(self, raw_json: Optional[str]) -> Dict[str, Any]:
        """安全反序列化元数据 JSON 对象，失败回退为空字典。"""
        if not raw_json:
            return {}
        try:
            parsed = json.loads(raw_json)
        except (TypeError, json.JSONDecodeError):
            return {}
        return parsed if isinstance(parsed, dict) else {}

    def _parse_embedding(self, raw_json: Optional[str]) -> List[float]:
        """安全反序列化向量 JSON 数组，失败回退为空列表。"""
        if not raw_json:
            return []
        try:
            parsed = json.loads(raw_json)
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(parsed, list):
            return []
        try:
            return [float(v) for v in parsed]
        except (TypeError, ValueError):
            return []

    def upsert_document(
        self,
        doc_id: str,
        namespace: str = "default",
        source: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """新增或更新文档元数据记录。

        实现原理：
            基于联合主键 (namespace, doc_id) 执行 INSERT OR REPLACE，确保
            同一文档在相同命名空间内重复入库时幂等更新而不产生脏副本。
        """
        meta_json = json.dumps(dict(metadata or {}), ensure_ascii=False, default=str)
        now_ts = datetime.now().timestamp()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO rag_documents (
                doc_id, namespace, source, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (doc_id, namespace, source, meta_json, now_ts),
        )
        self.conn.commit()

    def replace_document_chunks(
        self,
        doc_id: str,
        namespace: str,
        chunks: List[Dict[str, Any]],
    ) -> int:
        """原子替换指定文档在命名空间内的全部文本块。

        实现原理：
            在同一事务内先删除 (namespace, doc_id) 下的旧文本块，再批量
            插入新文本块，防止文档重新切块或变短后残留过期块。
        """
        now_ts = datetime.now().timestamp()
        with self.conn:
            self.conn.execute(
                "DELETE FROM rag_chunks WHERE namespace = ? AND doc_id = ?",
                (namespace, doc_id),
            )
            rows = []
            for chunk in chunks:
                emb_json = json.dumps(list(chunk.get("embedding") or []))
                meta_json = json.dumps(
                    dict(chunk.get("metadata") or {}),
                    ensure_ascii=False,
                    default=str,
                )
                rows.append(
                    (
                        str(chunk["chunk_id"]),
                        doc_id,
                        namespace,
                        int(chunk.get("chunk_index", 0)),
                        str(chunk.get("content", "")),
                        emb_json,
                        meta_json,
                        now_ts,
                    )
                )
            if rows:
                self.conn.executemany(
                    """
                    INSERT OR REPLACE INTO rag_chunks (
                        chunk_id, doc_id, namespace, chunk_index,
                        content, embedding_json, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        return len(rows)

    def get_chunks(
        self,
        namespace: str = "default",
        doc_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """读取指定命名空间（及可选 doc_id）下的文本块列表。

        实现原理：
            LEFT JOIN rag_documents 一并取出文档 source，按 (doc_id, chunk_index)
            升序返回解析后的字典，便于检索器直接计算相似度与构建引用。
        """
        sql = """
            SELECT
                c.chunk_id,
                c.doc_id,
                c.namespace,
                c.chunk_index,
                c.content,
                c.embedding_json,
                c.metadata_json,
                d.source
            FROM rag_chunks AS c
            LEFT JOIN rag_documents AS d
                ON c.namespace = d.namespace AND c.doc_id = d.doc_id
            WHERE c.namespace = ?
        """
        params: List[Any] = [namespace]
        if doc_id is not None:
            sql += " AND c.doc_id = ?"
            params.append(doc_id)
        sql += " ORDER BY c.doc_id ASC, c.chunk_index ASC"

        rows = self.conn.execute(sql, params).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "namespace": row["namespace"],
                    "chunk_index": int(row["chunk_index"]),
                    "content": row["content"],
                    "embedding": self._parse_embedding(row["embedding_json"]),
                    "metadata": self._parse_json_dict(row["metadata_json"]),
                    "source": row["source"],
                }
            )
        return results

    def delete_document(self, doc_id: str, namespace: str = "default") -> bool:
        """删除指定命名空间下的文档及其所有文本块。

        实现原理：
            在同一事务内同时清理 rag_chunks 与 rag_documents，以文档表
            rowcount > 0 返回该文档此前是否存在。
        """
        with self.conn:
            self.conn.execute(
                "DELETE FROM rag_chunks WHERE namespace = ? AND doc_id = ?",
                (namespace, doc_id),
            )
            cursor = self.conn.execute(
                "DELETE FROM rag_documents WHERE namespace = ? AND doc_id = ?",
                (namespace, doc_id),
            )
        return cursor.rowcount > 0

    def clear_namespace(self, namespace: str = "default") -> int:
        """清空指定命名空间下的全部文档和文本块，返回删除块数。

        实现原理：
            仅按 namespace 过滤执行 DELETE，确保其他命名空间的数据不受影响。
        """
        with self.conn:
            chunk_cursor = self.conn.execute(
                "DELETE FROM rag_chunks WHERE namespace = ?",
                (namespace,),
            )
            self.conn.execute(
                "DELETE FROM rag_documents WHERE namespace = ?",
                (namespace,),
            )
        return int(chunk_cursor.rowcount)

    def get_stats(self, namespace: str = "default") -> Dict[str, Any]:
        """获取指定命名空间的文档与文本块数量统计。

        实现原理：
            分别对 rag_documents 与 rag_chunks 执行带 namespace 条件的
            COUNT(*) 聚合查询。
        """
        doc_count = self.conn.execute(
            "SELECT COUNT(*) FROM rag_documents WHERE namespace = ?",
            (namespace,),
        ).fetchone()[0]
        chunk_count = self.conn.execute(
            "SELECT COUNT(*) FROM rag_chunks WHERE namespace = ?",
            (namespace,),
        ).fetchone()[0]
        return {
            "namespace": namespace,
            "documents_count": int(doc_count),
            "chunks_count": int(chunk_count),
            "db_path": self.db_path,
        }

    def list_namespaces(self) -> List[str]:
        """列出当前数据库中存在的全部命名空间名称。

        实现原理：
            从 rag_documents 查询去重并升序排列的 namespace 列。
        """
        rows = self.conn.execute(
            "SELECT DISTINCT namespace FROM rag_documents ORDER BY namespace ASC"
        ).fetchall()
        return [str(row["namespace"]) for row in rows]

    def close(self) -> None:
        """关闭 SQLite 数据库连接。

        实现原理：
            调用 sqlite3.Connection.close() 释放文件句柄与事务资源。
        """
        self.conn.close()
