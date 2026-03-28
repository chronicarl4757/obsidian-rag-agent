class ConfigService:
    def __init__(self, retriever_config: dict, rag_engine_config: dict | None = None) -> None:
        self.retriever_config = retriever_config
        self.rag_engine_config = rag_engine_config if rag_engine_config is not None else {}

    def get_config(self) -> dict:
        return {
            "status": "success",
            "config": dict(self.retriever_config),
        }

    def update_config(
        self,
        hybrid_enabled: bool | None = None,
        reranker_enabled: bool | None = None,
        multi_query_enabled: bool | None = None,
        hyde_enabled: bool | None = None,
    ) -> dict:
        updates = {}
        for key, value in {
            "hybrid_enabled": hybrid_enabled,
            "reranker_enabled": reranker_enabled,
            "multi_query_enabled": multi_query_enabled,
            "hyde_enabled": hyde_enabled,
        }.items():
            if value is None:
                continue
            self.retriever_config[key] = value
            if key in self.rag_engine_config:
                self.rag_engine_config[key] = value
            updates[key] = value

        return {
            "status": "success",
            "message": "配置已更新（仅当前会话有效）",
            "updates": updates,
            "current_config": dict(self.retriever_config),
        }
