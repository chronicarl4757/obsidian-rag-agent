from src import mcp_server


class FakeServerTools:
    def __init__(self) -> None:
        self.calls = []

    def incremental_index(self, directory=None, extensions=None):
        self.calls.append((directory, extensions))
        return {
            "status": "success",
            "message": "delegated",
            "indexed_files": ["note.md"],
        }


class FakeApp:
    def __init__(self, tools) -> None:
        self.tools = tools

    def get_server_tools(self):
        return self.tools


def test_incremental_index_delegates_to_server_tools(monkeypatch) -> None:
    tools = FakeServerTools()
    monkeypatch.setattr(mcp_server, "get_app", lambda: FakeApp(tools))

    result = mcp_server.incremental_index(directory="/vault", extensions=[".md"])

    assert result == {
        "status": "success",
        "message": "delegated",
        "indexed_files": ["note.md"],
    }
    assert tools.calls == [("/vault", [".md"])]
