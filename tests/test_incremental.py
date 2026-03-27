import sys
import os
import tempfile
import json
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.incremental import IncrementalIndexManager, incremental_update_documents


def test_incremental_index_manager_init():
    print("测试IncrementalIndexManager初始化...")

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)
        assert manager.state == {"files": {}, "last_updated": None}
        print("  初始化成功，状态为空")
        return True


def test_file_needs_indexing():
    print("\n测试文件索引状态检测...")

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)

        test_file = os.path.join(tmpdir, "test.txt")
        with open(test_file, "w") as f:
            f.write("test content")

        needs_indexing, status = manager.file_needs_indexing(test_file)
        print(f"  新文件需要索引: {needs_indexing}, 状态: {status}")
        assert needs_indexing == True
        assert status == "new"

        manager.mark_file_indexed(test_file, chunk_count=10)

        needs_indexing, status = manager.file_needs_indexing(test_file)
        print(f"  已索引文件不需要重新索引: {needs_indexing}, 状态: {status}")
        assert needs_indexing == False
        assert status == "unchanged"

        with open(test_file, "a") as f:
            f.write("\nmodified content")

        needs_indexing, status = manager.file_needs_indexing(test_file)
        print(f"  修改后的文件需要重新索引: {needs_indexing}, 状态: {status}")
        assert needs_indexing == True
        assert status == "modified"

        return True


def test_mark_file_indexed():
    print("\n测试文件索引标记...")

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)

        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("# Test\nContent")

        manager.mark_file_indexed(test_file, chunk_count=5)

        state_file = os.path.join(tmpdir, "index_state.json")
        assert os.path.exists(state_file)

        with open(state_file, "r") as f:
            state = json.load(f)

        assert test_file in state["files"]
        assert state["files"][test_file]["chunk_count"] == 5
        print(f"  文件已标记: {state['files'][test_file]}")

        return True


def test_get_deleted_files():
    print("\n测试已删除文件检测...")

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)

        fake_file = os.path.join(tmpdir, "deleted.md")
        with open(fake_file, "w") as f:
            f.write("fake content")
        manager.mark_file_indexed(fake_file, chunk_count=3)

        real_file = os.path.join(tmpdir, "existing.txt")
        with open(real_file, "w") as f:
            f.write("content")
        manager.mark_file_indexed(real_file, chunk_count=2)

        os.unlink(fake_file)

        deleted = manager.get_deleted_files([real_file])
        print(f"  检测到已删除文件: {deleted}")
        assert fake_file in deleted
        assert real_file not in deleted

        return True


def test_scan_directory_for_changes():
    print("\n测试目录变更扫描...")

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)

        new_file = os.path.join(tmpdir, "new.md")
        with open(new_file, "w") as f:
            f.write("new content")

        existing_file = os.path.join(tmpdir, "existing.md")
        with open(existing_file, "w") as f:
            f.write("existing content")
        manager.mark_file_indexed(existing_file, chunk_count=1)

        changes = manager.scan_directory_for_changes(tmpdir, extensions=[".md"])

        print(f"  新文件: {changes['new']}")
        print(f"  已存在: {changes['unchanged']}")

        assert new_file in changes["new"]
        assert existing_file in changes["unchanged"]

        return True


def test_get_stats():
    print("\n测试统计信息...")
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)

        for i in range(3):
            test_file = os.path.join(tmpdir, f"test{i}.md")
            with open(test_file, "w") as f:
                f.write(f"content {i}")
            manager.mark_file_indexed(test_file, chunk_count=i + 1)

        stats = manager.get_stats()
        print(f"  统计: {stats}")

        assert stats["total_files"] == 3
        assert stats["total_chunks"] == 6

        return True


def test_reset():
    print("\n测试重置状态...")

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)

        test_file = os.path.join(tmpdir, "test.md")
        with open(test_file, "w") as f:
            f.write("content")
        manager.mark_file_indexed(test_file, chunk_count=1)

        manager.reset()

        stats = manager.get_stats()
        assert stats["total_files"] == 0
        print("  状态已重置")

        return True


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    tests = [
        ("管理器初始化", test_incremental_index_manager_init),
        ("文件索引状态检测", test_file_needs_indexing),
        ("文件索引标记", test_mark_file_indexed),
        ("已删除文件检测", test_get_deleted_files),
        ("目录变更扫描", test_scan_directory_for_changes),
        ("统计信息", test_get_stats),
        ("重置状态", test_reset),
    ]

    passed = 0
    for name, test_fn in tests:
        try:
            if test_fn():
                print(f"✅ {name} 测试通过")
                passed += 1
            else:
                print(f"❌ {name} 测试失败")
        except Exception as e:
            print(f"❌ {name} 测试出错: {e}")
            import traceback

            traceback.print_exc()

    print(f"\n{'=' * 50}")
    print(f"测试完成: {passed}/{len(tests)} 通过")
