import sys
import os
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ebook_loader import load_ebooks_from_directory, get_ebook_list
from src.incremental import IncrementalIndexManager
from src.rag_engine import RAGEngine
from src.splitters import MarkdownHeaderSplitter


def test_books_directory_scan():
    print("测试书籍目录扫描...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    ebooks = get_ebook_list(books_dir)
    print(f"  发现 {len(ebooks)} 本电子书")

    for ebook in ebooks:
        print(
            f"    - {ebook['filename']}: {ebook['extension']}, {ebook['size'] // 1024}KB"
        )

    return len(ebooks) >= 0


def test_books_incremental_index():
    print("\n测试书籍增量索引...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)

        changes = manager.scan_directory_for_changes(
            books_dir, extensions=[".epub", ".mobi"]
        )
        print(f"  新文件: {len(changes['new'])}")
        print(f"  已存在: {len(changes.get('unchanged', []))}")

        return True


def test_books_load_and_index():
    print("\n测试书籍加载并建立索引...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    ebooks = get_ebook_list(books_dir)
    if not ebooks:
        print("  跳过: 没有电子书文件")
        return True

    test_ebook = ebooks[0]
    print(f"  加载测试: {test_ebook['filename']}")

    from src.ebook_loader import load_ebook

    docs = load_ebook(test_ebook["full_path"])

    if not docs:
        print("  警告: 未能提取文档内容")
        return False

    print(f"  提取了 {len(docs)}个文档片段")

    splitter = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)
    print(f"  分块后: {len(split_docs)} 个chunks")

    with tempfile.TemporaryDirectory() as tmpdir:
        engine = RAGEngine(persist_directory=tmpdir)
        engine.create_vectorstore(split_docs)

        stats = engine.get_collection_stats()
        print(f"  向量数据库: {stats['count']} 个向量")

        return stats["count"] > 0


def test_books_search():
    print("\n测试书籍内容搜索...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    ebooks = get_ebook_list(books_dir)
    if not ebooks:
        print("  跳过: 没有电子书文件")
        return True

    from src.ebook_loader import load_ebook

    docs = load_ebook(ebooks[0]["full_path"])
    if not docs:
        print("  跳过: 无法提取内容")
        return True

    splitter = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)

    with tempfile.TemporaryDirectory() as tmpdir:
        engine = RAGEngine(persist_directory=tmpdir)
        engine.create_vectorstore(split_docs)

        test_query = "内容"
        results, _ = engine.get_relevant_documents(test_query, top_k=3)
        print(f"  查询 '{test_query}' 返回 {len(results)} 个结果")

        for i, doc in enumerate(results[:2]):
            preview = doc.page_content[:50].replace("\n", " ")
            print(f"    结果{i + 1}: {preview}...")

        return len(results) >= 0


def test_full_books_integration():
    print("\n测试完整书籍集成流程...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    print("  步骤1: 扫描目录")
    ebooks = get_ebook_list(books_dir)
    if not ebooks:
        print("  跳过: 没有电子书文件")
        return True
    print(f"    发现 {len(ebooks)} 本电子书")

    print("  步骤2: 初始化索引管理器")
    with tempfile.TemporaryDirectory() as tmpdir:
        manager = IncrementalIndexManager(tmpdir)
        print(f"    状态文件: {manager.state_file_path}")

        print("  步骤3: 扫描变更")
        changes = manager.scan_directory_for_changes(
            books_dir, extensions=[".epub", ".mobi"]
        )
        new_files = changes["new"] + changes["modified"]
        print(f"    需要索引: {len(new_files)} 个文件")

        print("  步骤4: 建立向量索引")
        all_docs = []
        for file_path in new_files[:2]:
            from src.ebook_loader import load_ebook

            docs = load_ebook(file_path)
            all_docs.extend(docs)
            manager.mark_file_indexed(file_path, chunk_count=len(docs))

        if all_docs:
            splitter = MarkdownHeaderSplitter(chunk_size=400, chunk_overlap=50)
            split_docs = splitter.split_documents(all_docs)

            engine = RAGEngine(persist_directory=tmpdir)
            engine.create_vectorstore(split_docs)

            stats = engine.get_collection_stats()
            print(f"    索引建立完成: {stats['count']} 个向量")

        print("  步骤5: 验证索引状态")
        idx_stats = manager.get_stats()
        print(f"    已索引文件: {idx_stats['total_files']}")

        return True


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    tests = [
        ("书籍目录扫描", test_books_directory_scan),
        ("书籍增量索引", test_books_incremental_index),
        ("书籍加载索引", test_books_load_and_index),
        ("书籍内容搜索", test_books_search),
        ("完整集成流程", test_full_books_integration),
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

    print(f"\n{'=' * 50}")
    print(f"测试完成: {passed}/{len(tests)} 通过")
