import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.obsidian_loader import load_obsidian_notes, split_documents, get_note_list
from src.rag_engine import RAGEngine


def test_loader():
    print("测试笔记加载...")
    docs = load_obsidian_notes()
    print(f"加载了 {len(docs)} 个文档")

    for doc in docs[:3]:
        print(f"  - {doc.metadata.get('filename', 'unknown')}")

    return len(docs) > 0


def test_splitter():
    print("\n测试文档分块...")
    docs = load_obsidian_notes()
    split_docs = split_documents(docs)
    print(f"分块后得到 {len(split_docs)} 个 chunks")
    return len(split_docs) > 0


def test_vectorstore():
    print("\n测试向量数据库...")
    docs = load_obsidian_notes()
    if not docs:
        print("  没有文档可测试")
        return False

    split_docs = split_documents(docs)
    engine = RAGEngine(persist_directory="./test_chroma_db")

    import shutil

    if os.path.exists("./test_chroma_db"):
        shutil.rmtree("./test_chroma_db")

    engine.create_vectorstore(split_docs)
    print(f"  向量数据库创建成功，包含 {engine.get_collection_stats()['count']} 个向量")

    results = engine.search("测试查询")
    print(f"  检索测试成功，返回 {len(results)} 个结果")

    return True


def test_retriever():
    print("\n测试检索器...")
    docs = load_obsidian_notes()
    if not docs:
        print("  没有文档可测试")
        return False

    split_docs = split_documents(docs)
    engine = RAGEngine(persist_directory="./test_chroma_db")

    engine.create_vectorstore(split_docs)
    retriever = engine.get_retriever(top_k=3)

    docs = retriever.invoke("RAG 系统")
    print(f"  检索器返回 {len(docs)} 个文档")

    return len(docs) > 0


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    tests = [
        ("笔记加载", test_loader),
        ("文档分块", test_splitter),
        ("向量数据库", test_vectorstore),
        ("检索器", test_retriever),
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
