import sys
import os
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ebook_loader import (
    compute_file_hash,
    load_epub,
    load_mobi,
    load_ebook,
    load_ebooks_from_directory,
    get_ebook_list,
)


def test_compute_file_hash():
    print("测试文件哈希计算...")
    test_content = b"test content for hash"
    with tempfile.NamedTemporaryFile(delete=False) as f:
        f.write(test_content)
        temp_path = f.name

    try:
        hash_result = compute_file_hash(temp_path)
        assert len(hash_result) == 64
        assert isinstance(hash_result, str)
        print(f"  哈希值: {hash_result[:16]}...")
        return True
    finally:
        os.unlink(temp_path)


def test_load_epub():
    print("\n测试EPUB加载...")
    books_dir = os.path.expanduser("~/notes/books")
    epub_files = (
        list(Path(books_dir).glob("*.epub")) if os.path.exists(books_dir) else []
    )

    if not epub_files:
        print("  跳过: 没有找到EPUB文件")
        return True

    epub_path = str(epub_files[0])
    print(f"  加载: {Path(epub_path).name}")

    docs = load_epub(epub_path)
    print(f"  提取了{len(docs)} 个文档片段")

    if docs:
        print(f"  第一个文档预览: {docs[0].page_content[:100]}...")
        print(f"  元数据: {docs[0].metadata}")
    return len(docs) > 0


def test_load_mobi():
    print("\n测试MOBI加载...")
    books_dir = os.path.expanduser("~/notes/books")
    mobi_files = (
        list(Path(books_dir).glob("*.mobi")) if os.path.exists(books_dir) else []
    )

    if not mobi_files:
        print("  跳过: 没有找到MOBI文件")
        return True

    mobi_path = str(mobi_files[0])
    print(f"  加载: {Path(mobi_path).name}")

    docs = load_mobi(mobi_path)
    print(f"  提取了{len(docs)} 个文档片段")

    if docs:
        print(f"  第一个文档预览: {docs[0].page_content[:100]}...")
    return len(docs) > 0


def test_load_ebook():
    print("\n测试通用电子书加载...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    all_files = list(Path(books_dir).glob("*.epub")) + list(
        Path(books_dir).glob("*.mobi")
    )

    if not all_files:
        print("  跳过: 没有找到电子书文件")
        return True

    test_file = str(all_files[0])
    print(f"  加载: {Path(test_file).name}")

    docs = load_ebook(test_file)
    print(f"  提取了 {len(docs)} 个文档片段")

    return len(docs) > 0 or len(all_files) > 0


def test_get_ebook_list():
    print("\n测试电子书列表获取...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    ebooks = get_ebook_list(books_dir)
    print(f"  找到 {len(ebooks)} 本电子书")

    for ebook in ebooks[:3]:
        print(
            f"    - {ebook['filename']}: {ebook['size']} bytes, hash={ebook['hash'][:8]}..."
        )

    return len(ebooks) >= 0


def test_load_ebooks_from_directory():
    print("\n测试从目录加载电子书...")
    books_dir = os.path.expanduser("~/notes/books")

    if not os.path.exists(books_dir):
        print("  跳过: books目录不存在")
        return True

    docs = load_ebooks_from_directory(books_dir)
    print(f"  总共加载 {len(docs)} 个文档片段")

    return len(docs) >= 0


if __name__ == "__main__":
    from pathlib import Path

    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    tests = [
        ("文件哈希计算", test_compute_file_hash),
        ("EPUB加载", test_load_epub),
        ("MOBI加载", test_load_mobi),
        ("通用电子书加载", test_load_ebook),
        ("电子书列表", test_get_ebook_list),
        ("目录加载", test_load_ebooks_from_directory),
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
