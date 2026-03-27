from typing import List, Dict, Tuple, Optional
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)


class MarkdownHeaderSplitter:
    def __init__(
        self,
        headers_to_split_on: Optional[List[Tuple[str, str]]] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.headers_to_split_on = headers_to_split_on or [
            ("#", "Header1"),
            ("##", "Header2"),
            ("###", "Header3"),
        ]
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.header_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,
        )
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        split_docs = []

        for doc in documents:
            try:
                header_splits = self.header_splitter.split_text(doc.page_content)

                for split in header_splits:
                    metadata = dict(doc.metadata)
                    if hasattr(split, "metadata") and split.metadata:
                        metadata.update(split.metadata)

                    if len(split.page_content) > self.chunk_size:
                        chunks = self.text_splitter.split_text(split.page_content)
                        for chunk in chunks:
                            if chunk.strip():
                                split_docs.append(
                                    Document(
                                        page_content=chunk,
                                        metadata=metadata,
                                    )
                                )
                    else:
                        if split.page_content.strip():
                            split_docs.append(
                                Document(
                                    page_content=split.page_content,
                                    metadata=metadata,
                                )
                            )
            except Exception as e:
                chunks = self.text_splitter.split_documents([doc])
                split_docs.extend(chunks)

        return split_docs
