"""Document chunking helpers with lightweight structure metadata."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import config_data as config
from file_parser import FileParser

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    content: str
    metadata: Dict = field(default_factory=dict)


@dataclass
class Section:
    title: str
    heading_path: str
    content: str


def split_document_text(text: str, file_name: str) -> List[TextChunk]:
    """Split parsed document text and preserve section metadata when possible."""
    ext = FileParser.get_extension(file_name)
    sections = _extract_sections(text, ext)
    if sections:
        return _split_sections(sections)

    chunks = _semantic_or_recursive_split(text)
    return [TextChunk(content=chunk, metadata={}) for chunk in chunks]


def _extract_sections(text: str, ext: str) -> List[Section]:
    if ext == ".md":
        return _extract_markdown_sections(text)
    return _extract_plaintext_sections(text)


def _extract_markdown_sections(text: str) -> List[Section]:
    sections: List[Section] = []
    heading_stack: List[str] = []
    buffer: List[str] = []
    current_title = ""

    def flush():
        nonlocal buffer, current_title
        content = "\n".join(buffer).strip()
        if current_title and content:
            sections.append(Section(current_title, " > ".join(heading_stack), content))
        buffer = []

    for line in text.splitlines():
        match = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            heading_stack[:] = heading_stack[: level - 1]
            heading_stack.append(title)
            current_title = title
            continue
        buffer.append(line)
    flush()
    return sections


def _extract_plaintext_sections(text: str) -> List[Section]:
    heading_pattern = re.compile(
        r"^\s*((第[一二三四五六七八九十百\d]+[章节条])|([一二三四五六七八九十]+[、.．])|(\d+([.．]\d+)*[、.．\s]))\s*(.{1,80})$"
    )
    sections: List[Section] = []
    current_title = ""
    buffer: List[str] = []

    def flush():
        nonlocal buffer
        content = "\n".join(buffer).strip()
        if current_title and content:
            sections.append(Section(current_title, current_title, content))
        buffer = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped and heading_pattern.match(stripped):
            flush()
            current_title = stripped
            continue
        buffer.append(line)
    flush()
    return sections if len(sections) >= 2 else []


def _split_sections(sections: List[Section]) -> List[TextChunk]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        separators=config.separator,
    )
    chunks: List[TextChunk] = []
    for section in sections:
        section_text = section.content.strip()
        if not section_text:
            continue
        for chunk in splitter.split_text(section_text):
            chunks.append(
                TextChunk(
                    content=chunk,
                    metadata={
                        "section_title": section.title,
                        "heading_path": section.heading_path,
                    },
                )
            )
    return chunks


def _semantic_or_recursive_split(text: str) -> List[str]:
    try:
        from langchain_experimental.text_splitter import SemanticChunker
        from service_factory import EmbeddingFactory

        embedding_model = EmbeddingFactory.create_embedding(config.embedding_model)
        splitter = SemanticChunker(
            embeddings=embedding_model,
            breakpoint_threshold_type=config.semantic_breakpoint_type,
            breakpoint_threshold_amount=config.semantic_breakpoint_amount,
        )
        chunks = splitter.split_text(text)
        logger.info(f"Semantic chunking completed: {len(chunks)} chunks")
        return chunks
    except Exception as exc:
        logger.warning(f"Semantic chunking failed ({str(exc)[:100]}), using recursive splitter")
        from langchain_text_splitters import RecursiveCharacterTextSplitter

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            separators=config.separator,
        )
        chunks = splitter.split_text(text)
        logger.info(f"Recursive chunking completed: {len(chunks)} chunks")
        return chunks
