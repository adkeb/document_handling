"""Standalone document handling package."""

from .document_quality import evaluate_page_quality
from .local_document_parser import LocalDocumentParseError, ParseResult, parse_document
from .parser_router import ParsedDocument, ParsedPage, ParserRouter
from .structured_chunker import StructuredChunk, chunk_parsed_text

__all__ = [
    "LocalDocumentParseError",
    "ParseResult",
    "ParsedDocument",
    "ParsedPage",
    "ParserRouter",
    "StructuredChunk",
    "chunk_parsed_text",
    "evaluate_page_quality",
    "parse_document",
]
