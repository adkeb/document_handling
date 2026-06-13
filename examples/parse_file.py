#!/usr/bin/env python3
"""Parse one document with the standalone document_handling package."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from document_handling import ParserRouter, chunk_parsed_text


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("file", help="Document path to parse")
    parser.add_argument("--document-id", default="demo_document")
    parser.add_argument("--chunks", action="store_true", help="Also run structure-aware chunking")
    args = parser.parse_args()

    path = Path(args.file)
    parsed = ParserRouter().parse(file_path=str(path), file_name=path.name, document_id=args.document_id)
    payload = {
        "method": parsed.method,
        "warnings": parsed.warnings,
        "page_count": len(parsed.pages),
        "pages": [
            {
                "page_no": page.page_no,
                "parser_method": page.parser_method,
                "text_chars": len(page.text),
                "quality": page.quality_report,
                "artifact_path": page.source_artifact_path,
            }
            for page in parsed.pages
        ],
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if args.chunks:
        chunks = []
        next_index = 0
        for page in parsed.pages:
            page_chunks = chunk_parsed_text(
                page.text,
                parser_method=page.parser_method,
                page_no=page.page_no,
                quality_score=float((page.quality_report or {}).get("quality_score") or 0),
                source_artifact_path=page.source_artifact_path,
                start_index=next_index,
            )
            chunks.extend(page_chunks)
            next_index += len(page_chunks)
        print(json.dumps({"chunk_count": len(chunks)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
