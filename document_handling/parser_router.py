"""Document parser router with text-layer-first OCR artifacts."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .document_quality import evaluate_page_quality, write_quality_report
from .ingestion_paths import document_artifact_dir, page_artifact_dir
from .local_document_parser import (
    IMAGE_EXTENSIONS,
    LocalDocumentParseError,
    _env_int,
    _has_meaningful_text,
    _normalize_text,
    parse_document,
)
from .mineru_document_parser import MinerUPage, parse_with_mineru_hybrid, render_pdf_pages


@dataclass
class ParsedPage:
    page_no: int
    text: str
    parser_method: str
    quality_report: Dict[str, Any]
    image_path: Optional[str] = None
    ocr_json_path: Optional[str] = None
    ocr_text_path: Optional[str] = None
    spotting_json_path: Optional[str] = None
    box_image_path: Optional[str] = None
    quality_json_path: Optional[str] = None
    source_artifact_path: Optional[str] = None


@dataclass
class ParsedDocument:
    pages: List[ParsedPage]
    method: str
    warnings: List[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text.strip())


@dataclass
class PdfImageRegion:
    page_no: int
    index: int
    bbox: Tuple[float, float, float, float]
    area_ratio: float
    image_path: Path


class LayoutParser:
    """Reserved extension point for DeepDOC or Paddle layout parsing."""

    def parse(self, file_path: str, document_id: str) -> ParsedDocument:
        raise NotImplementedError


class ParserRouter:
    """Route files to direct parsers, page OCR, or future layout parsers."""

    def __init__(self, layout_parser: Optional[LayoutParser] = None):
        self.layout_parser = layout_parser

    def parse(self, *, file_path: str, file_name: str, document_id: str) -> ParsedDocument:
        path = Path(file_path)
        ext = Path(file_name or path.name).suffix.lower() or path.suffix.lower()
        if ext == ".pdf":
            return self._parse_pdf(path, document_id)
        if ext in IMAGE_EXTENSIONS:
            return self._parse_image(path, document_id)
        return self._parse_direct_file(path, file_name)

    def _parse_pdf(self, path: Path, document_id: str) -> ParsedDocument:
        warnings: List[str] = []
        text_pages, method = _extract_pdf_text_layer_pages(path, warnings)
        if text_pages:
            text_layer_pages: List[ParsedPage] = []
            ocr_page_numbers: List[int] = []
            for index, text in enumerate(text_pages, start=1):
                normalized = _normalize_text(text)
                if _has_meaningful_text(normalized):
                    report = evaluate_page_quality(
                        text_layer_text=normalized,
                        parser_method=method,
                        used_ocr=False,
                    )
                    page = ParsedPage(
                        page_no=index,
                        text=normalized,
                        parser_method=method,
                        quality_report=report,
                    )
                    page = self._ocr_embedded_images_on_text_page(path, document_id, page, warnings)
                    text_layer_pages.append(page)
                else:
                    ocr_page_numbers.append(index)

            if text_layer_pages:
                text_method = method
                if any("embedded_image_ocr" in page.parser_method for page in text_layer_pages):
                    text_method = f"{method}+embedded_image_ocr"
                if ocr_page_numbers:
                    warnings.append(
                        "Low-text PDF pages routed to MinerU OCR: "
                        f"{_format_page_numbers(ocr_page_numbers)}"
                    )
                    ocr_pages = self._ocr_pdf_pages(path, document_id, warnings, ocr_page_numbers)
                    pages = sorted(text_layer_pages + ocr_pages, key=lambda page: page.page_no)
                    return ParsedDocument(
                        pages=pages,
                        method=f"{text_method}+mineru_hybrid_ocr",
                        warnings=warnings,
                    )
                return ParsedDocument(pages=text_layer_pages, method=text_method, warnings=warnings)

        return self._ocr_pdf(path, document_id, warnings)

    def _parse_image(self, path: Path, document_id: str) -> ParsedDocument:
        page_dir = page_artifact_dir(document_id, 1)
        output_dir = page_dir / "mineru_hybrid"
        result = parse_with_mineru_hybrid(path, output_dir=output_dir)
        source_page = result.pages[0]
        page = _mineru_page_to_parsed_page(
            source_page,
            document_id=document_id,
            text_layer_text="",
            page_image_source=path,
            layout_image_source=None,
            mineru_result=result,
        )
        return ParsedDocument(pages=[page], method=page.parser_method)

    def _parse_direct_file(self, path: Path, file_name: str) -> ParsedDocument:
        result = parse_document(str(path), file_name=file_name)
        report = evaluate_page_quality(
            text_layer_text=result.text,
            parser_method=result.method,
            used_ocr=False,
        )
        page = ParsedPage(
            page_no=1,
            text=result.text,
            parser_method=result.method,
            quality_report=report,
        )
        return ParsedDocument(pages=[page], method=result.method, warnings=result.warnings)

    def _ocr_pdf(self, path: Path, document_id: str, warnings: List[str]) -> ParsedDocument:
        max_pages = _env_int("LOCAL_OCR_MAX_PAGES", 0)
        page_numbers = list(range(1, max_pages + 1)) if max_pages > 0 else None
        if page_numbers:
            warnings.append(f"OCR limited to first {max_pages} PDF pages.")
        pages = self._ocr_pdf_pages(path, document_id, warnings, page_numbers)
        return ParsedDocument(pages=pages, method="mineru:hybrid:medium:auto", warnings=warnings)

    def _ocr_pdf_pages(
        self,
        path: Path,
        document_id: str,
        warnings: List[str],
        page_numbers: Optional[List[int]],
    ) -> List[ParsedPage]:
        mineru_source = path
        source_page_numbers = page_numbers
        if page_numbers:
            mineru_source = _extract_pdf_page_subset(path, document_id, page_numbers)
            source_page_numbers = page_numbers

        output_dir = document_artifact_dir(document_id) / "mineru_hybrid"
        if source_page_numbers:
            output_dir = document_artifact_dir(document_id) / ("mineru_hybrid_pages_" + "_".join(str(n) for n in source_page_numbers))
        result = parse_with_mineru_hybrid(mineru_source, output_dir=output_dir)
        if not source_page_numbers:
            source_page_numbers = [page.page_no for page in result.pages]

        render_dir = document_artifact_dir(document_id) / "rendered_pages"
        if source_page_numbers:
            render_dir = document_artifact_dir(document_id) / ("rendered_pages_" + "_".join(str(n) for n in source_page_numbers))
        if render_dir.exists():
            shutil.rmtree(render_dir)
        image_paths = render_pdf_pages(mineru_source, render_dir, prefix_name="page")

        layout_paths: List[Path] = []
        if result.layout_pdf_path and result.layout_pdf_path.exists():
            layout_render_dir = document_artifact_dir(document_id) / "mineru_layout_pages"
            if source_page_numbers:
                layout_render_dir = document_artifact_dir(document_id) / ("mineru_layout_pages_" + "_".join(str(n) for n in source_page_numbers))
            if layout_render_dir.exists():
                shutil.rmtree(layout_render_dir)
            layout_paths = render_pdf_pages(result.layout_pdf_path, layout_render_dir, prefix_name="layout")

        pages = []
        for index, mineru_page in enumerate(result.pages, start=1):
            original_page_no = source_page_numbers[index - 1] if index - 1 < len(source_page_numbers) else mineru_page.page_no
            mapped_page = MinerUPage(
                page_no=original_page_no,
                markdown=mineru_page.markdown,
                text=mineru_page.text,
                blocks=mineru_page.blocks,
                box_count=mineru_page.box_count,
            )
            page = _mineru_page_to_parsed_page(
                mapped_page,
                document_id=document_id,
                text_layer_text="",
                page_image_source=image_paths[index - 1] if index - 1 < len(image_paths) else None,
                layout_image_source=layout_paths[index - 1] if index - 1 < len(layout_paths) else None,
                mineru_result=result,
            )
            pages.append(page)
        return pages

    def _ocr_embedded_images_on_text_page(
        self,
        path: Path,
        document_id: str,
        page: ParsedPage,
        warnings: List[str],
    ) -> ParsedPage:
        if not _env_bool("PDF_IMAGE_OCR_ENABLED", True):
            return page

        try:
            regions = _extract_pdf_image_regions(path, document_id, page.page_no)
        except Exception as exc:
            warnings.append(f"Embedded image detection failed on page {page.page_no}: {exc}")
            return page
        if not regions:
            return page

        page_dir = page_artifact_dir(document_id, page.page_no)
        embedded_ocr_dir = page_dir / "embedded_image_ocr"
        if embedded_ocr_dir.exists():
            shutil.rmtree(embedded_ocr_dir)
        embedded_ocr_dir.mkdir(parents=True, exist_ok=True)

        successful_regions: List[Dict[str, Any]] = []
        image_markdown_sections = []
        image_text_sections = []
        for region in regions:
            region_dir = embedded_ocr_dir / f"image_{region.index}"
            try:
                result = parse_with_mineru_hybrid(region.image_path, output_dir=region_dir / "mineru_hybrid")
            except Exception as exc:
                warnings.append(
                    f"Embedded image OCR failed on page {page.page_no}, image {region.index}: {exc}"
                )
                continue

            markdown = "\n\n".join(item.markdown.strip() for item in result.pages if item.markdown.strip())
            text = "\n\n".join((item.text or _plain_text_from_markdown(item.markdown)).strip() for item in result.pages)
            text = _normalize_text(text)
            blocks = [block for item in result.pages for block in item.blocks]
            box_count = sum(item.box_count for item in result.pages)

            region_dir.mkdir(parents=True, exist_ok=True)
            region_ocr_json_path = region_dir / "ocr_raw.json"
            region_ocr_md_path = region_dir / "ocr.md"
            region_ocr_text_path = region_dir / "ocr.txt"
            region_payload = {
                "engine": "mineru",
                "backend": "hybrid-engine",
                "method": result.method,
                "page_no": page.page_no,
                "image_index": region.index,
                "bbox": region.bbox,
                "area_ratio": region.area_ratio,
                "image_path": str(region.image_path),
                "markdown": markdown,
                "text": text,
                "blocks": blocks,
                "box_count": box_count,
                "mineru_output_dir": str(result.output_dir),
                "mineru_work_dir": str(result.work_dir),
                "mineru_markdown_path": str(result.markdown_path) if result.markdown_path else None,
                "mineru_content_list_path": str(result.content_list_path) if result.content_list_path else None,
                "mineru_content_list_v2_path": str(result.content_list_v2_path) if result.content_list_v2_path else None,
                "mineru_middle_json_path": str(result.middle_json_path) if result.middle_json_path else None,
                "mineru_model_json_path": str(result.model_json_path) if result.model_json_path else None,
                "mineru_layout_pdf_path": str(result.layout_pdf_path) if result.layout_pdf_path else None,
            }
            _write_json(region_ocr_json_path, region_payload)
            region_ocr_md_path.write_text(markdown, encoding="utf-8")
            region_ocr_text_path.write_text(text, encoding="utf-8")

            image_markdown_sections.append(f"## Embedded Image OCR {region.index}\n\n{markdown or text}".strip())
            image_text_sections.append(text)
            successful_regions.append(
                {
                    "image_index": region.index,
                    "bbox": region.bbox,
                    "area_ratio": region.area_ratio,
                    "image_path": str(region.image_path),
                    "ocr_json_path": str(region_ocr_json_path),
                    "ocr_md_path": str(region_ocr_md_path),
                    "ocr_text_path": str(region_ocr_text_path),
                    "markdown": markdown,
                    "text": text,
                    "box_count": box_count,
                    "method": result.method,
                }
            )

        if not successful_regions:
            return page

        page_image_path = page_dir / f"page_{page.page_no}.png"
        _render_pdf_page(path, page.page_no, page_image_path)

        ocr_json_path = page_dir / "ocr_raw.json"
        ocr_md_path = page_dir / "ocr.md"
        ocr_text_path = page_dir / "ocr.txt"
        spotting_json_path = page_dir / "spotting_raw.json"
        box_image_path = page_dir / "spotting_boxes.png"
        quality_path = page_dir / "quality.json"

        combined_markdown = "\n\n".join([page.text, *image_markdown_sections]).strip()
        image_ocr_text = "\n\n".join(image_text_sections).strip()
        combined_text = _normalize_text("\n\n".join([page.text, image_ocr_text]).strip())
        parser_method = f"{page.parser_method}+embedded_image_ocr"

        _write_json(
            ocr_json_path,
            {
                "engine": "mineru",
                "source": "pdf_embedded_images",
                "page_no": page.page_no,
                "text_layer_text": page.text,
                "combined_markdown": combined_markdown,
                "combined_text": combined_text,
                "embedded_images": successful_regions,
            },
        )
        ocr_md_path.write_text(combined_markdown, encoding="utf-8")
        ocr_text_path.write_text(combined_text, encoding="utf-8")
        _write_json(
            spotting_json_path,
            {
                "engine": "pymupdf",
                "source": "pdf_image_objects",
                "page_no": page.page_no,
                "image_region_count": len(regions),
                "successful_ocr_region_count": len(successful_regions),
                "regions": [
                    {
                        "image_index": region.index,
                        "bbox": region.bbox,
                        "area_ratio": region.area_ratio,
                        "image_path": str(region.image_path),
                    }
                    for region in regions
                ],
            },
        )
        if page_image_path.exists():
            _draw_pdf_image_regions(page_image_path, path, page.page_no, regions, box_image_path)

        report = evaluate_page_quality(
            text_layer_text=page.text,
            ocr_text=combined_text,
            spotting_box_count=sum(int(item.get("box_count") or 0) for item in successful_regions),
            parser_method=parser_method,
            used_ocr=True,
        )
        write_quality_report(quality_path, report)

        return ParsedPage(
            page_no=page.page_no,
            text=combined_text,
            parser_method=parser_method,
            quality_report=report,
            image_path=str(page_image_path) if page_image_path.exists() else page.image_path,
            ocr_json_path=str(ocr_json_path),
            ocr_text_path=str(ocr_text_path),
            spotting_json_path=str(spotting_json_path),
            box_image_path=str(box_image_path) if box_image_path.exists() else None,
            quality_json_path=str(quality_path),
            source_artifact_path=str(page_dir),
        )


def _extract_pdf_text_layer_pages(path: Path, warnings: List[str]) -> tuple[List[str], str]:
    if shutil.which("pdftotext"):
        try:
            completed = subprocess.run(
                ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
                check=False,
                capture_output=True,
                timeout=_env_int("PDFTOTEXT_TIMEOUT", 120),
            )
            if completed.returncode == 0:
                text = completed.stdout.decode("utf-8", errors="ignore")
                pages = _trim_trailing_empty_pages([page.strip() for page in text.split("\f")])
                if _has_meaningful_text("\n".join(pages)):
                    return pages, "pdf:pdftotext"
            else:
                error = completed.stderr.decode("utf-8", errors="ignore").strip()
                warnings.append(f"pdftotext returned {completed.returncode}: {error[:200]}")
        except Exception as exc:
            warnings.append(f"pdftotext failed: {exc}")
    else:
        warnings.append("pdftotext is not installed; skipped direct PDF extraction.")

    try:
        import pdfplumber

        with pdfplumber.open(str(path)) as pdf:
            pages = [(page.extract_text() or "").strip() for page in pdf.pages]
        if _has_meaningful_text("\n".join(pages)):
            return pages, "pdf:pdfplumber"
    except Exception as exc:
        warnings.append(f"pdfplumber failed: {exc}")
    return [], "pdf:text-layer-empty"


def _extract_pdf_image_regions(path: Path, document_id: str, page_no: int) -> List[PdfImageRegion]:
    import fitz

    min_area_ratio = _env_float("PDF_IMAGE_OCR_MIN_AREA_RATIO", 0.03)
    min_width = _env_int("PDF_IMAGE_OCR_MIN_WIDTH_PT", 72)
    min_height = _env_int("PDF_IMAGE_OCR_MIN_HEIGHT_PT", 72)
    max_regions = _env_int("PDF_IMAGE_OCR_MAX_REGIONS_PER_PAGE", 4)
    dpi = _env_int("LOCAL_OCR_DPI", 200)

    doc = fitz.open(path)
    try:
        if page_no < 1 or page_no > doc.page_count:
            return []
        page = doc.load_page(page_no - 1)
        page_area = max(float(page.rect.get_area()), 1.0)
        candidates: List[Tuple[float, fitz.Rect]] = []
        seen = set()
        for image in page.get_images(full=True):
            xref = image[0]
            for rect in page.get_image_rects(xref):
                clip = fitz.Rect(
                    max(rect.x0, page.rect.x0),
                    max(rect.y0, page.rect.y0),
                    min(rect.x1, page.rect.x1),
                    min(rect.y1, page.rect.y1),
                )
                if clip.get_area() <= 0:
                    continue
                key = tuple(round(value, 1) for value in (clip.x0, clip.y0, clip.x1, clip.y1))
                if key in seen:
                    continue
                seen.add(key)
                area_ratio = float(clip.get_area()) / page_area
                if area_ratio < min_area_ratio:
                    continue
                if clip.width < min_width or clip.height < min_height:
                    continue
                candidates.append((area_ratio, clip))

        candidates.sort(key=lambda item: item[0], reverse=True)
        if max_regions > 0:
            candidates = candidates[:max_regions]

        image_dir = page_artifact_dir(document_id, page_no) / "embedded_images"
        if image_dir.exists():
            shutil.rmtree(image_dir)
        image_dir.mkdir(parents=True, exist_ok=True)

        matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
        regions: List[PdfImageRegion] = []
        for index, (area_ratio, rect) in enumerate(candidates, start=1):
            image_path = image_dir / f"image_{index}.png"
            pix = page.get_pixmap(matrix=matrix, clip=rect, alpha=False)
            if pix.width <= 0 or pix.height <= 0:
                continue
            pix.save(image_path)
            regions.append(
                PdfImageRegion(
                    page_no=page_no,
                    index=index,
                    bbox=(float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)),
                    area_ratio=area_ratio,
                    image_path=image_path,
                )
            )
        return regions
    finally:
        doc.close()


def _render_pdf_page(path: Path, page_no: int, output_path: Path) -> None:
    import fitz

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(path)
    try:
        if page_no < 1 or page_no > doc.page_count:
            return
        page = doc.load_page(page_no - 1)
        dpi = _env_int("LOCAL_OCR_DPI", 200)
        pix = page.get_pixmap(matrix=fitz.Matrix(dpi / 72.0, dpi / 72.0), alpha=False)
        pix.save(output_path)
    finally:
        doc.close()


def _draw_pdf_image_regions(
    image_path: Path,
    pdf_path: Path,
    page_no: int,
    regions: List[PdfImageRegion],
    output_path: Path,
) -> None:
    try:
        import fitz
        from PIL import Image, ImageDraw

        image = Image.open(image_path).convert("RGB")
        doc = fitz.open(pdf_path)
        try:
            page_rect = doc.load_page(page_no - 1).rect
        finally:
            doc.close()

        scale_x = image.width / max(float(page_rect.width), 1.0)
        scale_y = image.height / max(float(page_rect.height), 1.0)
        overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)
        for region in regions:
            x0, y0, x1, y1 = region.bbox
            points = [
                (int((x0 - page_rect.x0) * scale_x), int((y0 - page_rect.y0) * scale_y)),
                (int((x1 - page_rect.x0) * scale_x), int((y0 - page_rect.y0) * scale_y)),
                (int((x1 - page_rect.x0) * scale_x), int((y1 - page_rect.y0) * scale_y)),
                (int((x0 - page_rect.x0) * scale_x), int((y1 - page_rect.y0) * scale_y)),
            ]
            color = (20, 110, 220, 255)
            draw.polygon(points, fill=color[:3] + (24,))
            draw.line(points + [points[0]], fill=color, width=4)
            _draw_label(draw, min(point[0] for point in points) + 4, min(point[1] for point in points) + 4, f"image {region.index}", color)
        Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB").save(output_path)
    except Exception:
        if image_path.exists():
            shutil.copyfile(image_path, output_path)


def _trim_trailing_empty_pages(pages: List[str]) -> List[str]:
    while pages and not pages[-1].strip():
        pages.pop()
    return pages


def _extract_pdf_page_subset(path: Path, document_id: str, page_numbers: List[int]) -> Path:
    if not shutil.which("pdfseparate") or not shutil.which("pdfunite"):
        raise LocalDocumentParseError("Page-level PDF OCR requires pdfseparate and pdfunite.")

    subset_dir = document_artifact_dir(document_id) / ("mineru_page_subset_" + "_".join(str(n) for n in page_numbers))
    if subset_dir.exists():
        shutil.rmtree(subset_dir)
    subset_dir.mkdir(parents=True, exist_ok=True)

    page_files = []
    for position, page_no in enumerate(page_numbers, start=1):
        page_file = subset_dir / f"selected_{position}_source_{page_no}.pdf"
        completed = subprocess.run(
            ["pdfseparate", "-f", str(page_no), "-l", str(page_no), str(path), str(page_file)],
            check=False,
            capture_output=True,
        )
        if completed.returncode != 0 or not page_file.exists():
            error = completed.stderr.decode("utf-8", errors="ignore").strip()
            raise LocalDocumentParseError(f"pdfseparate failed for page {page_no}: {error[:300]}")
        page_files.append(page_file)

    subset_pdf = subset_dir / "selected_pages.pdf"
    completed = subprocess.run(
        ["pdfunite", *[str(item) for item in page_files], str(subset_pdf)],
        check=False,
        capture_output=True,
    )
    if completed.returncode != 0 or not subset_pdf.exists():
        error = completed.stderr.decode("utf-8", errors="ignore").strip()
        raise LocalDocumentParseError(f"pdfunite failed for selected pages: {error[:300]}")
    return subset_pdf


def _format_page_numbers(page_numbers: List[int]) -> str:
    if not page_numbers:
        return ""
    ranges = []
    start = prev = page_numbers[0]
    for page_no in page_numbers[1:]:
        if page_no == prev + 1:
            prev = page_no
            continue
        ranges.append(f"{start}-{prev}" if start != prev else str(start))
        start = prev = page_no
    ranges.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(ranges)


def _mineru_page_to_parsed_page(
    page: MinerUPage,
    *,
    document_id: str,
    text_layer_text: str,
    page_image_source: Optional[Path],
    layout_image_source: Optional[Path],
    mineru_result: Any,
) -> ParsedPage:
    page_dir = page_artifact_dir(document_id, page.page_no)
    page_image = page_dir / f"page_{page.page_no}.png"
    if page_image_source:
        _copy_image_as_png(page_image_source, page_image)

    ocr_json_path = page_dir / "ocr_raw.json"
    ocr_md_path = page_dir / "ocr.md"
    ocr_text_path = page_dir / "ocr.txt"
    spotting_json_path = page_dir / "spotting_raw.json"
    box_image_path = page_dir / "spotting_boxes.png"
    quality_path = page_dir / "quality.json"

    parser_method = mineru_result.method
    markdown = page.markdown.strip() or page.text.strip()
    ocr_text = page.text.strip() or _plain_text_from_markdown(markdown)
    ocr_data = {
        "engine": "mineru",
        "backend": "hybrid-engine",
        "method": parser_method,
        "page_no": page.page_no,
        "markdown": markdown,
        "text": ocr_text,
        "blocks": page.blocks,
        "mineru_output_dir": str(mineru_result.output_dir),
        "mineru_work_dir": str(mineru_result.work_dir),
        "mineru_markdown_path": str(mineru_result.markdown_path) if mineru_result.markdown_path else None,
        "mineru_content_list_path": str(mineru_result.content_list_path) if mineru_result.content_list_path else None,
        "mineru_content_list_v2_path": str(mineru_result.content_list_v2_path) if mineru_result.content_list_v2_path else None,
        "mineru_middle_json_path": str(mineru_result.middle_json_path) if mineru_result.middle_json_path else None,
        "mineru_model_json_path": str(mineru_result.model_json_path) if mineru_result.model_json_path else None,
        "mineru_layout_pdf_path": str(mineru_result.layout_pdf_path) if mineru_result.layout_pdf_path else None,
    }
    spotting_data = {
        "engine": "mineru",
        "source": "content_list_v2_blocks",
        "page_no": page.page_no,
        "box_count": page.box_count,
        "blocks": page.blocks,
    }
    _write_json(ocr_json_path, ocr_data)
    ocr_md_path.write_text(markdown, encoding="utf-8")
    ocr_text_path.write_text(ocr_text, encoding="utf-8")
    _write_json(spotting_json_path, spotting_data)
    if layout_image_source:
        _copy_image_as_png(layout_image_source, box_image_path)
    elif page_image.exists():
        _draw_mineru_boxes(page_image, page.blocks, box_image_path)

    report = evaluate_page_quality(
        text_layer_text=text_layer_text,
        ocr_text=ocr_text,
        spotting_box_count=page.box_count,
        parser_method=parser_method,
        used_ocr=True,
    )
    write_quality_report(quality_path, report)

    return ParsedPage(
        page_no=page.page_no,
        text=_normalize_text(markdown),
        parser_method=parser_method,
        quality_report=report,
        image_path=str(page_image) if page_image.exists() else None,
        ocr_json_path=str(ocr_json_path),
        ocr_text_path=str(ocr_text_path),
        spotting_json_path=str(spotting_json_path),
        box_image_path=str(box_image_path) if box_image_path.exists() else None,
        quality_json_path=str(quality_path),
        source_artifact_path=str(page_dir),
    )


def _draw_mineru_boxes(image_path: Path, blocks: List[Dict[str, Any]], output_path: Path) -> None:
    try:
        from PIL import Image, ImageDraw

        image = Image.open(image_path).convert("RGB")
        overlay = Image.new("RGBA", image.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)
        colors = [
            (220, 30, 30, 255),
            (20, 110, 220, 255),
            (20, 150, 70, 255),
            (190, 110, 0, 255),
            (140, 60, 180, 255),
        ]
        bboxes = [block.get("bbox") for block in blocks if isinstance(block.get("bbox"), list)]
        max_x = max([float(box[2]) for box in bboxes if len(box) >= 4] or [image.width])
        max_y = max([float(box[3]) for box in bboxes if len(box) >= 4] or [image.height])
        scale_x = image.width / max(max_x, 1)
        scale_y = image.height / max(max_y, 1)
        for idx, bbox in enumerate(bboxes):
            if len(bbox) < 4:
                continue
            x1, y1, x2, y2 = [float(value) for value in bbox[:4]]
            points = [
                (int(x1 * scale_x), int(y1 * scale_y)),
                (int(x2 * scale_x), int(y1 * scale_y)),
                (int(x2 * scale_x), int(y2 * scale_y)),
                (int(x1 * scale_x), int(y2 * scale_y)),
            ]
            color = colors[idx % len(colors)]
            draw.polygon(points, fill=color[:3] + (22,))
            draw.line(points + [points[0]], fill=color, width=3)
            x = min(point[0] for point in points)
            y = min(point[1] for point in points)
            _draw_label(draw, int(x) + 2, int(y) + 2, str(idx), color)
        Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB").save(output_path)
    except Exception:
        shutil.copyfile(image_path, output_path)


def _normalize_poly(value: Any) -> List[tuple[int, int]]:
    points: List[tuple[int, int]] = []
    if not isinstance(value, list):
        return points
    for point in value:
        if (
            isinstance(point, list)
            and len(point) >= 2
            and isinstance(point[0], (int, float))
            and isinstance(point[1], (int, float))
        ):
            points.append((int(round(point[0])), int(round(point[1]))))
    return points


def _draw_label(draw: Any, x: int, y: int, text: str, color: tuple[int, int, int, int]) -> None:
    pad = 3
    bbox = draw.textbbox((x, y), text)
    draw.rectangle(
        (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
        fill=(255, 255, 255, 230),
        outline=color,
    )
    draw.text((x, y), text, fill=(0, 0, 0, 255))


def _copy_image_as_png(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == ".png":
        shutil.copyfile(source, target)
        return
    try:
        from PIL import Image

        Image.open(source).convert("RGB").save(target)
    except Exception:
        shutil.copyfile(source, target)


def _plain_text_from_markdown(markdown: str) -> str:
    text = markdown or ""
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[[^\]]+\]\([^)]+\)", lambda match: match.group(0).split("](", 1)[0].lstrip("["), text)
    text = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", text, flags=re.I)
    text = re.sub(r"</tr>\s*<tr[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _env_float(name: str, default: float) -> float:
    try:
        return float(str(os.environ.get(name, str(default))).strip())
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = str(os.environ.get(name, "")).strip().lower()
    if not raw:
        return default
    return raw not in {"0", "false", "no", "off"}


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "tolist"):
        try:
            return value.tolist()
        except Exception:
            pass
    return str(value)
