import re
import unicodedata
from pathlib import Path
from typing import Optional

import fitz
import numpy as np
from lxml import etree
from rapidocr_onnxruntime import RapidOCR

ocr_engine = RapidOCR()

RE_SECTION = re.compile(
    r"^(\d+(?:\.\d+)*)(?:\s+|(?=[A-Z]))([A-Z].{1,100})$"
)
RE_EQUATION_NUM = re.compile(r"\((\d+\.\d+)\)\s*$")
RE_CAPTION = re.compile(r"^(Figure|Table)\s+\d+[:.]", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalize line wraps and remove characters that XML 1.0 cannot contain."""
    text = re.sub(r"-\s*\n\s*", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return "".join(
        character
        for character in text
        if unicodedata.category(character) != "Cc"
        or character in "\t\n\r"
    )


def _text_layer_is_readable(text: str) -> bool:
    if not text:
        return False
    control_characters = sum(
        unicodedata.category(character) == "Cc"
        and character not in "\t\n\r"
        for character in text
    )
    return control_characters / len(text) <= 0.01


def _block_from_ocr(box: list, text: str, scale: float, page_width: float) -> dict:
    x_values = [point[0] for point in box]
    y_values = [point[1] for point in box]
    x0, y0 = min(x_values) * scale, min(y_values) * scale
    x1, y1 = max(x_values) * scale, max(y_values) * scale
    return {
        "bbox": (x0, y0, x1, y1),
        "text": text,
        "font_size": round(y1 - y0, 1),
        "is_bold": False,
        "page_width": page_width,
    }


def _join_ocr_lines(lines: list[dict]) -> list[dict]:
    """Join adjacent OCR lines into paragraph-sized blocks."""
    paragraphs = []
    for line in sorted(lines, key=lambda block: (block["bbox"][1], block["bbox"][0])):
        x0, y0, x1, y1 = line["bbox"]
        if paragraphs:
            previous = paragraphs[-1]
            px0, py0, px1, py1 = previous["bbox"]
            gap = y0 - py1
            horizontal_overlap = min(x1, px1) - max(x0, px0)
            same_column = (
                abs(x0 - px0) <= 24
                or abs((x0 + x1) / 2 - (px0 + px1) / 2) <= 24
                or horizontal_overlap >= -16
            )
            if -1 <= gap <= 5.5 and same_column:
                previous_text = previous["text"]
                next_text = line["text"]
                if previous_text.endswith("-") and next_text[:1].islower():
                    previous["text"] = previous_text[:-1] + next_text
                else:
                    previous["text"] = f"{previous_text} {next_text}"
                previous["bbox"] = (
                    min(px0, x0),
                    min(py0, y0),
                    max(px1, x1),
                    max(py1, y1),
                )
                previous["font_size"] = max(
                    previous["font_size"], line["font_size"]
                )
                continue
        paragraphs.append(line.copy())
    return paragraphs


def extract_page_blocks(page: fitz.Page) -> list[dict]:
    """Extract readable text blocks, using OCR when the PDF text map is corrupt."""
    page_dict = page.get_text("dict")
    extracted = []
    text_layer_text = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue

        x0, y0, x1, y1 = block["bbox"]
        lines_text = []
        font_sizes = []
        is_bold = False

        for line in block.get("lines", []):
            line_str = ""
            for span in line.get("spans", []):
                line_str += span["text"]
                font_sizes.append(span["size"])
                if "Bold" in span.get("font", "") or span.get("flags", 0) & 16:
                    is_bold = True
            lines_text.append(line_str)

        raw_text = "\n".join(lines_text).strip()
        if not raw_text:
            continue

        text_layer_text.append(raw_text)
        avg_size = sum(font_sizes) / len(font_sizes) if font_sizes else 10.0
        extracted.append({
            "bbox": (x0, y0, x1, y1),
            "text": raw_text,
            "font_size": round(avg_size, 1),
            "is_bold": is_bold,
            "page_width": page.rect.width,
        })

    if _text_layer_is_readable("\n".join(text_layer_text)):
        extracted.sort(key=lambda block: (block["bbox"][1], block["bbox"][0]))
        return extracted

    dpi = 180
    pixmap = page.get_pixmap(dpi=dpi, alpha=False)
    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    ocr_result, _ = ocr_engine(image)
    if not ocr_result:
        if text_layer_text:
            raise RuntimeError(
                f"OCR could not read page {page.number + 1} with an invalid text layer"
            )
        return []

    scale = 72 / dpi
    ocr_lines = [
        _block_from_ocr(box, text, scale, page.rect.width)
        for box, text, _ in ocr_result
        if text.strip()
    ]
    return _join_ocr_lines(ocr_lines)


def _format_bbox(block: dict, page_num: int, element_id: str) -> dict:
    x0, y0, x1, y1 = block["bbox"]
    center = (x0 + x1) / 2
    page_width = block["page_width"]
    if center < 0.4 * page_width:
        alignment = "left"
    elif center > 0.6 * page_width:
        alignment = "right"
    else:
        alignment = "center"
    return {
        "page": str(page_num),
        "align": alignment,
        "font_size": f'{block["font_size"]:.1f}',
        "x0": f"{x0:.2f}",
        "y0": f"{y0:.2f}",
        "x1": f"{x1:.2f}",
        "y1": f"{y1:.2f}",
        "id": element_id,
    }


def _add_text_element(parent, tag: str, text: str, block: dict, page_num: int,
                      element_id: str, kind: Optional[str] = None):
    attributes = _format_bbox(block, page_num, element_id)
    if kind:
        attributes["kind"] = kind
    element = etree.SubElement(parent, tag, **attributes)
    element.text = text
    return element


def _is_section_heading(text: str, block: dict) -> Optional[re.Match]:
    match = RE_SECTION.fullmatch(text)
    if not match or len(text) > 110 or len(text.split()) > 14:
        return None
    if not block["is_bold"] and block["font_size"] < 6.5:
        return None
    return match


def build_xml_from_pdf(pdf_path: Path, output_xml_path: Path) -> None:
    """Convert a PDF into the document/header/body XML structure."""
    doc = fitz.open(pdf_path)
    page_numbers = ",".join(str(number) for number in range(1, len(doc) + 1))
    root = etree.Element(
        "document",
        lang="english",
        reading_order_multicolumn_pages=page_numbers,
        reading_order_layout_source="extracted",
    )
    header = etree.SubElement(root, "header")
    body = etree.SubElement(root, "body")

    section_stack = []
    in_abstract = False
    in_references = False
    title_captured = False
    abstract_section = None
    paragraph_id = 0
    heading_id = 0

    def next_paragraph_id() -> str:
        nonlocal paragraph_id
        paragraph_id += 1
        return f"P{paragraph_id}"

    def add_section_heading(page_num: int, block: dict, number: Optional[str],
                            title: str, kind: str = "body"):
        nonlocal heading_id, in_references
        if number:
            level = number.count(".") + 2
        else:
            level = 2

        while section_stack and section_stack[-1]["level"] >= level:
            section_stack.pop()

        parent = section_stack[-1]["element"] if section_stack else body
        section = etree.SubElement(
            parent, "section", level=str(level), kind=kind
        )
        heading_id += 1
        tag = f"h{min(level, 6)}"
        attributes = _format_bbox(block, page_num, f"H{heading_id}")
        attributes.update({"kind": "section_heading", "level": str(level)})
        heading = etree.SubElement(section, tag, **attributes)
        heading.text = f"{number} {title}" if number else title
        section_stack.append({"level": level, "element": section})
        in_references = title.casefold() == "references"
        return section

    for page_num, page in enumerate(doc, start=1):
        etree.SubElement(
            body,
            "page",
            num=str(page_num),
            height=f"{page.rect.height:.2f}",
            width=f"{page.rect.width:.2f}",
        )

        for block in extract_page_blocks(page):
            text = clean_text(block["text"])
            if not text:
                continue
            y0, y1 = block["bbox"][1], block["bbox"][3]
            page_id = next_paragraph_id()

            if page_num > 1 and y1 <= 50:
                _add_text_element(
                    body, "page_header", text, block, page_num, page_id,
                    "publication_metadata",
                )
                continue
            if y0 >= page.rect.height * 0.92:
                _add_text_element(
                    body, "page_footer", text, block, page_num, page_id,
                    "publication_metadata",
                )
                continue

            if page_num == 1 and abstract_section is None:
                if text.upper() == "ABSTRACT":
                    abstract_section = etree.SubElement(
                        body, "section", level="1", kind="abstract"
                    )
                    heading_id += 1
                    attrs = _format_bbox(block, page_num, f"H{heading_id}")
                    attrs.update({"kind": "abstract", "level": "2"})
                    heading = etree.SubElement(abstract_section, "h2", **attrs)
                    heading.text = text
                    in_abstract = True
                    continue

                if y0 < 75:
                    _add_text_element(
                        header, "p", text, block, page_num, page_id,
                        "publication_metadata",
                    )
                elif not title_captured and y0 < 135 and block["font_size"] >= 9:
                    _add_text_element(
                        header, "h1", text, block, page_num, "H1", "title"
                    )
                    title_captured = True
                else:
                    kind = "byline" if y0 < 155 else "affiliation"
                    _add_text_element(
                        header, "p", text, block, page_num, page_id, kind
                    )
                continue

            if in_abstract:
                if text.startswith("Keywords:"):
                    _add_text_element(
                        abstract_section, "p", text, block, page_num, page_id,
                        "keywords",
                    )
                    continue
                if text.startswith((
                    "Mathematics Subject Classification",
                    "Computing Classification System",
                    "control theory,",
                )):
                    _add_text_element(
                        abstract_section, "p", text, block, page_num, page_id,
                        "keywords",
                    )
                    continue
                if _is_section_heading(text, block):
                    in_abstract = False
                else:
                    _add_text_element(
                        abstract_section, "p", text, block, page_num, page_id,
                        "abstract",
                    )
                    continue

            heading_match = _is_section_heading(text, block)
            if heading_match:
                add_section_heading(
                    page_num, block, heading_match.group(1),
                    heading_match.group(2),
                )
                continue

            if text.casefold() in {"acknowledgment", "acknowledgements", "references"}:
                add_section_heading(page_num, block, None, text)
                continue

            target = section_stack[-1]["element"] if section_stack else body
            if in_references:
                _add_text_element(
                    target, "reference", text, block, page_num, page_id
                )
                continue

            if RE_CAPTION.match(text):
                figure_wrap = etree.SubElement(
                    target, "figure_wrap", kind="figure_caption"
                )
                _add_text_element(
                    figure_wrap, "figcaption", text, block, page_num, page_id,
                    "figure_caption",
                )
                continue

            equation_match = RE_EQUATION_NUM.search(text)
            if equation_match and len(text) < 180:
                equation = etree.SubElement(
                    target, "equation", label=equation_match.group(1)
                )
                equation.text = RE_EQUATION_NUM.sub("", text).strip()
                continue

            _add_text_element(target, "p", text, block, page_num, page_id, "body")

    doc.close()

    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree = etree.ElementTree(root)
    tree.write(
        str(output_xml_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )
    etree.parse(str(output_xml_path))


def process_phase_directory(input_dir: str, output_dir: str) -> None:
    """Batch process all PDFs in input_dir into output_dir."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)

    for pdf_file in sorted(in_path.glob("*.pdf")):
        stem = pdf_file.stem
        out_name = (
            stem.replace("input", "output") + ".xml"
            if stem.startswith("input")
            else f"{stem}.xml"
        )
        build_xml_from_pdf(pdf_file, out_path / out_name)
