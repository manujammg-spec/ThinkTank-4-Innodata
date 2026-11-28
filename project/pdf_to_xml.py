import os
import re
from pathlib import Path
import fitz  # PyMuPDF
import numpy as np
from lxml import etree
from rapidocr_onnxruntime import RapidOCR

ocr_engine = RapidOCR()

# Regex patterns for academic/structured documents
RE_SECTION = re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^\n]+)$")
RE_EQUATION_NUM = re.compile(r"\((\d+\.\d+)\)\s*$")
RE_CAPTION = re.compile(r"^(Figure|Table)\s+\d+[:.]", re.IGNORECASE)
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")


def clean_text(text: str) -> str:
    """Normalize ligatures, hyphenated line breaks, and illegal XML control chars."""
    text = re.sub(r"-\s*\n\s*", "", text)  # Rejoin hyphenated line wraps
    text = re.sub(r"\s+", " ", text).strip()
    # Strip ASCII control characters invalid in XML 1.0
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)


def extract_page_blocks(page: fitz.Page) -> list[dict]:
    """Extract sorted text blocks with font metadata, falling back to RapidOCR if empty."""
    page_dict = page.get_text("dict")
    page_height = page.rect.height
    extracted = []

    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # Skip image blocks
            continue

        x0, y0, x1, y1 = block["bbox"]
        # Filter running headers and footers (top 8% and bottom 7% of page)
        if y0 < page_height * 0.08 or y1 > page_height * 0.93:
            continue

        lines_text = []
        font_sizes = []
        is_bold = False

        for line in block.get("lines", []):
            line_str = ""
            for span in line.get("spans", []):
                line_str += span["text"]
                font_sizes.append(span["size"])
                if "Bold" in span.get("font", "") or (span.get("flags", 0) & 16):
                    is_bold = True
            lines_text.append(line_str)

        raw_text = "\n".join(lines_text).strip()
        if not raw_text:
            continue

        avg_size = sum(font_sizes) / len(font_sizes) if font_sizes else 10.0
        extracted.append({
            "bbox": (x0, y0, x1, y1),
            "text": raw_text,
            "font_size": round(avg_size, 1),
            "is_bold": is_bold,
        })

    # Fallback to RapidOCR if the page is scanned/image-only
    if not extracted:
        pix = page.get_pixmap(dpi=200)
        img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        ocr_result, _ = ocr_engine(img_array)
        if ocr_result:
            for box, text, _score in ocr_result:
                y0 = box[0][1]
                extracted.append({
                    "bbox": (box[0][0], y0, box[2][0], box[2][1]),
                    "text": text,
                    "font_size": 10.0,
                    "is_bold": False,
                })

    # Sort top-to-bottom, then left-to-right
    extracted.sort(key=lambda b: (round(b["bbox"][1], 1), round(b["bbox"][0], 1)))
    return extracted


def build_xml_from_pdf(pdf_path: Path, output_xml_path: Path) -> None:
    """Convert a single PDF into a structured, validated XML document."""
    doc = fitz.open(pdf_path)
    root = etree.Element("article", source_file=pdf_path.name)

    front = etree.SubElement(root, "front")
    body = etree.SubElement(root, "body")
    back = etree.SubElement(root, "back")

    current_section = None
    in_references = False
    in_abstract = False
    title_captured = False

    for page_num, page in enumerate(doc, start=1):
        blocks = extract_page_blocks(page)

        for blk in blocks:
            raw = blk["text"]
            cleaned = clean_text(raw)
            if not cleaned:
                continue

            # 1. Front Matter (Page 1)
            if page_num == 1 and not current_section and not in_abstract:
                if not title_captured and blk["font_size"] >= 13.5:
                    title_el = etree.SubElement(front, "title")
                    title_el.text = cleaned
                    title_captured = True
                    continue

                if cleaned.upper() == "ABSTRACT":
                    in_abstract = True
                    continue

                if title_captured:
                    meta_tag = "email" if RE_EMAIL.search(cleaned) else "author_affiliation"
                    el = etree.SubElement(front, meta_tag)
                    el.text = cleaned
                    continue

            # 2. Abstract & Classification Block
            if in_abstract:
                if cleaned.startswith("Keywords:"):
                    kw_el = etree.SubElement(front, "keywords")
                    kw_el.text = cleaned.replace("Keywords:", "").strip()
                    continue
                if cleaned.startswith(("Mathematics Subject Classification", "Computing Classification System")):
                    cls_el = etree.SubElement(front, "classification")
                    cls_el.text = cleaned
                    continue
                if RE_SECTION.match(cleaned):
                    in_abstract = False  # Transition into body
                else:
                    abs_el = front.find("abstract")
                    if abs_el is None:
                        abs_el = etree.SubElement(front, "abstract")
                    p = etree.SubElement(abs_el, "p")
                    p.text = cleaned
                    continue

            # 3. References / Back Matter
            if cleaned.lower() == "references":
                in_references = True
                continue

            if in_references:
                ref_el = etree.SubElement(back, "reference")
                ref_el.text = cleaned
                continue

            # 4. Numbered Sections & Subsections
            sec_match = RE_SECTION.match(cleaned)
            if sec_match and (blk["is_bold"] or blk["font_size"] >= 10.5):
                sec_num, sec_title = sec_match.groups()
                current_section = etree.SubElement(body, "section", number=sec_num)
                heading = etree.SubElement(current_section, "title")
                heading.text = sec_title
                continue

            # Ensure a default container exists if body text precedes Section 1
            target_parent = current_section if current_section is not None else body

            # 5. Figures / Tables
            if RE_CAPTION.match(cleaned):
                fig_el = etree.SubElement(target_parent, "caption")
                fig_el.text = cleaned
                continue

            # 6. Numbered Equations
            eq_match = RE_EQUATION_NUM.search(cleaned)
            if eq_match and len(cleaned) < 180:
                eq_el = etree.SubElement(target_parent, "equation", label=eq_match.group(1))
                eq_el.text = RE_EQUATION_NUM.sub("", cleaned).strip()
                continue

            # 7. Standard Paragraph
            p_el = etree.SubElement(target_parent, "p")
            p_el.text = cleaned

    doc.close()

    # Write formatted XML with UTF-8 declaration
    tree = etree.ElementTree(root)
    output_xml_path.parent.mkdir(parents=True, exist_ok=True)
    tree.write(
        str(output_xml_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )

    # Strict validation check
    etree.parse(str(output_xml_path))


def process_phase_directory(input_dir: str, output_dir: str) -> None:
    """Batch process all PDFs in input_dir into output_dir."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)

    for pdf_file in sorted(in_path.glob("*.pdf")):
        # Maps input1.pdf -> output1.xml or <id>.pdf -> <id>.xml
        stem = pdf_file.stem
        out_name = stem.replace("input", "output") + ".xml" if stem.startswith("input") else f"{stem}.xml"
        build_xml_from_pdf(pdf_file, out_path / out_name)
