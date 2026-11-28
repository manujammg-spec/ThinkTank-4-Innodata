import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional

import fitz
import numpy as np
from lxml import etree
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from rapidocr_onnxruntime import RapidOCR

ocr_engine = RapidOCR()

RE_SECTION = re.compile(
    r"^(\d+(?:\.\d+)*)(?:\s+|(?=[A-Z]))([A-Z].{1,100})$"
)
RE_EQUATION_NUM = re.compile(r"\((\d+\.\d+)\)\s*$")
RE_CAPTION = re.compile(r"^(Figure|Table)\s+\d+[:.]", re.IGNORECASE)
WORD_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
MIN_CORRECTION_CONFIDENCE = 0.86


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


def _word_matches(text: str) -> list:
    return list(WORD_PATTERN.finditer(text))


def _pdf_source_units(document_xml_path: Path) -> list:
    root = etree.parse(str(document_xml_path))
    units = []
    nodes = root.xpath(
        "//*[self::p or self::reference or self::figcaption or "
        "self::h1 or self::h2 or self::h3 or self::h4 or self::h5 or self::h6]"
    )
    for node in nodes:
        text = clean_text(" ".join(node.itertext()))
        if not text:
            continue
        page = node.get("page")
        candidates = [text]
        candidates.extend(SENTENCE_BOUNDARY.split(text))
        candidates.extend(
            re.split(r"(?<=[,:;])\s+|\s+(?:and|but)\s+", text)
        )
        for candidate in candidates:
            words = _word_matches(candidate)
            if len(words) >= 5:
                units.append(
                    (candidate, page, words, [word.group().casefold() for word in words])
                )
    return units


def _best_pdf_match(text: str, source_units: list) -> tuple:
    target_words = _word_matches(text)
    if len(target_words) < 5:
        return text, 0.0, None

    target_tokens = [match.group().casefold() for match in target_words]
    best_tokens = target_tokens
    best_score = 0.0
    best_page = None
    target_positions = {}
    for index, token in enumerate(target_tokens):
        target_positions.setdefault(token, []).append(index)
    minimum_shared_words = max(3, round(len(target_positions) * 0.4))

    for _, page, source_words, source_tokens in source_units:
        shared_tokens = target_positions.keys() & set(source_tokens)
        if len(shared_tokens) < minimum_shared_words:
            continue
        minimum_size = max(1, len(target_tokens) - 2)
        maximum_size = min(len(source_tokens), len(target_tokens) + 2)
        if maximum_size < minimum_size:
            continue

        token_positions = {}
        for index, token in enumerate(source_tokens):
            if token in shared_tokens:
                token_positions.setdefault(token, []).append(index)
        anchors = sorted(
            shared_tokens,
            key=lambda token: len(token_positions[token]),
        )[:3]
        starts = set()
        for anchor in anchors:
            for target_index in target_positions[anchor]:
                for source_index in token_positions[anchor]:
                    for offset in range(-2, 3):
                        starts.add(source_index - target_index + offset)

        for start in starts:
            if start < 0:
                continue
            for size in range(minimum_size, maximum_size + 1):
                end = start + size
                if end > len(source_tokens):
                    continue
                candidate_tokens = source_tokens[start:end]
                score = SequenceMatcher(
                    None, target_tokens, candidate_tokens, autojunk=False
                ).ratio()
                if score > best_score:
                    best_tokens = [
                        word.group() for word in source_words[start:end]
                    ]
                    best_score = score
                    best_page = page

    if best_score < MIN_CORRECTION_CONFIDENCE:
        return text, best_score, best_page

    return (
        _apply_word_corrections(text, " ".join(best_tokens), best_score),
        best_score,
        best_page,
    )


def _apply_word_corrections(original: str, source: str, confidence: float) -> str:
    original_words = _word_matches(original)
    source_words = _word_matches(source)
    original_tokens = [match.group().casefold() for match in original_words]
    source_tokens = [match.group().casefold() for match in source_words]
    matcher = SequenceMatcher(
        None, original_tokens, source_tokens, autojunk=False
    )
    edits = []
    allow_insertions = confidence >= 0.93 and not re.search(
        r"(?:https?://|www\.)", original, re.IGNORECASE
    )

    for operation, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if operation == "insert":
            if not allow_insertions:
                continue
            inserted_words = source_words[new_start:new_end]
            if any(
                re.search(r"[A-Za-z]", word.group())
                and re.search(r"\d", word.group())
                for word in inserted_words
            ):
                continue
            insertion = " ".join(
                match.group() for match in inserted_words
            )
            if old_start < len(original_words):
                position = original_words[old_start].start()
                insertion = f"{insertion} "
            else:
                position = original_words[-1].end()
                insertion = f" {insertion}"
            edits.append((position, position, insertion))
            continue

        if operation != "replace" or old_end - old_start != new_end - new_start:
            continue

        for original_word, source_word in zip(
            original_words[old_start:old_end],
            source_words[new_start:new_end],
        ):
            original_token = original_word.group()
            source_token = source_word.group()
            if (
                original_token.casefold() == source_token.casefold()
                or (re.search(r"[A-Za-z]", original_token) and
                    re.search(r"\d", original_token))
                or (re.search(r"[A-Za-z]", source_token) and
                    re.search(r"\d", source_token))
            ):
                continue
            edits.append(
                (original_word.start(), original_word.end(), source_token)
            )

    corrected = original
    for char_start, char_end, replacement in reversed(edits):
        corrected = (
            corrected[:char_start] + replacement + corrected[char_end:]
        )
    return corrected


def _set_paragraph_text_preserving_runs(paragraph, new_text: str) -> bool:
    runs = list(paragraph.runs)
    old_text = "".join(run.text for run in runs)
    if not runs or old_text != paragraph.text:
        return False
    if len(runs) == 1:
        runs[0].text = new_text
        return True

    run_ranges = []
    offset = 0
    for run in runs:
        run_ranges.append((offset, offset + len(run.text)))
        offset += len(run.text)

    def run_for_position(position: int) -> int:
        for index, (start, end) in enumerate(run_ranges):
            if start <= position < end:
                return index
        return len(runs) - 1

    output_by_run = ["" for _ in runs]
    matcher = SequenceMatcher(None, old_text, new_text, autojunk=False)
    for operation, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if operation == "equal":
            for offset in range(old_end - old_start):
                run_index = run_for_position(old_start + offset)
                output_by_run[run_index] += new_text[new_start + offset]
        elif operation in {"replace", "insert"}:
            run_index = run_for_position(old_start)
            output_by_run[run_index] += new_text[new_start:new_end]

    for run, text in zip(runs, output_by_run):
        run.text = text
    return "".join(run.text for run in runs) == new_text


def _iter_paragraphs(shapes):
    for shape in shapes:
        if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
            yield from _iter_paragraphs(shape.shapes)
            continue

        if shape.has_text_frame:
            for index, paragraph in enumerate(shape.text_frame.paragraphs):
                yield str(shape.shape_id), index, paragraph

        if shape.has_table:
            for row_index, row in enumerate(shape.table.rows):
                for column_index, cell in enumerate(row.cells):
                    shape_id = f"{shape.shape_id}-table-{row_index}-{column_index}"
                    for index, paragraph in enumerate(cell.text_frame.paragraphs):
                        yield shape_id, index, paragraph


def correct_presentation(
    pdf_xml_path: Path,
    presentation_path: Path,
    output_presentation_path: Path,
    corrections_xml_path: Path,
) -> int:
    """Apply high-confidence text corrections supported by the PDF extraction."""
    source_units = _pdf_source_units(pdf_xml_path)
    presentation = Presentation(str(presentation_path))
    report = etree.Element(
        "correction_report",
        source_pdf_xml=pdf_xml_path.name,
        source_presentation=presentation_path.name,
        corrected_presentation=output_presentation_path.name,
        minimum_confidence=str(MIN_CORRECTION_CONFIDENCE),
    )
    changes = etree.SubElement(report, "changes")
    applied_count = 0

    for slide_number, slide in enumerate(presentation.slides, start=1):
        for shape_id, paragraph_index, paragraph in _iter_paragraphs(slide.shapes):
            original = paragraph.text.strip()
            if not original or not original.isascii():
                continue

            corrected, confidence, source_page = _best_pdf_match(
                original, source_units
            )
            if corrected == original:
                continue
            if not _set_paragraph_text_preserving_runs(paragraph, corrected):
                continue

            attributes = {
                "slide": str(slide_number),
                "shape_id": shape_id,
                "paragraph_index": str(paragraph_index),
                "confidence": f"{confidence:.3f}",
                "status": "applied",
            }
            if source_page:
                attributes["source_page"] = source_page
            change = etree.SubElement(changes, "change", **attributes)
            etree.SubElement(change, "original_text").text = original
            etree.SubElement(change, "corrected_text").text = corrected
            applied_count += 1

    changes.set("count", str(applied_count))
    output_presentation_path.parent.mkdir(parents=True, exist_ok=True)
    presentation.save(str(output_presentation_path))

    corrections_xml_path.parent.mkdir(parents=True, exist_ok=True)
    etree.ElementTree(report).write(
        str(corrections_xml_path),
        encoding="utf-8",
        xml_declaration=True,
        pretty_print=True,
    )
    etree.parse(str(corrections_xml_path))
    return applied_count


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
    """Convert each PDF and its matching error presentation into outputs."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    pdf_files = sorted(in_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {in_path}")

    presentations = sorted(in_path.glob("*.pptx"))
    if not presentations:
        raise FileNotFoundError(f"No PowerPoint files found in {in_path}")

    for pdf_file in pdf_files:
        matching_presentations = [
            path
            for path in presentations
            if re.sub(r"_errors$", "", path.stem, flags=re.IGNORECASE).casefold()
            == pdf_file.stem.casefold()
        ]
        if len(matching_presentations) != 1:
            raise FileNotFoundError(
                f"Expected one matching PowerPoint for {pdf_file.name}; "
                f"found {len(matching_presentations)}"
            )

        stem = pdf_file.stem
        output_xml_path = out_path / f"{stem}.xml"
        corrections_xml_path = out_path / f"{stem}_corrections.xml"
        output_presentation_path = out_path / f"{stem}_corrected.pptx"
        build_xml_from_pdf(pdf_file, output_xml_path)
        changes = correct_presentation(
            output_xml_path,
            matching_presentations[0],
            output_presentation_path,
            corrections_xml_path,
        )
        print(f"Generated document XML: {output_xml_path}")
        print(f"Generated correction XML: {corrections_xml_path}")
        print(f"Generated corrected presentation: {output_presentation_path}")
        print(f"Applied {changes} high-confidence text corrections")


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    repository_dir = project_dir.parent
    input_dir = repository_dir / "phase-1" / "input"
    output_dir = repository_dir / "phase-1" / "output"
    process_phase_directory(str(input_dir), str(output_dir))


if __name__ == "__main__":
    main()
