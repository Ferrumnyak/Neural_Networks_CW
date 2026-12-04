"""Редактируемый Word из тех же разделов, таблиц и рисунков, что и PDF."""

import argparse
import os
from pathlib import Path
from xml.etree import ElementTree

from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

from build_report import AUTHORS, COVER_HEADERS, TITLE, link, write_content


def word_element(tag, **attributes):
    element = OxmlElement(f"w:{tag}")
    for key, value in attributes.items():
        element.set(qn(f"w:{key}"), str(value))
    return element


def setup_style(style, size=14, leading=18.75, after=0):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor.from_string("000000")
    fonts = style.element.get_or_add_rPr().rFonts
    fonts.attrib.clear()
    for name in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{name}"), "Times New Roman")
    style.paragraph_format.line_spacing = Pt(leading)
    style.paragraph_format.space_before = Pt(0)
    style.paragraph_format.space_after = Pt(after)


def add_markup(paragraph, text):
    """В общем тексте отчёта встречаются ссылки, жирный шрифт и степени."""
    def add_children(element, parent=None, bold=None, underline=None, superscript=None):
        def append(value):
            if not value:
                return
            run = paragraph.add_run(value)
            run.bold = bold
            run.underline = underline
            run.font.superscript = superscript
            if parent is not None:
                run.font.color.rgb = RGBColor.from_string("204E7A")
                parent.append(run._r)

        append(element.text)
        for child in element:
            if child.tag == "link":
                target = paragraph.part.relate_to(child.attrib["href"], RELATIONSHIP_TYPE.HYPERLINK,
                                                  is_external=True)
                hyperlink = OxmlElement("w:hyperlink")
                hyperlink.set(qn("r:id"), target)
                paragraph._p.append(hyperlink)
                add_children(child, hyperlink, bold, underline, superscript)
            else:
                add_children(child, parent, bold or child.tag == "b", underline or child.tag == "u",
                             superscript or child.tag == "super")
            append(child.tail)

    add_children(ElementTree.fromstring(f"<text>{text}</text>"))


class WordReport:
    def __init__(self, figures):
        self.figures = figures
        self.document = Document()
        self.document.core_properties.title = TITLE
        self.document.core_properties.author = AUTHORS
        self.document.core_properties.subject = "Курсовая работа по курсу «Нейронные сети»"
        self.document.core_properties.keywords = "Fashion-MNIST, прореживание, локальность"
        self.first_body_page = True

        styles = self.document.styles
        setup_style(styles["Normal"], after=12)
        styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        setup_style(styles["Heading 1"], after=6)
        styles["Heading 1"].font.bold = True
        styles["Heading 1"].paragraph_format.keep_with_next = True
        styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
        setup_style(styles["Caption"], size=12, leading=14.5, after=11)
        styles["Caption"].font.italic = False
        styles["Caption"].paragraph_format.space_before = Pt(5)
        styles["Caption"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        setup_style(styles["Footer"])
        for name, size, leading in (("Титульный лист", 14, 18.75), ("Текст таблицы", 10.6, 13)):
            style = styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style.base_style = styles["Normal"]
            setup_style(style, size, leading)
            style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT

        self.cover()

    def cover(self):
        section = self.document.sections[0]
        section.page_width = Mm(210)
        section.page_height = Mm(297)
        section.left_margin = Pt(43.8)
        section.right_margin = Pt(29.8)
        section.top_margin = Pt(73)
        section.bottom_margin = Pt(71)
        section.footer_distance = Pt(28)

        center = WD_ALIGN_PARAGRAPH.CENTER
        right = WD_ALIGN_PARAGRAPH.RIGHT
        left = WD_ALIGN_PARAGRAPH.LEFT

        def line(text, alignment=center, before=0, bold=False):
            paragraph = self.document.add_paragraph(style="Титульный лист")
            paragraph.alignment = alignment
            paragraph.paragraph_format.space_before = Pt(before)
            paragraph.add_run(text).bold = bold

        for text in COVER_HEADERS:
            line(text, bold=True)
        line("АКАДЕМИЯ «ВЫСШАЯ ИНЖЕНЕРНАЯ ШКОЛА»", before=56)
        line("КУРСОВАЯ РАБОТА", before=56, bold=True)
        line("по курсу")
        line("«Нейронные сети»")
        line("на тему", before=56)
        line(f"«{TITLE}»")
        line("Выполнили:", right, before=56)
        line("студенты 4 курса ВИШ РУТ МИИТ", right)
        line(AUTHORS, right)
        line("Руководитель:", right, before=18.75)
        line("Н. С. Мартыненко", right)
        line("Сдана на проверку:", left, before=56)
        line("______________________", left)
        line("Дата защиты и оценка:", left)
        line("______________________", left)

        footer = section.footer.paragraphs[0]
        footer.alignment = center
        footer.add_run("Москва, 2026").bold = True
        body = self.document.add_section(WD_SECTION_START.NEW_PAGE)
        body.footer_distance = Pt(48)
        body.footer.is_linked_to_previous = False
        footer = body.footer.paragraphs[0]
        footer.alignment = center
        footer._p.append(word_element("fldSimple", instr="PAGE"))

    def page(self, heading):
        paragraph = self.section(heading)
        if not self.first_body_page:
            paragraph.paragraph_format.page_break_before = True
        self.first_body_page = False

    def section(self, heading):
        return self.document.add_paragraph(heading, style="Heading 1")

    def text(self, *paragraphs):
        for text in paragraphs:
            add_markup(self.document.add_paragraph(), text)

    def table(self, headers, rows, widths, caption):
        table = self.document.add_table(rows=0, cols=len(headers))
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        for column, width in zip(table.columns, widths, strict=True):
            column.width = Pt(width)

        properties = table._tbl.tblPr
        borders = word_element("tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            borders.append(word_element(edge, val="single", sz=3, color="7D8790"))
        margins = word_element("tblCellMar")
        for edge, width in (("top", 100), ("bottom", 100), ("left", 120), ("right", 120)):
            margins.append(word_element(edge, w=width, type="dxa"))
        properties.append(borders)
        properties.append(margins)

        for index, values in enumerate([headers, *rows]):
            row = table.add_row()
            row_props = row._tr.get_or_add_trPr()
            row_props.append(word_element("cantSplit"))
            if index == 0:
                row_props.append(word_element("tblHeader"))
            for cell, value, width in zip(row.cells, values, widths, strict=True):
                cell.width = Pt(width)
                cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
                paragraph = cell.paragraphs[0]
                paragraph.style = "Текст таблицы"
                paragraph.paragraph_format.keep_with_next = True
                paragraph.add_run(str(value)).bold = index == 0
                if index == 0:
                    cell._tc.get_or_add_tcPr().append(word_element("shd", val="clear", fill="E9EDF1"))
        self.document.add_paragraph(caption, style="Caption")

    def figure(self, filename, width, caption):
        paragraph = self.document.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.paragraph_format.space_after = Pt(0)
        paragraph.paragraph_format.keep_with_next = True
        picture = paragraph.add_run().add_picture(str(self.figures / filename), width=Pt(width))
        picture._inline.docPr.set("descr", caption)
        self.document.add_paragraph(caption, style="Caption")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("output/word/coursework.docx"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--code-url")
    args = parser.parse_args()
    report = WordReport(args.results / "figures")
    note = None
    if args.archive:
        target = Path(os.path.relpath(args.archive, args.output.parent)).as_posix()
        note = (f"В архиве {link(target, args.archive.name)} находятся код, инструкция запуска, чекпойнт, "
                "таблицы и рисунки. Этот же архив вложен в PDF-версию отчёта.")
    write_content(report, args.results, note, args.code_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report.document.save(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
