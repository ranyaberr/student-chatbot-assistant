from sentence_transformers import SentenceTransformer 
from pypdf import PdfReader
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from io import BytesIO
import pdfplumber


def extract_text_from_file(uploaded_file):
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".pdf"):
        pages = []

        with pdfplumber.open(BytesIO(uploaded_file.getvalue())) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                tables = page.extract_tables() or []

                page_content = f"[Page {page_number}]\n{text}"

                for table_number, table in enumerate(tables, start=1):
                    table_text = "\n".join(
                        " | ".join(str(cell or "") for cell in row)
                        for row in table
                    )

                    page_content += (
                        f"\n\n[Table {table_number}]\n{table_text}"
                    )

                pages.append(page_content)

        return "\n".join(pages)

    elif file_name.endswith(".docx"):
        doc = Document(BytesIO(uploaded_file.getvalue()))
        content = []

        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph):
                if block.text.strip():
                    content.append(block.text)

            elif isinstance(block, Table):
                table_text = "\n".join(
                    " | ".join(cell.text.strip() for cell in row.cells)
                    for row in block.rows
                )

                content.append(f"[Table]\n{table_text}")

        return "\n".join(content)

    elif file_name.endswith(".txt"):
        return uploaded_file.getvalue().decode("utf-8")

    else:
        raise ValueError("Unsupported file format")

