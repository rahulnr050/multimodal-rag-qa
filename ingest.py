import fitz  # PyMuPDF
from langchain_core.documents import Document
from PIL import Image
import pytesseract
import io

PDF_PATH = "data/pdfs/qatar_test_doc.pdf"


def extract_text_tables_images_and_charts():
    documents = []

    doc = fitz.open(PDF_PATH)

    for page_index in range(len(doc)):
        page = doc[page_index]
        page_num = page_index + 1

        # ---------------- TEXT ----------------
        try:
            text = page.get_text("text")
            if text.strip():
                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "page": page_num,
                            "type": "text",
                            "source": "pymupdf"
                        }
                    )
                )
        except Exception:
            pass

        # ---------------- IMAGES + OCR ----------------
        try:
            image_list = page.get_images(full=True)

            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]

                image = Image.open(io.BytesIO(image_bytes))
                ocr_text = pytesseract.image_to_string(image)

                if ocr_text.strip():
                    documents.append(
                        Document(
                            page_content=ocr_text,
                            metadata={
                                "page": page_num,
                                "type": "image_ocr",
                                "image_index": img_index
                            }
                        )
                    )
        except Exception:
            pass

    return documents
