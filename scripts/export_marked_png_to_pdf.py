from pathlib import Path
import fitz


SOURCE_PDF = Path("input/sample.pdf")
MARKED_PNG = Path("output/high_confidence_overlap_marked_VISIBLE_150dpi.png")
OUT_PDF = Path("output/high_confidence_overlap_review.pdf")


def main():
    if not SOURCE_PDF.exists():
        raise FileNotFoundError(f"Source PDF not found: {SOURCE_PDF}")

    if not MARKED_PNG.exists():
        raise FileNotFoundError(f"Marked PNG not found: {MARKED_PNG}")

    src = fitz.open(SOURCE_PDF)
    page_rect = src[0].rect
    src.close()

    doc = fitz.open()
    page = doc.new_page(width=page_rect.width, height=page_rect.height)
    page.insert_image(page.rect, filename=str(MARKED_PNG))

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PDF, garbage=4, deflate=True)
    doc.close()

    print(f"Review PDF written to: {OUT_PDF}")


if __name__ == "__main__":
    main()
