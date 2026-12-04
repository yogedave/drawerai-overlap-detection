from pathlib import Path
import fitz


INPUT_PDF = Path("input/sample.pdf")
OUTPUT_PDF = Path("output/normalized/sample_normalized.pdf")


def main():
    if not INPUT_PDF.exists():
        raise FileNotFoundError(f"Input PDF not found: {INPUT_PDF}")

    doc = fitz.open(INPUT_PDF)

    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)

    doc.save(
        OUTPUT_PDF,
        garbage=4,
        deflate=True,
        clean=True,
    )

    doc.close()

    print(f"Normalized PDF written to: {OUTPUT_PDF}")

    # Quick verification
    normalized = fitz.open(OUTPUT_PDF)
    print(f"Normalized page count: {normalized.page_count}")
    print(f"Page 1 size: {normalized[0].rect}")
    text_count = len(normalized[0].get_text('text'))
    print(f"Extracted text characters from page 1: {text_count}")
    normalized.close()


if __name__ == "__main__":
    main()
