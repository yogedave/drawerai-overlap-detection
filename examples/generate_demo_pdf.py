"""Create a fictional PDF for exercising the local overlap review pipeline."""

from pathlib import Path

import fitz


def main() -> None:
    destination = Path(__file__).with_name("demo_synthetic_drawing.pdf")
    document = fitz.open()
    page = document.new_page(width=612, height=792)

    page.insert_text((48, 42), "SYNTHETIC ELECTRICAL LABEL REVIEW", fontsize=16)
    page.insert_text((48, 63), "Fictional labels and geometry for a local walkthrough", fontsize=9)
    page.draw_rect(fitz.Rect(35, 90, 575, 730), color=(0.55, 0.55, 0.55), width=1)

    page.insert_text((62, 125), "CL1-1", fontsize=17)
    page.insert_text((62, 210), "NL2-4", fontsize=17)
    page.insert_text((74, 211), "QL3-7", fontsize=17, color=(0.75, 0.1, 0.1))
    page.draw_line((52, 202), (226, 202), color=(0.8, 0.1, 0.1), width=7)

    page.insert_text((62, 304), "QL3-7", fontsize=17)
    page.draw_rect(
        fitz.Rect(74, 282, 108, 305),
        color=(0.15, 0.45, 0.2),
        fill=(0.15, 0.45, 0.2),
        width=2,
    )
    page.insert_text((62, 397), "L6-20R", fontsize=17)
    page.draw_line((52, 386), (216, 386), color=(0.6, 0.1, 0.5), width=6)
    page.insert_text((48, 690), "DEMO ONLY - not an engineering drawing", fontsize=11)

    document.set_metadata(
        {
            "title": "Synthetic electrical label overlap demo",
            "author": "Demo fixture",
            "subject": "Invented review sample",
        }
    )
    document.save(destination)
    document.close()
    print(destination)


if __name__ == "__main__":
    main()
