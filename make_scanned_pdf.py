"""
Creates the input document for the assignment: a 4-page "scanned" PDF.

Every page is a picture (JPEG) with no text layer, so the only way to get the
text back is OCR. A repeated header, a footer, a page number, one repeated note
and a few hyphenated line breaks are added on purpose so that the cleaning step
has real work to do.

Run once:  python make_scanned_pdf.py
Output:    data/library_handbook_scanned.pdf
"""

import io
import random
import textwrap
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFilter, ImageFont

OUT_PATH = Path("data/library_handbook_scanned.pdf")

HEADER = "NORTHFIELD INSTITUTE OF TECHNOLOGY | Library and Lab Handbook 2026-27"
FOOTER = "Office of the Librarian | For student circulation only"
NOTE = "Note: Library cards are not transferable. Lending your card to another student is treated as misuse."

# Each page is a list of blocks. A block starting with "#" is a section heading.
PAGES = [
    [
        "# Section 1: Library Timings and Membership",
        "The central library is open from 8:00 am to 10:00 pm on weekdays and from 10:00 am to 6:00 pm on Saturdays. "
        "It stays closed on Sundays and on gazetted holidays.",
        "During the end-semester examinations, the reading hall stays open 24 hours a day, from the first exam day "
        "to the last exam day. Only students with a valid library card are allowed in after 10:00 pm.",
        "Every student is issued a library card at the time of admission. The card is valid for the full length of "
        "the programme and must be shown at the entry gate every time.",
        "A lost library card can be replaced at the circulation desk for a fee of Rs 200. A police report is not needed, "
        "but the student must fill in the duplicate card form.",
        NOTE,
        "# Section 2: Borrowing Books",
        "Undergraduate students may borrow up to 4 books at a time for a period of 14 days. "
        "Postgraduate students and research scholars may borrow up to 6 books at a time for 21 days.",
        "Reference books, journals, magazines and project theses cannot be taken out of the library. "
        "They can only be read inside the reference section.",
    ],
    [
        "A book can be renewed two times through the online library portal, as long as no other student has reserved it. "
        "A book that has been reserved must be returned on the due date.",
        "The late fine is Rs 5 per book per day for the first week after the due date, and Rs 10 per book per day after "
        "that. The total fine for a book never goes above the cost of the book.",
        "If a book is lost or badly damaged, the student must either replace it with a new copy of the same edition "
        "or pay twice the current price of the book.",
        "Students with unpaid library fines above Rs 500 cannot borrow any more books, and their hall ticket for the "
        "end-semester examination will not be cleared until the fine is paid.",
        "# Section 3: Digital Resources and Printing",
        "E-books and e-journals such as IEEE Xplore, the ACM Digital Library and SpringerLink can be used from outside "
        "the campus through the remote access login. Students sign in with their college email ID.",
        "Each student may print 100 pages free of cost every semester at the library print station. After the free "
        "pages are used, printing costs Rs 2 per page for black and white and Rs 10 per page for colour.",
        "Scanning of documents is free, and scanned files are sent to the college email ID of the student.",
    ],
    [
        "# Section 4: Computer Labs",
        "The computer labs in Block C are open from 9:00 am to 8:00 pm, Monday to Saturday. "
        "On Sundays the labs are open only for scheduled exams and workshops.",
        "Students must log in with their own student ID. Sharing login details with another person is a "
        "disciplinary offence.",
        "Installing software on lab computers is not allowed. Requests for new software must be emailed to the lab "
        "in-charge at least one week before it is needed.",
        "Food and drinks are not allowed inside the labs. Water bottles must be kept on the shelf near the entrance.",
        "Files saved on the desktop of lab computers are deleted automatically every night at 11:00 pm. Students should "
        "save their work on their cloud drive or on a pen drive.",
        "Each student can connect up to 2 devices to the campus Wi-Fi. The daily data limit is 5 GB per student, and "
        "the limit resets at midnight.",
        NOTE,
    ],
    [
        "# Section 5: Conduct and Penalties",
        "Silence must be kept in the reading hall at all times. Mobile phones must be on silent mode, and calls can be "
        "taken only in the corridor outside the hall.",
        "Writing in, highlighting, tearing or folding the pages of a library book is treated as damage. The student "
        "has to pay a fine equal to the full cost of the book.",
        "Group study rooms can be booked through the library portal for up to 2 hours per day. A booking needs a group "
        "of 3 to 6 students.",
        "For breaking library rules, the first offence leads to a written warning. A second offence leads to suspension "
        "of library membership for one month.",
        "# Section 6: Help and Contact",
        "The librarian can be reached on campus extension 2145, and the lab in-charge on extension 2210. "
        "Complaints and suggestions can be written in the feedback register kept at the circulation desk.",
        "Lost items found inside the library are kept at the circulation desk for 30 days. After 30 days, unclaimed "
        "items are handed over to the security office.",
    ],
]

DPI = 200
PAGE_W, PAGE_H = int(8.27 * DPI), int(11.69 * DPI)  # A4
MARGIN = int(0.9 * DPI)


def load_font(size, bold=False):
    name = "DejaVuSerif-Bold.ttf" if bold else "DejaVuSerif.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def wrap_with_hyphens(text, width, rng):
    """Wrap a paragraph. Now and then split a long word with a hyphen at the
    line end, like a typeset page, so the cleaning step has to join it back."""
    lines = textwrap.wrap(text, width=width)
    out = []
    carry = ""
    for i, line in enumerate(lines):
        line = (carry + " " + line).strip() if carry else line
        carry = ""
        words = line.split(" ")
        last = words[-1]
        if i < len(lines) - 1 and len(last) >= 9 and last.isalpha() and rng.random() < 0.5:
            cut = len(last) // 2
            words[-1] = last[:cut] + "-"
            carry = last[cut:]
        out.append(" ".join(words))
    if carry:
        out.append(carry)
    return out


def render_page(blocks, page_no, total, rng):
    img = Image.new("L", (PAGE_W, PAGE_H), 255)
    draw = ImageDraw.Draw(img)
    body = load_font(30)
    heading = load_font(34, bold=True)
    small = load_font(24)

    # header
    draw.text((MARGIN, int(0.45 * DPI)), HEADER, font=small, fill=40)

    y = int(0.95 * DPI)
    for block in blocks:
        if block.startswith("# "):
            y += 18
            draw.text((MARGIN, y), block[2:], font=heading, fill=10)
            y += 62
            continue
        for line in wrap_with_hyphens(block, 72, rng):
            draw.text((MARGIN, y), line, font=body, fill=15)
            y += 44
        y += 26

    # footer + page number
    draw.text((MARGIN, PAGE_H - int(0.68 * DPI)), FOOTER, font=small, fill=40)
    draw.text((PAGE_W // 2 - 70, PAGE_H - int(0.45 * DPI)), f"Page {page_no} of {total}", font=small, fill=40)

    # make it look scanned: small tilt, blur and paper noise
    img = img.rotate(rng.uniform(-0.6, 0.6), resample=Image.BICUBIC, fillcolor=255)
    img = img.filter(ImageFilter.GaussianBlur(0.6))
    noise = Image.effect_noise((PAGE_W, PAGE_H), 18)
    img = Image.blend(img, noise, 0.06)
    return img


def main():
    rng = random.Random(42)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = fitz.open()
    for i, blocks in enumerate(PAGES, start=1):
        img = render_page(blocks, i, len(PAGES), rng)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        page = doc.new_page(width=595, height=842)  # A4 in points
        page.insert_image(page.rect, stream=buf.getvalue())
    doc.save(OUT_PATH)
    print(f"Saved {OUT_PATH} with {len(PAGES)} image-only pages")


if __name__ == "__main__":
    main()
