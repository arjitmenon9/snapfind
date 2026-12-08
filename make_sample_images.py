"""
Generates a handful of synthetic "screenshot" images (WiFi password, receipt,
bill payment, class notes, resume) into sample_images/, so the OCR + search
pipeline can be demoed and tested without needing a real phone gallery.
"""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent / "sample_images"
OUT.mkdir(exist_ok=True)


def font(size):
    for candidate in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def render(filename, title, lines, size=(720, 960), bg=(255, 255, 255), fg=(20, 20, 20)):
    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    y = 60
    d.text((40, y), title, font=font(38), fill=(10, 10, 90))
    y += 70
    d.line((40, y, size[0] - 40, y), fill=(200, 200, 200), width=2)
    y += 30
    for line in lines:
        d.text((40, y), line, font=font(26), fill=fg)
        y += 46
    img.save(OUT / filename)
    print("wrote", filename)


render(
    "wifi_password.png",
    "Home WiFi",
    [
        "Network: NETGEAR-5G-Home",
        "Password: SunflowerBreeze92",
        "Router model: Nighthawk AX12",
        "Guest network: NETGEAR-Guest",
        "Guest password: WelcomeFriend2024",
    ],
)

render(
    "target_receipt.png",
    "Target — Receipt",
    [
        "Store #1147, Cambridge MA",
        "Date: 08/14/2026  Time: 6:42 PM",
        "",
        "Notebook (3 pack)         $8.99",
        "USB-C Cable                $12.49",
        "Granola Bars (12ct)         $6.29",
        "",
        "Subtotal:                  $27.77",
        "Tax:                         $1.94",
        "Total:                     $29.71",
        "",
        "Card ending in 4471 — APPROVED",
        "Thank you for shopping at Target!",
    ],
)

render(
    "electric_bill.png",
    "Con Edison — Bill Payment Confirmation",
    [
        "Account: 8823-4471-002",
        "Billing period: Jul 1 - Jul 31",
        "Amount due: $142.36",
        "Payment date: Aug 3, 2026",
        "Payment method: Chase Debit ...9021",
        "Status: PAID",
        "Confirmation #: EC-2026-771029",
        "Next billing date: Sep 1, 2026",
    ],
)

render(
    "bio_class_notes.png",
    "Bio 101 — Class Notes",
    [
        "Chapter 5: Photosynthesis",
        "",
        "- Light reactions occur in the thylakoid membrane",
        "- Calvin cycle occurs in the stroma",
        "- Chlorophyll absorbs red and blue light, reflects green",
        "- Overall equation:",
        "  6CO2 + 6H2O + light -> C6H12O6 + 6O2",
        "",
        "Quiz Friday: know light vs dark reactions",
    ],
)

render(
    "arjit_resume.png",
    "Arjit Menon — Resume",
    [
        "Objective: Software Engineering internship, Summer 2027",
        "",
        "Education",
        "  B.S. Computer Science, expected 2028",
        "",
        "Experience",
        "  Teaching Assistant, Intro to Data Structures",
        "  Built SnapFind: OCR-based gallery search (Python, SQLite FTS5)",
        "",
        "Skills: Python, SQL, React, Git",
    ],
)

# A deliberately low-contrast / small image to exercise the preprocessing path
render(
    "faint_note.png",
    "Sticky Note",
    ["Call dentist to reschedule", "Pick up dry cleaning by Friday"],
    size=(340, 280),
    bg=(235, 235, 235),
    fg=(150, 150, 150),
)

print("Sample images ready in", OUT)
