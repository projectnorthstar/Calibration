import cv2
import argparse
import numpy as np

from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader


def generate_board(
    output="aruco_board_a4.pdf",
    cols=5,
    rows=7,
    marker_length=None,
    marker_separation=5,
    border=20,
    dpi=300
):
    # ============================================================
    # A4 dimensions
    # ============================================================

    a4_width_mm = 210
    a4_height_mm = 297

    # Printable area after border
    available_width_mm = a4_width_mm - (border * 2)
    available_height_mm = a4_height_mm - (border * 2)

    if available_width_mm <= 0 or available_height_mm <= 0:
        raise ValueError("Border is too large for A4")

    # ============================================================
    # Calculate marker size
    # ============================================================

    if marker_length is None:
        # Calculate the largest square marker size that fits
        # inside the available A4 area while preserving the
        # requested marker separation.

        marker_length_width = (
            available_width_mm
            - (cols - 1) * marker_separation
        ) / cols

        marker_length_height = (
            available_height_mm
            - (rows - 1) * marker_separation
        ) / rows

        marker_length = min(
            marker_length_width,
            marker_length_height
        )

    # Board dimensions
    board_width_mm = (
        cols * marker_length
        + (cols - 1) * marker_separation
    )

    board_height_mm = (
        rows * marker_length
        + (rows - 1) * marker_separation
    )

    if board_width_mm > available_width_mm + 1e-6:
        raise ValueError(
            "Board width exceeds the 20 mm A4 border"
        )

    if board_height_mm > available_height_mm + 1e-6:
        raise ValueError(
            "Board height exceeds the 20 mm A4 border"
        )

    # ============================================================
    # Create ArUco dictionary and board
    # ============================================================

    aruco_dict = cv2.aruco.getPredefinedDictionary(
        cv2.aruco.DICT_4X4_1000
    )

    board = cv2.aruco.GridBoard(
        (cols, rows),
        marker_length,
        marker_separation,
        aruco_dict
    )

    # ============================================================
    # Render board
    # ============================================================

    board_width_px = round(
        board_width_mm * dpi / 25.4
    )

    board_height_px = round(
        board_height_mm * dpi / 25.4
    )

    board_img = board.generateImage(
        (board_width_px, board_height_px),
        marginSize=0,
        borderBits=1
    )

    # ============================================================
    # Convert OpenCV image to RGB
    # ============================================================

    board_img_rgb = cv2.cvtColor(
        board_img,
        cv2.COLOR_GRAY2RGB
    )

    # Convert to PNG bytes in memory for ReportLab
    import io
    from PIL import Image

    image = Image.fromarray(board_img_rgb)

    image_buffer = io.BytesIO()

    image.save(
        image_buffer,
        format="PNG",
        dpi=(dpi, dpi)
    )

    image_buffer.seek(0)

    # ============================================================
    # Create A4 PDF
    # ============================================================

    # ReportLab uses points.
    mm_to_pt = 72.0 / 25.4

    page_width_pt = a4_width_mm * mm_to_pt
    page_height_pt = a4_height_mm * mm_to_pt

    board_width_pt = board_width_mm * mm_to_pt
    board_height_pt = board_height_mm * mm_to_pt

    # Center board inside the 20 mm border area.
    x_mm = (
        border
        + (available_width_mm - board_width_mm) / 2
    )

    y_mm = (
        border
        + (available_height_mm - board_height_mm) / 2
    )

    x_pt = x_mm * mm_to_pt
    y_pt = y_mm * mm_to_pt

    pdf = canvas.Canvas(
        output,
        pagesize=A4
    )

    pdf.drawImage(
        ImageReader(image_buffer),
        x_pt,
        y_pt,
        width=board_width_pt,
        height=board_height_pt,
        preserveAspectRatio=True,
        mask="auto"
    )

    pdf.showPage()
    pdf.save()

    # ============================================================
    # Output information
    # ============================================================

    print(f"Saved: {output}")
    print()
    print(
        f"Page: A4 portrait "
        f"({a4_width_mm} x {a4_height_mm} mm)"
    )
    print(
        f"Border: {border} mm"
    )
    print(
        f"Printable area: "
        f"{available_width_mm:.2f} x "
        f"{available_height_mm:.2f} mm"
    )
    print()
    print(
        f"Board: {cols} x {rows} markers"
    )
    print(
        f"Marker length: {marker_length:.3f} mm"
    )
    print(
        f"Marker separation: "
        f"{marker_separation:.3f} mm"
    )
    print(
        f"Board size: "
        f"{board_width_mm:.3f} x "
        f"{board_height_mm:.3f} mm"
    )
    print()
    print(
        f"Remaining horizontal space inside border: "
        f"{available_width_mm - board_width_mm:.3f} mm"
    )
    print(
        f"Remaining vertical space inside border: "
        f"{available_height_mm - board_height_mm:.3f} mm"
    )


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Generate an A4 ArUco GridBoard as a PDF "
            "with a configurable page border."
        )
    )

    parser.add_argument(
        "--output",
        default="aruco_board_a4.pdf"
    )

    parser.add_argument(
        "--cols",
        type=int,
        default=5
    )

    parser.add_argument(
        "--rows",
        type=int,
        default=7
    )

    parser.add_argument(
        "--marker-length",
        type=float,
        default=None,
        help=(
            "Marker size in mm. "
            "If omitted, automatically calculates "
            "the largest size that fits."
        )
    )

    parser.add_argument(
        "--marker-separation",
        type=float,
        default=5
    )

    parser.add_argument(
        "--border",
        type=float,
        default=20
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300
    )

    args = parser.parse_args()

    generate_board(
        output=args.output,
        cols=args.cols,
        rows=args.rows,
        marker_length=args.marker_length,
        marker_separation=args.marker_separation,
        border=args.border,
        dpi=args.dpi
    )