"""XLSX export for challenge tracking data."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from ball_tracker.export.csv_export import TRACKING_COLUMNS
from ball_tracker.models import TrackedState


def export_tracking_xlsx(path: str | Path, states: Iterable[TrackedState]) -> None:
    """Write tracked states to an XLSX workbook with the challenge schema."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "tracking_data"
    sheet.append(TRACKING_COLUMNS)

    for cell in sheet[1]:
        cell.font = Font(bold=True)

    for state in states:
        row = state.to_export_row()
        sheet.append([row.get(column) for column in TRACKING_COLUMNS])

    sheet.freeze_panes = "A2"
    _autosize_columns(sheet)
    workbook.save(output_path)


def _autosize_columns(sheet) -> None:
    for column_cells in sheet.columns:
        column_letter = get_column_letter(column_cells[0].column)
        max_length = max(
            len("" if cell.value is None else str(cell.value))
            for cell in column_cells
        )
        sheet.column_dimensions[column_letter].width = min(max(max_length + 2, 10), 28)

