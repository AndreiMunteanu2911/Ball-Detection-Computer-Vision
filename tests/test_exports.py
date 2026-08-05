import csv

from openpyxl import load_workbook

from ball_tracker.export import TRACKING_COLUMNS, export_tracking_csv, export_tracking_xlsx
from ball_tracker.models import (
    BoundingBox,
    MetricEstimate,
    Point2D,
    TrackedState,
    TrackingStatus,
)


def test_csv_export_populates_pixel_columns_and_leaves_metric_columns_empty_without_depth(tmp_path):
    output_path = tmp_path / "tracking.csv"
    state = _state(status=TrackingStatus.DETECTED, metric=None)

    export_tracking_csv(output_path, [state])

    rows = _read_csv(output_path)
    assert list(rows[0].keys()) == TRACKING_COLUMNS
    assert rows[0]["x_px"] == "20"
    assert rows[0]["y_px"] == "30"
    assert rows[0]["tracking_status"] == "detected"
    assert rows[0]["estimated_x_m"] == ""
    assert rows[0]["estimated_y_m"] == ""
    assert rows[0]["estimated_z_m"] == ""
    assert rows[0]["metric_method"] == "none"


def test_xlsx_export_includes_numeric_metric_columns_when_depth_exists(tmp_path):
    output_path = tmp_path / "tracking.xlsx"
    metric = MetricEstimate(
        x_m=1.25,
        y_m=-0.5,
        z_m=4.0,
        confidence=0.7,
        validation_status="temporally_consistent",
    )
    state = _state(status=TrackingStatus.DETECTED, metric=metric)

    export_tracking_xlsx(output_path, [state])

    workbook = load_workbook(output_path)
    sheet = workbook["tracking_data"]
    headers = [cell.value for cell in sheet[1]]
    values = dict(zip(headers, [cell.value for cell in sheet[2]], strict=True))

    assert headers == TRACKING_COLUMNS
    assert values["estimated_x_m"] == 1.25
    assert values["estimated_y_m"] == -0.5
    assert values["estimated_z_m"] == 4.0
    assert values["estimated_distance_m"] is not None
    assert values["depth_confidence"] == 0.7


def test_export_preserves_predicted_tracking_status(tmp_path):
    output_path = tmp_path / "tracking.csv"
    state = _state(status=TrackingStatus.PREDICTED, metric=None)

    export_tracking_csv(output_path, [state])

    rows = _read_csv(output_path)
    assert rows[0]["tracking_status"] == "predicted"


def test_empty_exports_still_write_headers(tmp_path):
    csv_path = tmp_path / "empty.csv"
    xlsx_path = tmp_path / "empty.xlsx"

    export_tracking_csv(csv_path, [])
    export_tracking_xlsx(xlsx_path, [])

    assert _read_csv(csv_path) == []
    workbook = load_workbook(xlsx_path)
    assert [cell.value for cell in workbook["tracking_data"][1]] == TRACKING_COLUMNS


def _state(
    *,
    status: TrackingStatus,
    metric: MetricEstimate | None,
) -> TrackedState:
    return TrackedState(
        frame_index=3,
        timestamp_s=0.3,
        center=Point2D(20, 30),
        bbox=BoundingBox(15, 25, 10, 10),
        radius_px=5,
        confidence=0.8,
        status=status,
        metric=metric,
    )


def _read_csv(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))

