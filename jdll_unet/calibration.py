"""Acquisition measurements from the same reader and file signature as the image pixels."""
from jdll_roi.calibration import calibration_summary, measured_spacing as _measured_spacing, tiff_spacing


def measured_spacing(path):
    from .image_reading import current_read_session
    return _measured_spacing(path, read_tiff=lambda p: current_read_session().read(
        p, lambda handle, kind: tiff_spacing(handle) if kind == "TIFF" else (None,)*3, pixels=False))
