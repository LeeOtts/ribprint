"""Loading scans and keeping patient details out of everything we write.

Volumes are returned as numpy arrays in (z, y, x) order, reoriented to LPS:
  x grows toward the patient's Left, y toward Posterior, z toward Superior (head).
Spacing is (z, y, x) in millimetres.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# DICOM tags that identify a person or place. We never copy these into outputs,
# and `anonymize_dicom_folder` blanks them when making a shareable copy.
PHI_KEYWORDS = [
    "PatientName", "PatientID", "PatientBirthDate", "PatientBirthTime",
    "PatientAddress", "PatientTelephoneNumbers", "OtherPatientIDs",
    "OtherPatientNames", "PatientMotherBirthName", "MilitaryRank",
    "EthnicGroup", "ReferringPhysicianName", "PerformingPhysicianName",
    "OperatorsName", "PhysiciansOfRecord", "InstitutionName",
    "InstitutionAddress", "InstitutionalDepartmentName", "StationName",
    "AccessionNumber", "StudyID", "RequestingPhysician",
    "MedicalRecordLocator", "IssuerOfPatientID", "DeviceSerialNumber",
]


@dataclass
class Scan:
    hu: np.ndarray                 # float32 Hounsfield units (CT) or raw intensity (MRI)
    spacing: tuple                 # (z, y, x) mm
    origin: tuple                  # LPS mm of voxel (0,0,0), (x, y, z) order as ITK gives
    modality: str = "CT"
    description: str = ""
    phi_found: list = field(default_factory=list)  # names of PHI tags that were present (values never kept)

    @property
    def shape_mm(self):
        return tuple(round(n * s, 1) for n, s in zip(self.hu.shape, self.spacing))


# Single-file 3D scans (often shared online or made by 3D Slicer): NRRD, NIfTI, MetaImage.
VOLUME_EXTS = (".nrrd", ".nhdr", ".nii", ".nii.gz", ".mha", ".mhd")
FILE_PREFIX = "file:"        # list_series marks a single-file scan this way in "uid"
# Header fields in those files that can name a person or place (e.g. copied from DICOM).
_PHI_META = ("patient", "0010|", "institution", "physician", "operator", "accession",
             "0008|0080", "0008|0081", "0008|0090", "0008|1050", "0008|1070", "0020|0010")


def is_volume_file(path) -> bool:
    name = str(path).lower()
    return os.path.isfile(path) and name.endswith(VOLUME_EXTS)


def _volume_entry(path: str) -> dict:
    r = sitk.ImageFileReader()
    r.SetFileName(str(path))
    r.ReadImageInformation()
    size, spacing = r.GetSize(), r.GetSpacing()
    return {"uid": FILE_PREFIX + str(path), "folder": os.path.dirname(str(path)), "file": str(path),
            "slices": int(size[2]) if len(size) > 2 else 1, "modality": "CT",
            "description": os.path.basename(str(path)),
            "slice_mm": round(float(spacing[2]), 2) if len(spacing) > 2 else 0.0}


def _phi_in_header(img: sitk.Image) -> list[str]:
    found = []
    for k in img.GetMetaDataKeys():
        if any(w in k.lower() for w in _PHI_META) and img.GetMetaData(k).strip():
            found.append(k)
    return found


def _pick_series(folder: str) -> tuple[str, list[str]]:
    """Return (series_uid, files) of the series to open in a folder tree: a plain CT
    series before sharpened lung or bone series and the like (see series_rank), then
    the one with the most slices."""
    import pydicom
    reader = sitk.ImageSeriesReader
    best, best_key = (None, []), None
    for root, _dirs, _files in os.walk(folder):
        for uid in reader.GetGDCMSeriesIDs(root) or []:
            files = reader.GetGDCMSeriesFileNames(root, uid)
            try:
                ds = pydicom.dcmread(files[0], stop_before_pixels=True)
                entry = {"modality": str(getattr(ds, "Modality", "")),
                         "description": str(getattr(ds, "SeriesDescription", ""))}
            except Exception:
                entry = {}
            key = (series_rank(entry), -len(files))
            if best_key is None or key < best_key:
                best, best_key = (uid, list(files)), key
    if not best[1]:
        raise FileNotFoundError(f"No DICOM series found under {folder}")
    return best


def list_series(folder: str) -> list[dict]:
    """List every scan in a folder tree (a scan CD often holds several DICOM series),
    including single-file scans (.nrrd, .nii.gz, .mha). `folder` may also be one such file."""
    import pydicom
    if is_volume_file(folder):
        return [_volume_entry(folder)]
    out = []
    for root, _dirs, files in os.walk(folder):
        for f in sorted(files):
            if f.lower().endswith(VOLUME_EXTS):
                try:
                    out.append(_volume_entry(os.path.join(root, f)))
                except Exception:
                    pass        # not a readable scan after all
        for uid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(root) or []:
            files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(root, uid)
            ds = pydicom.dcmread(files[0], stop_before_pixels=True)
            out.append({
                "uid": uid, "folder": root, "slices": len(files),
                "modality": str(getattr(ds, "Modality", "")),
                "description": str(getattr(ds, "SeriesDescription", "")),
                "slice_mm": float(getattr(ds, "SliceThickness", 0) or 0),
            })
    return sorted(out, key=lambda s: (series_rank(s), -s["slices"]))


# Series that suit bone and cartilage finding badly: sharpened lung or bone series are
# grainy, and the rest are not a plain stack of slices through the body.
_POOR_SERIES = re.compile(r"\b(LUNG|LUNGS|BONE|SHARP|MIP|MINIP|SCOUT|LOCALI[SZ]ER|TOPO\w*|SURVIEW|DOSE|SCREEN\w*)\b")


def series_rank(entry: dict) -> int:
    """0 for a series to open first (plain CT, soft-tissue filter), higher for ones to
    open only if nothing better is there: sharpened lung or bone series, scouts, dose
    reports and the like (judged from the series name), and non-CT scans."""
    rank = 0 if str(entry.get("modality", "CT")).upper() in ("CT", "") else 2
    if _POOR_SERIES.search(str(entry.get("description", "")).upper()):
        rank += 1
    return rank


def _read_watched(reader, progress):
    """reader.Execute(), telling progress(share 0..1) how far it is. If progress
    raises (the app's Stop button), reading is cut short and that error raised."""
    if progress is None:
        return reader.Execute()
    stop = []

    def tick():
        if stop:
            return
        try:
            progress(reader.GetProgress())
        except Exception as e:  # noqa: BLE001  (an exception can't cross into SimpleITK)
            stop.append(e)
            reader.Abort()
    reader.AddCommand(sitk.sitkProgressEvent, tick)
    try:
        img = reader.Execute()
    except RuntimeError:
        if stop:
            raise stop[0] from None
        raise
    if stop:
        raise stop[0]
    return img


def load_scan(path: str, series_uid: str | None = None, progress=None) -> Scan:
    """Load a DICOM folder (picks a series as _pick_series does unless one is named) or a NIfTI/NRRD/MHA file.
    series_uid may also name a single-file scan as list_series gives it ("file:<path>").
    progress(share 0..1), if given, hears how far reading has got."""
    import pydicom
    if series_uid and series_uid.startswith(FILE_PREFIX):
        path, series_uid = series_uid[len(FILE_PREFIX):], None
    p = Path(path)
    phi, modality, desc = [], "CT", ""
    if p.is_dir():
        if series_uid:
            files = None
            for root, _d, _f in os.walk(path):
                if series_uid in (sitk.ImageSeriesReader.GetGDCMSeriesIDs(root) or []):
                    files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(root, series_uid)
                    break
            if not files:
                raise FileNotFoundError(f"Series {series_uid} not found")
        else:
            _uid, files = _pick_series(path)
        ds = pydicom.dcmread(files[0], stop_before_pixels=True)
        phi = [k for k in PHI_KEYWORDS if str(getattr(ds, k, "") or "").strip()]
        modality = str(getattr(ds, "Modality", "CT")) or "CT"
        desc = str(getattr(ds, "SeriesDescription", ""))
        r = sitk.ImageSeriesReader()
        r.SetFileNames(files)
        img = _read_watched(r, progress)   # applies RescaleSlope/Intercept -> HU for CT
    else:
        r = sitk.ImageFileReader()
        r.SetFileName(str(p))
        img = _read_watched(r, progress)
        phi = _phi_in_header(img)
        desc = p.name
    img = sitk.DICOMOrient(img, "LPS")
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (z, y, x)
    sx, sy, sz = img.GetSpacing()
    return Scan(hu=arr, spacing=(sz, sy, sx), origin=img.GetOrigin(),
                modality=modality, description=desc, phi_found=phi)


def to_sitk(arr: np.ndarray, scan: Scan) -> sitk.Image:
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((scan.spacing[2], scan.spacing[1], scan.spacing[0]))
    img.SetOrigin(scan.origin)
    return img


def anonymize_volume_file(src: str, dst: str) -> str:
    """Write a copy of a single-file scan (.nrrd, .nii.gz, .mha) to folder `dst` with only
    the image and its size and position kept: every other header field is dropped.
    Returns the new file's path."""
    img = sitk.ReadImage(str(src))
    clean = sitk.GetImageFromArray(sitk.GetArrayFromImage(img))
    clean.SetSpacing(img.GetSpacing())
    clean.SetOrigin(img.GetOrigin())
    clean.SetDirection(img.GetDirection())
    os.makedirs(dst, exist_ok=True)
    out = os.path.join(dst, "scan_anonymous.nrrd")
    sitk.WriteImage(clean, out, useCompression=True)
    return out


def anonymize_dicom_folder(src: str, dst: str) -> int:
    """Copy a DICOM folder with identifying tags blanked, so a scan can be shared
    with whoever does the printing. Returns the number of files written."""
    import pydicom
    n = 0
    for root, _dirs, files in os.walk(src):
        for name in files:
            f = os.path.join(root, name)
            try:
                ds = pydicom.dcmread(f)
            except Exception:
                continue
            for k in PHI_KEYWORDS:
                if k in ds:
                    ds.data_element(k).value = "" if k != "PatientName" else "ANONYMOUS"
            ds.remove_private_tags()
            ds.PatientIdentityRemoved = "YES"
            os.makedirs(dst, exist_ok=True)
            ds.save_as(os.path.join(dst, f"slice_{n:05d}.dcm"))
            n += 1
    return n
