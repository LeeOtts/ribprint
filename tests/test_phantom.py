"""End-to-end checks on fake chest CTs. Run:  python tests/test_phantom.py
(or `python -m pytest tests`). No real patient data is used."""
import os
import sys
import tempfile

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import make_phantom  # noqa: E402
from ribprint import mesh as meshlib, pipeline, scan_io, segment, viewer  # noqa: E402

SP = (make_phantom.SZ, make_phantom.SY, make_phantom.SX)


def holes_through(mask):
    """Number of tunnels (holes you could poke a pin through) in a 3D mask."""
    c = ndi.label(mask)[1]
    v = ndi.label(ndi.binary_fill_holes(mask) & ~mask)[1]
    return c + v - euler_number(mask, connectivity=3)


def scores(noise, defects, verbose):
    vol, truth = make_phantom.build(return_truth=True, defects=defects, noise_sd=noise)
    m = segment.segment(vol, SP)
    tb, tc, td, tk = (truth == 1) | (truth == 3), truth == 2, truth == 4, truth == 5
    b, c, d, k = m["bone"], m["cartilage"], m["discs"], m["calcium"]
    # The fake scan has 4 calcium spots loose inside cartilage (findable) and 2 fused
    # to bone (one at a rib tip, one at a disc edge), which the rule can't separate.
    tlab, tn = ndi.label(tk)
    near_true = ndi.binary_dilation(tk, iterations=2)
    klab, kn = ndi.label(k)
    r = {
        "bone_found": (b & tb).sum() / tb.sum(),
        "bone_holes": holes_through(b),
        "cart_dice": 2 * (c & tc).sum() / (c.sum() + tc.sum()),
        "discs": ndi.label(d)[1],
        "disc_precision": (d & td).sum() / max(d.sum(), 1),
        "calcium_found": sum(((tlab == i) & k).sum() > 0.5 * (tlab == i).sum() for i in range(1, tn + 1)),
        "calcium_false": sum(not ((klab == i) & near_true).any() for i in range(1, kn + 1)),
    }
    if verbose:
        print(f"noise {noise} HU, faint spots {defects}: " + ", ".join(
            f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
    return r


def test_normal_scan(verbose=False):
    r = scores(25, False, verbose)
    # The thin-wall step (for hollow front rib ends) can leave one tiny ring where a rib
    # of this simple fake meets its cartilage; on a real thin-slice scan it took the
    # rings through the front half of the bone from 93 down to 13.
    assert r["bone_found"] > 0.97 and r["bone_holes"] <= 2
    assert r["cart_dice"] > 0.75
    assert r["discs"] >= 9 and r["disc_precision"] > 0.9   # 9 discs have bone above and below
    assert r["calcium_found"] >= 4 and r["calcium_false"] == 0


def test_noisy_scan_has_no_holes(verbose=False):
    """The problem this tool was made for: scan noise punching holes through vertebrae and ribs."""
    r = scores(55, True, verbose)
    assert r["bone_found"] > 0.95
    assert r["bone_holes"] <= 2          # the old method left 23 here
    assert r["cart_dice"] > 0.6
    assert r["discs"] >= 8 and r["disc_precision"] > 0.85
    assert r["calcium_found"] >= 3 and r["calcium_false"] == 0


def test_files_and_privacy():
    import trimesh
    vol = make_phantom.build()
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "scan")
        make_phantom.write_dicom(vol, src)
        scan = scan_io.load_scan(src)
        assert "PatientName" in scan.phi_found
        out = os.path.join(tmp, "out")
        rep = pipeline.convert(src, out, region="whole", log=lambda *a: None)
        for name in ("bone", "cartilage", "calcium"):
            assert rep["parts"][name]["watertight"], name
        assert rep["calcium_spots_found"] >= 4
        assert rep["spinal_discs_found"] >= 9
        assert rep["warnings"] == [] and "shoulders_ml" in rep["left_out"]
        assert rep["print_3mf"]["parts"] == ["bone", "cartilage", "calcium"]
        # the one-colour file is one closed outside surface, the size the report says
        assert rep["single_colour"]["watertight"]
        assert all("not watertight" not in w for w in rep["print_warnings"])
        one = trimesh.load(os.path.join(out, "all_parts.stl"))
        assert one.is_watertight and one.is_winding_consistent
        assert np.allclose(one.extents, rep["single_colour"]["size_mm"], atol=0.051)
        assert set(rep["fixes_ml"]) == {"filled", "bridged", "joined", "sealed"} and rep["fixes_ml"]["filled"] > 0
        for f in os.listdir(out):
            data = open(os.path.join(out, f), "rb").read()
            if f.endswith(".3mf"):                      # zipped: check what's inside
                import zipfile
                with zipfile.ZipFile(os.path.join(out, f)) as z:
                    data = b"".join(z.read(n) for n in z.namelist())
            # (long, distinctive strings: short ones like "DOE" turn up by chance in binary data)
            assert b"DOE^JANE" not in data and b"FAKE12345" not in data and b"Fake Hospital" not in data
        anon = os.path.join(tmp, "anon")
        scan_io.anonymize_dicom_folder(src, anon)
        a = scan_io.load_scan(anon)
        assert a.phi_found == ["PatientName"]     # set to ANONYMOUS, everything else blank
        assert a.hu.shape == scan.hu.shape
        anonymize_hard_cases(src, os.path.join(tmp, "anon2"), scan.hu.shape)


def anonymize_hard_cases(src, anon, shape):
    """Patient details that hide in less obvious places on a real scan CD: dates, free
    text, nested sequences, the file header, overlays, the hospital's ID numbers (UIDs),
    the CD's DICOMDIR index and screenshots with the name burned into the picture."""
    import pydicom
    from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
    from pydicom.sequence import Sequence
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    first = pydicom.dcmread(os.path.join(src, sorted(os.listdir(src))[0]))
    secrets = [b"DOE^JANE", b"FAKE12345", b"Fake Hospital", b"20260122", b"HOSP_CT1", b"ACC998877",
               b"Dr Who", str(first.StudyInstanceUID).encode(), str(first.SeriesInstanceUID).encode()]
    for name in os.listdir(src):
        p = os.path.join(src, name)
        ds = pydicom.dcmread(p)
        secrets.append(str(ds.SOPInstanceUID).encode())
        ds.StudyDate, ds.ImageComments, ds.AccessionNumber = "20260122", "DOE^JANE follow-up", "ACC998877"
        ds.PatientAge, ds.PatientSex = "045Y", "F"
        ds.SeriesDescription = "LOW DOSE CHEST LUNG Dr Who"      # a real CT, not a dose report
        ds.file_meta.SourceApplicationEntityTitle = "HOSP_CT1"
        other = Dataset()
        other.PatientID = "FAKE12345"
        ds.OtherPatientIDsSequence = Sequence([other])
        nested = Dataset()
        nested.PatientName, nested.PatientID = "DOE^JANE", "FAKE12345"
        nested.StudyInstanceUID = first.StudyInstanceUID
        ds.ReferencedSeriesSequence = Sequence([nested])
        ds.add_new((0x6000, 0x3000), "OW", b"DOE^JANE overlay")   # text drawn over the image
        ds.save_as(p)

    def extra(fname, sop_class, **tags):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID = sop_class, generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = sop_class, meta.MediaStorageSOPInstanceUID
        ds.PatientName = "DOE^JANE"
        for k, v in tags.items():
            setattr(ds, k, v)
        ds.save_as(os.path.join(src, fname), enforce_file_format=True)

    def picture():
        return dict(Rows=1, Columns=1, BitsAllocated=8, BitsStored=8, HighBit=7, PixelRepresentation=0,
                    SamplesPerPixel=1, PhotometricInterpretation="MONOCHROME2", PixelData=b"\x00")
    record = Dataset()
    record.PatientName, record.PatientID = "DOE^JANE", "FAKE12345"
    extra("DICOMDIR", "1.2.840.10008.1.3.10", DirectoryRecordSequence=Sequence([record]))
    extra("SC_SCREEN", "1.2.840.10008.5.1.4.1.1.7", **picture())
    extra("CT_BURNED", "1.2.840.10008.5.1.4.1.1.2", BurnedInAnnotation="YES", **picture())
    extra("CT_DOSE", "1.2.840.10008.5.1.4.1.1.2", SeriesDescription="Dose Report", **picture())
    extra("SR_REPORT", "1.2.840.10008.5.1.4.1.1.88.22")
    with open(os.path.join(src, "AUTORUN.INF"), "w") as f:
        f.write("[autorun]\nopen=viewer.exe\n")

    info = {}
    assert scan_io.anonymize_dicom_folder(src, anon, info) == make_phantom.NZ
    assert info["skipped"] == {"index": 1, "screenshot": 3, "no_image": 1} and info["other_files"] == 1, info
    for name in os.listdir(anon):
        raw = open(os.path.join(anon, name), "rb").read()
        for secret in secrets:
            assert secret not in raw, (name, secret)
    a = scan_io.load_scan(anon)
    assert a.phi_found == ["PatientName"] and a.hu.shape == shape    # still one series, all slices
    assert a.description == "LOW DOSE CHEST LUNG"      # scan words kept: the lung-series warning still works
    ds = pydicom.dcmread(os.path.join(anon, sorted(os.listdir(anon))[0]))
    assert ds.ReferencedSeriesSequence[0].StudyInstanceUID == ds.StudyInstanceUID   # renumbered alike
    assert ds.file_meta.MediaStorageSOPInstanceUID == ds.SOPInstanceUID
    assert scan_io.safe_series_name("Smith^John 2026-01-26") == "CT"


def test_lifelike_scan(verbose=False):
    """A fake CT shaped like a normal adult rib cage (make_phantom_real.py)."""
    import make_phantom_real as R
    vol, truth = R.build(return_truth=True, noise_sd=25)
    m = segment.segment(vol, (R.SZ, R.SY, R.SX))
    tb, tc, td, tk = np.isin(truth, (1, 3)), truth == 2, truth == 4, truth == 5
    b, c, d, k = m["bone"], m["cartilage"], m["discs"], m["calcium"]
    tlab, tn = ndi.label(tk)
    klab, kn = ndi.label(k)
    near_true = ndi.binary_dilation(tk, iterations=2)
    r = {
        "bone_found": (b & tb).sum() / tb.sum(),
        "bone_holes": holes_through(b & ~ndi.binary_dilation(np.isin(truth, (3,)), iterations=3)),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "discs": ndi.label(d)[1],
        "calcium_found": sum(((tlab == i) & k).sum() > 0.5 * (tlab == i).sum() for i in range(1, tn + 1)),
        "calcium_false": sum(not ((klab == i) & near_true).any() for i in range(1, kn + 1)),
    }
    if verbose:
        print("lifelike scan: " + ", ".join(f"{a} {v:.2f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items()))
    assert r["bone_found"] > 0.9
    assert r["cart_found"] > 0.7 and r["cart_precision"] > 0.75
    assert r["discs"] >= 12          # of 13; thin ones that blur into the bone are found as dark layers
    assert r["calcium_found"] >= 5 and r["calcium_false"] == 0   # 6 loose spots; 2 fused to bone
    # cartilage is only looked for around the lungs: that must take in all of it
    z0, z1, x0, x1 = segment.rib_cage_limits(vol, m["body"], (R.SZ, R.SY, R.SX))
    zs, _ys, xs = np.nonzero(tc)
    assert z0 <= zs.min() and zs.max() < z1 and x0 <= xs.min() and xs.max() < x1


def test_real_scan_problems(verbose=False):
    """The lifelike fake CT with what made a real thin-slice scan hard (see
    make_phantom_real.py, real_problems=True): a breastbone and front rib ends with a
    wall one pixel thick around dark marrow, faint cartilage joined into one big piece
    with the liver right behind it, and discs closed off by bony rims. The version
    before this test was added found a fifth of that bone, marked the marrow inside
    it as cartilage, found 2 of 13 discs and marked 54 false calcium spots."""
    import make_phantom_real as R
    vol, truth = R.build(return_truth=True, noise_sd=20, real_problems=True)
    m = segment.segment(vol, (R.SZ, R.SY, R.SX))
    tb, tc, tk = np.isin(truth, (1, 3)), truth == 2, truth == 5
    b, c, d, k = m["bone"], m["cartilage"], m["discs"], m["calcium"]
    y_mm = (np.arange(R.NY) - R.NY / 2) * R.SY
    front_bone = tb & (y_mm < -40)[None, :, None]     # breastbone and the front ends of the ribs
    tlab, tn = ndi.label(tk)
    klab, kn = ndi.label(k)
    near_true = ndi.binary_dilation(tk, iterations=2)
    r = {
        "front_bone_found": (b & front_bone).sum() / front_bone.sum(),
        "front_bone_as_cartilage": (c & front_bone).sum() / front_bone.sum(),
        "bone_holes": holes_through(b & ~ndi.binary_dilation(truth == 3, iterations=3)),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "discs": ndi.label(d)[1],
        "calcium_found": sum(((tlab == i) & k).sum() > 0.5 * (tlab == i).sum() for i in range(1, tn + 1)),
        "calcium_false": sum(not ((klab == i) & near_true).any() for i in range(1, kn + 1)),
    }
    if verbose:
        print("real-scan problems: " + ", ".join(f"{a} {v:.2f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items()))
    assert r["front_bone_found"] > 0.9 and r["front_bone_as_cartilage"] < 0.05
    assert r["bone_holes"] <= 4
    assert r["cart_found"] > 0.7 and r["cart_precision"] > 0.7
    assert r["discs"] >= 12
    assert r["calcium_found"] >= 5 and r["calcium_false"] == 0


def test_thin_cartilage_and_hollow_rib_ends(verbose=False):
    """The lifelike fake CT with what a real thin-slice scan still got wrong after
    test_real_scan_problems passed (make_phantom_real.py, thin_problems=True): front rib
    ends whose last 12 mm is a faint wall around fatty marrow, open where the rib meets
    its cartilage, and a right 4th cartilage only 5 mm thick. The version before this
    test was added made 3% of the inside of those rib ends bone (they printed as open
    cups) and found none of the thin cartilage."""
    import make_phantom_real as R
    vol, truth = R.build(return_truth=True, noise_sd=12, thin_problems=True)
    m = segment.segment(vol, (R.SZ, R.SY, R.SX))
    b, c = m["bone"], m["cartilage"]
    tc, marrow, thin = np.isin(truth, (2, 6)), truth == 7, truth == 6
    lab, n = ndi.label(marrow)
    per_end = [((lab == i) & b).sum() / (lab == i).sum() for i in range(1, n + 1)]
    r = {
        "rib_end_inside_bone": (b & marrow).sum() / marrow.sum(),
        "worst_rib_end": min(per_end),
        "thin_cart_found": (c & thin).sum() / thin.sum(),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "bone_holes": holes_through(b & ~ndi.binary_dilation(truth == 3, iterations=3)),
        # the solid rib ends are the automatic fixes' work, and every voxel of it is marked,
        # so the app can show it and give the model as found without it
        "rib_end_marked_as_fix": (((m["fixes"] & segment.FIX_KIND) != 0) & marrow).sum() / marrow.sum(),
    }
    if verbose:
        print("thin cartilage, hollow rib ends: " + ", ".join(
            f"{a} {v:.2f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items()))
    assert r["rib_end_inside_bone"] > 0.8 and r["worst_rib_end"] > 0.7
    assert r["rib_end_marked_as_fix"] > 0.75
    assert r["thin_cart_found"] > 0.6
    assert r["cart_found"] > 0.8 and r["cart_precision"] > 0.75
    assert r["bone_holes"] <= 4


def test_shoulders_and_dye_left_out(verbose=False):
    """The model is the rib cage, spine and breastbone: shoulder blades and collar bones
    are left out (make_phantom_real.py, shoulders=True: joined to the breastbone at a
    joint, to each other at the shoulder, and the left blade to rib 5 by a thin link),
    and so is contrast dye in the bowel, along with the cartilage-bright bowel wall
    around it. Not a single rib voxel may go with them."""
    import make_phantom_real as R
    sp = (R.SZ, R.SY, R.SX)
    vol, truth = R.build(seed=1, noise_sd=18, return_truth=True, shoulders=True)
    m = segment.segment(vol, sp)
    kept = segment.segment(vol, sp, segment.Settings(keep_shoulders=True))
    b, c = m["bone"], m["cartilage"]
    rib, girdle, dye, tc = truth == 1, truth == 8, truth == 9, np.isin(truth, (2, 6))
    near_dye = ndi.binary_dilation(dye, iterations=4)
    r = {
        "rib_found": (b & rib).sum() / rib.sum(),
        "rib_found_keeping_shoulders": (kept["bone"] & rib).sum() / rib.sum(),
        "spine_found": (b & (truth == 3)).sum() / (truth == 3).sum(),
        "shoulders_left": (b & girdle).sum() / girdle.sum(),
        "shoulders_kept_when_asked": (kept["bone"] & girdle).sum() / girdle.sum(),
        "dye_left": (b & dye).sum() / dye.sum(),
        "cart_near_dye": int(((c | m["calcium"]) & near_dye).sum()),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "calcium_spots": ndi.label(m["calcium"])[1],
    }
    if verbose:
        print("shoulders and dye: " + ", ".join(f"{a} {v:.3f}" if isinstance(v, float) else f"{a} {v}" for a, v in r.items())
              + f", left out {m['left_out']}")
    assert r["rib_found"] > 0.93 and r["rib_found"] >= r["rib_found_keeping_shoulders"] - 0.002
    assert r["spine_found"] > 0.98
    assert r["shoulders_left"] < 0.05 and r["shoulders_kept_when_asked"] > 0.95
    assert r["dye_left"] == 0 and r["cart_near_dye"] == 0
    assert r["cart_found"] > 0.8 and r["cart_precision"] > 0.75
    assert r["calcium_spots"] == 6            # the dye in its bright rim must not pass for calcium
    assert m["left_out"]["shoulders_ml"] > 100 and m["left_out"]["dye_ml"] > 2
    assert m["warnings"] == []


def test_contrast_blood_left_out(verbose=False):
    """IV contrast dye makes the blood as bright as bone (a scan looking for clots in the
    lungs). The heart's chambers and the aorta must not print as bone, even where the
    aorta lies against the spine, and the heart's cartilage-bright muscle must not print
    as cartilage. Not a rib or vertebra may go with them (make_phantom_real.py,
    contrast=True)."""
    import make_phantom_real as R
    sp = (R.SZ, R.SY, R.SX)
    vol, truth = R.build(seed=2, noise_sd=18, return_truth=True, contrast=True)
    m = segment.segment(vol, sp)
    b, c = m["bone"], m["cartilage"]
    rib, spine, blood, tc = truth == 1, truth == 3, truth == 10, truth == 2
    r = {
        "blood_left": (b & blood).sum() / blood.sum(),
        "rib_found": (b & rib).sum() / rib.sum(),
        "spine_found": (b & spine).sum() / spine.sum(),
        "cart_found": (c & tc).sum() / tc.sum(),
        "cart_precision": (c & tc).sum() / c.sum(),
        "contrast_ml": m["left_out"]["contrast_ml"],
    }
    if verbose:
        print("contrast: " + ", ".join(f"{a} {v:.3f}" for a, v in r.items()))
    # the same chest without dye: nothing at all is taken for blood, and dye costs no bone
    plain = segment.segment(R.build(seed=2, noise_sd=18), sp)
    assert plain["left_out"]["contrast_ml"] == 0
    assert r["blood_left"] < 0.03
    assert r["rib_found"] > 0.92 and r["rib_found"] >= (plain["bone"] & rib).sum() / rib.sum() - 0.002
    assert r["spine_found"] > 0.98
    assert r["cart_found"] > 0.8 and r["cart_precision"] > 0.75


def test_warnings_and_series_choice():
    """Plain-words warnings for scans the rules don't suit, and which series opens first."""
    assert segment.scan_warnings(5.0, 150.0) == []
    assert len(segment.scan_warnings(14.0, 150.0)) == 1                   # grainy: a lung-filter series
    assert "LUNG" in segment.scan_warnings(5.0, 150.0, "7 LUNG 1.0")[0]
    assert "MIP" in segment.scan_warnings(5.0, 150.0, "603 CHEST MIP")[0]
    assert segment.scan_warnings(5.0, 150.0, "MIPMAP") == []
    assert len(segment.scan_warnings(14.0, 400.0, "7 LUNG 1.0")) == 2     # named lung, and far too much cartilage
    rank = [scan_io.series_rank({"modality": "CT", "description": d}) for d in
            ("2 SOFT TISSUE 0.6", "Body 1.0 B31f", "CHEST 1.25 STND", "7 LUNG 1.0", "Lungs 1.0 B70f",
             "Bone 2mm", "Topogram")]
    assert rank == [0, 0, 0, 1, 1, 1, 1]
    # the starting height: the chest from the lungs, or the whole scan when no lungs are seen
    lung = np.zeros((400, 4, 4), bool)
    assert segment.chest_range((lung, (100, 200)), 400, (2.0, 1.0, 1.0)) == (35, 220)
    assert segment.chest_range((None, None), 400, (2.0, 1.0, 1.0)) == (0, 400)


def test_joins_meet_flush(verbose=False):
    """Where a rib meets its cartilage the two surfaces share the face between them
    and the outside runs straight through: no rounded ends, groove, gap or overlap,
    and smoothing doesn't shrink either part."""
    sp = (0.8, 0.8, 0.8)
    z, y, x = np.mgrid[0:40, 0:40, 0:100].astype(float)
    r_vox = 6.0
    tube = ((z - 19.5) ** 2 + (y - 19.5) ** 2 <= r_vox ** 2) & (x >= 10) & (x < 90)
    bone, cart = tube & (x < 50), tube & (x >= 50)       # a straight rib turning into cartilage
    parts = meshlib.joined_meshes({"bone": bone, "cartilage": cart}, sp, 15,
                                  min_piece_ml={"bone": 0.1, "cartilage": 0.03})
    centre = 19.5 * 0.8

    def outside_radius(meshes, x0, x1):
        v = np.vstack([m.vertices for m in meshes])
        v = v[(v[:, 0] >= x0) & (v[:, 0] < x1)]
        dy, dz = v[:, 1] - centre, v[:, 2] - centre
        sector = ((np.arctan2(dz, dy) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
        best = np.zeros(36)
        np.maximum.at(best, sector, np.hypot(dy, dz))      # the outside in each direction
        return best.mean()
    join = 49.5 * 0.8
    at_join = outside_radius(parts.values(), join - 1.2, join + 1.2)
    away = (outside_radius([parts["bone"]], 16, 28) + outside_radius([parts["cartilage"]], 52, 64)) / 2
    vox_ml = float(np.prod(sp)) / 1000
    volume = {k: abs(m.volume) / 1000 / ((bone if k == "bone" else cart).sum() * vox_ml) for k, m in parts.items()}
    bone_pts = set(map(tuple, np.round(parts["bone"].vertices, 4)))
    shared = sum(tuple(p) in bone_pts for p in np.round(parts["cartilage"].vertices, 4))
    if verbose:
        print(f"joins: outside radius at the join {at_join:.2f} mm, away {away:.2f} mm, "
              f"volume kept {volume}, shared vertices {shared}")
    assert all(m.is_watertight for m in parts.values())
    assert at_join > 0.97 * away                 # the old way pinched in about 8% here
    assert all(abs(v - 1) < 0.03 for v in volume.values())   # the old way lost 12%
    assert shared > 50                           # one meeting face, used by both parts
    # the screen shading gets its own vertices on each side of a sharp edge
    import trimesh
    box = viewer.split_creases(trimesh.creation.box((10, 10, 10)))
    assert len(box.vertices) == 24 and len(box.faces) == 12
    ball = trimesh.creation.icosphere(3)
    assert len(viewer.split_creases(ball).vertices) == len(ball.vertices)


def test_slipping_rib_gaps(verbose=False):
    """Slipping rib: a rib-9 cartilage that has come apart (muscle in a ~6 mm gap) must
    stay apart, never be joined. Faint cartilage elsewhere is joined by default, and
    every join is listed; with joining off the same spots are listed as gaps left open
    and the cartilage isn't changed there."""
    vol, truth = make_phantom.build(return_truth=True, defects=True, slipping_rib=True)
    _cut, end_a, end_b = make_phantom.slipping_rib_cut()

    def vox(p):
        return (int(round(p[2] / make_phantom.SZ)), int(round(p[1] / make_phantom.SY + make_phantom.NY / 2)),
                int(round(p[0] / make_phantom.SX + make_phantom.NX / 2)))
    on = segment.segment(vol, SP)
    off = segment.segment(vol, SP, segment.Settings(join_cart_gaps=False))
    for m in (on, off):
        lab = ndi.label(m["cartilage"], np.ones((3, 3, 3)))[0]
        a, b = lab[vox(end_a)], lab[vox(end_b)]
        assert a > 0 and a != b, (a, b)            # found, and the two ends not joined
    joins = on["repairs"]["cartilage"]
    assert joins and off["repairs"]["cartilage"] == []
    assert [g["from_voxel"] for g in off["cartilage_gaps_open"]] == [g["from_voxel"] for g in joins]
    extra_off = (off["cartilage"] & ~on["cartilage"]).sum()
    assert extra_off < 0.01 * on["cartilage"].sum(), extra_off
    if verbose:
        print(f"slipping rib: ends apart; {len(joins)} faint spot(s) joined, or listed as open when joining is off")


def test_cartilage_joins_one_bone_only():
    """A loose cartilage piece between two ribs joins the nearer one only: joining
    it to both would tie two ribs together."""
    from ribprint import repair
    shape, sp = (30, 30, 80), (1.0, 1.0, 1.0)
    hu = np.full(shape, 90.0, np.float32)          # brighter than muscle all along
    bone = np.zeros(shape, bool)
    bone[10:20, 10:20, 2:12] = True                # rib A
    bone[10:20, 10:20, 60:75] = True               # rib B
    cart = np.zeros(shape, bool)
    cart[12:18, 12:18, 19:52] = True               # 7 mm from A, 8 mm from B
    out, joins = repair.bridge_gaps(cart, hu, sp, 12.0, 65.0, other=bone)
    assert len(joins) == 1 and joins[0]["to"] == "bone" and joins[0]["to_voxel"][2] < 15, joins
    assert out[:, :, 13:18].any() and not out[:, :, 53:59].any()      # joined to A only


if __name__ == "__main__":
    test_cartilage_joins_one_bone_only()
    test_slipping_rib_gaps(verbose=True)
    test_contrast_blood_left_out(verbose=True)
    test_joins_meet_flush(verbose=True)
    test_warnings_and_series_choice()
    test_shoulders_and_dye_left_out(verbose=True)
    test_thin_cartilage_and_hollow_rib_ends(verbose=True)
    test_real_scan_problems(verbose=True)
    test_lifelike_scan(verbose=True)
    test_normal_scan(verbose=True)
    test_noisy_scan_has_no_holes(verbose=True)
    test_files_and_privacy()
    print("All tests passed")
