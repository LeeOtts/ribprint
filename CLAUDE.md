# ribprint: notes for AI coding assistants and contributors

ribprint is a local-only, rule-based tool (no AI model weights) that turns chest and
abdomen CT scans into 3D-printable rib cage models. It reads DICOM folders or
`.nrrd`/`.nii`/`.nii.gz`/`.mha`/`.mhd` files and writes `print_model.3mf`, STLs,
`viewer.html` and `report.json`. Many users are patients, often with slipping rib
syndrome, looking at a model of their own body.

## Rules that come first
1. **Patient safety.** Never let the app mislead someone about their own model.
   - Never show partial, old or empty results as if they were final. A failed or empty
     step says so in plain words and clears the old model. It must not show a blank
     view marked "ready", or the last scan's model.
   - Never quietly lower model quality. If a fix would make a worse model on some
     scans, it needs a visible warning or it doesn't ship.
   - Features that only change the display (previews, markers, highlights) must not change
     the exported files. Prove it with a test (see the `peek` checks in `tests/test_app.py`).
   - Say plainly what a model can't show. A still CT can miss a rib that only slips when
     the body moves, and a normal-looking model doesn't rule slipping rib out.
2. **Privacy.** Scans never leave the computer. Nothing written by the app (outputs,
   export folder names, logs, the anonymized copy) may carry patient details. This
   repository is public:
   - No real scans, screenshots of real scans or patient details in code, tests, commits,
     issues or pull requests. Tests use synthetic phantoms only (`tests/make_phantom*.py`).
   - The anonymizer (`scan_io.anonymize_dicom_folder`) blanks names, dates and free text
     by value type everywhere, nested sequences included. It renumbers UIDs consistently,
     drops overlays, and leaves out files that can't be cleaned (DICOMDIR, screenshots,
     burned-in text, non-image files), and the app reports what it left out. Keep it
     that strict. Widen it rather than add a fixed list of tags.
   - The troubleshooting log (`tlog.py`) is shared on public issues. Every line goes
     through `tlog.scrub` (paths, user and computer names, e-mails, UIDs), and paths the
     user picks are registered with `tlog.private` before anything can log them. Never
     log DICOM values or free-text series names (use `scan_io.safe_series_name`).
     `test_troubleshooting_log_keeps_patient_details_out` must keep passing.
3. **Builds.** Windows, macOS and Linux builds must all pass on every push to main.

## Commands
- Converter and segmentation tests: `python tests/test_phantom.py`
- 3MF and browser-export tests (use Node.js when available): `python tests/test_threemf.py`
- Desktop engine tests: `python tests/test_app.py`
- Run the app from source: `python -m ribprint.app` (add `--browser` to skip pywebview)
- Command line: `python -m ribprint SCAN OUTPUT_FOLDER` (`--anonymize-to FOLDER` for a shareable copy)
- Package: `pyinstaller packaging/ribprint.spec --noconfirm`. The packaged app is checked
  with `--self-test REPORT` (and `--window-test REPORT` on Windows and macOS).
- Pinned versions: `packaging/constraints.txt` (Python 3.10+; CI uses 3.13).

## Architecture and things not to break
- **Coordinates:** `scan_io.py` returns volumes in LPS `(z, y, x)` order (+x patient left,
  +y posterior, +z head). `mesh.py` turns them into `(x, y, z)` mm for export.
- **Segmentation (`segment.py`):** keep `masked_smooth` (no blurring bone into
  cartilage), `ridge_strength`/`thin_walls` (one-voxel cortical walls at the sternum and
  front rib ends), `contrast_blood` (dye-filled heart and vessels left out), and the
  live `peek` view read-only, holding masks only through `weakref`.
- **Changing segmentation defaults:** synthetic phantoms aren't enough. Compare full,
  uncropped runs on real scans locally (never committed) before changing thresholds.
- **Vertebrae (`spine.py`):** joints are only drawn where a dark line between end plates
  is seen (`find_joints`); never invent one to make the spacing look regular. Where no
  disc shows, vertebrae stay joined and `_check_spacing` notes it. The spine is its own
  mesh part ("spine", same filament as bone), split at mesh time from the bone mask.
- **Mesh joins (`mesh.py`):** touching parts (bone, cartilage and discs) go through
  `joined_meshes`/`smooth_together` (shared vertices, windowed-sinc smoothing), so
  multi-colour 3MF parts meet flush without shrinking.
- **Quick preview (`app/session.py`):** `_halve` uses a majority vote but keeps thin
  parts and calcium, so ribs aren't fattened and thin walls don't vanish.
- **Window icon (`app/__main__.py`):** `window_icon()` stays Linux-only. Passing a
  `.png` icon to pywebview on Windows kills the app with no error.

## Slipping-rib domain notes
- The key area is the front lower costal cartilage (ribs 8 to 10): overlaps, detached
  tips, subluxations.
- Gaps work both ways. Joining cartilage across a gap (`repair.bridge_gaps`) can hide a
  real separation, and faint, thin cartilage the rules miss can make a healthy rib look
  detached. Don't add silent repairs. Record where they're made (`repairs`) and show them.
