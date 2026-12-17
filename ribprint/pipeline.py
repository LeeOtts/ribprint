"""One call from scan to print files. The desktop app (step 2) will call this.

Output files (all in millimetres, lined up with each other for multi-colour prints):
  bone.stl        ribs, spine, breastbone (shoulder blades, collar bones and arms left out) -> ivory
  cartilage.stl   costal cartilage AND spinal discs, printed in the same material     -> translucent yellow
  calcium.stl     calcium buildup found inside cartilage or discs                      -> red
  all_parts.stl   everything together, for a one-colour print
  print_model.3mf all of the above in one file, as separate named, coloured parts lined up in
                  place: open it in Bambu Studio / OrcaSlicer / PrusaSlicer / Cura and give each
                  part its own filament
  viewer.html     one-file 3D viewer to share: turn, zoom, hide parts, download the 3MF or STLs
  report.json     what was found, what was repaired, and places worth checking by hand
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict

import numpy as np
from scipy import ndimage as ndi

from . import mesh as meshlib, scan_io, segment as seg


def estimate_noise(hu: np.ndarray, body: np.ndarray, spacing) -> float:
    """Rough CT noise level in HU (see segment.estimate_noise)."""
    return seg.estimate_noise(hu, body, spacing)


def convert(scan_path: str, out_dir: str, region: str = "chest",
            z_range_mm: tuple | None = None, settings: seg.Settings | None = None,
            seeds_vox: list | None = None,
            scale: float = 1.0, smooth_iters: int = 15, make_viewer: bool = True,
            viewer_title: str = "3D model from CT scan", log=print) -> dict:
    """region: 'chest' (the rib cage height, with the spine beside it: the whole scan for
    a chest CT, just the chest on a whole-body scan), 'whole' (everything scanned) or
    'lower-ribs' (a height band around ribs 8-12, with the spine at that height).
    z_range_mm: (bottom, top) in mm from the first slice, overrides the region."""
    settings = settings or seg.Settings()
    scan = scan_io.load_scan(scan_path)
    log(f"Loaded {scan.modality} scan: {scan.hu.shape[0]} slices, {scan.shape_mm} mm")
    if scan.phi_found:
        log(f"Patient details found in the scan ({len(scan.phi_found)} fields). "
            "They are not copied into any output file.")
    if scan.modality not in ("CT", ""):
        log("Warning: automatic bone/cartilage finding is tuned for CT. MRI support comes later.")

    body = seg.body_mask(scan.hu)
    noise = estimate_noise(scan.hu, body, scan.spacing)
    log(f"Scan noise: about {noise:.0f} HU" + ("  (noisy scan: holes are repaired automatically, "
                                               "but check the cartilage)" if noise > 40 else ""))

    n = scan.hu.shape[0]
    if z_range_mm:
        z_range = (int(z_range_mm[0] / scan.spacing[0]), int(z_range_mm[1] / scan.spacing[0]) + 1)
    elif region == "lower-ribs":
        z_range = seg.lower_ribs_range(scan.hu, body, scan.spacing)
    elif region == "chest":
        z_range = seg.chest_range(seg.find_lungs(scan.hu, body, scan.spacing), n, scan.spacing)
        if z_range == (0, n):
            z_range = None
        else:
            log(f"Keeping the chest: {z_range[0] * scan.spacing[0]:.0f}-{z_range[1] * scan.spacing[0]:.0f} mm "
                f"of the scan's {n * scan.spacing[0]:.0f} mm (use --region whole for all of it)")
    else:
        z_range = None

    if z_range:
        log(f"Keeping slices {z_range[0]}-{z_range[1]} "
            f"({z_range[0]*scan.spacing[0]:.0f}-{z_range[1]*scan.spacing[0]:.0f} mm from bottom)")
    masks = seg.segment(scan.hu, scan.spacing, settings, z_range, seeds_vox, log=log,
                        description=scan.description)

    n_discs = int(ndi.label(masks["discs"])[1])
    n_calc = int(ndi.label(masks["calcium"])[1])
    calc_ml = float(masks["calcium"].sum() * np.prod(scan.spacing) / 1000)
    soft = masks["cartilage"] | masks["discs"]
    # bone and cartilage are made together so they meet flush at every join
    parts = meshlib.joined_meshes({"bone": masks["bone"], "cartilage": soft}, scan.spacing, smooth_iters,
                                  min_piece_ml={"bone": 0.1, "cartilage": 0.03})
    # calcium spots are tiny: keep every piece, and smooth gently so they keep their shape
    parts["calcium"] = meshlib.mask_to_mesh(masks["calcium"], scan.spacing, min(smooth_iters, 5),
                                            min_piece_ml=0.0)
    placed = meshlib.place_for_printing(parts, scale)

    os.makedirs(out_dir, exist_ok=True)
    report = {
        "method": "threshold", "scale": scale,
        "noise_hu": round(noise, 1),
        "spinal_discs_found": n_discs,
        "calcium_spots_found": n_calc, "calcium_ml": round(calc_ml, 2),
        "gaps_repaired": {k: len(v) for k, v in masks["repairs"].items()},
        # places to check against the slices: a join can hide a real separation, and an
        # open gap can be faint cartilage the rules missed (voxel numbers are z, y, x)
        "cartilage_joins": masks["repairs"]["cartilage"],
        "cartilage_gaps_open": masks.get("cartilage_gaps_open", []),
        "loose_cartilage_to_check": masks["loose_cartilage"],
        "left_out": masks.get("left_out", {}), "warnings": masks.get("warnings", []),
        "slices_kept": list(z_range) if z_range else [0, n],
        "settings": asdict(settings), "parts": {},
    }
    log(f"Spinal discs found: {n_discs} (saved with the cartilage, same material)")
    log(f"Calcium spots found: {n_calc} ({calc_ml:.2f} ml)" + ("  -> calcium.stl" if n_calc else ""))
    for name, m in placed.items():
        path = os.path.join(out_dir, f"{name}.stl")
        m.export(path)
        report["parts"][name] = {"file": os.path.basename(path), **meshlib.mesh_report(m)}
        log(f"Saved {name}.stl: {report['parts'][name]}")
    if len(placed) > 1:
        import trimesh
        trimesh.util.concatenate(list(placed.values())).export(os.path.join(out_dir, "all_parts.stl"))
    from . import threemf
    if threemf.usable(placed):
        report["print_3mf"] = {"file": "print_model.3mf",
                               "parts": threemf.save_3mf(placed, os.path.join(out_dir, "print_model.3mf"),
                                                         viewer_title)}
        log("Saved print_model.3mf: bone, cartilage and calcium as separate parts, one filament each")
    if make_viewer and placed:
        from . import viewer
        note = (f"{n_discs} spinal discs and {n_calc} calcium spot(s) found. Suggested print colours: "
                "bone ivory, cartilage and discs translucent yellow, calcium red.")
        report["viewer_faces"] = viewer.build_viewer(placed, os.path.join(out_dir, "viewer.html"),
                                                     title=viewer_title, note=note)
        log("Saved viewer.html: open it in any browser to turn the model around")
    if masks["loose_cartilage"]:
        log(f"{len(masks['loose_cartilage'])} cartilage piece(s) don't touch bone: worth a look "
            "(listed in report.json)")
    with open(os.path.join(out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=2, default=float)
    return report
