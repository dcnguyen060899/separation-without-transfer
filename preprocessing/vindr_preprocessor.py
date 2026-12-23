import ast
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

# NOTE, resize vs pad: each 912x1520 view is resized to 512x512 with LANCZOS, which changes its aspect
# ratio (0.60 -> 1.00). This follows the MammoWise paper (Sec. 3.2); the MammoWise code pads instead.
# replicating MammoWise's constants exactly
BIRADS_DESCRIPTIONS = {
    "0": "Incomplete - Additional imaging evaluation and/or comparison to prior mammograms (or other imaging tests) is needed.",
    "1": "Negative. Healthy Breast.",
    "2": "Benign (non-cancerous) finding",
    "3": "Probably benign finding. Follow-up in a short time frame is suggested",
    "4": "Suspicious abnormality. Biopsy should be considered",
    "5": "Highly suggestive of malignancy. Appropriate action should be taken",
    "6": "Known biopsy-proven malignancy. Appropriate action should be taken",
}

DENSITY_DESCRIPTIONS = {
    "A": "Almost all fatty tissue.",
    "B": "Scattered areas of dense glandular and fibrous tissue (seen as white areas on the mammogram).",
    "C": "Heterogeneously Dense. More of the breast is made of dense glandular and fibrous tissue. This can make it hard to see small masses in or around the dense tissue, which also appear as white areas.",
    "D": "Extremely Dense. Hard to see masses or other findings that may appear as white areas on the mammogram.",
}

REQUIRED_VIEWS = [("L", "CC"), ("L", "MLO"), ("R", "CC"), ("R", "MLO")]

LATERALITY_FULL = {"R": "right", "L": "left"}
VIEW_FULL = {"CC": "cranio-caudal (CC)", "MLO": "medio-lateral oblique (MLO)"}


class VinDrPreprocessor:
    """Replicates MammoWise preprocessNmerge_vindr.py as a reusable OOP class.

    MammoWise hardcodes paths in config.py and uses a flat main() function.
    This class takes paths as constructor arguments so it can be instantiated
    with different datasets/splits without touching any config file.
    """

    def __init__(
        self,
        breast_csv: str,
        finding_csv: str,
        images_dir: str,
        output_images_dir: str,
        output_reports_dir: str,
    ):
        self.breast_csv         = Path(breast_csv)
        self.finding_csv        = Path(finding_csv)
        self.images_dir         = Path(images_dir)
        self.output_images_dir  = Path(output_images_dir)
        self.output_reports_dir = Path(output_reports_dir)

    # ------------------------------------------------------------------
    # Public entry point — replicates MammoWise's main()
    # ------------------------------------------------------------------

    def run(self) -> Dict[str, int]:
        """Loops all studies, merges 4 views, builds JSON report, saves outputs.

        Returns a summary dict: {written, skipped_incomplete, skipped_error}
        """
        self.output_images_dir.mkdir(parents=True, exist_ok=True)
        self.output_reports_dir.mkdir(parents=True, exist_ok=True)

        breast_df  = pd.read_csv(self.breast_csv)
        finding_df = pd.read_csv(self.finding_csv)

        # build a global stem → path index once (recursive, same as MammoWise)
        png_index = self._index_pngs()
        print(f"Indexed {len(png_index)} PNGs under {self.images_dir}")

        studies = list(breast_df.groupby("study_id"))
        print(f"Found {len(studies)} studies")

        written = skipped_incomplete = skipped_error = 0

        for study_id, study_rows in tqdm(studies, desc="preprocessing"):

            # map (laterality, view) → image path for this study
            paths_by_view = self._resolve_view_paths(study_rows, png_index)

            # skip if any of the 4 required views is missing
            if any(k not in paths_by_view for k in REQUIRED_VIEWS):
                skipped_incomplete += 1
                continue

            merged_img_path = self.output_images_dir / f"{study_id}.png"

            try:
                self._merge_four_views(paths_by_view, merged_img_path)
            except Exception as e:
                print(f"Warning: merge failed for {study_id}: {e}")
                skipped_error += 1
                continue

            # finding rows for this study
            finding_rows = finding_df[finding_df["study_id"] == study_id]
            report = self._build_report(study_id, study_rows, finding_rows, merged_img_path)

            out_path = self.output_reports_dir / f"{study_id}.json"
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)

            written += 1

        print(f"Done — written: {written}, skipped incomplete views: {skipped_incomplete}, errors: {skipped_error}")
        return {"written": written, "skipped_incomplete": skipped_incomplete, "skipped_error": skipped_error}

    # ------------------------------------------------------------------
    # _index_pngs — replicates MammoWise's index_all_pngs()
    # ------------------------------------------------------------------

    def _index_pngs(self) -> Dict[str, Path]:
        """Recursively walks images_dir and builds {stem → path} dict.

        MammoWise needs to find images by image_id (no extension).
        Our folder structure is {study_id}/{image_id}.png — rglob finds all.
        """
        index: Dict[str, Path] = {}
        for p in self.images_dir.rglob("*.png"):
            if p.is_file() and p.stem not in index:
                index[p.stem] = p
        return index

    # ------------------------------------------------------------------
    # _resolve_view_paths — maps (lat, view) → Path for one study
    # ------------------------------------------------------------------

    def _resolve_view_paths(
        self,
        study_rows: pd.DataFrame,
        png_index: Dict[str, Path],
    ) -> Dict[Tuple[str, str], Path]:
        """For each row in the study, normalize laterality+view and look up PNG."""
        paths_by_view: Dict[Tuple[str, str], Path] = {}
        for _, row in study_rows.iterrows():
            lat  = self._normalize_lat(row.get("laterality"))
            view = self._normalize_view(row.get("view_position"))
            img_stem = Path(str(row.get("image_id", "")).strip()).stem

            if (lat, view) not in paths_by_view:
                p = png_index.get(img_stem)
                if p is not None:
                    paths_by_view[(lat, view)] = p
        return paths_by_view

    # ------------------------------------------------------------------
    # _merge_four_views — replicates MammoWise's merge_four_views() exactly
    # ------------------------------------------------------------------

    def _merge_four_views(
        self,
        paths_by_view: Dict[Tuple[str, str], Path],
        out_path: Path,
        view_size: int = 512,
    ) -> None:
        """Merges 4 views into 2×2 grid:
            row 0: L-CC | R-CC
            row 1: L-MLO | R-MLO

        Paper (Section 3.2): resize each view to 512×512 first, then merge
        → final composite is 1024×1024.
        MammoWise code only pads (no resize) — we follow the paper here.
        """
        imgs = {}
        for k in REQUIRED_VIEWS:
            img = Image.open(paths_by_view[k]).convert("L")
            # paper: resize each view to 512×512 before merging
            img = img.resize((view_size, view_size), Image.LANCZOS)
            imgs[k] = img

        merged = Image.new("L", (view_size * 2, view_size * 2), 0)
        merged.paste(imgs[("L", "CC")],  (0,         0))
        merged.paste(imgs[("R", "CC")],  (view_size, 0))
        merged.paste(imgs[("L", "MLO")], (0,         view_size))
        merged.paste(imgs[("R", "MLO")], (view_size, view_size))

        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.save(out_path)

    # ------------------------------------------------------------------
    # _build_report — replicates MammoWise's report dict exactly
    # ------------------------------------------------------------------

    def _build_report(
        self,
        study_id: str,
        study_rows: pd.DataFrame,
        finding_rows: pd.DataFrame,
        merged_img_path: Path,
    ) -> Dict:
        """Builds the JSON report from structured labels.

        This is the ground truth MedGemma is evaluated against
        (BERTScore, ROUGE-L, accuracy).
        """
        # density: first non-empty across views
        # birads: max across views (clinical caution — worst case wins)
        density_char   = ""
        birads_max_digit = ""

        for _, row in study_rows.iterrows():
            d = self._safe_last_alnum(row.get("breast_density"))
            b = self._safe_last_alnum(row.get("breast_birads"))
            if not density_char and d:
                density_char = d.upper()
            if b.isdigit():
                if not birads_max_digit or int(b) > int(birads_max_digit):
                    birads_max_digit = b

        density_text = self._format_density(density_char)
        birads_text  = self._format_birads(birads_max_digit)
        suspicion    = self._birads_to_suspicion(birads_max_digit)

        findings_sentence, mass, calc, asym = self._build_findings_sentence(finding_rows)

        return {
            "image_id":      merged_img_path.name,   # file name only: never store an absolute local path
            "study_id":      str(study_id),
            "dataset":       "vindr",
            "breast_density": density_text,
            "birads":        birads_text,
            "findings":      findings_sentence,
            "mass":          int(mass),
            "calcification": int(calc),
            "asymmetry":     int(asym),
            "suspicion":     suspicion,
        }

    # ------------------------------------------------------------------
    # _build_findings_sentence — replicates build_findings_sentence_and_flags()
    # ------------------------------------------------------------------

    def _build_findings_sentence(
        self,
        finding_rows: pd.DataFrame,
    ) -> Tuple[str, int, int, int]:
        """Aggregates finding categories per view into one human-readable sentence.

        Returns (sentence, mass_flag, calc_flag, asym_flag).
        MedGemma is evaluated against this sentence with BERTScore/ROUGE-L.
        """
        if finding_rows.empty:
            return "Healthy Breast. No Findings", 0, 0, 0

        mass = calc = asym = 0
        grouped: Dict[Tuple[str, str], Dict[str, int]] = {}
        all_no_finding = True

        for _, row in finding_rows.iterrows():
            lat  = self._normalize_lat(row.get("laterality", ""))
            view = self._normalize_view(row.get("view_position", ""))
            cats = self._parse_categories(row.get("finding_categories", "[]"))

            for cat in cats:
                cat_l = cat.lower().strip()
                if not cat_l:
                    continue
                if "mass" in cat_l:
                    mass = 1
                if "calcification" in cat_l:
                    calc = 1
                if "asymmetry" in cat_l:
                    asym = 1
                if cat_l != "no finding":
                    all_no_finding = False
                grouped.setdefault((lat, view), {}).setdefault(cat, 0)
                grouped[(lat, view)][cat] += 1

        if all_no_finding:
            return "Healthy Breast. No Findings", mass, calc, asym

        parts: List[str] = []
        for (lat, view), cat_counts in grouped.items():
            filtered = {c: n for c, n in cat_counts.items() if c.lower() != "no finding"}
            if not filtered:
                continue
            lat_full  = LATERALITY_FULL.get(lat, lat.lower())
            view_full = VIEW_FULL.get(view, view)
            if len(filtered) > 1:
                phrase = " and ".join(c.lower() for c in filtered)
                parts.append(f"{phrase} found in {lat_full} {view_full}")
            else:
                cat, cnt = next(iter(filtered.items()))
                phrase = cat.lower()
                parts.append(
                    f"{cnt} {phrase}s found in {lat_full} {view_full}"
                    if cnt > 1
                    else f"{phrase} found in {lat_full} {view_full}"
                )

        sentence = " and ".join(parts) if parts else "Healthy Breast. No Findings"
        return sentence, mass, calc, asym

    # ------------------------------------------------------------------
    # _birads_to_suspicion — replicates MammoWise's mapping exactly
    # ------------------------------------------------------------------

    def _birads_to_suspicion(self, birads_digit: str) -> str:
        """Maps BI-RADS digit to 3-class suspicion label for classification evaluation.
            1 → healthy
            2, 3 → benign
            4, 5, 0, 6 → suspicious
        """
        if birads_digit == "1":
            return "healthy"
        if birads_digit in {"2", "3"}:
            return "benign"
        return "suspicious"

    # ------------------------------------------------------------------
    # Private helpers — replicate MammoWise utility functions
    # ------------------------------------------------------------------

    def _safe_last_alnum(self, s: Any) -> str:
        """Extracts last alphanumeric char (e.g. 'Density C' → 'C', 'BI-RADS 4' → '4')."""
        if s is None or (isinstance(s, float) and pd.isna(s)):
            return ""
        for ch in reversed(str(s).strip()):
            if ch.isalnum():
                return ch
        return ""

    def _normalize_lat(self, x: Any) -> str:
        t = str(x).strip().upper() if x is not None else ""
        if t.startswith("L"):
            return "L"
        if t.startswith("R"):
            return "R"
        return t[:1]

    def _normalize_view(self, x: Any) -> str:
        t = str(x).strip().upper() if x is not None else ""
        if "MLO" in t:
            return "MLO"
        if "CC" in t:
            return "CC"
        return t

    def _parse_categories(self, raw: Any) -> List[str]:
        """Parses finding_categories which may be a stringified list like ['Mass', 'Asymmetry']."""
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            return []
        s = str(raw).strip()
        if not s:
            return []
        try:
            out = ast.literal_eval(s)
            if isinstance(out, list):
                return [str(x).strip() for x in out if str(x).strip()]
            return [str(out).strip()] if str(out).strip() else []
        except Exception:
            s2 = s.strip("[]").replace("'", "").replace('"', "")
            return [x.strip() for x in s2.split(",") if x.strip()]

    def _format_density(self, char: str) -> str:
        desc = DENSITY_DESCRIPTIONS.get(char, "")
        if char and desc:
            return f"Density {char} - {desc}"
        return f"Density {char}" if char else ""

    def _format_birads(self, digit: str) -> str:
        desc = BIRADS_DESCRIPTIONS.get(digit, "")
        if digit and desc:
            return f"BIRADS {digit} - {desc}"
        return f"BIRADS {digit}" if digit else "BIRADS unknown"
