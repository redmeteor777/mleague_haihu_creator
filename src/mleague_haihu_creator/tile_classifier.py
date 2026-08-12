from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class TilePrediction:
    code: int
    score: float


def template_file_codes() -> dict[str, int]:
    values = {f"man_{rank}.png": 10 + rank for rank in range(1, 10)}
    values.update({f"pin_{rank}.png": 20 + rank for rank in range(1, 10)})
    values.update({f"sou_{rank}.png": 30 + rank for rank in range(1, 10)})
    values.update({f"honor_{rank}.png": 40 + rank for rank in range(1, 8)})
    values.update(
        {
            "man_5_red.png": 51,
            "pin_5_red.png": 52,
            "sou_5_red.png": 53,
        }
    )
    return values


def _face_feature(rgb: np.ndarray) -> np.ndarray:
    rgb = _normalized_face_rgb(rgb)
    resized = cv2.resize(rgb, (48, 72), interpolation=cv2.INTER_AREA)
    value = resized.astype(np.float32) / 255.0
    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    darkness = 1.0 - gray
    red = np.maximum(0.0, value[:, :, 0] - np.maximum(value[:, :, 1], value[:, :, 2]))
    green = np.maximum(0.0, value[:, :, 1] - np.maximum(value[:, :, 0], value[:, :, 2]))
    blue = np.maximum(0.0, value[:, :, 2] - np.maximum(value[:, :, 0], value[:, :, 1]))
    feature = np.stack([darkness, red * 2.0, green * 2.0, blue * 2.0], axis=0)
    feature[0] = np.maximum(0.0, feature[0] - 0.16)
    return feature


def _normalized_face_rgb(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    light = (hsv[:, :, 2] >= 130) & (hsv[:, :, 1] <= 125)
    row_fraction = np.mean(light, axis=1)
    rows = np.flatnonzero(row_fraction >= 0.25)
    if len(rows) >= 8:
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        rgb = rgb[top:bottom]
    return rgb


def _glyph_feature(rgb: np.ndarray) -> np.ndarray:
    rgb = _normalized_face_rgb(rgb)
    value = rgb.astype(np.float32) / 255.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    darkness = np.maximum(0.0, 1.0 - gray - 0.12)
    red = np.maximum(0.0, value[:, :, 0] - np.maximum(value[:, :, 1], value[:, :, 2]))
    green = np.maximum(0.0, value[:, :, 1] - np.maximum(value[:, :, 0], value[:, :, 2]))
    return np.stack([darkness, red * 1.6, green * 1.6], axis=2)


class TileGlyphTemplateClassifier:
    """Locate rendered glyphs inside imperfect broadcast tile crops."""

    def __init__(self, template_dir: str | Path) -> None:
        root = Path(template_dir)
        templates: dict[int, np.ndarray | None] = {}
        for filename, code in template_file_codes().items():
            path = root / filename
            if not path.exists() and filename == "man_5_red.png":
                path = root / "man_5.png"
            if not path.exists():
                raise FileNotFoundError(path)
            with Image.open(path) as image:
                feature = _glyph_feature(np.asarray(image.convert("RGB")))
            if code == 45:
                templates[code] = None
                continue
            foreground = np.max(feature, axis=2) >= 0.14
            rows, columns = np.nonzero(foreground)
            if not len(rows):
                templates[code] = None
                continue
            padding = 2
            top = max(0, int(rows.min()) - padding)
            bottom = min(feature.shape[0], int(rows.max()) + padding + 1)
            left = max(0, int(columns.min()) - padding)
            right = min(feature.shape[1], int(columns.max()) + padding + 1)
            templates[code] = feature[top:bottom, left:right]
        self.templates = templates

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        query = _glyph_feature(rgb)
        query_ink = float(np.mean(np.max(query, axis=2) >= 0.14))
        scored: list[TilePrediction] = []
        for code, template in self.templates.items():
            if template is None:
                # White dragon: score the central face, tolerating narrow
                # neighbour fragments at either crop edge.
                central = query[:, round(query.shape[1] * 0.2) : round(query.shape[1] * 0.8)]
                central_ink = float(np.mean(np.max(central, axis=2) >= 0.14))
                scored.append(TilePrediction(code=code, score=min(1.0, central_ink * 12.0)))
                continue
            best_similarity = -1.0
            for scale in np.linspace(0.25, 1.65, 29):
                target_width = max(3, round(template.shape[1] * scale))
                target_height = max(3, round(template.shape[0] * scale))
                if target_width > query.shape[1] or target_height > query.shape[0]:
                    continue
                resized = cv2.resize(
                    template,
                    (target_width, target_height),
                    interpolation=cv2.INTER_LINEAR,
                )
                matches = cv2.matchTemplate(query, resized, cv2.TM_CCOEFF_NORMED)
                if matches.size:
                    best_similarity = max(best_similarity, float(np.max(matches)))
            # Very sparse query crops should not win merely through a tiny
            # accidental correlation.
            reliability = min(1.0, query_ink * 12.0)
            similarity = best_similarity * reliability
            scored.append(TilePrediction(code=code, score=1.0 - similarity))
        return sorted(scored, key=lambda value: value.score)[:limit]


def _normalized_glyph(rgb: np.ndarray) -> np.ndarray | None:
    feature = _glyph_feature(rgb)
    foreground = np.max(feature, axis=2) >= 0.16
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        foreground.astype(np.uint8), connectivity=8
    )
    kept = np.zeros_like(foreground)
    for label in range(1, count):
        x, _, width, _, area = stats[label]
        if area < 4:
            continue
        # Narrow fragments touching a crop edge usually belong to a neighbour.
        if (x == 0 or x + width == feature.shape[1]) and width < feature.shape[1] * 0.20:
            continue
        kept |= labels == label
    rows, columns = np.nonzero(kept)
    if not len(rows):
        return None
    top, bottom = int(rows.min()), int(rows.max()) + 1
    left, right = int(columns.min()), int(columns.max()) + 1
    glyph = feature[top:bottom, left:right]
    return cv2.resize(glyph, (56, 72), interpolation=cv2.INTER_AREA)


class TileNormalizedGlyphClassifier:
    """Compare complete normalized glyph extents instead of local fragments."""

    def __init__(self, template_dir: str | Path) -> None:
        root = Path(template_dir)
        templates: dict[int, np.ndarray | None] = {}
        for filename, code in template_file_codes().items():
            path = root / filename
            if not path.exists() and filename == "man_5_red.png":
                path = root / "man_5.png"
            if not path.exists():
                raise FileNotFoundError(path)
            with Image.open(path) as image:
                templates[code] = None if code == 45 else _normalized_glyph(
                    np.asarray(image.convert("RGB"))
                )
        self.templates = templates
        variant_codes: list[int] = []
        variant_vectors: list[np.ndarray] = []
        for code, template in templates.items():
            if template is None:
                continue
            for vertical in range(-5, 6, 2):
                for horizontal in range(-5, 6, 2):
                    shifted = np.roll(template, (vertical, horizontal), axis=(0, 1))
                    variant_codes.append(code)
                    variant_vectors.append(shifted.reshape(-1))
        self._variant_codes = np.asarray(variant_codes, dtype=np.int16)
        self._variant_matrix = np.ascontiguousarray(
            np.stack(variant_vectors).astype(np.float32)
        )
        self._variant_norms = np.linalg.norm(self._variant_matrix, axis=1)

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        glyph = _normalized_glyph(rgb)
        if glyph is None:
            return [TilePrediction(code=45, score=0.0)]
        left = np.ascontiguousarray(glyph.reshape(-1), dtype=np.float32)
        left_norm = float(np.linalg.norm(left))
        denominator = self._variant_norms * left_norm
        similarities = np.divide(
            self._variant_matrix @ left,
            denominator,
            out=np.zeros_like(denominator),
            where=denominator > 0,
        )
        best_by_code: dict[int, float] = {}
        for code, similarity in zip(
            self._variant_codes, similarities, strict=True
        ):
            value = float(similarity)
            key = int(code)
            if value > best_by_code.get(key, -1.0):
                best_by_code[key] = value
        scored = [
            TilePrediction(code=code, score=1.0 - similarity)
            for code, similarity in best_by_code.items()
        ]
        scored.append(TilePrediction(code=45, score=1.0))
        return sorted(scored, key=lambda value: value.score)[:limit]


class TileTemplateClassifier:
    def __init__(self, template_dir: str | Path) -> None:
        root = Path(template_dir)
        templates: dict[int, np.ndarray] = {}
        for filename, code in template_file_codes().items():
            path = root / filename
            if not path.exists() and filename == "man_5_red.png":
                # The current analyzer asset set has no separate red-five-man
                # rendering. Keep the class in the candidate space; color and
                # physical tile-count constraints must disambiguate it later.
                path = root / "man_5.png"
            if not path.exists():
                raise FileNotFoundError(path)
            with Image.open(path) as image:
                templates[code] = _face_feature(np.asarray(image.convert("RGB")))
        self.templates = templates

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        feature = _face_feature(rgb)
        scored: list[TilePrediction] = []
        for code, template in self.templates.items():
            best = float("inf")
            for vertical in range(-12, 13, 4):
                for horizontal in range(-6, 7, 3):
                    shifted = np.roll(feature, (vertical, horizontal), axis=(1, 2))
                    if vertical > 0:
                        shifted[:, :vertical, :] = 0
                    elif vertical < 0:
                        shifted[:, vertical:, :] = 0
                    if horizontal > 0:
                        shifted[:, :, :horizontal] = 0
                    elif horizontal < 0:
                        shifted[:, :, horizontal:] = 0
                    left = shifted.reshape(-1)
                    right = template.reshape(-1)
                    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
                    similarity = (
                        float(np.dot(left, right) / denominator) if denominator else 0.0
                    )
                    distance = 1.0 - similarity
                    best = min(best, distance)
            scored.append(TilePrediction(code=code, score=best))
        return sorted(scored, key=lambda value: value.score)[:limit]


class TileEmbeddingClassifier:
    def __init__(self, template_dir: str | Path) -> None:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        self._torch = torch
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval()
        self.transform = weights.transforms()

        images = []
        codes = []
        root = Path(template_dir)
        for filename, code in template_file_codes().items():
            path = root / filename
            if not path.exists() and filename == "man_5_red.png":
                path = root / "man_5.png"
            with Image.open(path) as image:
                face = _normalized_face_rgb(np.asarray(image.convert("RGB")))
            images.append(self.transform(Image.fromarray(face)))
            codes.append(code)
        with torch.inference_mode():
            vectors = self.model(torch.stack(images))
            self.template_vectors = torch.nn.functional.normalize(vectors, dim=1)
        self.codes = codes

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        torch = self._torch
        face = _normalized_face_rgb(rgb)
        tensor = self.transform(Image.fromarray(face)).unsqueeze(0)
        with torch.inference_mode():
            vector = torch.nn.functional.normalize(self.model(tensor), dim=1)
            similarities = (vector @ self.template_vectors.T)[0]
        indexes = torch.argsort(similarities, descending=True)[:limit].tolist()
        return [
            TilePrediction(code=self.codes[index], score=1.0 - float(similarities[index]))
            for index in indexes
        ]


class TileExemplarClassifier:
    def __init__(self, calibration_dir: str | Path) -> None:
        import json
        import torch
        from torchvision.models import ResNet18_Weights, resnet18

        self._torch = torch
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        self.model = model.eval()
        self.transform = weights.transforms()
        images = []
        codes = []
        for manifest_path in Path(calibration_dir).rglob("manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("artifactType") != "reference_assisted_tile_calibration":
                continue
            if manifest.get("productionInputEligible") is not False:
                raise ValueError("reference-assisted calibration must not be production input")
            if manifest.get("positionLabelsVerified") is not True:
                raise ValueError(
                    "reference-assisted calibration requires verified positional labels"
                )
            for value in manifest["tiles"]:
                with Image.open(manifest_path.parent / value["image"]) as image:
                    face = _normalized_face_rgb(np.asarray(image.convert("RGB")))
                images.append(self.transform(Image.fromarray(face)))
                codes.append(int(value["tileCode"]))
        if not images:
            raise ValueError("calibration directory contains no tile exemplars")
        with torch.inference_mode():
            vectors = self.model(torch.stack(images))
            self.vectors = torch.nn.functional.normalize(vectors, dim=1)
        self.codes = codes

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        torch = self._torch
        face = _normalized_face_rgb(rgb)
        tensor = self.transform(Image.fromarray(face)).unsqueeze(0)
        with torch.inference_mode():
            vector = torch.nn.functional.normalize(self.model(tensor), dim=1)
            similarities = (vector @ self.vectors.T)[0]
        by_code: dict[int, float] = {}
        for index, code in enumerate(self.codes):
            by_code[code] = max(by_code.get(code, -1.0), float(similarities[index]))
        values = sorted(by_code.items(), key=lambda value: value[1], reverse=True)[:limit]
        return [
            TilePrediction(code=code, score=1.0 - similarity)
            for code, similarity in values
        ]


class TilePixelExemplarClassifier:
    """Compare broadcast tile patches with labelled patches from other frames."""

    def __init__(self, calibration_dir: str | Path) -> None:
        import json

        by_code: dict[int, list[np.ndarray]] = {}
        for manifest_path in Path(calibration_dir).rglob("manifest.json"):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("artifactType") != "reference_assisted_tile_calibration":
                continue
            if manifest.get("productionInputEligible") is not False:
                raise ValueError("reference-assisted calibration must not be production input")
            if manifest.get("positionLabelsVerified") is not True:
                raise ValueError(
                    "reference-assisted calibration requires verified positional labels"
                )
            for value in manifest["tiles"]:
                with Image.open(manifest_path.parent / value["image"]) as image:
                    feature = _face_feature(np.asarray(image.convert("RGB")))
                by_code.setdefault(int(value["tileCode"]), []).append(feature)
        if not by_code:
            raise ValueError("calibration directory contains no tile exemplars")

        self._variants: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for code, exemplars in by_code.items():
            variants: list[np.ndarray] = []
            for exemplar in exemplars:
                for vertical in range(-6, 7, 2):
                    for horizontal in range(-4, 5, 2):
                        shifted = np.roll(exemplar, (vertical, horizontal), axis=(1, 2))
                        if vertical > 0:
                            shifted[:, :vertical, :] = 0
                        elif vertical < 0:
                            shifted[:, vertical:, :] = 0
                        if horizontal > 0:
                            shifted[:, :, :horizontal] = 0
                        elif horizontal < 0:
                            shifted[:, :, horizontal:] = 0
                        variants.append(shifted.reshape(-1))
            matrix = np.ascontiguousarray(np.stack(variants), dtype=np.float32)
            self._variants[code] = (matrix, np.linalg.norm(matrix, axis=1))

    def predict(self, rgb: np.ndarray, *, limit: int = 3) -> list[TilePrediction]:
        query = np.ascontiguousarray(_face_feature(rgb).reshape(-1), dtype=np.float32)
        query_norm = float(np.linalg.norm(query))
        scored: list[TilePrediction] = []
        for code, (matrix, norms) in self._variants.items():
            denominator = norms * query_norm
            similarities = np.divide(
                matrix @ query,
                denominator,
                out=np.zeros_like(norms),
                where=denominator > 1e-8,
            )
            if query_norm <= 1e-8 and np.any(norms <= 1e-8):
                best = 1.0
            else:
                best = float(np.max(similarities))
            scored.append(TilePrediction(code=code, score=1.0 - best))
        return sorted(scored, key=lambda value: value.score)[:limit]
