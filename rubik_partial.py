"""Infer one completely unobserved face from five canonical cube faces."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from rubik_state import FACES, validate_facelets


class PartialInferenceStatus(str, Enum):
    UNIQUE = "unique"
    UNCERTAIN = "uncertain"
    INVALID = "invalid"


@dataclass(frozen=True)
class PartialStateInference:
    status: PartialInferenceStatus
    missing_face: str | None
    facelets: str | None
    candidates_checked: int
    reason: str | None = None


def infer_missing_face(partial_facelets: str) -> PartialStateInference:
    """Complete one unknown face only when legality gives a unique state.

    ``partial_facelets`` uses canonical URFDLB order. All nine cells of exactly
    one face must be ``?``. The missing center is restored from its fixed face
    identity, then the remaining eight stickers are enumerated from the color
    counts. Each candidate passes the complete fixed-center cubie legality
    validator before it can be returned.
    """
    if not isinstance(partial_facelets, str) or len(partial_facelets) != 54:
        return _invalid("invalid_length")
    if any(sticker not in FACES and sticker != "?" for sticker in partial_facelets):
        return _invalid("invalid_characters")

    unknown_faces = [
        face
        for face_index, face in enumerate(FACES)
        if partial_facelets[face_index * 9 : face_index * 9 + 9] == "?" * 9
    ]
    if len(unknown_faces) != 1:
        return _invalid("missing_face_count")
    missing_face = unknown_faces[0]
    unknown_count = partial_facelets.count("?")
    if unknown_count != 9:
        return _invalid("unknowns_outside_missing_face", missing_face)

    for face_index, face in enumerate(FACES):
        if face == missing_face:
            continue
        center_index = face_index * 9 + 4
        if partial_facelets[center_index] != face:
            return _invalid("center_mismatch", missing_face)

    known_counts = {face: partial_facelets.count(face) for face in FACES}
    remaining_counts = {face: 9 - known_counts[face] for face in FACES}
    remaining_counts[missing_face] -= 1
    if any(count < 0 for count in remaining_counts.values()) or sum(remaining_counts.values()) != 8:
        return _invalid("impossible_color_counts", missing_face)

    face_index = FACES.index(missing_face)
    missing_start = face_index * 9
    unknown_indices = [index for index in range(missing_start, missing_start + 9) if index != missing_start + 4]
    candidate = list(partial_facelets)
    candidate[missing_start + 4] = missing_face
    valid_candidates: list[str] = []
    candidates_checked = 0

    def search(next_cell: int) -> None:
        nonlocal candidates_checked
        if len(valid_candidates) > 1:
            return
        if next_cell == len(unknown_indices):
            candidate_facelets = "".join(candidate)
            candidates_checked += 1
            if validate_facelets(candidate_facelets):
                valid_candidates.append(candidate_facelets)
            return

        sticker_index = unknown_indices[next_cell]
        for face in FACES:
            if remaining_counts[face] == 0:
                continue
            remaining_counts[face] -= 1
            candidate[sticker_index] = face
            search(next_cell + 1)
            remaining_counts[face] += 1
            if len(valid_candidates) > 1:
                return

    search(0)
    if not valid_candidates:
        return PartialStateInference(
            status=PartialInferenceStatus.INVALID,
            missing_face=missing_face,
            facelets=None,
            candidates_checked=candidates_checked,
            reason="no_legal_completion",
        )
    if len(valid_candidates) > 1:
        return PartialStateInference(
            status=PartialInferenceStatus.UNCERTAIN,
            missing_face=missing_face,
            facelets=None,
            candidates_checked=candidates_checked,
            reason="multiple_legal_completions",
        )
    return PartialStateInference(
        status=PartialInferenceStatus.UNIQUE,
        missing_face=missing_face,
        facelets=valid_candidates[0],
        candidates_checked=candidates_checked,
    )


def _invalid(reason: str, missing_face: str | None = None) -> PartialStateInference:
    return PartialStateInference(
        status=PartialInferenceStatus.INVALID,
        missing_face=missing_face,
        facelets=None,
        candidates_checked=0,
        reason=reason,
    )


def infer_from_five_complete_faces(observed: str) -> PartialStateInference:
    """Complete a sixth face, checking any stickers already seen on it."""
    if not isinstance(observed, str) or len(observed) != 54:
        return _invalid("invalid_length")
    if any(sticker not in FACES and sticker != "?" for sticker in observed):
        return _invalid("invalid_characters")
    incomplete = [start for start in range(0, 54, 9) if "?" in observed[start : start + 9]]
    if len(incomplete) != 1:
        return _invalid("missing_face_count")
    start = incomplete[0]
    inference = infer_missing_face(observed[:start] + "?" * 9 + observed[start + 9 :])
    if inference.facelets is not None and any(
        actual != "?" and actual != resolved
        for actual, resolved in zip(observed, inference.facelets, strict=True)
    ):
        return PartialStateInference(
            status=PartialInferenceStatus.INVALID, missing_face=inference.missing_face,
            facelets=None, candidates_checked=inference.candidates_checked, reason="observed_sticker_conflict",
        )
    return inference
