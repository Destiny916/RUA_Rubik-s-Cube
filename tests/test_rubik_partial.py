import pytest
from rubik_solver import Cube, init_solver

from rubik_partial import PartialInferenceStatus, infer_from_five_complete_faces, infer_missing_face
from rubik_state import FACES, prepare_scramble


def _hide_face(facelets: str, face: str) -> str:
    face_index = FACES.index(face)
    hidden = list(facelets)
    hidden[face_index * 9 : face_index * 9 + 9] = "?" * 9
    return "".join(hidden)


@pytest.mark.parametrize("seed", (41, 123, 20261210))
@pytest.mark.parametrize("missing_face", tuple(FACES))
def test_infers_each_missing_face_from_seeded_legal_scrambles(seed, missing_face):
    scramble = prepare_scramble(seed=seed, move_count=25)

    result = infer_missing_face(_hide_face(scramble.facelets, missing_face))

    assert result.status is PartialInferenceStatus.UNIQUE
    assert result.missing_face == missing_face
    assert result.facelets == scramble.facelets
    assert result.candidates_checked >= 1
    assert result.reason is None


def test_rejects_partial_input_with_invalid_length_or_characters():
    assert infer_missing_face("?").reason == "invalid_length"
    assert infer_missing_face("?" * 53 + "x").reason == "invalid_characters"


def test_rejects_input_without_exactly_one_full_missing_face():
    solved = Cube().as_string()
    assert infer_missing_face(solved).reason == "missing_face_count"
    two_missing = list(solved)
    two_missing[0:9] = "?" * 9
    two_missing[9:18] = "?" * 9
    assert infer_missing_face("".join(two_missing)).reason == "missing_face_count"

    partial_face = list(_hide_face(solved, "U"))
    partial_face[18] = "?"
    assert infer_missing_face("".join(partial_face)).reason == "unknowns_outside_missing_face"


def test_rejects_known_face_with_wrong_center_or_overfull_color_count():
    solved = list(Cube().as_string())
    solved[13] = "F"
    assert infer_missing_face(_hide_face("".join(solved), "U")).reason == "center_mismatch"

    partial = list(_hide_face(Cube().as_string(), "U"))
    for index in (*range(9, 13), *range(14, 18)):
        partial[index] = "U"
    partial[18] = "U"
    assert infer_missing_face("".join(partial)).reason == "impossible_color_counts"


def test_returns_invalid_when_no_legal_completion_exists():
    visible = list(Cube().as_string())
    visible[9], visible[18] = visible[18], visible[9]

    result = infer_missing_face(_hide_face("".join(visible), "U"))

    assert result.status is PartialInferenceStatus.INVALID
    assert result.facelets is None
    assert result.reason == "no_legal_completion"


def test_returns_uncertain_if_more_than_one_legal_candidate_is_reported(monkeypatch):
    import rubik_partial

    init_solver()
    monkeypatch.setattr(rubik_partial, "validate_facelets", lambda _: True)
    partial = list(_hide_face(Cube().as_string(), "U"))
    partial[9] = "U"
    partial[18] = "U"
    result = rubik_partial.infer_missing_face("".join(partial))

    assert result.status is PartialInferenceStatus.UNCERTAIN
    assert result.facelets is None
    assert result.reason == "multiple_legal_completions"
    assert result.candidates_checked == 2



def test_five_complete_faces_require_agreement_with_visible_stickers_on_sixth_face():
    scramble = prepare_scramble(seed=41)
    observed = list(_hide_face(scramble.facelets, "R"))
    observed[9] = scramble.facelets[9]

    accepted = infer_from_five_complete_faces("".join(observed))
    assert accepted.status is PartialInferenceStatus.UNIQUE
    assert accepted.facelets == scramble.facelets

    observed[9] = next(color for color in FACES if color != observed[9])
    rejected = infer_from_five_complete_faces("".join(observed))
    assert rejected.status is PartialInferenceStatus.INVALID
    assert rejected.reason == "observed_sticker_conflict"
    assert rejected.facelets is None
