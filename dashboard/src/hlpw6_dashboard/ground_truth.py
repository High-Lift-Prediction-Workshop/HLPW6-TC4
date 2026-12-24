from __future__ import annotations

from typing import Any

import numpy as np
from hlpw6_aiml.contracts import ContractError, official_splits
from hlpw6_aiml.profiles import decode_cp, validate_profile_payload
from hlpw6_aiml.rebuilt_profiles import RebuiltProfiles
from hlpw6_aiml.reference.compact_profiles import compact_case_metadata, decode_velocity_storage

GroundTruthError = ContractError


class GroundTruthStore:
    def __init__(self, rebuilt: RebuiltProfiles):
        self.rebuilt = rebuilt
        # Coverage is known before any local profile is requested.
        case_ids = {
            case_id for split in official_splits().values() for case_id in split["case_ids"]
        }
        self.locations = dict.fromkeys(sorted(case_ids))
        self.index = {"case_count": len(self.locations)}

    def summary(self) -> dict[str, Any]:
        return {
            "case_count": self.index["case_count"],
            "case_ids": list(self.locations),
            "usage": "Rebuilt CFD profiles; scoring uses the evaluator's pinned support.",
        }

    def case(
        self,
        case_id: str,
        *,
        prediction_payload: bytes | None = None,
        metadata: dict[str, Any] | None = None,
        scope: str = "surface_and_volume",
    ) -> dict[str, Any]:
        if case_id not in self.locations:
            raise ContractError("ground truth is unavailable for the selected case")
        truth, _ = self.rebuilt.case(case_id)
        cp_coordinate = truth["cp_xyz_in"][:, 0]
        velocity_coordinate = truth["velocity_requested_xyz_in"][:, 2]
        valid = truth["velocity_valid_mask"]
        velocity_offsets = truth["velocity_station_row_offsets"]
        velocity_truth = np.where(valid, truth["velocity_truth_speed_over_uinf"], np.nan)
        predictions = None
        if prediction_payload is not None:
            if metadata is None:
                raise ContractError("prediction profile metadata is missing")
            expected = compact_case_metadata(truth)
            if metadata["surface_cp"] != expected["surface_cp"]:
                raise ContractError("prediction and plotting support identities differ")
            if (
                scope == "surface_and_volume"
                and metadata["volume_velocity"] != expected["volume_velocity"]
            ):
                raise ContractError("velocity prediction and plotting support identities differ")
            predictions = validate_profile_payload(prediction_payload, metadata, scope)
        series = []
        cp_pred = (
            decode_cp(predictions["cp_q_delta"], truth["cp_branch_point_offsets"])
            if predictions is not None
            else None
        )
        offsets = truth["cp_branch_point_offsets"]
        for code, label in enumerate("ABCDEFGHIJ"):
            x, y, prediction = [], [], []
            for branch, row_code in enumerate(truth["cp_branch_row_code"]):
                if row_code != code:
                    continue
                start, end = int(offsets[branch]), int(offsets[branch + 1])
                # Explicit separators preserve every disconnected branch; never sort by x.
                x.extend([*cp_coordinate[start:end].astype(float).tolist(), None])
                y.extend([*truth["cp_truth"][start:end].astype(float).tolist(), None])
                if cp_pred is not None:
                    prediction.extend([*cp_pred[start:end].tolist(), None])
            series.append(
                {
                    "panel": "cp",
                    "station": label,
                    "coordinate": x,
                    "truth": y,
                    "prediction": prediction if cp_pred is not None else None,
                    "x_label": "Streamwise x (in)",
                    "y_label": "Cp",
                }
            )
        velocity_pred = None
        if predictions is not None and scope == "surface_and_volume":
            velocity_pred = np.full(valid.shape, np.nan, dtype=np.float64)
            velocity_pred[valid] = decode_velocity_storage(predictions["velocity_speed_over_u_inf"])
        for index, station in enumerate(("B.2", "B.3", "C.1", "C.2", "C.3")):
            start, end = int(velocity_offsets[index]), int(velocity_offsets[index + 1])

            def values(array):
                return [float(value) if np.isfinite(value) else None for value in array[start:end]]

            series.append(
                {
                    "panel": "velocity",
                    "station": station,
                    "coordinate": values(velocity_coordinate),
                    "truth": values(velocity_truth),
                    "prediction": values(velocity_pred) if velocity_pred is not None else None,
                    "x_label": "z (in)",
                    "y_label": "Speed / freestream speed",
                }
            )
        return {"case_id": case_id, "prediction_scope": scope, "series": series}
