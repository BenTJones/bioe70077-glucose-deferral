import math
from src.envs.action_mapping import ActionMapping

def nominal_basal_from_patient(patient):

    params = patient._params

    u2ss = float(params["u2ss"])
    weight = float(params["BW"])

    if not all(math.isfinite(v) and v > 0 for v in (
        u2ss,
        weight,
    )):
        raise ValueError("Invalid nominal basal parameters")

    basal = u2ss * weight / 6000.0

    if not math.isfinite(basal) or basal <= 0:
        raise ValueError("Invalid nominal basal")

    return basal


def patient_relative_mapping(
    nominal_basal,
    absolute_maximum,
):

    basal = float(nominal_basal)
    ceiling = float(absolute_maximum)

    if not math.isfinite(basal) or basal <= 0:
        raise ValueError("Invalid nominal basal")

    if not math.isfinite(ceiling) or ceiling <= 0:
        raise ValueError("Invalid absolute ceiling")

    maximum = 2.0 * basal

    if maximum > ceiling:
        raise ValueError(
            "Patient-relative maximum exceeds "
            "the experimental absolute ceiling"
        )

    return ActionMapping(
        minimum=0.0,
        maximum=maximum,
        curvature=0.0,
    )