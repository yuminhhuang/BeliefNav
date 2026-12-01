import numpy as np
import quaternion
from habitat.core.utils import try_cv2_import
from habitat.tasks.utils import cartesian_to_polar
from habitat.utils.geometry_utils import quaternion_rotate_vector
from habitat_baselines.common.baseline_registry import baseline_registry

cv2 = try_cv2_import()
obs_trans_to_eq = baseline_registry.get_obs_transformer("CubeMap2Equirect")
UUIDS_EQ = ["rgbback", "rgbdown", "rgbfront", "rgbright", "rgbleft", "rgbup"]
CUBE2EQ = obs_trans_to_eq(UUIDS_EQ, (224, 448))


def heading_from_quaternion(quat: quaternion.quaternion) -> float:
    heading_vector = quaternion_rotate_vector(quat.inverse(), np.array([0, 0, -1]))
    phi = cartesian_to_polar(-heading_vector[2], heading_vector[0])[1]
    return phi % (2 * np.pi)
