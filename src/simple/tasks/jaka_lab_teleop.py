"""JAKA teleoperation in laboratory world coordinates."""

from simple.jaka_lab import TABLE, layout
from simple.tasks.jaka_wholebody_sim import JakaWholebodySim
from simple.tasks.jaka_vla_cameras import jaka_vla_sensor_cfgs
from simple.tasks.registry import TaskRegistry


@TaskRegistry.register("jaka_lab_teleop")
class JakaLabTeleop(JakaWholebodySim):
    uid = "jaka_lab_teleop"
    label = "JAKA laboratory conference table"
    metadata = JakaWholebodySim.metadata.copy()
    scene_mjcf = TABLE

    def __init__(self, *args, lab_camera=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.lab_camera = lab_camera
        self._instruction = "Pick up the orange cube on the conference table."

    def reset(self, seed=None, options=None):
        super().reset(seed, options)
        self.base_position, _ = layout()
        self.layout.robot.pose.position = self.base_position.tolist()
        if self.lab_camera:
            camera = jaka_vla_sensor_cfgs()["head_stereo"]
            camera.pose["quaternion"] = self.robot.head_camera_orientation
            self.layout.add_camera("head_stereo", camera)

    @staticmethod
    def prepare_robot_mjcf(spec):
        # The lab defines the base pose and ground. Remove the robot file's
        # built-in -5 cm floor and avoid adding the base translation twice.
        spec.delete(spec.geom("floor"))
        spec.body("base_link").pos = [0, 0, 0]
