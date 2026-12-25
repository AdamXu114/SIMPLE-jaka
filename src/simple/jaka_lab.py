"""Shared world-space poses for the conference table, JAKA and the Isaac viewer."""

import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "data"
TABLE = DATA / "scenes/conference_table.xml"
ROBOT = DATA / "robots/jaka/Khan_mini_simplified_new_bigfeet.xml"
CUBE = "grasp_cube"
# Linux abstract socket, restricted to local use and independent of the VLA ports.
ENDPOINT = f"ipc://@simple-jaka-lab-{os.getuid()}"


def layout():
    world = ET.parse(TABLE).find("worldbody")
    start = world.find("site[@name='jaka_start']")
    cube = world.find(f"body[@name='{CUBE}']")
    return tuple(np.fromstring(node.attrib["pos"], sep=" ") for node in (start, cube))


def body_names():
    # One wire order, independent of the compiled model's internal body IDs.
    from simple.jaka_rl.config import BODY_NAMES

    return [*BODY_NAMES, CUBE]


def poses(data, ids):
    return np.column_stack((data.xpos[ids], data.xquat[ids]))


def initial_frame():
    import mujoco
    from simple.jaka_rl.config import DEFAULT_QPOS

    model = mujoco.MjModel.from_xml_path(str(ROBOT))
    data = mujoco.MjData(model)
    start, cube = layout()
    data.qpos[:] = DEFAULT_QPOS
    data.qpos[:3] = start
    mujoco.mj_forward(model, data)
    names = body_names()
    ids = [model.body(name).id for name in names[:-1]]
    return names, np.vstack((poses(data, ids), [*cube, 1, 0, 0, 0]))


class LabPublisher:
    """Send a single latest frame without blocking the MF control loop."""

    def __init__(self, model):
        import zmq

        self.socket = zmq.Context.instance().socket(zmq.PUB)
        self.socket.setsockopt(zmq.CONFLATE, 1)
        self.socket.bind(ENDPOINT)
        self.refresh(model)

    def refresh(self, model):
        self.ids = [model.body(name).id for name in body_names()]

    def send(self, data):
        self.socket.send(poses(data, self.ids).tobytes())

    def close(self):
        self.socket.close(linger=0)
