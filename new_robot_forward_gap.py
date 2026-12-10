"""Measure B2 to right TCP along body_link +X using new-robot local extrinsics."""
import json
import base64
from pathlib import Path
import sys
import tempfile

import numpy as np
import cv2
import rclpy

sys.path.insert(0,str(Path.home()/"new_robot_wall75"))
from button_preapproach_plan import NAMES, TCP
from coarse_button_check import capture, current_state, observe_series
import head_mount_fk
from right_joint_feedback import RightJointFeedback
from wall_live_path import _fk

rclpy.init()
node = rclpy.create_node("new_robot_b2_forward_gap_read_only")
try:
    arm = RightJointFeedback(node)
    # Both the camera mount and the arms descend from body_link. Compute the
    # camera pose on only that branch so lift height cancels in this measurement.
    mount_pose = head_mount_fk.mount_pose
    def mount_from_body(chain, positions, *args, **kwargs):
        body_end = [i for i, segment in enumerate(chain) if segment[0] == "body_joint"]
        if len(body_end) != 1:
            raise ValueError("Expected one body_joint in the head-camera URDF chain")
        return mount_pose(chain[body_end[0]+1:], positions, *args, **kwargs)
    head_mount_fk.mount_pose = mount_from_body
    try:
        frames, joints = capture(node)
    finally:
        head_mount_fk.mount_pose = mount_pose
    info = {"observations":[]}
    with tempfile.TemporaryDirectory(prefix="new_robot_b2_gap_") as tmp:
        try:
            sample, button = observe_series(frames, info, Path(tmp))
        except ValueError:
            preview = cv2.resize(frames[-1]["rgb"], (640,480), interpolation=cv2.INTER_AREA)
            ok, image = cv2.imencode(".jpg",preview,[cv2.IMWRITE_JPEG_QUALITY,78])
            if ok:
                print("B2_PREVIEW="+base64.b64encode(image).decode())
            print(json.dumps(info["observations"]))
            raise
    q = np.asarray(sample.get("self_arm_q"))
    if q.shape != (7,) or sample.get("self_arm_bracket_span_rad",float("inf")) > .002:
        raise ValueError("No stationary right-arm state at the selected RGB-D exposure")
    if np.max(abs(q-np.deg2rad(arm.degrees(max_age=.25)))) > .003:
        raise ValueError("Right-arm feedback differs from the camera exposure")
    state = current_state(node,joints)
    for name, angle in zip(NAMES,q):
        state.joint_state.position[state.joint_state.name.index(name)] = float(angle)
    poses = _fk(node,state,["body_link", TCP])
    body_from_base = np.linalg.inv(poses["body_link"])
    button_body = np.asarray(button["point"])
    tip_body = body_from_base @ poses[TCP][:,3]
    if np.max(abs(q-np.deg2rad(arm.degrees(max_age=.25)))) > .003:
        raise ValueError("Right arm changed during measurement")
    print(json.dumps({"forward_gap_mm":1000*(button_body[0]-tip_body[0]),
                      "button_body_mm":(button_body*1000).tolist(),
                      "right_tcp_body_mm":(tip_body[:3]*1000).tolist(),
                      "head_depth_mm":1000*button["depth_m"],
                      "valid_observations":sum("point" in o for o in info["observations"]),
                      "center_span_mm":info["centre_span_mm"],
                      "rgb_s":sample["rgb_s"],"extrinsic_mode":sample["transform_mode"],
                      "lift_encoder_mm":1000*sample["head_positions"]["lift_joint"],
                      "camera_extrinsic_reference":"body_link via head joints and local optical calibration"}))
finally:
    node.destroy_node()
    rclpy.shutdown()
