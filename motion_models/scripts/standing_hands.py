"""State-conditioned, continuous-time whole-body references for stationary hand skills."""

import numpy as np
import torch
from torch import nn

from motion_models.scripts.masked_flow import pelvis_angles, wrap
from motion_models.scripts.presentation import CUES, PRESENT, presentation_input, schedule
from motion_models.scripts.masked_inference import MaskedReferencePolicy, Reference, model_skill

HAND_SKILLS = ("offer_handshake", "retract_hand", "wait_neutral")
INVITE = "invite_to_exhibit"


def features(
    skill,
    elapsed,
    current_joints,
    velocity,
    onset_joints,
    onset_velocity,
    onset_target,
    visitor_local,
    from_wave=False,
    *, invite_direction=None, turn_side=None,
):
    """Use only state available at the replan and latched at the actual intention change."""
    t = np.atleast_1d(elapsed)
    if skill == PRESENT:
        direction = np.asarray(invite_direction)
        if direction.shape != (2,) or not np.isclose(np.linalg.norm(direction), 1):
            raise ValueError("Presentation requires a unit exhibit direction")
        code = np.r_[3., direction]
        context = 1. if direction[1] > 0 else -1.
        visitor_local = np.zeros(2)
        clock = schedule(t)
    elif skill == INVITE:
        if turn_side not in ("left", "right") or np.shape(invite_direction) != (2,) or not np.isclose(np.linalg.norm(invite_direction), 1):
            raise ValueError("Invitation requires a unit exhibit direction and a turn side")
        # A distinct tag reuses the old skill-code slots. Visitor XY stays zero.
        code = np.r_[2., invite_direction]
        context = 1. if turn_side == "left" else -1.
        visitor_local = np.zeros(2)
        t = np.clip(t, 0., 4.4)
        clock = np.column_stack((t, np.tanh((t - 2) * 2), np.tanh((t - 3) * 4), np.tanh((t - 3.4) * 4)))
    else:
        t = np.clip(t, 0., 3.2)
        code = np.eye(len(HAND_SKILLS))[HAND_SKILLS.index(skill)]
        context = from_wave
        clock = np.column_stack((t, np.exp(-t), np.minimum(t, 1.0), np.minimum(t, 2.0)))

    def repeat(values):
        return np.broadcast_to(values, (len(t), len(values)))

    return np.column_stack(
        (
            repeat(code),
            np.full(len(t), context),
            clock,
            repeat(current_joints),
            repeat(np.clip(velocity, -6, 6)),
            repeat(onset_joints),
            repeat(np.clip(onset_velocity, -6, 6)),
            repeat(onset_target),
            repeat(visitor_local),
        )
    ).astype(np.float32)


def visitor_local_xy(root, visitor, *, mask_visitor_xy=False):
    if mask_visitor_xy:
        return np.zeros(2)
    yaw = pelvis_angles(root[3:])[2]
    x, y = np.asarray(visitor) - root[:2]
    return np.array([np.cos(yaw) * x + np.sin(yaw) * y, -np.sin(yaw) * x + np.cos(yaw) * y])


def exhibit_direction(root_pose, exhibit_xy):
    xy = np.asarray(exhibit_xy, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("Missing planar exhibit position")
    local = visitor_local_xy(root_pose, xy)
    length = np.linalg.norm(local)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("Exhibit direction is undefined at the pelvis")
    return local / length


def decoder_input(x, mean, scale, invite):
    normalized = (x - mean) / scale
    if invite:
        # Standing-state scales are narrow. Bound their influence during a step.
        normalized[:, 8:156] = .10 * np.clip(normalized[:, 8:156], -6., 6.)
    return normalized


class HandDecoder(nn.Module):
    def __init__(self, count):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(count, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
        )

    def forward(self, x):
        return self.net(x)


class StandingHandPolicy:
    """One checkpoint: original gesture weights and a supervised standing-skill decoder."""

    yaw_trace = None

    def __init__(self, gesture, spec, joint_names):
        self.gesture = gesture
        self.warmup_ticks = gesture.warmup_ticks
        self.active_skill = None
        self.gesture_skill = "wave_greet"
        self.plan = None
        self.gesture_entry = None
        self.tick = -1
        self.onset = 0
        self.mask_visitor_xy = spec["mask_visitor_xy"] if spec.get("version", 1) in (2, 3, 4) else False
        self.waist_yaw = list(joint_names).index("waist_yaw_joint") if self.mask_visitor_xy else None
        self.mean = spec["mean"].numpy()
        self.scale = spec["scale"].numpy()
        self.output_mean = spec["output_mean"].numpy()
        self.output_scale = spec["output_scale"].numpy()
        # Loading the fitted head must preserve the frozen gesture sampler's RNG stream.
        with torch.random.fork_rng(devices=[]):
            self.net = HandDecoder(len(self.mean))
        self.net.load_state_dict(spec["weights"])
        self.net.eval()
        groups = ["robot_state", "current_skill"]
        if not self.mask_visitor_xy:
            groups.insert(1, "visitor_relative_xy")
        self.masks = {**gesture.masks, **{skill: list(groups) for skill in HAND_SKILLS}}
        self.decoder_skills = tuple(spec.get("skills", HAND_SKILLS))
        if INVITE in self.decoder_skills:
            self.masks[INVITE] = ["robot_state", "current_skill", "exhibit_direction"]
        if PRESENT in self.decoder_skills:
            with torch.random.fork_rng(devices=[]):
                self.presenter = HandDecoder(len(self.mean))
            self.presenter.load_state_dict(spec["present_weights"])
            self.presenter.eval()
            self.masks[PRESENT] = ["robot_state", "current_skill", "exhibit_direction", "gesture_phase"]
        self.wave_observation = None

    def warmup(self, tick, root, joints):
        result = self.gesture.warmup(tick, root, joints)
        self.last = result.pose.copy()
        return result

    def _blend_plans(self, old, new, weight):
        plan = (1.0 - weight) * old + weight * new
        if self.mask_visitor_xy:
            plan[:, 31] = old[:, 31] + weight[:, 0] * wrap(new[:, 31] - old[:, 31])
        return plan

    @torch.inference_mode()
    def step(self, *, skill, exhibit_xy=None, **state):
        self.tick += 1
        if skill not in self.masks:
            raise ValueError(f"Unsupported standing-policy skill: {skill}")
        q = np.asarray(state["joints"])
        dq = np.asarray(state["joint_velocities"])
        if model_skill(skill) != model_skill(self.active_skill):
            self.from_wave = model_skill(self.active_skill) == "wave_greet"
            target = self.last.copy()
            self.transition_ticks = 0
            if PRESENT in (skill, self.active_skill):
                self.present_entry = self.last.copy()
                interrupted = (self.active_skill == PRESENT and skill == "wait_neutral"
                               and self.tick - self.onset < round(50 * CUES[-1][0]))
                self.transition_ticks = 80 if interrupted else 40
            if self.mask_visitor_xy and skill in HAND_SKILLS:
                if self.active_skill == PRESENT:
                    self.held_heading = self.exhibit_heading
                    self.held_waist = self.present_waist
                elif self.active_skill not in HAND_SKILLS:
                    self.held_heading = pelvis_angles(state["root_pose"][3:7])[2]
                    self.held_waist = q[self.waist_yaw]
                # Standing demonstrations were captured facing forward. Present the previous
                # reference in the entry heading frame, including at later hand-to-hand switches.
                target[31] = wrap(target[31] - self.held_heading)
            if skill in (INVITE, PRESENT):
                if skill == PRESENT:
                    self.present_waist = q[self.waist_yaw]
                self.invite_direction = exhibit_direction(state["root_pose"], exhibit_xy)
                # Pick the shorter turn in the entry frame. An exact rear tie goes right.
                self.invite_side = "left" if self.invite_direction[1] > 1e-7 else "right"
                self.exhibit_heading = pelvis_angles(state["root_pose"][3:7])[2]
                target[31] = wrap(target[31] - self.exhibit_heading)
            self.onset = self.tick
            self.anchor = (q.copy(), dq.copy(), target)
            self.gesture_entry = (
                (self.first, self.plan) if skill not in self.decoder_skills and self.plan is not None else None
            )
        self.active_skill = skill
        if skill not in self.decoder_skills:
            self.gesture_skill = skill
        # Keep the original gesture history warm across standing commands.
        wave = self.gesture.step(skill=self.gesture_skill, **state)
        self.wave_observation = self.gesture.latest_observation
        publish = self.tick % 10 == 0
        if publish:
            first = max(0, self.tick - 2)
            frames = np.arange(first, self.tick + 61)
            if skill in self.decoder_skills:
                local = visitor_local_xy(
                    state["root_pose"], state["visitor_xy"], mask_visitor_xy=self.mask_visitor_xy
                )
                condition = dict(invite_direction=self.invite_direction, turn_side=self.invite_side) if skill in (INVITE, PRESENT) else {}
                x = features(skill, (frames - self.onset) / 50.0, q, dq, *self.anchor, local, self.from_wave, **condition)
                if skill == PRESENT:
                    model = self.presenter
                    inputs = presentation_input(x, self.mean, self.scale)
                else:
                    model = self.net
                    inputs = decoder_input(x, self.mean, self.scale, skill == INVITE)
                plan = model(torch.from_numpy(inputs)).numpy() * self.output_scale + self.output_mean
                if skill == PRESENT:
                    plan[:, 31] = self.exhibit_heading
                elif skill == INVITE:
                    plan[:, 31] += self.exhibit_heading
                elif self.mask_visitor_xy:
                    plan[:, 31] = self.held_heading
                    plan[:, self.waist_yaw] = self.held_waist
            else:
                index = frames + self.warmup_ticks - wave.start_frame
                plan = wave.future_pose[index].copy()
                if self.gesture_entry is not None and first < self.onset + 50:
                    old_first, old_plan = self.gesture_entry
                    old = old_plan[np.clip(frames - old_first, 0, len(old_plan) - 1)]
                    u = np.clip((frames - self.onset) / 50.0, 0.0, 1.0)[:, None]
                    blend = u**3 * (10.0 - 15.0 * u + 6.0 * u**2)
                    plan = self._blend_plans(old, plan, blend)
            # A mid-point interruption can start with an extended arm and a rotated waist.
            if self.transition_ticks and skill in self.decoder_skills and first < self.onset + self.transition_ticks:
                u = np.clip((frames - self.onset) / self.transition_ticks, 0., 1.)[:, None]
                old = np.broadcast_to(self.present_entry, plan.shape)
                plan = self._blend_plans(old, plan, u**3 * (10. - 15. * u + 6. * u**2))
            if self.plan is not None:
                ix = np.clip(frames - self.first, 0, len(self.plan) - 1)
                # Short publication overlap; the learned decoder generates the entire handoff motion.
                u = np.clip((frames - self.tick) / 8.0, 0.0, 1.0)[:, None]
                u = u * u * (3.0 - 2.0 * u)
                plan = self._blend_plans(self.plan[ix], plan, u)
            plan[:, :29] = np.clip(
                plan[:, :29], self.gesture.limits[:, 0] + 0.001, self.gesture.limits[:, 1] - 0.001
            )
            self.plan, self.first = plan, first
            self.rates = np.gradient(plan[:, :29], axis=0) * 50.0
        i = self.tick - self.first
        self.last = self.plan[i].copy()
        return Reference(
            self.last,
            self.rates[i],
            self.first + self.warmup_ticks,
            self.plan if publish else None,
            self.rates if publish else None,
        )


def load_standing_policy(checkpoint, names, limits):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    spec = state["standing_hands"]
    version = spec["version"]
    expected = {1: HAND_SKILLS, 2: HAND_SKILLS, 3: HAND_SKILLS + (INVITE,),
                4: HAND_SKILLS + (INVITE, PRESENT)}
    if (tuple(spec["skills"]) != expected.get(version)
            or (version in (3, 4) and spec.get("mask_visitor_xy") is not True)
            or (version == 4 and ("present_weights" not in spec or len(spec["mean"]) != 158))):
        raise ValueError("Unsupported standing skill decoder")
    return StandingHandPolicy(
        MaskedReferencePolicy(checkpoint, names, limits, "wave_greet"), state["standing_hands"], names
    )
