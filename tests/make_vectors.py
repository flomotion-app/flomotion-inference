import json
import struct
import sys
from pathlib import Path

import numpy as np

ALIGN = 8
STEPS = 5
STEP_S = 0.02
HIDDEN = 4
CLIP_UNIT = 100.0
CLIP_RATE_HZ = 10.0
START_PHASE = 0.25
SPEED_SCALE = 0.1
SPIN_SCALE = 0.25
MEMORY_SLOTS = 2
GATES = 3


def layer_tensors(index: int, layer: tuple) -> list[tuple]:
    parts = ("weight", "bias") if len(layer) == 2 else ("weight_ih", "bias_ih", "weight_hh", "bias_hh")
    return [(f"layer.{index}.{part}", array, "F32", "<f4") for part, array in zip(parts, layer)]


def model_file(metadata: dict, layers: list[tuple], clip: np.ndarray | None, schema: str = "2") -> bytes:
    tensors, offset, entries = [], 0, {"__metadata__": {"format": "flomotion-policy", "schema": schema, **metadata, "policy_id": "test", "model_id": "test"}}
    named = [tensor for index, layer in enumerate(layers) for tensor in layer_tensors(index, layer)]
    if clip is not None:
        named.append(("clip", clip, "I16", "<i2"))
    for name, array, dtype, layout in named:
        data = np.ascontiguousarray(array, dtype=layout).tobytes()
        entries[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(data)]}
        tensors.append(data)
        offset += len(data)
    header = json.dumps(entries, separators=(",", ":")).encode()
    header += b" " * ((-len(header)) % ALIGN)
    return struct.pack("<Q", len(header)) + header + b"".join(tensors)


def network(rng: np.random.Generator, sizes: list[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(rng.normal(0, 0.8, (sizes[index + 1], sizes[index])).astype(np.float32), rng.normal(0, 0.3, sizes[index + 1]).astype(np.float32)) for index in range(len(sizes) - 1)]


def forward(layers: list[tuple[np.ndarray, np.ndarray]], observation: np.ndarray) -> np.ndarray:
    values = observation.astype(np.float32)
    for index, (weight, bias) in enumerate(layers):
        values = weight @ values + bias
        values = np.tanh(values) if index < len(layers) - 1 else values
    return np.clip(values, -1, 1)


def task(rng: np.random.Generator) -> tuple[bytes, list[str]]:
    sensors, outputs, history = 2, 2, 2
    layers = network(rng, [(sensors + outputs) * history, HIDDEN, outputs])
    metadata = {"control_dt": repr(STEP_S), "history": str(history), "inputs": "sensor:line:2:-:1.0,lastAction:-:2:-:1.0", "outputs": "motor:wheel_l:3300.0:0.08:reverse,motor:wheel_r:3300.0:0.08:forward"}
    measured = rng.uniform(-1, 1, (STEPS, sensors)).astype(np.float32)
    last, stacked, lines = np.zeros(outputs, np.float32), None, []
    for step in range(STEPS):
        current = np.concatenate([measured[step], last])
        stacked = np.tile(current, history) if stacked is None else np.concatenate([current, stacked[:-len(current)]])
        last = forward(layers, stacked).astype(np.float32)
        lines.append(" ".join(f"{value:.7f}" for value in [*measured[step], *last]))
    return model_file(metadata, layers, None), lines


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-values))


def remember(cell: tuple, values: np.ndarray, carried: np.ndarray) -> np.ndarray:
    fresh, kept = np.split(cell[0] @ values + cell[1], GATES), np.split(cell[2] @ carried + cell[3], GATES)
    reset, update = sigmoid(fresh[0] + kept[0]), sigmoid(fresh[1] + kept[1])
    return ((1 - update) * np.tanh(fresh[2] + reset * kept[2]) + update * carried).astype(np.float32)


def remembering(rng: np.random.Generator) -> tuple[bytes, list[str]]:
    sensors, outputs = 2, 2
    width = sensors + outputs + MEMORY_SLOTS
    (encoder, head), cell = network(rng, [width, HIDDEN]) + network(rng, [HIDDEN, outputs + MEMORY_SLOTS]), tuple(
        rng.normal(0, 0.6, shape).astype(np.float32) for shape in ((GATES * HIDDEN, HIDDEN), (GATES * HIDDEN,), (GATES * HIDDEN, HIDDEN), (GATES * HIDDEN,))
    )
    inputs = f"sensor:line:2:-:1.0,lastAction:-:2:-:1.0,memory:-:{MEMORY_SLOTS}:-:1.0"
    metadata = {"control_dt": repr(STEP_S), "history": "1", "inputs": inputs, "outputs": "motor:wheel_l:3300.0:0.08:reverse,motor:wheel_r:3300.0:0.08:forward"}
    measured = rng.uniform(-1, 1, (STEPS, sensors)).astype(np.float32)
    last, carried, lines = np.zeros(outputs + MEMORY_SLOTS, np.float32), np.zeros(HIDDEN, np.float32), []
    for step in range(STEPS):
        carried = remember(cell, np.tanh(encoder[0] @ np.concatenate([measured[step], last]) + encoder[1]), carried)
        last = np.clip(head[0] @ carried + head[1], -1, 1).astype(np.float32)
        lines.append(" ".join(f"{value:.7f}" for value in [*measured[step], *last[:outputs]]))
    return model_file(metadata, [encoder, cell, head], None, "3"), lines


def mimic(rng: np.random.Generator) -> tuple[bytes, list[str]]:
    joints, frames, width = 2, 8, 2 + 2 + 6 + 2
    layers = network(rng, [width, HIDDEN, joints])
    clip = np.round(rng.uniform(-30, 30, (frames, joints)) * CLIP_UNIT).astype(np.int16)
    metadata = {
        "control_dt": repr(STEP_S), "history": "1", "start_phase": repr(START_PHASE), "clip_rate_hz": repr(CLIP_RATE_HZ), "clip_loop": "1",
        "inputs": f"joint:angle:2:rad:1.0,joint:speed:2:rad:{SPEED_SCALE},root:gravity+angVel:6:-:1.0+{SPIN_SCALE},reference:phase+clip:2:-:1.0",
        "outputs": "target:hip:20.0:ref:forward,follow:knee:-:forward",
    }
    lines = []
    for step in range(STEPS):
        angles, speeds, gravity, spin = (rng.uniform(-1, 1, size).astype(np.float32) for size in (joints, joints, 3, 3))
        phase = (START_PHASE + step * STEP_S / (frames / CLIP_RATE_HZ)) % 1.0
        observation = np.concatenate([angles, speeds * SPEED_SCALE, gravity, spin * SPIN_SCALE, [np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)]])
        action = forward(layers, observation)
        pose = np.radians(clip[min(int(phase * frames), frames - 1)] / CLIP_UNIT)
        targets = [pose[0] + action[0] * np.radians(20.0), pose[1]]
        lines.append(" ".join(f"{value:.7f}" for value in [*angles, *speeds, *gravity, *spin, *targets]))
    return model_file(metadata, layers, clip), lines


def main(folder: Path) -> None:
    rng = np.random.default_rng(7)
    for name, build in (("task", task), ("mimic", mimic), ("memory", remembering)):
        content, lines = build(rng)
        (folder / f"{name}_model.safetensors").write_bytes(content)
        (folder / f"{name}_expected.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent)
