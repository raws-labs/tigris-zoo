"""Compile and validate the Wake Vision MobileNetV2 person detector as an int8 plan."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np

from tigris.emitters.binary.reader import read_binary_plan
from tigris.zoo import digest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from int8_common import (ROOT, checkout, example_image, fetch, micro_version, recipe_commit, run,  # noqa: E402
                         runner, slow_arena_gate)

COMPILER = "cd24e7ab8670794cee7d2d4dd8d3f558a9f45cf6"
COMPILER_VERSION = "0.15.2"
RUNTIME = "7c22a9a63871a3d46ac50b17da387960f2ccd89f"
RUNTIME_VERSION = "0.15.2"
MODEL = ("https://raw.githubusercontent.com/harvard-edge/Wake_Vision/241fca74e10f5c71a18faed7821d81eb16601654/"
         "model_zoo/wv_quality_mobilenetv2.tflite")
MODEL_SHA = "865e1b04e0c8fadb7c2f21cf6911fb100467aac638f0b4815008ff84c41d6bd1"
DATASET = ("https://huggingface.co/datasets/Harvard-Edge/Wake-Vision/resolve/"
           "bfa4325b0f695248c5c360ed6f83b0c9a133f093/data/")
# The first four of the 32 test-split shards.
DATASET_FILES = {
    "test-00000-of-00032.parquet": "63376dcda8facf05a36562b01f099ba796591e547f73249c0bee26174d8526e9",
    "test-00001-of-00032.parquet": "12b51003e964bcb3eebba34a16661417dfa00f75aecc9bd3adeb33d36105b14d",
    "test-00002-of-00032.parquet": "b52a9baaad0a59406477e7c951d442df188f71931a986c891bc04041380731f3",
    "test-00003-of-00032.parquet": "67b34778313a2f64e6b3ca839bcafb2194de3708dd8fb94a324c9a6ab240d462",
}
# The example is a public-domain photograph; the Wake Vision images are used
# for evaluation only and not redistributed.
EXAMPLE = "https://upload.wikimedia.org/wikipedia/commons/d/d9/STS-135_Astrovan_pre-flight_photo.jpg"
EXAMPLE_SHA = "a571c353f769a7e41f891e1cc81ddab807624329d5143e4e52505c71ce6a0aa3"
LABELS = ["non_person", "person"]
# Wake Vision's published test accuracy for this model, 0.847, rounded down.
ACCURACY_FLOOR = 0.84
# The least total RAM of the tiled plans.
BUDGET = 32 * 1024
SIZE = 224
INPUT_SHAPE = [1, SIZE, SIZE, 3]
INTERFACE = [["serving_default_input_1:0"], ["StatefulPartitionedCall:0"]]


def _positions(out_size, in_size):
    """TensorFlow's half-pixel bilinear sample rows or columns along one axis, in float32."""
    position = ((np.arange(out_size, dtype=np.float32) + np.float32(0.5)) * np.float32(in_size / out_size)
                - np.float32(0.5))
    floor = np.floor(position)
    lower = np.maximum(floor, 0).astype(np.intp)
    upper = np.minimum(np.ceil(position), in_size - 1).astype(np.intp)
    return lower, upper, (position - floor).astype(np.float32)


def resize(image, size=SIZE):
    """tf.image.resize(image, (size, size), "bilinear") followed by a cast to uint8,
    the preprocessing of Wake Vision's model_zoo/test.py, for one uint8 HWC image."""
    y0, y1, wy = _positions(size, image.shape[0])
    x0, x1, wx = _positions(size, image.shape[1])
    pixels = image.astype(np.float32)
    wx = wx[None, :, None]
    top = pixels[y0][:, x0] + (pixels[y0][:, x1] - pixels[y0][:, x0]) * wx
    bottom = pixels[y1][:, x0] + (pixels[y1][:, x1] - pixels[y1][:, x0]) * wx
    return (top + (bottom - top) * wy[:, None, None]).astype(np.uint8)


def test_images(data):
    """The images and person labels of the pinned shards, in shard and row order."""
    import pyarrow.parquet as pq
    from PIL import Image
    images, labels = [], []
    for name, sha in DATASET_FILES.items():
        table = pq.read_table(fetch(DATASET + name, data / f"wake-vision-{name}", sha), columns=["image", "person"])
        for record, label in zip(table.column("image").to_pylist(), table.column("person").to_pylist()):
            if label not in (0, 1):
                raise ValueError(f"unexpected person label {label!r} in {name}")
            images.append(resize(np.asarray(Image.open(io.BytesIO(record["bytes"])).convert("RGB"))))
            labels.append(label)
    return np.stack(images), np.array(labels)


def references(model_path, images):
    """TFLite Micro's uint8 scores for uint8 NHWC images."""
    from tflite_micro.python.tflite_micro import runtime as micro
    interpreter = micro.Interpreter.from_file(str(model_path), arena_size=2 * 1024 * 1024)
    outputs = []
    for image in images:
        interpreter.set_input(image[None], 0)
        interpreter.invoke()
        outputs.append(interpreter.get_output(0).reshape(-1).copy())
    return np.array(outputs, dtype=np.uint8)


def check_plan(path, budget):
    """The plan's schema, budget and interface, and its int8 boundary tensors: the
    uint8 input and output are stored as int8 at the same scale with zero point -128,
    so a uint8 value v is the int8 value v - 128. Returns the stage count."""
    plan = read_binary_plan(path.read_bytes())
    if plan["version"] != 12 or plan["budget"] != budget:
        raise ValueError("unexpected compiled plan contract")
    boundary = [[plan["tensors"][i] for i in plan[key]] for key in ("model_inputs", "model_outputs")]
    if [[tensor["name"] for tensor in group] for group in boundary] != INTERFACE:
        raise ValueError("unexpected plan interface")
    for (tensor,), scale in zip(boundary, (1.0, 1 / 256)):
        quant = plan["quant_params"][tensor["quant_param_idx"]]
        if (tensor["dtype"], tensor["iface_dtype"], quant["scale"], quant["zero_point"]) != (3, 2, scale, -128):
            raise ValueError(f"unexpected boundary tensor {tensor['name']}")
    return len(plan["stages"])


def model(data):
    """The source model and the test images with their labels and references."""
    tflite_path = fetch(MODEL, data / "wv_quality_mobilenetv2.tflite", MODEL_SHA)
    images, labels = test_images(data)
    reference = references(tflite_path, images)
    metrics = {
        "test_images": len(labels), "labels": LABELS,
        "reference": "TFLite Micro reference kernels", "reference_package": f"tflite-micro {micro_version()}",
        "reference_accuracy": float((reference.argmax(axis=1) == labels).mean()),
        "accuracy_floor": ACCURACY_FLOOR,
        "tested_runtime_versions": [RUNTIME_VERSION], "runtime_commit": RUNTIME,
        "scope": ("The first four of the 32 shards of the Wake Vision test split, with its manually checked "
                  "person labels, resized to 224 x 224 as Wake Vision's own evaluation does."),
    }
    return images, labels, reference, tflite_path, metrics


def runtime_gates(executable, plan, images, reference, labels, metrics, fast_bytes, workdir):
    """The acceptance gates for a plan on one runtime: scores identical to TFLite
    Micro on every image, accuracy at or above the floor, the fast budget, and the
    measured slow-arena peak as the minimum. Raises on any failure."""
    # Flipping the top bit maps uint8 v to int8 v - 128 and back.
    np.bitwise_xor(images, 0x80).view(np.int8).tofile(workdir / "inputs.bin")
    report = json.loads(run([executable, plan, workdir / "inputs.bin", workdir / "outputs.bin"]))
    scores = np.bitwise_xor(np.fromfile(workdir / "outputs.bin", dtype=np.uint8), 0x80).reshape(reference.shape)
    if report["samples"] != len(reference):
        raise ValueError("runner did not process every image")
    differing = int((scores != reference).any(axis=1).sum())
    accuracy = float((scores.argmax(axis=1) == labels).mean())
    evaluation = dict(metrics, parity_passed=differing == 0, images_differing=differing,
                      max_abs_lsb=int(np.abs(scores.astype(np.int32) - reference).max()),
                      runtime_accuracy=accuracy,
                      measured_fast_peak_bytes=report["fast_peak"],
                      measured_slow_bytes=report["slow_peak"],
                      host_executor_workspace_bytes=report["workspace_bytes"])
    if differing:
        raise ValueError(f"runtime scores differ from TFLite Micro on {differing} images")
    if accuracy < ACCURACY_FLOOR or report["fast_peak"] > fast_bytes:
        raise ValueError("runtime accuracy or memory gate failed")
    slow_arena_gate(executable, plan, workdir, report["slow_peak"])
    return evaluation


def example_gate(runtime, plan, directory, workdir, env=None):
    """`tigris run` on the declared uint8 interface, with the host library built from
    the runtime checkout under test, reproduces the example output."""
    run(["cmake", "-S", runtime, "-B", workdir / "host", "-DCMAKE_BUILD_TYPE=Release", "-DTIGRIS_BUILD_HOST=ON"])
    run(["cmake", "--build", workdir / "host", "--target", "tigris_host", "--parallel", "8"])
    library = next((workdir / "host").rglob("libtigris_host.so"))
    env = dict(env or os.environ, TIGRIS_HOST_LIBRARY=str(library))
    run([sys.executable, "-c", "from tigris.cli import main; main()", "run", plan,
         "--input", directory / "example-input.bin", "--output", workdir / "example-run.bin"], env=env)
    if (workdir / "example-run.bin").read_bytes() != (directory / "example-output.bin").read_bytes():
        raise ValueError("tigris run does not reproduce the example output")


def revalidate(plan, manifest, runtime, output, data):
    """Rerun this recipe's runtime gates on published plan bytes with another runtime
    checkout, using the installed compiler's code generator. Returns the evaluation."""
    if digest(plan) != next(item["sha256"] for item in manifest["files"] if item["path"] == "model.tgrs"):
        raise ValueError("plan bytes differ from the published manifest")
    source = manifest["source"]
    if (source["model_sha256"], source["dataset_files"]) != (MODEL_SHA, DATASET_FILES):
        raise ValueError("artifact was built from a different model or dataset")
    output.mkdir(parents=True)
    check_plan(plan, manifest["memory"]["fast_bytes"])
    images, labels, reference, _, metrics = model(data)
    executable = runner(runtime, output, plan, output / "codegen")
    evaluation = runtime_gates(executable, plan, images, reference, labels, metrics,
                               manifest["memory"]["fast_bytes"], output)
    example_gate(runtime, plan, plan.parent, output)
    return evaluation


def readme(budget, evaluation, metrics, predicted, stages):
    return (
        "# Person detection (Wake Vision MobileNetV2 0.25, int8)\n\n"
        "The Wake Vision reference person detector, a MobileNetV2 with width\n"
        "multiplier 0.25 trained on the Wake Vision dataset, decides whether a\n"
        "224 x 224 RGB image contains a person.\n\n"
        "Input: uint8 [1, 224, 224, 3], height by width by RGB, pixel values 0 to\n"
        "255. Wake Vision's own evaluation resizes the whole image to 224 x 224 with\n"
        "half-pixel bilinear interpolation, without cropping. Output: uint8 [1, 2]\n"
        f"probabilities for {LABELS[0]} and {LABELS[1]} from an int8 Softmax, in steps of 1/256.\n\n"
        f"The test set is the {metrics['test_images']} images of the first four of the 32 shards of\n"
        "the Wake Vision test split, whose person labels were checked by hand,\n"
        "preprocessed as above. The runtime's scores equal TFLite Micro's on every\n"
        f"image, and top-1 accuracy is {evaluation['runtime_accuracy']:.4f}. The recipe requires {ACCURACY_FLOOR:.2f}:\n"
        "Wake Vision publishes a test accuracy of 0.847 for this model.\n\n"
        "example.png is a public-domain NASA photograph of four astronauts reduced to\n"
        "224 x 224; it is not from Wake Vision. example-input.bin holds its pixels\n"
        "and example-output.bin the TFLite Micro scores, both uint8, which\n"
        f"`tigris run` reproduces exactly. The model predicts {predicted} for it.\n\n"
        "The plan uses int8 reference kernels with weights read in place from flash.\n"
        f"It runs in {stages} stages so that each fits the {budget // 1024} KiB fast arena; the slow\n"
        "arena holds the input image and the tensors passed between stages.\n\n"
        f"Measured: {evaluation['measured_fast_peak_bytes']} bytes fast, "
        f"{evaluation['measured_slow_bytes']} bytes slow. Arena requirements\n"
        "exclude stack, runtime structures, and executor workspace. Tested on the\n"
        f"host with runtime {RUNTIME_VERSION}; no hardware latency measurements are claimed.\n"
        "Runtime 0.14.0 or newer is required: older runtimes refuse schema 12\n"
        "plans. Current constraints and validation history are preserved in\n"
        "download.json when this artifact is downloaded.\n"
    )


def build(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError("output already exists; use a new build directory")
    compiler = checkout(args.compiler_source, "https://github.com/raws-labs/tigris.git", COMPILER)
    runtime = checkout(args.runtime_source, "https://github.com/raws-labs/tigris-runtime.git", RUNTIME)
    output.mkdir(parents=True)
    data = args.data.resolve()
    from PIL import Image
    images, labels, reference, tflite_path, metrics = model(data)
    if metrics["reference_accuracy"] < ACCURACY_FLOOR:
        raise ValueError("the source model misses the accuracy floor on the test set")
    photo = fetch(EXAMPLE, data / "vww-example.jpg", EXAMPLE_SHA)
    example = example_image(photo, SIZE)
    example_scores = references(tflite_path, example[None])[0]
    predicted = LABELS[int(example_scores.argmax())]
    recipe_files = {name: digest(ROOT / name) for name in
                    ("recipes/int8_common.py", "recipes/int8_runner.c", "requirements-build.txt")}
    recipe_hash = digest(Path(__file__))
    env = dict(os.environ, PYTHONPATH=str(compiler / "src"))
    directory = output / f"{BUDGET // 1024}k"
    directory.mkdir()
    run([sys.executable, "-c", "from tigris.cli import main; main()", "compile",
         tflite_path, "-m", str(BUDGET), "--xip", "-o", directory / "model.tgrs"], env=env)
    stages = check_plan(directory / "model.tgrs", BUDGET)
    executable = runner(runtime, output, directory / "model.tgrs", output / "codegen", env=env)
    evaluation = runtime_gates(executable, directory / "model.tgrs", images, reference, labels, metrics,
                               BUDGET, output)
    evaluation["stages"] = stages
    example.reshape(INPUT_SHAPE).tofile(directory / "example-input.bin")
    example_scores.tofile(directory / "example-output.bin")
    example_gate(runtime, directory / "model.tgrs", directory, output, env)
    Image.fromarray(example).save(directory / "example.png", optimize=False)
    (directory / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n")
    (directory / "license.txt").write_text(
        (ROOT / "LICENSE").read_text() + "\nModel attribution:\n"
        "Wake Vision MobileNetV2 0.25 person detector (wv_quality_mobilenetv2.tflite),\n"
        "https://github.com/harvard-edge/Wake_Vision, Apache License 2.0.\n"
        "\nExample image:\n"
        "STS-135 crew walking to the Astrovan, Kennedy Space Center, 2011-07-08,\n"
        "NASA/Kim Shiflett, KSC-2011-5206. Public domain as a work of the United\n"
        f"States government. {EXAMPLE}\n"
        "example.png and example-input.bin are the photograph center-cropped and\n"
        "reduced to 224 x 224 pixels.\n"
        "\nEvaluation data: the Wake Vision test split (Banbury et al., 2024), labels\n"
        "CC BY 4.0, images from Open Images V7. It is used for evaluation only; no\n"
        "Wake Vision image is included.\n"
    )
    (directory / "readme.md").write_text(readme(BUDGET, evaluation, metrics, predicted, stages))
    build_hash = hashlib.sha256((recipe_hash + "".join(recipe_files.values()) + digest(directory / "model.tgrs")
                                 + COMPILER + RUNTIME).encode()).hexdigest()[:16]
    metadata = {
        "format_version": 1, "id": f"wake-vision-mobilenetv2-s8-s12-{BUDGET // 1024}k-{build_hash}",
        "model": "wake-vision-mobilenetv2", "category": "person-detection", "schema": 12,
        "quantization": "int8", "backends": ["reference"],
        "runtime": {"min": "0.14.0", "max": None},
        "compatibility_note": "Schema 12 int8 plan, which runtimes before 0.14.0 refuse; no known upper cutoff.",
        "memory": {"fast_bytes": BUDGET, "slow_bytes": evaluation["measured_slow_bytes"],
                   "flash_bytes": (directory / "model.tgrs").stat().st_size},
        "inputs": [{"name": INTERFACE[0][0], "shape": INPUT_SHAPE, "dtype": "uint8"}],
        "outputs": [{"name": INTERFACE[1][0], "shape": [1, len(LABELS)], "dtype": "uint8"}],
        "license": "apache-2.0",
        "compiler": {"version": COMPILER_VERSION, "commit": COMPILER},
        "source": {"model": MODEL, "model_sha256": MODEL_SHA, "dataset": DATASET, "dataset_files": DATASET_FILES,
                   "example": EXAMPLE, "example_sha256": EXAMPLE_SHA, "recipe": "recipes/wake_vision.py",
                   "recipe_sha256": recipe_hash, "recipe_commit": recipe_commit(),
                   "recipe_files": recipe_files, "numpy": np.__version__, "tflite-micro": micro_version()},
        "evaluation": evaluation,
        "files": [{"path": p.name, "size": p.stat().st_size, "sha256": digest(p)}
                  for p in sorted(directory.iterdir())],
    }
    (directory / "artifact.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({"id": metadata["id"], "stages": stages, "evaluation": evaluation}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ROOT / ".build", help="Download cache for model and dataset")
    parser.add_argument("--compiler-source", type=Path, default=ROOT / ".build/compiler-wake-vision")
    parser.add_argument("--runtime-source", type=Path, default=ROOT / ".build/runtime-wake-vision")
    args = parser.parse_args()
    try:
        build(args)
    except (ValueError, OSError, AssertionError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
