import importlib.util
import json
import os
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image, PngImagePlugin

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/name-camera-crops.py"
SPEC = importlib.util.spec_from_file_location("name_camera_crops", SCRIPT)
crops = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(crops)


def png(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("catalog", "fictional target or prompt injection")
    Image.new("RGB", (3, 2), color).save(path, pnginfo=metadata)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    model_dir = tmp_path / "local-model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    images = tmp_path / "camera-state"
    images.mkdir()
    output = tmp_path / "results.json"
    args = ["--model", str(model_dir), "--images", str(images), "--json", str(output)]
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "0")
    monkeypatch.chdir(tmp_path)
    return SimpleNamespace(model_dir=model_dir, images=images, output=output, args=args,
                           report=lambda:json.loads(output.read_text()))


@pytest.fixture
def mlx(monkeypatch, workspace):
    calls = []
    ml = ModuleType("mlx_vlm")
    prompts = ModuleType("mlx_vlm.prompt_utils")
    model, processor = SimpleNamespace(config=object()), object()

    def load(path, **kwargs):
        calls.append("load")
        assert path == str(workspace.model_dir.resolve())
        assert kwargs == {"local_files_only": True, "trust_remote_code": False}
        for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
            assert os.environ[name] == "1"
        return model, processor

    def template(used_processor, config, prompt, **kwargs):
        calls.append("template")
        assert used_processor is processor and config is model.config
        assert kwargs == {"num_images":1}
        assert prompt == crops.PROMPT
        assert not any(term in prompt for term in ("camera-state", "nested", "catalog", "query", "fictional"))
        return "<image>" + prompt

    def generate(used_model, used_processor, prompt, *, image, temperature, max_tokens, verbose):
        assert used_model is model and used_processor is processor
        assert prompt == "<image>" + crops.PROMPT
        assert len(image)==1 and temperature==0. and max_tokens==16 and verbose is False
        rgb, = image
        assert isinstance(rgb, Image.Image) and rgb.mode=="RGB" and rgb.size==(3,2)
        assert not hasattr(rgb,"filename") and rgb.info=={}
        pixel = rgb.getpixel((0,0))
        assert rgb.tobytes()==bytes(pixel)*6
        calls.append(pixel)
        return " An Apple! " if pixel[0]==1 else SimpleNamespace(text="Water Bottle.")

    ml.load, ml.generate, prompts.apply_chat_template = load, generate, template
    monkeypatch.setitem(sys.modules, ml.__name__, ml)
    monkeypatch.setitem(sys.modules, prompts.__name__, prompts)
    return SimpleNamespace(module=ml, calls=calls)


def test_load_once_and_pass_only_pixels_in_relative_path_order(workspace, mlx):
    png(workspace.images / "z.png", (2, 3, 4))
    png(workspace.images / "nested" / "fictional-query.png", (1, 2, 3))
    (workspace.images / "unused.txt").write_text("catalog")
    assert crops.main(workspace.args)==0
    assert mlx.calls==["load", "template", (1,2,3), (2,3,4)]
    report = workspace.report()
    assert report["model_dir"]==str(workspace.model_dir.resolve())
    assert report["images_dir"]==str(workspace.images.resolve())
    assert report["count"]==2 and report["errors"]==0 and report["error"] is None
    assert [(row["path"], row["name"]) for row in report["results"]]==[
        ("nested/fictional-query.png", "apple"), ("z.png", "water bottle")]
    assert report["total_s"]>=report["load_s"]>=0.
    for row in report["results"]:
        assert row["error"] is None
        assert report["total_s"]>=row["elapsed_s"]>=0.


@pytest.mark.parametrize(("text", "expected"), [
    (" `A HAND-DRILL!` ", "hand-drill"), ("The tea kettle.", "tea kettle"),
    ("UNKNOWN.", "unknown"), ("", "unknown"), ("I cannot identify this.", "unknown"),
    ("Unanswerable.", "unknown"), ("unidentified", "unknown"), ("Unclear", "unknown"),
    ("No object", "unknown"), ("No visible object", "unknown"),
    ("apple\npear", "unknown"), ("an apple or a pear", "unknown"),
])
def test_normalize_short_noun_or_unknown(text, expected):
    assert crops.normalize(text)==crops.normalize(SimpleNamespace(text=text))==expected


@pytest.mark.parametrize("invalid", ["missing-model", "remote-id", "missing-config",
                                     "missing-images", "empty-images"])
def test_invalid_inputs_fail_before_loading(workspace, mlx, invalid):
    args = workspace.args.copy()
    if invalid!="empty-images":
        png(workspace.images / "object.png", (1,2,3))
    if invalid=="missing-model":
        args[1] = "missing"
    elif invalid=="remote-id":
        args[1] = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    elif invalid=="missing-config":
        (workspace.model_dir / "config.json").unlink()
    elif invalid=="missing-images":
        args[3] = "missing"
    assert crops.main(args)==1 and mlx.calls==[]
    report = workspace.report()
    assert report["error"] and report["errors"]==1
    assert all(row["name"]=="unknown" and row["error"] for row in report["results"])


def test_corrupt_png_and_non_png_fail_closed_without_losing_good_results(workspace, mlx):
    (workspace.images / "a.png").write_bytes(b"truncated")
    Image.new("RGB", (3, 2)).save(workspace.images / "b.png", format="JPEG")
    png(workspace.images / "c.png", (1,2,3))
    assert crops.main(workspace.args)==1
    report = workspace.report()
    assert report["errors"]==2 and report["count"]==3
    a,b,c = report["results"]
    assert all(item["name"]=="unknown" and item["error"] for item in (a,b))
    assert c["name"]=="apple" and c["error"] is None
    assert mlx.calls==["load","template",(1,2,3)]


def test_model_load_error_is_reported_for_every_path(workspace, mlx, monkeypatch):
    png(workspace.images / "object.png", (1,2,3))

    def fail(*args, **kwargs):
        raise OSError("weights missing")

    monkeypatch.setattr(mlx.module, "load", fail)
    assert crops.main(workspace.args)==1
    report = workspace.report()
    assert report["error"]=="OSError: weights missing" and report["errors"]==1
    assert report["results"][0]["error"]==report["error"]
    assert report["results"][0]["name"]=="unknown"


def test_inference_error_is_not_a_successful_unknown(workspace, mlx, monkeypatch):
    png(workspace.images / "object.png", (1,2,3))
    monkeypatch.setattr(mlx.module, "generate", lambda *args, **kwargs: SimpleNamespace(text=None))
    assert crops.main(workspace.args)==1
    result, = workspace.report()["results"]
    assert result["name"]=="unknown" and result["error"].startswith("TypeError:")


def test_required_arguments(workspace, mlx):
    with pytest.raises(SystemExit) as error:
        crops.main(workspace.args[:-2])
    assert error.value.code==2 and mlx.calls==[] and not workspace.output.exists()


def test_specific_type_keeps_the_pair_together_and_checks_exposures(
    workspace, mlx, monkeypatch
):
    panel = Image.new("RGB", (456, 224), (127, 127, 127))
    panel.paste((45, 30, 60), (0, 0, 224, 224))
    panel.paste((45, 30, 60), (232, 0, 456, 224))
    panel.save(workspace.images / "duplicate.png")
    panel.paste((50, 35, 65), (232, 0, 456, 224))
    panel.save(workspace.images / "fictional-target.png")
    png(workspace.images / "single.png", (1, 2, 3))
    calls = []

    def template(processor, config, prompt, *, num_images):
        assert num_images == 1
        assert prompt == crops.SPECIFIC_TYPE_PROMPT
        assert prompt not in (
            crops.PAIRED_PROMPT,
            crops.SINGLE_VIEW_PROMPT,
            crops.PROMPT,
        )
        assert "fictional" not in prompt
        return prompt

    def generate(model, processor, prompt, *, image, **kwargs):
        assert prompt == crops.SPECIFIC_TYPE_PROMPT
        (view,) = image
        assert not hasattr(view, "filename") and not view.info
        assert view.tobytes() == panel.tobytes()
        calls.append(view.size)
        return "A Field Guide."

    monkeypatch.setattr(
        sys.modules["mlx_vlm.prompt_utils"], "apply_chat_template", template
    )
    monkeypatch.setattr(mlx.module, "generate", generate)
    assert crops.main([*workspace.args, "--paired", "--specific-type"]) == 1
    assert calls == [(456, 224)]
    report = workspace.report()
    assert report["errors"] == 2 and report["count"] == 3
    duplicate, good, single = report["results"]
    assert good["name"] == "field guide" and good["error"] is None
    assert "Duplicate" in duplicate["error"] and "separated" in single["error"]


@pytest.mark.parametrize("options", [[], ["--paired", "--independent-views"]])
def test_specific_type_needs_one_joint_pair(workspace, mlx, options):
    with pytest.raises(SystemExit) as error:
        crops.main([*workspace.args, "--specific-type", *options])
    assert error.value.code == 2 and not mlx.calls and not workspace.output.exists()
    with pytest.raises(ValueError, match="paired"):
        crops.run(
            workspace.model_dir,
            workspace.images,
            specific_type=True,
            paired="--paired" in options,
            independent_views="--independent-views" in options,
        )


def gallery(monkeypatch, *options):
    path = SCRIPT.with_name("inspect-camera-gallery.py")
    args = [str(path), "frames", "reports", "db", "--specific-type", *options]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(str(path), run_name="__main__")


@pytest.mark.parametrize(
    "options",
    [[], ["--paired", "--independent-views"], ["--paired", "--label-reader", "ocr"]],
)
def test_gallery_rejects_invalid_specific_type_modes(monkeypatch, capsys, options):
    with pytest.raises(SystemExit) as error:
        gallery(monkeypatch, *options)
    assert error.value.code == 2
    flag = "--label-reader" if "--label-reader" in options else "--specific-type"
    assert flag in capsys.readouterr().err


def test_gallery_routes_specific_type_to_caption_batch(monkeypatch):
    from pipeline.training import vocabulary_learning

    class Routed(Exception):
        pass

    def batch(path, **options):
        assert path == Path("db")
        assert options["specific_type"] and options["paired"]
        assert not options["independent_views"]
        raise Routed

    monkeypatch.setattr(vocabulary_learning, "CaptionBatch", batch)
    with pytest.raises(Routed):
        gallery(monkeypatch, "--paired", "--python", "python", "--model", "local")
