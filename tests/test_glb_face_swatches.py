from pathlib import Path
import runpy

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("PIL.Image")
pytest.importorskip("scipy.spatial")
pytest.importorskip("trimesh")
pytest.importorskip("fast_simplification")

from pipeline.training import local_props

tool = runpy.run_path(str(Path(__file__).parents[1] / "scripts/convert-glb-face-swatches.py"))


def test_swatch_padding_split_and_c392_round_trip(tmp_path):
    xyz = np.array([(0.,0.,0.),(.1,0.,0.),(0.,.1,0.),(0.,0.,.1)])
    triangles = xyz[[[0,1,2],[0,3,1],[0,2,3],[1,3,2]]]
    colors = np.array([[0,0,0],[230,180,170],[30,40,50],[250,205,3]],np.uint8)
    path = tmp_path / "Prop.glb"
    path.write_bytes(tool["pack"](triangles,colors))
    doc,_ = tool["C431"]["read_glb"](path.read_bytes())
    assert doc["accessors"][0]["count"] == 3*len(triangles)
    _,_,actual,_,_ = local_props._parse(path.read_bytes())
    np.testing.assert_array_equal(actual,colors)
    faces,uv,atlas,factor = tool["read"](path,y_up=True)
    np.testing.assert_allclose(faces,triangles)
    uv = uv.mean(axis=1)
    for dx,dy in [(-3,-3),(3,3),(-3,3),(3,-3)]:
        shifted = uv+np.array([dx,dy])/atlas.shape[0]
        np.testing.assert_array_equal(tool["sample"](shifted,atlas,factor),colors)


def test_closest_surface_is_not_nearest_centroid():
    triangles = np.array([[(0.,0.,0.),(90.,0.,0.),(0.,90.,0.)],
                          [(1.,1.,2.),(2.,1.,2.),(1.,2.,2.)]])
    point = np.array([[1.,1.,.25]])
    closest,distance,face = tool["Surface"](triangles).closest(point)
    np.testing.assert_allclose(closest,[[1.,1.,0.]])
    np.testing.assert_allclose(distance,[.25])
    assert face.tolist() == [0]


def test_limits_and_fail_closed():
    with pytest.raises(ValueError,match="10,000"):
        tool["pack"](np.zeros((10001,3,3)),np.zeros((10001,3)))
    report = dict(source_to_target={"p95":0,"sampled_max":0},target_to_source={"p95":0,"sampled_max":0},
                  centroid_outlier_area=0,centroid_outlier_fraction=0,source_dark_area=0,target_dark_area=0,
                  renders=[dict(color_delta=0,mask_iou=1,source_dark_fraction=0,target_dark_fraction=0)])
    tool["validate"](report)
    with pytest.raises(ValueError,match="centroid"):
        tool["validate"](dict(report,centroid_outlier_fraction=.1))
    with pytest.raises(ValueError,match="alignment"):
        tool["validate"](dict(report,source_to_target={"p95":0,"sampled_max":.3}))
    with pytest.raises(ValueError,match="render"):
        tool["validate"](dict(report,renders=[dict(report["renders"][0],mask_iou=.5)]))
