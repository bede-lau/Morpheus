"""The bundle file: what is accepted, what is refused, and that nothing in it can run."""
import io
import json
import pickle
import struct
import unittest
import zipfile

from hypothesis import given, settings, strategies as st
import numpy as np

from pipeline.training import policy_bundle as B
from tests.bundle_fixtures import NOW, bundle, profile, remanifest, rezip

GOOD = bundle()


def refusal(data, digest=None):
    try:
        B.read(data,digest)
    except B.Refused as exc:
        return exc.code
    return None


class Format(unittest.TestCase):
    def test_a_bundle_reads_back_and_packs_to_the_same_bytes(self):
        read = B.read(GOOD,B.sha256(GOOD))
        self.assertEqual(B.pack({k:v for k,v in read.manifest.items() if k!="files"},read.members),GOOD)
        B.check_fit(read,profile(),now=NOW,allow_standins=True)

    def test_a_standin_is_refused_unless_the_receiver_allows_it(self):
        with self.assertRaises(B.Refused) as caught:
            B.check_fit(B.read(GOOD),profile(),now=NOW)
        self.assertEqual(caught.exception.code,"standin_evidence")

    def test_the_weights_layout_is_plain_safetensors(self):
        try:
            from safetensors.numpy import load, save
        except ImportError:
            self.skipTest("safetensors is not installed")
        values = {"a":np.arange(6,dtype=np.float32).reshape(2,3),"n":np.array(7,np.int64)}
        for back in (load(B.tensors_to_bytes(values)),B.tensors_from_bytes(save(values))):
            for name in values:
                np.testing.assert_array_equal(back[name],values[name])

    def test_paths_that_leave_the_bundle_are_refused(self):
        for name in ("../evil.json","/etc/passwd","records/../../x.json","C:\\x","weights.safetensors/","records/extra.json",
                     "weights.pt","policy.py","records\\scene.json"):
            with self.subTest(name=name):
                self.assertEqual(refusal(rezip(GOOD,lambda rows:rows+[(name,b"x")])),"unsafe_path")

    def test_a_name_that_hides_its_end_behind_a_null_byte_is_refused(self):
        data = rezip(GOOD,lambda rows:rows+[("weights.safetensorsX.py",b"x")])
        self.assertEqual(refusal(data.replace(b"safetensorsX.py",b"safetensors\0.py")),"unsafe_path")

    def test_a_link_in_place_of_a_file_is_refused(self):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(GOOD)) as old,zipfile.ZipFile(out,"w") as new:
            for item in old.infolist():
                entry = zipfile.ZipInfo(item.filename)
                if item.filename==B.WEIGHTS:
                    entry.create_system,entry.external_attr = 3,0o120777<<16
                new.writestr(entry,b"/etc/passwd" if item.filename==B.WEIGHTS else old.read(item))
        self.assertEqual(refusal(out.getvalue()),"unsafe_path")

    def test_a_pickle_is_refused_and_never_runs(self):
        ran = []

        class Bomb:
            def __reduce__(self):
                return ran.append,(1,)
        body = pickle.dumps(Bomb())
        self.assertEqual(refusal(bundle(weights=body)),"bad_weights")
        self.assertEqual(ran,[])

    def test_compressed_repeated_and_oversized_files_are_refused(self):
        out = io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(GOOD)) as old,zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as new:
            for item in old.infolist():
                new.writestr(item.filename,old.read(item))
        self.assertEqual(refusal(out.getvalue()),"compressed")
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.assertEqual(refusal(rezip(GOOD,lambda rows:rows+[rows[0]])),"duplicate_entry")
        big = lambda rows:[(n,b" "*(B.MAX_RECORD+1) if n==B.SCENE else b) for n,b in rows]
        self.assertEqual(refusal(rezip(GOOD,big)),"too_large")
        self.assertEqual(refusal(bytes(B.MAX_BYTES+1)),"too_large")

    def test_weights_that_are_not_finite_or_do_not_fill_the_file_are_refused(self):
        nan = B.tensors_to_bytes({"w":np.array([1.,np.nan],np.float32)})
        whole = B.tensors_to_bytes({"w":np.ones(4,np.float32)})
        def header(change):
            size, = struct.unpack_from("<Q",whole)
            head = json.loads(whole[8:8+size])
            change(head["w"])
            text = json.dumps(head).encode()
            return struct.pack("<Q",len(text))+text+whole[8+size:]
        cases = dict(nan=nan,short=whole[:-1],long=whole+b"\0",empty=b"",length=b"\xff"*16,
                     negative=header(lambda w:w.update(shape=[-2,-2])),shape=header(lambda w:w.update(shape=[5])),
                     huge=header(lambda w:w.update(shape=[2**62,4])),dtype=header(lambda w:w.update(dtype="OBJECT")),
                     gap=header(lambda w:w.update(data_offsets=[4,20])),extra=header(lambda w:w.update(code="x")))
        for name,body in cases.items():
            with self.subTest(name=name):
                with self.assertRaises(B.Refused) as caught:
                    B.tensors_from_bytes(body)
                self.assertEqual(caught.exception.code,"bad_weights")

    def test_manifest_text_is_strict(self):
        good = json.loads(zipfile.ZipFile(io.BytesIO(GOOD)).read("manifest.json"))
        texts = dict(repeated=b'{"format":1,"format":1}',nan=json.dumps(dict(good,version=float("nan"))).encode(),
                     nested=b'{"a":'*30000+b"1"+b"}"*30000,array=b"[]",latin=b'{"a":"\xff"}')
        for name,text in texts.items():
            with self.subTest(name=name):
                self.assertEqual(refusal(remanifest(GOOD,lambda m:text)),"bad_manifest")

    def test_every_field_of_the_manifest_is_required_and_typed(self):
        def paths(value, at=()):
            for key,item in value.items():
                yield (*at,key)
                if isinstance(item,dict) and key!="training":
                    yield from paths(item,(*at,key))
        good = B.read(GOOD).manifest
        count = 0
        for path in paths(good):
            for edit in ("drop","type","extra"):
                def change(m):
                    at = m
                    for key in path[:-1]:
                        at = at[key]
                    if edit=="drop":
                        del at[path[-1]]
                    elif edit=="type":
                        at[path[-1]] = [["x"]]
                    else:
                        at["unknown"] = 1
                    return B.canonical(m)
                with self.subTest(path=path,edit=edit):
                    self.assertEqual(refusal(remanifest(GOOD,change)),"bad_manifest")
                    count += 1
        self.assertGreater(count,120)

    @settings(max_examples=300,deadline=None)
    @given(st.data())
    def test_no_damaged_file_is_accepted_or_crashes_the_reader(self, data):
        body = bytearray(GOOD)
        for _ in range(data.draw(st.integers(1,4))):
            body[data.draw(st.integers(0,len(body)-1))] ^= data.draw(st.integers(1,255))
        body = bytes(body[:data.draw(st.integers(0,len(body)))]) if data.draw(st.booleans()) else bytes(body)
        if body!=GOOD:
            self.assertEqual(refusal(body,B.sha256(GOOD)),"corrupt")
            refusal(body)       # with a matching digest it may only refuse, never raise anything else

    def test_camera_error_measures_small_turns(self):
        import math
        a = profile()["camera"]
        for degrees in (.01,.4,5.,90.):
            t = math.radians(degrees)
            turn = np.eye(4)
            turn[:2,:2] = ((math.cos(t),-math.sin(t)),(math.sin(t),math.cos(t)))
            b = dict(a,T_base_camera=(turn@np.reshape(a["T_base_camera"],(4,4))).ravel().tolist())
            # The fixture's rotation is rounded to three digits.
            self.assertAlmostEqual(math.degrees(B.camera_error(a,b)[1]),degrees,delta=.001*degrees+1e-6)


if __name__=="__main__":
    unittest.main()
