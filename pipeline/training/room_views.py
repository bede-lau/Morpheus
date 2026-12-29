"""Bounded alternative SigLIP views, scoped to one room and one transaction."""

import numpy as np


def _anchor(record):
    f = record["feature"]
    if f.shape != (1024,):
        raise ValueError("View history needs a texture and a SigLIP feature")
    return f[256:] * np.float32(2**0.5)


class RoomViews:
    """Keep the original descriptor immutable and up to two other observations.

    A view is evidence for an existing identity. It cannot create an identity,
    cast a naming vote, transfer trusted measurements or override a spatial veto.
    """

    def __init__(self, detections):
        self.detections = detections

    def load(self, db, room, records):
        db.execute(
            "CREATE TABLE IF NOT EXISTS room_views_v1("
            "room TEXT NOT NULL,id INTEGER NOT NULL,revision INTEGER NOT NULL,"
            "vector BLOB NOT NULL,PRIMARY KEY(room,id,revision))"
        )
        self.gallery = {r["id"]: [_anchor(r)] for r in records}
        self.latest = {}
        for key, revision, data in db.execute(
            "SELECT id,revision,vector FROM room_views_v1 WHERE room=? "
            "ORDER BY id,revision",
            (room,),
        ):
            vector = np.frombuffer(data, dtype="<f4")
            if (
                key not in self.gallery
                or len(self.gallery[key]) >= 3
                or vector.shape != (768,)
                or not abs(float(vector @ vector) - 1) <= 0.002
            ):
                raise ValueError("Invalid room view")
            self.gallery[key].append(vector)
            self.latest[key] = revision

    def compare(self, records, scores):
        if not self.latest:
            return
        # A single batched cosine matrix includes every competing identity.
        vectors = np.stack([d["embedding"] for d in self.detections])
        groups = [self.gallery[r["id"]] for r in records]
        offsets = np.cumsum([0] + [len(g) for g in groups])
        cosines = vectors @ np.concatenate(groups).T
        best = np.maximum.reduceat(cosines, offsets[:-1], axis=1)
        links = []
        anchors = set()
        for i, j in enumerate(best.argmax(axis=1)):
            value = best[i, j]
            rec = records[j]
            if (
                value < 0.93
                or self.detections[i]["partial"]
                or rec["name"]
                or rec["dimensions"]
                or np.count_nonzero(best[i] >= value - 0.035) > 1
                or np.count_nonzero(best[:, j] >= value - 0.035) > 1
                or np.count_nonzero(scores[i] >= 0.90) > int(scores[i, j] >= 0.90)
                or np.count_nonzero(scores[:, j] >= 0.90) > int(scores[i, j] >= 0.90)
            ):
                continue
            support = cosines[i, offsets[j] : offsets[j + 1]]
            if np.count_nonzero(support >= 0.90) < 2:
                continue
            revision = self.latest[rec["id"]]
            strong = value >= 0.95
            if strong and rec["status"] != "visible":
                anchors.add(revision)
            links.append((i, j, strong, revision))
        for i, j, strong, revision in links:
            # A weaker return requires another strong, independently matched
            # item seen in that same earlier exposure. Wall clocks can reset.
            if strong or (
                revision in anchors
                and records[j]["status"] != "visible"
                and records[j]["misses"] < 2
            ):
                scores[i, j] = max(scores[i, j], 0.96)

    def store(self, db, room, revision, records, matched):
        pending = []
        for i, key in matched.items():
            d = self.detections[i]
            old = records[key]
            if (
                d["partial"]
                or old["name"]
                or old["dimensions"]
                or d.get("surface_reused")
            ):
                continue
            vector = d["embedding"]
            views = self.gallery[key]
            # Require direct support from the original. Successive weak
            # matches cannot gradually replace the object's appearance.
            texture = 2 * (d["feature"][:256] @ old["feature"][:256])
            if max(texture, vector @ views[0]) < 0.91:
                continue
            if any(vector @ v >= 0.9999 for v in views):
                continue
            pending.append((room, key, revision, vector.astype("<f4").tobytes()))
        db.executemany(
            "INSERT INTO room_views_v1 VALUES(?,?,?,?)",
            pending,
        )
        db.executemany(
            "DELETE FROM room_views_v1 WHERE room=? AND id=? AND revision < ?",
            (
                (room, key, self.latest[key])
                for _, key, _, _ in pending
                if len(self.gallery[key]) == 3
            ),
        )
