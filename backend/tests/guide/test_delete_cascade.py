"""deleting a guide must take its whole on-disk tree with it — the old
suite's documented known bug was orphaned media files after delete."""

import asyncio

import pytest

from kiara.db.session import create_all
from kiara.guides import mutation
from kiara.guides.mutation import create_guide
from kiara.guides.paths import guide_dir


@pytest.fixture(scope="module", autouse=True)
def _db():
    asyncio.run(create_all())
    yield


def test_delete_removes_media_tree():
    import uuid

    guide = create_guide(
        {"guideId": uuid.uuid4().hex, "title": "cascade-test", "formatVersion": "1.0"}
    )
    gid = guide["guideId"]
    # simulate uploaded media + index as the sync surface would write them
    media = guide_dir(gid) / "images"
    media.mkdir(parents=True, exist_ok=True)
    (media / "photo.jpg").write_bytes(b"fake-image")
    (guide_dir(gid) / "media_index.json").write_text("[]")
    assert guide_dir(gid).exists()

    assert mutation.delete_guide(gid) is True
    assert not guide_dir(gid).exists()
