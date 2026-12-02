import numpy as np
import tifffile
from PIL import Image

from jdll_unet.geometry import DomainReader
from jdll_unet.source_cache import choose


def test_source_subset_maximizes_reads():
    assert choose([("a",200,200),("b",100,140),("c",100,130)],200) == {"b","c"}


def test_planned_cache_keeps_originals_and_cleans_backing(tmp_path):
    a = np.arange(64*64,dtype=np.uint8).reshape(64,64)
    paths = [tmp_path/"tiled.tif",tmp_path/"memory.png",tmp_path/"overflow.png"]
    tifffile.imwrite(paths[0],a,tile=(16,16),compression="deflate")
    for path in paths[1:]:
        Image.fromarray(a).save(path)
    reader = DomainReader(4096+512)
    reader.plan_sources(dict(zip(paths,(3,6,2))),tmp_path)
    assert reader.source_cache.resident == {str(paths[1])}
    for p in paths*2:
        np.testing.assert_array_equal(reader.read(p,selection=(slice(9,24),slice(21,40))),a[9:24,21:40])
        assert reader.bytes+reader.source_cache.bytes <= reader.max_bytes
    assert str(paths[2]) in reader.source_cache.backing
    reader.close()
    assert sorted(tmp_path.iterdir()) == sorted(paths)
