"""Choose decoded images for a small run and cache remaining compressed TIFF chunks."""

import math
import os
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path
from jdll_roi.cache import ChunkCache, choose

import numpy as np


def describe(reader, fmt):
    if fmt == "NPY":
        return "mapped", reader.array.nbytes
    if fmt == "TIFF":
        s = reader.series[0]
        mapped = s.dataoffset is not None and s[0].is_memmappable
        return "mapped" if mapped else "tiles", math.prod(s.shape)*s.dtype.itemsize
    from PIL import ImageMode
    bands = 3 if reader.mode=="P" else len(reader.getbands())
    return "full", math.prod(reader.size)*bands*np.dtype(ImageMode.getmode(reader.mode).typestr).itemsize


class SourceCache(ChunkCache):
    def __init__(self,reader,reads,directory,workers):
        self.budget = reader.max_bytes // (1+workers)
        self.temporary = None
        self.backing = {}
        super().__init__()
        self.directory = directory
        info = {os.path.abspath(p): reader.session.read(p,describe,pixels=False) for p in reads}
        counts = {os.path.abspath(p):n for p,n in reads.items()}
        self.resident = choose([(k,size,counts[k]) for k,(kind,size) in info.items() if kind!="mapped"],self.budget)
        self.full = {k for k,(kind,_) in info.items() if kind == "full" and counts[k]>1} - self.resident

    def __getstate__(self):
        return {**vars(self),"temporary":None,"blocks":OrderedDict(),"bytes":0}

    def store_backing(self,path,array):
        if path not in self.full or path in self.backing:
            return
        if self.temporary is None:
            self.temporary = tempfile.TemporaryDirectory(prefix=".decoded-",dir=self.directory,ignore_cleanup_errors=True)
        folder = Path(self.temporary.name)
        free = shutil.disk_usage(folder).free
        if free < array.nbytes+4096:
            raise OSError(f"{path} requires {array.nbytes} bytes of temporary decoded storage; {free} bytes are free on {folder.anchor}.")
        dest = folder/f"{len(self.backing)}.npy"
        np.save(dest,array,allow_pickle=False)
        self.backing[path] = str(dest)

    def close(self):
        self.blocks.clear()
        self.backing.clear()
        if self.temporary is not None:
            self.temporary.cleanup()
