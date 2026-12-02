"""Choose decoded images for a small run and cache remaining compressed TIFF chunks."""

import itertools
import math
import os
import shutil
import tempfile
from collections import OrderedDict
from pathlib import Path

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


def choose(entries, budget):
    """Entries are (path, decoded bytes, expected draws), one per original source."""
    best = (-1,0)
    chosen = ()
    for count in range(len(entries)+1):
        for group in itertools.combinations(sorted(entries),count):
            size = sum(row[1] for row in group)
            score = sum(row[2] for row in group), -size
            if size <= budget and score > best:
                chosen,best = group,score
    return {path for path,_,_ in chosen}


class SourceCache:
    def __init__(self,reader,reads,directory,workers):
        self.budget = reader.max_bytes // (1+workers)
        self.temporary = None
        self.backing = {}
        self.blocks = OrderedDict()
        self.bytes = 0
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

    def trim(self,limit):
        while self.blocks and self.bytes>limit:
            self.bytes -= self.blocks.popitem(last=False)[1].nbytes

    def region(self,key,array,selection,limit):
        """Only decompressed blocks consume the shared tile budget."""
        spans = [s.indices(n) for s,n in zip(selection,array.shape)]
        if len(spans)!=len(array.shape) or any(t!=1 or hi<=lo for lo,hi,t in spans):
            return np.asarray(array[selection])
        target = np.empty(tuple(hi-lo for lo,hi,_ in spans),array.dtype)
        for offsets in itertools.product(*(range(lo//c,(hi-1)//c+1) for (lo,hi,_),c in zip(spans,array.chunks))):
            block_key = key,offsets
            block = self.blocks.pop(block_key,None)
            start = [i*c for i,c in zip(offsets,array.chunks)]
            if block is None:
                block = np.asarray(array[tuple(slice(a,min(n,a+c)) for a,c,n in zip(start,array.chunks,array.shape))])
                if block.nbytes <= limit:
                    self.trim(limit-block.nbytes)
                    self.blocks[block_key] = block
                    self.bytes += block.nbytes
            else:
                self.blocks[block_key] = block
            low = [max(a,s[0]) for a,s in zip(start,spans)]
            high = [min(a+n,s[1]) for a,n,s in zip(start,block.shape,spans)]
            src = tuple(slice(l-a,h-a) for l,h,a in zip(low,high,start))
            dst = tuple(slice(l-s[0],h-s[0]) for l,h,s in zip(low,high,spans))
            target[dst] = block[src]
        return target

    def close(self):
        self.blocks.clear()
        self.backing.clear()
        if self.temporary is not None:
            self.temporary.cleanup()
