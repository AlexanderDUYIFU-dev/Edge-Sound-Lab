"""Acquire public LOCATA development Task 1, DICIT only, verified by ZIP CRC."""

import re
import zipfile
from pathlib import Path

import fetch_pump as remote


def main():
    remote.URL = "https://zenodo.org/records/3630471/files/dev.zip?download=1"
    remote.SIZE = 6207354195
    remote.CACHE = Path("data/locata-parts")
    remote.CACHE.mkdir(exist_ok=True, parents=True)
    a = remote.Archive()
    a.add(remote.SIZE - 2**20, remote.SIZE)
    with zipfile.ZipFile(a) as z:
        entries = sorted(z.infolist(), key=lambda m: m.header_offset)
        recordings = sorted(
            {
                m.filename.split("/")[2]
                for m in entries
                if re.fullmatch(
                    "dev/task1/recording[0-9]+/dicit/audio_array_dicit.wav", m.filename
                )
            }
        )
        print(recordings, flush=True)
        for name in recordings:
            ids = [
                i
                for i, m in enumerate(entries)
                if m.filename.startswith(f"dev/task1/{name}/dicit/")
                and re.fullmatch(
                    r"(audio_array_dicit\.wav|position_(array_dicit|source_loudspeaker\d+)\.txt)",
                    Path(m.filename).name,
                )
            ]
            if len(ids) != 3:
                raise ValueError(f"Check array layout in {name}")
            start, end = (
                entries[ids[0]].header_offset,
                entries[ids[-1] + 1].header_offset,
            )
            if end - start > 60000000:
                raise ValueError("Unexpected member layout")
            a.add(start, end)
            out = Path("data/locata") / name
            out.mkdir(exist_ok=True, parents=True)
            for i in ids:
                raw = z.read(entries[i])
                path = out / Path(entries[i].filename).name
                if path.exists() and path.read_bytes() != raw:
                    raise ValueError("Existing file differs")
                if not path.exists():
                    path.write_bytes(raw)
            print(name, end - start, flush=True)
            a.regions.pop()


if __name__ == "__main__":
    main()
