"""Read contiguous ZIP members from the public DCASE development archive."""

import hashlib
import re
import time
import zipfile
from collections import defaultdict
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

URL = "https://zenodo.org/records/3678171/files/dev_data_pump.zip?download=1"
SIZE = 1031279015
CACHE = Path("data/parts")
OUT = Path("data/pump")
PER_CLASS = 16


def block(start, end):
    part = CACHE / f"{start}-{end}"
    if part.exists() and part.stat().st_size == end - start:
        return part.read_bytes()
    request = Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
    for i in range(4):
        try:
            with urlopen(request, timeout=90) as response:
                expected = f"bytes {start}-{end - 1}/{SIZE}"
                if (
                    response.status != 206
                    or response.headers["Content-Range"] != expected
                ):
                    raise ValueError("Server did not honor range")
                data = response.read()
                if len(data) != end - start:
                    raise OSError("truncated response")
                part.write_bytes(data)
                return data
        except (HTTPError, OSError) as e:
            if i == 3:
                raise
            time.sleep(60 if getattr(e, "code", 0) == 429 else 2**i)


class Archive:
    """Sparse read-only view. The final megabyte contains the ZIP directory."""

    def __init__(self):
        self.pos = 0
        self.regions = []

    def add(self, start, end):
        self.regions.append((start, block(start, end)))

    def seek(self, pos, whence=0):
        self.pos = [0, self.pos, SIZE][whence] + pos
        return self.pos

    def tell(self):
        return self.pos

    def seekable(self):
        return True

    def read(self, n=-1):
        end = SIZE if n < 0 else min(SIZE, self.pos + n)
        start = self.pos
        for offset, buf in self.regions:
            if offset <= start and end <= offset + len(buf):
                self.pos = end
                return buf[start - offset : end - offset]
        raise OSError(f"uncached archive region {start}-{end}")


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    archive = Archive()
    archive.add(SIZE - 1048576, SIZE)
    with zipfile.ZipFile(archive) as z:
        members = sorted(z.infolist(), key=lambda m: m.header_offset)
        groups = defaultdict(list)
        for idx, m in enumerate(members):
            match = re.search(
                r"(?:^|/)test/(normal|anomaly)_id_(\d+)_(\d+)\.wav$", m.filename
            )
            if match:
                groups[match[1], match[2]].append(idx)
        print({k: (len(v), v[0], v[-1]) for k, v in groups.items()}, flush=True)
        if len(groups) != 8 or min(map(len, groups.values())) < PER_CLASS:
            raise ValueError("Unexpected dataset layout")
        checks = []
        for key, ids in sorted(groups.items()):
            take = ids[:PER_CLASS]
            if take[-1] - take[0] > 2 * PER_CLASS:
                raise ValueError("Members are not contiguous")
            end = (
                members[take[-1] + 1].header_offset
                if take[-1] + 1 < len(members)
                else SIZE
            )
            archive.add(members[take[0]].header_offset, end)
            for i in take:
                m = members[i]
                raw = z.read(m)  # verifies ZIP CRC
                file = OUT / Path(m.filename).name
                if file.exists() and file.read_bytes() != raw:
                    raise ValueError("Existing recording differs")
                if not file.exists():
                    file.write_bytes(raw)
                checks.append(hashlib.sha256(raw).hexdigest() + "  " + file.name)
            print(key, len(take), "CRC checked", flush=True)
        (OUT / "SHA256SUMS").write_text("\n".join(checks) + "\n")


if __name__ == "__main__":
    main()
