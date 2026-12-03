"""Download the cornea share (sciebo public link) into a folder, file by file via WebDAV, skipping files that
already exist with the right size. cornea_download.py <share token> <dest dir>"""
import re
import sys
import urllib.parse
import urllib.request
import base64
from pathlib import Path

tok, dest = sys.argv[1], Path(sys.argv[2])
BASE = "https://uni-koeln.sciebo.de/public.php/webdav/"
auth = "Basic " + base64.b64encode(f"{tok}:".encode()).decode()
req = urllib.request.Request(BASE, method="PROPFIND", headers={"Depth": "infinity", "Authorization": auth})
x = urllib.request.urlopen(req, timeout=120).read().decode()
files = [(urllib.parse.unquote(h).replace("/public.php/webdav/", ""), int(s)) for h, s in
         re.findall(r"<d:href>([^<]+)</d:href>.*?<d:getcontentlength>(\d+)</d:getcontentlength>", x, re.S)]
print(len(files), "files", round(sum(s for _, s in files) / 1e9, 2), "GB", flush=True)
for k, (rel, size) in enumerate(files):
    out = dest / rel
    if not rel or rel.endswith("/") or ".." in Path(rel).parts:
        continue
    if out.exists() and out.stat().st_size == size:
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    r = urllib.request.Request(BASE + urllib.parse.quote(rel), headers={"Authorization": auth})
    tmp = out.with_suffix(out.suffix + ".part")
    with urllib.request.urlopen(r, timeout=600) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 22):
            fh.write(chunk)
    tmp.rename(out)
    if k % 25 == 0:
        print(k, rel, flush=True)
print("done", flush=True)
