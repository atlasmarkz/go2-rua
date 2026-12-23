"""Download one ProcTHOR validation house and the THOR objects it is built from, nothing else.

    python fetch_scene.py 415

Everything goes under ~/multinav (MLSPACES_ASSETS_DIR, MLSPACES_CACHE_DIR). MolmoSpaces would otherwise also set up
every other scene family, robot and grasp set on first use, so its version table is cut down before it is read.
"""

import os
from pathlib import Path
import sys

HOME = Path.home() / "multinav"
os.environ.setdefault("MLSPACES_ASSETS_DIR", str(HOME / "assets"))
os.environ.setdefault("MLSPACES_CACHE_DIR", str(HOME / "cache"))

import molmo_spaces.molmo_spaces_constants as constants  # noqa: E402

table = constants.DATA_TYPE_TO_SOURCE_TO_VERSION
wanted = {"scenes": ["procthor-10k-val"], "objects": ["thor"]}
kept = {kind: {source: table[kind][source] for source in sources} for kind, sources in wanted.items()}
table.clear()
table.update(kept)

from molmo_spaces.utils.lazy_loading_utils import install_scene_from_source_index  # noqa: E402

house = int(sys.argv[1])
constants.get_resource_manager()
print("installed", install_scene_from_source_index("procthor-10k-val", house))
for path in sorted((HOME / "assets/scenes/procthor-10k-val").glob(f"val_{house}*")):
    print(path.name, round(path.stat().st_size / 1e3), "kB")
