"""The same web on another machine: what is not in GitHub goes from one clone to the other (docs/portatil.md).

``bundle.py`` says what that is (``samples.py``, which few photos of the datasets), ``share.py`` offers it on the
local network or in a zip, ``receive.py`` puts it in its place, ``frontend.py`` brings the built web of the
version and ``check.py`` asks the web for everything it shows.
"""

#: Folder of the clone where the photos of the datasets go.
PHOTOS = "data/shared"
#: The machine profile that ``receive`` writes to place them.
PROFILE = "shared.local"
