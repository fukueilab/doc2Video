"""インストール版（PyInstaller）の入口。本体は doc2video/desktop.py の main()。"""

import sys

from doc2video.desktop import main

if __name__ == "__main__":
    sys.exit(main())
