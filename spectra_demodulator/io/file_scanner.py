from pathlib import Path


def scan_spectrum_files(root, patterns=(".txt", ".csv"), recursive=True):
    """
    Scan a folder for spectrum files.

    :param root: root directory to scan.
    :param patterns: tuple of file extensions.
    :param recursive: whether to scan recursively.
    :return: list of file paths.
    """
    root_path = Path(root)
    if recursive:
        candidates = root_path.rglob("*")
    else:
        candidates = root_path.glob("*")

    files = []
    patterns = tuple(p.lower() for p in patterns)
    for path in candidates:
        if path.is_file() and path.suffix.lower() in patterns:
            files.append(path)
    return files
