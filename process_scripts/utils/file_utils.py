"""File-related utility functions."""

import io
import json
import os
import re
import shutil
import tempfile

import urllib.parse as urlparse

import requests


def _get_naming_config():
    """Helper to determine root directory and prefix based on env variable."""
    tmp_prfx_env = os.getenv('TMPDIR_PRFX')
    
    if tmp_prfx_env:
        # If env var exists, use it to split into dir and prefix
        root_dir = os.path.dirname(tmp_prfx_env)
        prefix = os.path.basename(tmp_prfx_env)
    else:
        # Fallback: Current working directory, default prefix 'tmp_'
        root_dir = os.getcwd()
        prefix = "tmp_"
        
    return root_dir, prefix

def get_tmp_dpath():
    """Get the directory path to temporary files.
    
    If TMPDIR_PRFX is set, creates a temp dir matching that pattern.
    Otherwise, creates a temp dir in the current working directory.

    Args: n/a

    Returns:
    * tmp_dpath: directory path to temporary files
    """
    root_dir, prefix = _get_naming_config()

    # Ensure the root directory exists (e.g., if TMPDIR_PRFX points to a new folder)
    if root_dir:
        os.makedirs(root_dir, exist_ok=True)
    
    # Use mkdtemp instead of TemporaryDirectory.
    # mkdtemp persists until explicitly deleted (via clear_tmp_files),
    # whereas TemporaryDirectory might be garbage collected and deleted unexpectedly.
    tmp_dpath = tempfile.mkdtemp(prefix=prefix, dir=root_dir)

    return tmp_dpath


def clear_tmp_files():
    """Clear-up temporary files based on the prefix configuration.

    Args: n/a

    Returns: n/a
    """
    root_dir, prefix = _get_naming_config()

    # If the root directory doesn't exist, there is nothing to clear
    if not os.path.exists(root_dir):
        return

    for name in os.listdir(root_dir):
        if name.startswith(prefix):
            tmp_dpath = os.path.join(root_dir, name)
            # Check if it is actually a directory before removing
            if os.path.isdir(tmp_dpath):
                try:
                    shutil.rmtree(tmp_dpath)
                    print(f"Removed: {tmp_dpath}")
                except OSError as e:
                    print(f"Error removing {tmp_dpath}: {e}")


def find_files_by_suffix(root_dir, suffix):
    """Recursively find all the files with certain suffix (e.g. '.pdb').

    Args:
    * root_dir: root directory path
    * suffix: file name suffix

    Returns:
    * file_paths: full paths to all the matched files
    """

    file_paths = []
    for name in os.listdir(root_dir):
        full_path = os.path.join(root_dir, name)
        if os.path.isdir(full_path):
            file_paths.extend(find_files_by_suffix(full_path, suffix))
        elif name.endswith(suffix):
            file_paths.append(full_path)

    return file_paths


def recreate_directory(path):
    """Re-create the directory.

    Args:
    * path: path to the directory to be re-created

    Returns: n/a
    """

    if os.path.exists(path):
        shutil.rmtree(path)
    os.makedirs(path)


def unpack_archive(axv_fpath, root_dir):
    """Unpack a *.tar.gz / *.tgz / *.tar archive file to the specified directory.

    Args:
    * axv_fpath: path to the *.tar.gz / *.tgz / *.tar archive file
    * root_dir: directory path to unpack the archive file

    Returns:
    * axv_dpath: directory path to the unpacked archive file
    """

    regex = re.compile(r'\.(tar\.gz|tgz|tar)$')
    axv_fname = os.path.basename(axv_fpath)
    suffix = re.search(regex, axv_fname).group()
    axv_dname = axv_fname.replace(suffix, '')
    axv_dpath = os.path.join(root_dir, axv_dname)
    if os.path.exists(axv_dpath):
        shutil.rmtree(axv_dpath)
    os.makedirs(root_dir, exist_ok=True)
    shutil.unpack_archive(axv_fpath, root_dir)

    return axv_dpath


def make_archive(axv_dpath, axv_fpath):
    """Pack a directory into a *.tar.gz / *.tgz / *.tar archive file.

    Args:
    * axv_dpath: directory path to the unpacked archive file
    * axv_fpath: path to the *.tar.gz / *.tgz / *.tar archive file

    Return: n/a
    """

    regex = re.compile(r'\.(tar\.gz|tgz|tar)$')
    base_name = re.sub(regex, '', axv_fpath)
    axv_format = 'tar' if axv_fpath.endswith('.tar') else 'gztar'
    root_dir = os.path.dirname(axv_dpath)
    base_dir = os.path.basename(axv_dpath)
    axv_fpath_tmp = shutil.make_archive(base_name, axv_format, root_dir, base_dir)
    if axv_fpath_tmp != axv_fpath:
        os.rename(axv_fpath_tmp, axv_fpath)


def filename_from_url(url):
    """:return: detected filename as unicode or None"""
    # [ ] test urlparse behavior with unicode url
    fname = os.path.basename(urlparse.urlparse(url).path)
    if len(fname.strip(" \n\t.")) == 0:
        return None

    return fname


def download_file(url, output=None, overwrite=False, max_try_times=10):
    if output is None:
        output = filename_from_url(url) or 'download.tfold'

    if os.path.isfile(output) and not overwrite:
        print(f"exist file: {output}")
        return output

    ok = False
    for i in range(max_try_times):
        response = requests.get(url)
        if response.status_code != 200:
            continue

        with open(output, mode="wb") as f:
            f.write(response.content)
            ok = True
            break

    if not ok:
        print(f"failed to download {url}")
    return output if ok else None


def jload(f, mode='r', object_pairs_hook=None):
    """Load a .json file into a dictionary."""
    if not isinstance(f, io.IOBase):
        f = open(f, mode=mode)
    jdict = json.load(f, object_pairs_hook=object_pairs_hook)
    f.close()
    return jdict


def jdump(obj, f, mode="w", indent=4, default=str):
    """Dump a str or dictionary to a file in json format.
    Args:
        obj: An object to be written.
        f: A file handle or string path to the location on disk.
        mode: Mode for opening the file.
        indent: Indent for storing json dictionaries.
        default: A function to handle non-serializable entries; defaults to `str`.
    """
    is_fio = isinstance(f, io.IOBase)
    if not is_fio:
        folder = os.path.dirname(f)
        if folder != "":
            os.makedirs(folder, exist_ok=True)
        f = open(f, mode=mode)

    if isinstance(obj, (dict, list)):
        json.dump(obj, f, indent=indent, default=default)

    elif isinstance(obj, str):
        f.write(obj)
    else:
        raise ValueError(f"Unexpected type: {type(obj)}")

    if not is_fio:
        f.close()
