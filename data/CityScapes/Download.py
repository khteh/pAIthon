"""
Download and extract the Cityscapes dataset (leftImg8bit + gtFine, train/val/test).
https://ftp.cdc.gov/pub/Health_Statistics/NCHS
https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage
https://ftp.cdc.gov/pub/Health_Statistics/NCHS/datalinkage/linked_mortality
Credentials are read from the environment (or a .env file) if present:
    CITYSCAPES_USERNAME=...
    CITYSCAPES_PASSWORD=...
otherwise you are prompted for them.

Usage:
    python Download.py [output_dir]      # default: ./data
"""
import os, sys, re, zipfile, getpass
import requests
from dotenv import load_dotenv

LOGIN_URL = "https://www.cityscapes-dataset.com/login/"
DOWNLOAD_URL = "https://www.cityscapes-dataset.com/file-handling/?packageID={}"
# packageID -> expected archive name
PACKAGES = {
    1: "gtFine_trainvaltest.zip",
    3: "leftImg8bit_trainvaltest.zip",
}

def login(session: requests.Session, username: str, password: str) -> None:
    r = session.post(LOGIN_URL,
                     data={"username": username, "password": password, "submit": "Login"},
                     allow_redirects=False)
    # A successful login redirects (302); a failed one re-renders the login page (200).
    if r.status_code != 302:
        raise RuntimeError("Cityscapes login failed - check your username/password "
                           "and that your account has been approved.")

def download(session: requests.Session, package_id: int, out_dir: str) -> str:
    fallback = PACKAGES[package_id]
    with session.get(DOWNLOAD_URL.format(package_id), stream=True) as r:
        r.raise_for_status()
        if "text/html" in r.headers.get("Content-Type", ""):
            raise RuntimeError(f"Got an HTML page instead of {fallback}; "
                               "the session is probably not logged in.")
        m = re.search(r'filename="?([^";]+)"?', r.headers.get("Content-Disposition", ""))
        filename = m.group(1) if m else fallback
        path = os.path.join(out_dir, filename)
        total = int(r.headers.get("Content-Length", 0))
        if os.path.exists(path) and total and os.path.getsize(path) == total:
            print(f"{filename} already downloaded, skipping.")
            return path
        done = 0
        with open(path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                done += len(chunk)
                if total:
                    print(f"\r{filename}: {done / total:6.1%} ({done >> 20} / {total >> 20} MB)", end="", flush=True)
        print()
    return path

def extract(path: str, out_dir: str) -> None:
    print(f"Extracting {os.path.basename(path)} ...")
    with zipfile.ZipFile(path) as z:
        z.extractall(out_dir)

def main(out_dir: str = "data") -> None:
    load_dotenv()
    username = os.environ.get("CITYSCAPES_USERNAME") or input(
        "What is your Cityscapes username? (https://www.cityscapes-dataset.com) ")
    password = os.environ.get("CITYSCAPES_PASSWORD") or getpass.getpass(
        "What is your Cityscapes password? ")

    os.makedirs(out_dir, exist_ok=True)
    with requests.Session() as session:
        login(session, username, password)
        for package_id in PACKAGES:
            extract(download(session, package_id, out_dir), out_dir)
    print(f"Done. Images in {os.path.join(out_dir, 'leftImg8bit')}, "
          f"labels in {os.path.join(out_dir, 'gtFine')}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/CityScapes")
