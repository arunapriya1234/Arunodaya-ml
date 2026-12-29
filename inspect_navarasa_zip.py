import zipfile

path = r"C:\Users\aruna\Downloads\NAVARASA.zip"

with zipfile.ZipFile(path) as z:
    for name in z.namelist():
        if "readme" in name.lower() or name.lower().endswith((".csv", ".json", ".txt")):
            print(name)
