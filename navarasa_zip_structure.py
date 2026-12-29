import zipfile

path = r"C:\Users\aruna\Downloads\NAVARASA.zip"

with zipfile.ZipFile(path) as z:
    print("ZIP CONTENTS:")
    for name in z.namelist():
        print(name)
