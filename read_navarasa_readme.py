import zipfile

path = r"C:\Users\aruna\Downloads\NAVARASA.zip"

with zipfile.ZipFile(path) as z:
    content = z.read("NAVARASA/README.md").decode("utf-8", errors="replace")
    print(content)
