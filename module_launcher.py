import subprocess
import sys
from pathlib import Path


MODULES = {
    "1": ("Hasta Mudra Detection", "run_hasta_mudra.py"),
    "2": ("Navarasa Facial Expression Recognition", "run_navarasa.py"),
    "3": ("Body Posture Detection", "run_body_posture.py"),
}


def main():
    project_root = Path(__file__).resolve().parent
    while True:
        print("\nArunodaya NrityaSetu - Independent AI Modules")
        for choice, (label, _script) in MODULES.items():
            print(f"{choice}. {label}")
        print("4. Exit")
        choice = input("Choose a module to run: ").strip()

        if choice == "4":
            return
        if choice not in MODULES:
            print("Please choose 1, 2, 3, or 4.")
            continue

        label, script = MODULES[choice]
        print(f"\nLaunching {label}...\n")
        result = subprocess.run(
            [sys.executable, str(project_root / script)],
            cwd=project_root,
            check=False,
        )
        if result.returncode:
            print(f"{label} exited with status {result.returncode}.")
        input("\nPress Enter to return to the module menu.")


if __name__ == "__main__":
    main()
