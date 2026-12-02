"""医用データ科学II：授業用Python環境の確認。"""
import importlib
import sys

print("使用中のPython:", sys.executable)
print("Pythonのバージョン:", sys.version.split()[0])
modules = {}
errors = []
for name, label in [("numpy", "NumPy"), ("matplotlib", "matplotlib"),
                    ("sklearn", "scikit-learn"), ("torch", "PyTorch"),
                    ("pandas", "pandas")]:
    try:
        module = importlib.import_module(name)
        modules[name] = module
        print(f"{label}: {module.__version__}")
    except Exception as exc:
        errors.append(f"{label}: {type(exc).__name__}: {exc}")
        print(f"{label}: 読み込みに失敗しました")

if "numpy" in modules and "torch" in modules:
    try:
        tensor = modules["torch"].from_numpy(modules["numpy"].array([1.0]))
        print("NumPyからPyTorchへの変換:", tensor)
        if tensor.numel() != 1 or tensor.item() != 1.0:
            raise ValueError("変換結果が期待値と異なります")
    except Exception as exc:
        errors.append(f"NumPyとPyTorchの連携: {type(exc).__name__}: {exc}")

if errors:
    print("\n確認できなかった項目:")
    for error in errors:
        print(" -", error)
    print("授業用環境を有効にしているか確認し、エラーを教員・TAに知らせてください。")
    sys.exit(1)
print("\n必要なライブラリとNumPy・PyTorchの連携を確認できました。")
