from risk.data import write_demo
from pathlib import Path
if __name__=="__main__":
    write_demo(Path(__file__).resolve().parent/"data")
