import sys
sys.path.insert(0, "src")
from rag.ingest.parse_pdf import _md_parse_row

line = "| the UCF<br>~~C~~C | C<br>~~5~~0 dataset. | dataset. |"
cells = _md_parse_row(line)
print("Cleaned cells:", cells)

line2 = "| **333.73** | ~~old~~ new |"
print("Bold/strike:", _md_parse_row(line2))

line3 = "| Method | MAE | MSD |"
print("Normal:", _md_parse_row(line3))
