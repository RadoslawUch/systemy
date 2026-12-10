# Klasyfikacja wina — Projekt A

Prosta aplikacja konsolowa w Pythonie do określania klasy wina na podstawie 13 cech chemicznych oraz zapisywania historii predykcji w bazie SQLite.

## Zawartość projektu
- `app.py` — główna aplikacja konsolowa (walidacja danych, predykcja, przegląd historii)
- `train_models.py` — trenowanie i porównanie modeli klasyfikacji
- `database.py` — zapis i odczyt historii predykcji w SQLite
- `data/wine.csv` — dane wejściowe (178 próbek, 13 cech, kolumny `target` i `target_name`)
- `models/wine_model.joblib` — zapisany model końcowy (`RandomForestClassifier`)
- `notebooks/analiza_i_model.ipynb` — analiza danych, wykresy i porównanie modeli
- `raport.pdf` — raport podsumowujący projekt
- `requirements.txt` — wymagane biblioteki

## Instalacja
```powershell
py -m pip install -r requirements.txt