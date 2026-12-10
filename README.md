# Projekt A: Klasyfikacja jakości wina (Wine Quality Classification)

Aplikacja konsolowa w języku Python służąca do klasyfikacji próbek wina na podstawie 13 cech fizykochemicznych oraz zapisywania historii predykcji w lokalnej bazie danych SQLite.

## Struktura projektu
- data/wine.csv - zbiór danych wejściowych (178 rekordów, 13 cech numerycznych, kolumny target oraz target_name)
- notebooks/analiza_i_model.ipynb - notatnik z eksploracyjną analizą danych (EDA), wykresami oraz porównaniem modeli
- models/wine_model.joblib - zapisany model klasyfikacyjny (RandomForestClassifier)
- database.py - obsługa bazy SQLite (init_db, save_prediction, get_history)
- train_models.py - skrypt trenujący i porównujący 3 modele (LogisticRegression, KNN, RandomForest)
- app.py - aplikacja konsolowa (CLI) z walidacją danych wejściowych, predykcją oraz podglądem historii
- requirements.txt - lista wymaganych bibliotek Pythona
- README.md - dokumentacja projektu i instrukcja uruchomienia
- raport.pdf - raport końcowy z podsumowaniem analizy, wyników modeli i działania aplikacji

## Instalacja bibliotek
py -m pip install -r requirements.txt

## Trenowanie modeli
py train_models.py

## Uruchomienie aplikacji
py app.py
