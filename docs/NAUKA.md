# Nauka projektu od zera

Ten plik tłumaczy cały projekt od podstaw. Nie trzeba wcześniej znać sieci neuronowych ani ONNX.

**Jak się uczyć:** jedna lekcja naraz, po kolei, około 20–30 minut każda. W każdej lekcji:

1. przeczytaj wyjaśnienie,
2. wykonaj „Zrób sam”,
3. odpowiedz na pytania **na głos**, a dopiero potem rozwiń odpowiedzi.

Jeśli odpowiedź nie idzie, wróć do lekcji. Następna i tak na niej stoi.

| Lekcja | O czym | Najważniejszy plik |
|---|---|---|
| [1](#lekcja-1-co-robi-ten-projekt) | co robi cały projekt | `api/index.html` (strona) |
| [2](#lekcja-2-zdjęcie-to-liczby) | jak zdjęcie staje się liczbami | `api/preprocess.py` |
| [3](#lekcja-3-co-to-jest-sieć-neuronowa) | co to jest sieć neuronowa | `src/model.py` |
| [4](#lekcja-4-jak-sieć-się-uczy) | jak sieć się uczy | `src/train.py` |
| [5](#lekcja-5-dane-i-uczciwy-egzamin) | dane i uczciwy egzamin | `src/data.py`, `src/crossval.py` |
| [6](#lekcja-6-jak-ocenić-model) | metryki i próg `unknown` | `src/evaluate.py` |
| [7](#lekcja-7-onnx) | ONNX | `src/export_onnx.py`, `src/check_onnx.py` |
| [8](#lekcja-8-kwantyzacja-int8) | kwantyzacja INT8 i pomiar czasu | `src/quantize.py`, `src/benchmark.py` |
| [9](#lekcja-9-api) | API | `api/main.py` |
| [10](#lekcja-10-docker-i-testy) | Docker i testy | `docker/Dockerfile`, `tests/` |

**Przygotowanie.** Do ćwiczeń wystarczy Docker. W folderze projektu uruchom `docker compose up` i zostaw to okno otwarte. Ćwiczenia z Pythonem wpisuje się w drugim oknie, po uruchomieniu:

```bash
docker compose exec api python
```

Pojawi się `>>>`. Wklejaj linie z ćwiczeń, a na końcu wyjdź przez `exit()`.

---

## Lekcja 1. Co robi ten projekt

Wysyłam zdjęcie produktu ze sklepu, a program odpowiada, co to jest. Zna 81 produktów: owoce, warzywa i kartony. Gdy nie jest pewny, odpowiada `unknown`, czyli „nie wiem”. Takie zadanie, czyli wybór jednej nazwy z listy, to **klasyfikacja**, a nazwy na liście to **klasy**.

```
5421 zdjęć → uczenie → plik modelu → mniejszy plik → API → Docker
             PyTorch    ONNX          INT8            FastAPI
```

- **Uczenie** robi się raz, na komputerze autora. Powstaje z tego plik z modelem.
- **Używanie** modelu dzieje się za każdym razem, gdy ktoś wyśle zdjęcie. Do tego wystarczy plik modelu i mały program.

To rozdzielenie jest sensem całego projektu. Do uczenia potrzebny jest duży PyTorch, a do używania już nie. Dlatego model jest zapisany w formacie ONNX.

Porównanie: uczenie to nauka do egzaminu, plik modelu to wiedza w głowie, a API to okienko, w którym ktoś zadaje pytanie i dostaje odpowiedź.

**Zrób sam.** Otwórz <http://localhost:8000>, kliknij po kolei wszystkie przykłady i dodaj jedno własne zdjęcie. Zobacz, kiedy pojawia się `unknown`.

**Pytania**

1. Co wchodzi do programu, a co z niego wychodzi?
2. Czym różni się uczenie od używania modelu?
3. Po co jest odpowiedź `unknown`?

<details><summary>Odpowiedzi</summary>

1. Wchodzi zdjęcie, wychodzi nazwa jednego z 81 produktów albo `unknown`, a do tego trzy najlepsze klasy z prawdopodobieństwami.
2. Uczenie robi się raz i powstaje z niego plik modelu. Używanie to odpowiedź na jedno zdjęcie, model się przy tym nie zmienia.
3. Model musi wybrać coś z 81 klas, nawet gdy na zdjęciu jest świątynia. Bez `unknown` podałby złą nazwę tak, jakby był pewny.

</details>

---

## Lekcja 2. Zdjęcie to liczby

Komputer nie widzi banana, tylko liczby. Każdy punkt zdjęcia (**piksel**) to trzy liczby od 0 do 255: ile jest czerwonego, zielonego i niebieskiego. Żółty to dużo czerwonego i zielonego, a mało niebieskiego.

Zanim zdjęcie trafi do modelu, przechodzi **preprocessing**, czyli przygotowanie. Zawsze te same kroki:

| Krok | Co się dzieje | Po co |
|---|---|---|
| 1 | krótszy bok do 256 pikseli | każde zdjęcie ma podobną wielkość |
| 2 | wycięcie środka 224 × 224 | sieć przyjmuje tylko taki kwadrat |
| 3 | dzielenie przez 255 | liczby od 0 do 1 zamiast od 0 do 255 |
| 4 | normalizacja | liczby wokół zera, takie jak w pierwszej nauce sieci |
| 5 | zmiana kolejności na kolor, wiersz, kolumna | tak czyta je sieć |

Normalizacja to odjęcie średniej i podzielenie przez odchylenie. Przykład z pliku `banan.jpg`: środkowy piksel ma 255 czerwonego, średnia czerwieni to 0,485, a odchylenie 0,229:

```
255 / 255 = 1,0
(1,0 − 0,485) / 0,229 = 2,249
```

Na końcu powstaje **tensor**, czyli tabela liczb o kształcie `(1, 3, 224, 224)`: jedno zdjęcie, 3 kolory, 224 wiersze, 224 kolumny. To razem 150 528 liczb.

**Zrób sam.** Wpisz w Pythonie z kontenera:

```python
from PIL import Image
from api.preprocess import preprocess
zdjecie = Image.open("samples/banan.jpg")
zdjecie.size
tensor = preprocess(zdjecie)
tensor.shape
tensor[0, 0, 112, 112]
```

Ostatnia linia pokaże 2,249, czyli tę samą liczbę co wyżej. Potem otwórz `api/preprocess.py` i znajdź w kodzie każdy z pięciu kroków.

**Pytania**

1. Co oznaczają cztery liczby w kształcie `(1, 3, 224, 224)`?
2. Dlaczego przygotowanie zdjęcia w API musi być takie samo jak podczas uczenia?
3. Co się stanie z produktem, który leży przy krawędzi zdjęcia?

<details><summary>Odpowiedzi</summary>

1. Liczba zdjęć, kolory, wiersze i kolumny.
2. Model nauczył się na liczbach przygotowanych w jeden sposób. Inne liczby to dla niego inne zdjęcie i odpowiadałby gorzej. Pilnuje tego `tests/test_preprocess.py`.
3. Może zostać obcięty, bo model widzi tylko środek. Strona pokazuje ten wycinek w kroku 2.

</details>

---

## Lekcja 3. Co to jest sieć neuronowa

Sieć to długi wzór. Wchodzi do niego 150 528 liczb ze zdjęcia, a wychodzi 81 liczb, po jednej na produkt. W środku wzoru jest 11,2 miliona liczb, które można zmieniać. To **wagi**. Cała wiedza modelu to te wagi.

Sieć składa się z **warstw**. Wynik jednej warstwy wchodzi do następnej. Najważniejsza jest **konwolucja**: małe okienko, które przesuwa się po zdjęciu i szuka jednego wzoru. Przykład z jednym wierszem pikseli i okienkiem `[−1, 1]`, czyli „prawy minus lewy”:

```
piksele:   10   10   200   200
wynik:        0    190     0
```

Duża liczba pojawiła się dokładnie tam, gdzie jest krawędź. Pierwsze warstwy znajdują krawędzie i kolory, następne faktury i kształty, a ostatnie całe fragmenty produktów. Okienek nikt nie wymyśla ręcznie, sieć znajduje je podczas uczenia.

**ResNet-18** to gotowy projekt sieci z 18 warstwami z wagami. Ma skróty: wejście grupy warstw dodaje się do jej wyniku. Dzięki temu głęboka sieć daje się uczyć.

**Transfer learning.** Nie zaczynam od zera. Biorę sieć nauczoną na ponad milionie zdjęć z bazy ImageNet, która zna już krawędzie i kształty. Zmieniam tylko ostatnią warstwę, bo stara miała 1000 wyjść, a ja potrzebuję 81:

```python
model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
```

Porównałem trzy sposoby (wynik na teście):

| Sposób | Co się uczy | Wynik |
|---|---|---|
| tylko ostatnia warstwa, czyli zamrożony backbone (`frozen`) | nowa warstwa, reszta ma stałe wagi z ImageNet | 73,7% |
| **fine-tuning** (`finetune`) | cała sieć, start z ImageNet | **85,2%** |
| od zera (`scratch`) | cała sieć, start z losowych wag | 63,7% |

Porównanie: osoba, która zna już angielski, szybciej nauczy się niemieckiego niż ktoś, kto uczy się dopiero mówić.

**Zrób sam.** Otwórz `src/model.py`. Znajdź w `build_model` miejsce, w którym powstaje różnica między trzema sposobami. To tylko dwa warunki `if`.

**Pytania**

1. Co to są wagi i ile ich jest?
2. Dlaczego trzeba było wymienić ostatnią warstwę?
3. Dlaczego uczenie od zera dało najgorszy wynik?
4. Co robi `param.requires_grad = False`?

<details><summary>Odpowiedzi</summary>

1. Liczby we wzorze sieci, które zmienia uczenie. Jest ich 11,2 miliona.
2. Stara dawała 1000 wyników dla klas ImageNet, a moich klas jest 81.
3. Zdjęć do nauki jest tylko 2494. To za mało, żeby nauczyć 11 milionów wag od początku.
4. Zamraża wagę: uczenie jej nie zmieni. Nowa ostatnia warstwa powstaje po tej linii, więc nadal się uczy.

</details>

---

## Lekcja 4. Jak sieć się uczy

Uczenie to cztery kroki powtarzane tysiące razy:

1. sieć zgaduje,
2. liczę, jak bardzo się pomyliła (**strata**),
3. liczę, w którą stronę zmienić każdą wagę (**gradient**),
4. zmieniam wagi o mały krok (**learning rate**).

Te cztery kroki to pięć linii w `src/train.py`:

```python
optimizer.zero_grad()              # kasuje gradienty z poprzedniego kroku
outputs = model(images)            # 1. sieć zgaduje
loss = criterion(outputs, labels)  # 2. strata
loss.backward()                    # 3. gradienty
optimizer.step()                   # 4. zmiana wag
```

**Przykład na kartce.** Sieć z jedną wagą: `wynik = waga × 2`. Ma wyjść 10, a waga to teraz 3.

```
zgaduje:    3 × 2 = 6
strata:     (6 − 10)² = 16
gradient:   2 × (6 − 10) × 2 = −16
nowa waga:  3 − 0,1 × (−16) = 4,6        (0,1 to learning rate)
sprawdzam:  4,6 × 2 = 9,2, strata (9,2 − 10)² = 0,64
```

Po jednym kroku strata spadła z 16 do 0,64. Prawdziwa sieć robi to samo, tylko dla 11,2 miliona wag naraz.

Strata w tym projekcie to **cross-entropy**. Patrzy na prawdopodobieństwo, które sieć dała właściwej klasie: dla 0,99 strata to 0,01, dla 0,5 to 0,69, a dla czystego zgadywania (1/81) to 4,39.

| Słowo | Znaczenie | U mnie |
|---|---|---|
| batch | porcja zdjęć w jednym kroku | 32 |
| epoka | jedno przejście przez wszystkie zdjęcia do nauki | 20 epok |
| learning rate | wielkość kroku, po każdych 7 epokach 10 razy mniejsza | 0,01 |
| augmentacja | losowe wycięcie, odbicie i zmiana jasności, żeby sieć nie uczyła się zdjęć na pamięć | `src/images.py` |
| przeuczenie | świetny wynik na zdjęciach do nauki, słaby na nowych | |

**Zrób sam.** Policz następny krok z kartki, zaczynając od wagi 4,6. Potem otwórz `results/history/finetune_lr0.01.csv` i zobacz, jak `train_loss` spada z 2,20 do 0,01.

**Pytania**

1. Co mówi strata, a co gradient?
2. Co się stanie, gdy learning rate będzie za duży, a co, gdy za mały?
3. Po co jest `zero_grad()`?
4. Jak rozpoznać przeuczenie?

<details><summary>Odpowiedzi</summary>

Krok z kartki: 4,6 × 2 = 9,2, gradient 2 × (9,2 − 10) × 2 = −3,2, nowa waga 4,6 + 0,32 = 4,92, wynik 9,84.

1. Strata mówi, jak bardzo sieć się pomyliła. Gradient mówi, w którą stronę i jak mocno zmiana wagi zmieni stratę.
2. Za duży przeskakuje dobre miejsce i strata skacze. Za mały uczy bardzo wolno.
3. PyTorch dodaje nowe gradienty do starych, więc przed każdym krokiem trzeba je skasować.
4. Strata na zdjęciach do nauki dalej maleje, a na walidacji zaczyna rosnąć.

</details>

---

## Lekcja 5. Dane i uczciwy egzamin

Zdjęcia dzielę na trzy części:

| Część | Ile zdjęć | Porównanie | Do czego |
|---|---|---|---|
| train | 2494 | podręcznik | uczenie wag |
| val | 442 | próbny egzamin | wybór ustawień |
| test | 2485 | prawdziwy egzamin | wynik końcowy |

Gdyby w egzaminie były zadania z podręcznika, wynik byłby za dobry. To **wyciek danych**. W zbiorze są zdjęcia zrobione chwilę po sobie, prawie identyczne. Dlatego `src/data.py` znajduje takie zdjęcia i trzyma je zawsze w tej samej części.

**Najważniejsza historia projektu.** Na walidacji było 98,6%, a na teście 85,2%. Zdjęcia w walidacji pochodziły z tych samych sklepów co zdjęcia do nauki: to samo światło, te same półki. Próbny egzamin był za łatwy.

Rozwiązanie jest w `src/crossval.py`. Zdjęcia dzielę na **sceny**, czyli grupy podobnych ujęć, w przybliżeniu jedna półka. Cała scena trafia albo do nauki, albo do sprawdzenia. Uczę pięć modeli, za każdym razem sprawdzając na innej części. Średnia wyszła **85,9%**, czyli prawie tyle co na teście.

**Zrób sam.** W folderze `data/GroceryStoreDataset/train/Fruit/Orange` porównaj zdjęcia `Orange_026.jpg` i `Orange_056.jpg`. Powiedz na głos, dlaczego nie mogą trafić do dwóch różnych części. Potem znajdź oba w pliku `data/splits/train.csv`.

**Pytania**

1. Po co trzy części, skoro wystarczyłyby dwie?
2. Skąd wzięła się różnica między 98,6% a 85,2%?
3. Dlaczego nie użyłem gotowej walidacji ze zbioru?

<details><summary>Odpowiedzi</summary>

1. Na walidacji wybieram ustawienia, więc pośrednio dopasowuję do niej model. Wynik końcowy musi pochodzić ze zdjęć, które w niczym nie pomagały.
2. Walidacja była z tych samych sklepów co nauka, a test z innych.
3. Ma tylko 60 z 81 klas. O pozostałych 21 nic by nie powiedziała.

</details>

---

## Lekcja 6. Jak ocenić model

**Accuracy** to odsetek dobrych odpowiedzi: 85,2%. Ma wadę: częsty produkt liczy się w niej bardziej niż rzadki.

**F1** ocenia jedną klasę. Przykład: na zdjęciach jest 10 bananów, model powiedział „banan” 12 razy i 8 razy miał rację.

```
precyzja:  8 / 12 = 0,67     (ile z jego „bananów” to banany)
czułość:   8 / 10 = 0,80     (ile bananów znalazł)
F1:        2 × 0,67 × 0,80 / (0,67 + 0,80) = 0,73
```

**Macro-F1** to średnia F1 ze wszystkich 81 klas. Rzadka klasa waży tyle samo co częsta. To główna metryka projektu: 0,867.

**Przedział ufności** 83,7–86,6% mówi, jak bardzo wynik mógłby się zmienić na innym zestawie zdjęć. Dlatego nie twierdzę, że jestem lepszy od publikacji, która ma 84,0%: ta liczba mieści się w moim przedziale.

**Softmax.** Sieć daje 81 zwykłych liczb (**logity**). Softmax zamienia je na prawdopodobieństwa, które razem dają 1. Przykład dla trzech klas:

```
logity:    2       1       0
e^logit:   7,39    2,72    1       suma 11,11
wynik:     0,67    0,24    0,09
```

**Próg.** Gdy najwyższe prawdopodobieństwo jest mniejsze niż 0,96, odpowiedzią jest `unknown`. Próg zatrzymuje 85% błędów, ale odrzuca też 27% dobrych odpowiedzi. Wybrałem go na walidacji po scenach z lekcji 5, nie na teście.

**Gdzie model się myli.** Z 68 zdjęć satsum 47 nazwał pomarańczami. Te owoce różnią się głównie wielkością, której na zdjęciu nie widać.

**Zrób sam.** Wpisz w Pythonie z kontenera, a potem zmień liczby w pierwszej liście:

```python
import numpy as np
from api.main import softmax
softmax(np.array([2.0, 1.0, 0.0]))
softmax(np.array([5.0, 1.0, 0.0]))
```

Obejrzyj też `results/confusion_groups.png` i `results/worst_examples.png`.

**Pytania**

1. Dlaczego sama accuracy nie wystarcza?
2. Co się stanie, gdy obniżę próg z 0,96 do 0,5?
3. Dlaczego progu nie wolno wybrać na teście?

<details><summary>Odpowiedzi</summary>

1. Klasy mają różną liczbę zdjęć. Model słaby w rzadkich produktach nadal może mieć wysoką accuracy.
2. Mniej dobrych odpowiedzi zostanie odrzuconych, ale przejdzie więcej błędów. Zdjęcie świątyni dostałoby nazwę „Asparagus”, bo ma 0,52.
3. Test przestałby być uczciwym egzaminem, bo ustawienie byłoby dopasowane do niego.

</details>

---

## Lekcja 7. ONNX

Nauczony model żyje w PyTorch. To dobra biblioteka do uczenia, ale duża. Do samego odpowiadania nie jest potrzebna.

**ONNX** to format pliku z modelem. Porównanie: dokument można pisać w dużym edytorze, ale po zapisaniu do PDF otworzy go każdy mały czytnik. PyTorch to edytor, plik `.onnx` to PDF, a **ONNX Runtime** to czytnik.

W pliku `.onnx` są dwie rzeczy:

- **graf**, czyli lista działań i ich kolejność; mój ma 49 działań (węzłów),
- **wagi**, czyli 11,2 miliona liczb. Każda zajmuje 4 bajty, więc plik ma 44,9 MB.

Tak wygląda fragment grafu w programie Netron:

![Fragment grafu w programie Netron](assets/netron.png)

**Eksport** jest w `src/export_onnx.py`:

| Linia | Znaczenie |
|---|---|
| `example = torch.randn(2, 3, CROP, CROP)` | przykładowe wejście, z którym eksporter przechodzi przez sieć i zapisuje działania |
| `opset_version=18` | wersja listy dozwolonych działań |
| `input_names`, `output_names` | nazwy wejścia (`image`) i wyjścia (`logits`) |
| `dynamic_shapes` z `Dim("batch")` | plik przyjmie dowolną liczbę zdjęć naraz |
| `external_data=False` | wagi są w tym samym pliku |
| `onnx.checker.check_model` | sprawdza, czy plik jest poprawny |

**Sprawdzenie** jest w `src/check_onnx.py`. Te same 2485 zdjęć przechodzi przez PyTorch i przez ONNX Runtime. Wszystkie odpowiedzi są takie same, a prawdopodobieństwa różnią się najwyżej o 0,000006. Małe różnice biorą się z zaokrągleń, bo obie biblioteki liczą w innej kolejności.

**Zrób sam.** Uruchom model bez API i bez PyTorch:

```python
import numpy as np, onnxruntime as ort
from PIL import Image
from api.preprocess import preprocess
sesja = ort.InferenceSession("models/grocerylens_fp32.onnx")
sesja.get_inputs()[0].name, sesja.get_inputs()[0].shape
tensor = preprocess(Image.open("samples/banan.jpg"))
logity = sesja.run(None, {"image": tensor})[0]
logity.shape
logity.argmax(), logity.max()
```

Kształt `(1, 81)` to jedno zdjęcie i 81 wyników. Tak samo robi to `api/main.py`. Wpisz jeszcze `import torch`: pojawi się błąd, bo w kontenerze nie ma PyTorch, a model i tak działa.

Plik `models/grocerylens_fp32.onnx` możesz też obejrzeć na <https://netron.app>.

**Pytania**

1. Co jest w pliku `.onnx`?
2. Czym różni się ONNX od ONNX Runtime?
3. Po co dynamiczny batch?
4. Skąd wiadomo, że eksport niczego nie zepsuł?

<details><summary>Odpowiedzi</summary>

1. Graf działań i wagi.
2. ONNX to format pliku, a ONNX Runtime to program, który ten plik wykonuje.
3. Ten sam plik działa dla jednego zdjęcia w API i dla ośmiu naraz w pomiarze czasu.
4. Plik sprawdza `onnx.checker`, a `src/check_onnx.py` porównuje odpowiedzi z PyTorch na całym teście: 100% zgodnych.

</details>

---

## Lekcja 8. Kwantyzacja INT8

Waga w zwykłym modelu (**FP32**) to dokładna liczba z przecinkiem, 32 bity. **INT8** to liczba całkowita, 8 bitów, tylko 256 możliwych wartości. Kwantyzacja zamienia pierwsze na drugie. Plik jest 4 razy mniejszy, a procesor liczy szybciej.

Porównanie: linijka, która ma tylko 256 kresek. Każdą liczbę przesuwam do najbliższej kreski i zapisuję jej numer.

**Przykład na kartce**, liczba 2,249 z lekcji 2. Odstęp między kreskami (**skala**) to 0,01866, a zero leży na kresce 114 (**punkt zerowy**):

```
zapis:    2,249 / 0,01866 = 120,5 → 121,   121 + 114 = 235
odczyt:   (235 − 114) × 0,01866 = 2,258
błąd:     0,009
```

Skąd wiadomo, jaka ma być skala? Z **kalibracji**: przez model przechodzi 300 zdjęć z train, a program zapisuje, jak duże liczby pojawiają się w każdym miejscu sieci.

- **Statyczna** kwantyzacja (ta, której używam) liczy skale raz, przed użyciem.
- **Dynamiczna** liczy część skal przy każdym zdjęciu, więc jest wolniejsza.
- `per_channel=True` daje osobną skalę każdemu kanałowi wag, dzięki czemu zaokrąglenia są dokładniejsze.

| Model | Rozmiar | Accuracy | Czas jednego zdjęcia (mediana) |
|---|---|---|---|
| PyTorch | 44,9 MB | 85,2% | 7,6 ms |
| ONNX FP32 | 44,9 MB | 85,2% | 12,5 ms |
| ONNX INT8 dynamiczna | 11,3 MB | 85,2% | 7,4 ms |
| **ONNX INT8 statyczna** | **11,4 MB** | **85,6%** | **3,3 ms** |

Trzy wnioski:

- Sam ONNX nie przyspieszył modelu na moim komputerze. Zrobiła to dopiero kwantyzacja.
- INT8 nie jest „mądrzejszy” o 0,4 punktu. To przypadek, różnica mieści się w przedziale ufności.
- Czas mierzę 200 razy po 20 próbach na rozgrzewkę. **Mediana** to typowy czas, a w **p95** mieści się 95% prób.

**Zrób sam.** Policz to samo w Pythonie, potem zmień `x` na inną liczbę:

```python
skala, zero = 0.01866, 114
x = 2.249
zapis = round(x / skala) + zero
zapis, (zapis - zero) * skala
```

**Pytania**

1. Dlaczego plik jest mniejszy akurat około 4 razy?
2. Dlaczego kalibracja używa zdjęć z train, a nie z testu?
3. Co bym zrobił, gdyby jakość mocno spadła?

<details><summary>Odpowiedzi</summary>

1. Jedna waga zajmuje 1 bajt zamiast 4.
2. Kalibracja wpływa na model, a test nie może na niego wpływać.
3. Więcej zdjęć do kalibracji, inna metoda kalibracji albo pominięcie warstw, które tracą najwięcej.

</details>

---

## Lekcja 9. API

**API** to sposób, w jaki inne programy mogą zapytać model. Działa jak okienko w urzędzie: podaję zdjęcie, dostaję odpowiedź w formacie JSON. Zbudowałem je w **FastAPI**.

| Adres | Co robi |
|---|---|
| `GET /health` | mówi, że serwer działa |
| `GET /model-info` | nazwa modelu, 81 klas, próg, wyniki |
| `POST /predict` | przyjmuje zdjęcie i zwraca odpowiedź |
| `GET /` | strona do klikania, pyta `/predict` |

Droga zdjęcia w funkcji `predict` (`api/main.py`), po kolei:

1. Czy to JPEG, PNG albo WebP? Jeśli nie: błąd **415**.
2. Czy plik nie jest za duży? Jeśli jest: **413**.
3. Czy to naprawdę zdjęcie? Jeśli nie: **400**.
4. `exif_transpose` obraca zdjęcie, jeśli telefon zapisał je bokiem.
5. `preprocess` robi tensor (lekcja 2).
6. `session.run` daje 81 logitów (lekcja 7).
7. `softmax` zamienia je na prawdopodobieństwa (lekcja 6).
8. `np.argsort` wybiera trzy najlepsze klasy.
9. Poniżej progu etykietą jest `unknown`.

Model wczytuje się raz, przy starcie serwera (funkcja `lifespan`), a nie przy każdym zdjęciu.

**Zrób sam.** W drugim oknie terminala (w PowerShell zamiast `curl` wpisz `curl.exe`):

```bash
curl -F "file=@samples/banan.jpg" http://localhost:8000/predict
curl -F "file=@README.md;type=text/plain" http://localhost:8000/predict
```

Potem otwórz `api/main.py` i wskaż palcem wszystkie dziewięć kroków.

**Pytania**

1. Dlaczego model wczytuje się tylko raz?
2. Co dostanie ktoś, kto wyśle plik tekstowy?
3. Gdzie w kodzie powstaje odpowiedź `unknown`?

<details><summary>Odpowiedzi</summary>

1. Wczytanie trwa dłużej niż sama odpowiedź, więc każde zapytanie byłoby wolniejsze.
2. Kod 415 i komunikat, jakie pliki są dozwolone.
3. W linii `label = ...`, gdzie najwyższe prawdopodobieństwo porównuję z progiem.

</details>

---

## Lekcja 10. Docker i testy

**Docker** rozwiązuje problem „u mnie działa”. Pakuje program razem z Pythonem i bibliotekami do **obrazu**. Uruchomiony obraz to **kontener**. Porównanie: obraz to przepis z gotowymi składnikami, kontener to ugotowane danie.

`docker/Dockerfile` po kolei:

| Linia | Znaczenie |
|---|---|
| `FROM python:3.12-slim` | zacznij od małego systemu z Pythonem |
| `COPY api/requirements.txt`, `RUN pip install` | zainstaluj biblioteki, bez PyTorch |
| `COPY api/`, `models/`, `samples/` | dodaj kod, modele i przykłady |
| `USER appuser` | nie działaj jako administrator |
| `EXPOSE 8000` | informacja, że serwer używa portu 8000 |
| `HEALTHCHECK` | co 30 sekund sprawdź `/health` |
| `CMD` | uruchom serwer |

Biblioteki są przed kodem celowo. Po zmianie kodu Docker nie instaluje ich od nowa.

`docker-compose.yml` zapisuje ustawienia uruchomienia, dlatego wystarcza jedno polecenie: `docker compose up`.

**Testy** to małe programy, które sprawdzają projekt. Jest ich 48:

| Plik | Co sprawdza |
|---|---|
| `tests/test_data.py` | części zbioru się nie mieszają |
| `tests/test_preprocess.py` | API przygotowuje zdjęcie tak samo jak uczenie |
| `tests/test_onnx.py` | pliki ONNX są poprawne i zgodne z PyTorch |
| `tests/test_api.py` | dobre odpowiedzi i kody błędów |

**Zrób sam.** Zatrzymaj projekt (`Ctrl+C`), uruchom `docker compose up` jeszcze raz i zmierz, po ilu sekundach strona działa. Potem uruchom model FP32: `MODEL_VARIANT=fp32 docker compose up`, a w PowerShell najpierw `$env:MODEL_VARIANT="fp32"`.

**Pytania**

1. Czym różni się obraz od kontenera?
2. Dlaczego w obrazie nie ma PyTorch?
3. Po co test zgodności preprocessingu?

<details><summary>Odpowiedzi</summary>

1. Obraz to gotowa paczka na dysku, kontener to jej uruchomiona kopia.
2. Do odpowiadania wystarcza ONNX Runtime. PyTorch dodałby setki megabajtów.
3. Preprocessing jest napisany dwa razy: w torchvision do uczenia i w NumPy do API. Test pilnuje, że wynik jest ten sam.

</details>

---

## Cały projekt w minutę

Gdy umiesz powiedzieć to własnymi słowami, bez patrzenia, znasz projekt:

> Rozpoznaję 81 produktów spożywczych ze zdjęcia. Wziąłem sieć ResNet-18 nauczoną na ImageNet i nauczyłem ją na 2494 zdjęciach. Na teście ma 85,2%. Zwykła walidacja pokazywała 98,6%, bo zdjęcia były z tych samych sklepów, więc oddzieliłem całe sceny i wyszło 85,9%. Model zapisałem w ONNX i sprawdziłem, że odpowiada tak samo jak w PyTorch. Kwantyzacja do INT8 zmniejszyła go z 44,9 do 11,4 MB i skróciła czas z 7,6 do 3,3 ms bez straty jakości. Model działa w API w FastAPI, a całość uruchamia `docker compose up`. Gdy model nie jest pewny, odpowiada `unknown`.

Dalej: [jak sprawdzić projekt](SPRAWDZENIE.md), [dziennik decyzji](DECISIONS.md), [analiza błędów](ERROR_ANALYSIS.md) i [raport](report/2026_AiPO_Raport_Dawid_Olko.pdf).
